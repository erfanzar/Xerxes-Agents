// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import type { SupervisorConfirmation } from '../../client/hubParsers.js'
import { ConfirmationCard } from '../components/XerxesTab.js'
import { settle } from './fakes.js'
import { renderEl } from './renderHelpers.js'
import { createLiveMobileHarness, reconnectHarness } from './support/mobileHarness.js'

const AT = '2026-10-24T10:00:00.000Z', CHAT = 'owner-chat'
const message = (id: string, thread_id: string) => ({ id, thread_id, role: 'xerxes', text: id, at: AT })
const card = { id: 'c1', tool: 'workspace.run', summary: 'Run workspace command: echo…', targets: [], state: 'pending' }

describe("the owner's own chat on the phone", () => {
  it('keeps Team messages out of the private chat and reads the full request before it can be confirmed', async () => {
    let confirmations: Record<string, unknown>[] = []
    const h = await createLiveMobileHarness(undefined, { start: true, selfUserId: 'u1', handlers: {
      'supervisor.thread.open': () => ({ thread_id: CHAT, busy: false, messages: [message('m1', CHAT)], confirmations }),
    } })
    const view = () => h.store.getSnapshot().supervisor
    h.socket.event('supervisor.thread_event', { thread_id: 'shared', message: message('team-before', 'shared') })
    await h.controller.supervisorOpen(); await settle()
    expect(view().threadId).toBe(CHAT); expect(view().messages.map(m => m.id)).toEqual(['m1'])

    h.socket.event('supervisor.thread_event', { thread_id: 'shared', message: message('team-after', 'shared') })
    h.socket.event('supervisor.confirmation', { thread_id: 'shared', confirmation: { ...card, id: 'team-card' } })
    h.socket.event('supervisor.thread_event', { thread_id: CHAT, message: message('m2', CHAT) })
    expect(view().messages.map(m => m.id)).toEqual(['m1', 'm2']); expect(view().confirmations).toEqual([])

    confirmations = [{ ...card, detail: 'command: echo\nargs: ["all of it"]' }]
    const live = { thread_id: CHAT, confirmation: { ...card, needs_detail: true }, refresh: true }
    h.socket.event('supervisor.thread_event', live)
    expect(view().confirmations[0]).toMatchObject({ needsDetail: true })
    await settle()
    expect(view().confirmations[0]?.detail).toContain('all of it'); expect(view().confirmations[0]?.needsDetail).toBeUndefined()
    // A later live update does not take the request away again.
    h.socket.event('supervisor.thread_event', { ...live, refresh: false })
    expect(view().confirmations[0]?.detail).toContain('all of it'); expect(view().confirmations[0]?.needsDetail).toBeUndefined()
  })

  it('recovers by itself when the computer comes back, and keeps asking for a full request it could not read', async () => {
    let offline = true, confirmations: Record<string, unknown>[] = []
    const h = await createLiveMobileHarness(undefined, { start: true, clock: true, selfUserId: 'u1', handlers: {
      'supervisor.thread.open': () => offline ? { __error: { code: 'unavailable', message: 'Not connected' } } : { thread_id: CHAT, busy: false, messages: [message('m1', CHAT)], confirmations },
    } })
    const view = () => h.store.getSnapshot().supervisor
    await h.controller.supervisorOpen(); await settle(); expect(view().phase).toBe('error')
    offline = false; h.socket.event('supervisor.thread_event', { thread_id: CHAT, refresh: true }); await settle()
    expect(view().phase).toBe('ready'); expect(view().messages.map(m => m.id)).toEqual(['m1'])

    offline = true; confirmations = [{ ...card, detail: 'command: echo' }]
    h.socket.event('supervisor.thread_event', { thread_id: CHAT, confirmation: { ...card, needs_detail: true }, refresh: true }); await settle()
    expect(view().confirmations[0]?.needsDetail).toBe(true)
    offline = false; h.timers.advance(3_000); await settle()
    expect(view().confirmations[0]).toMatchObject({ detail: 'command: echo' }); expect(view().confirmations[0]?.needsDetail).toBeUndefined()
  })

  it('slows down while the full request cannot be read, and stops when this device may not read it', async () => {
    let code: string | undefined
    // Every request needs an answer: unanswered ones time out, and the phone then replaces the connection.
    const none = () => ({ __error: { code: 'unsupported', message: 'Not on this Hub' } })
    const h = await createLiveMobileHarness(undefined, { start: true, clock: true, selfUserId: 'u1', handlers: {
      'supervisor.autopilot.get': none, 'supervisor.watch.list': none, 'supervisor.config.get': none,
      'supervisor.thread.open': () => code ? { __error: { code, message: 'No' } } : { thread_id: CHAT, busy: false, messages: [], confirmations: [] },
    } })
    await h.controller.supervisorOpen(); await settle()
    const opens = () => h.hub.all('supervisor.thread.open').length
    const wait = async (seconds: number) => { for (let i = 0; i < seconds; i += 1) { h.timers.advance(1_000); await settle() } }
    code = 'unavailable'
    h.socket.event('supervisor.thread_event', { thread_id: CHAT, confirmation: { ...card, needs_detail: true }, refresh: true }); await settle()
    const first = opens(); await wait(120)
    expect(opens() - first).toBeGreaterThanOrEqual(3); expect(opens() - first).toBeLessThanOrEqual(8)
    code = 'forbidden'; await wait(40)
    const refused = opens(); await wait(120); expect(opens()).toBe(refused)
  })

  it('remembers which answer failed, so trying again never turns a cancel into a confirm', async () => {
    let refuse: string | undefined = 'forbidden'
    const h = await createLiveMobileHarness(undefined, { start: true, selfUserId: 'u1', handlers: {
      'supervisor.thread.open': () => ({ thread_id: CHAT, busy: false, messages: [], confirmations: [{ ...card, detail: 'command: echo' }] }),
      'supervisor.confirmation.respond': () => refuse ? { __error: { code: refuse, message: 'Not allowed' } } : { confirmation: { id: 'c1', state: 'failed', message: 'The command failed' } },
    } })
    await h.controller.supervisorOpen(); await settle()
    await h.controller.supervisorRespond('c1', 'cancel'); await settle()
    const failed = h.store.getSnapshot().supervisor.confirmations[0]!
    expect(failed).toMatchObject({ state: 'failed', failedDecision: 'cancel' })
    const html = (item: SupervisorConfirmation) => renderEl(<ConfirmationCard item={item} canAct onRespond={() => undefined} />)
    expect(html(failed)).toContain('>Try cancelling again<')
    expect(html({ ...failed, failedDecision: 'confirm' })).toContain('>Try again<')
    expect(html({ ...failed, failedDecision: 'confirm', localOnly: true })).not.toContain('>Try again<')
    // A temporary outage during the retry keeps the button, for the same answer.
    refuse = 'unavailable'; await h.controller.supervisorRespond('c1', 'cancel'); await settle()
    const again = h.store.getSnapshot().supervisor.confirmations[0]!
    expect(again).toMatchObject({ state: 'failed', failedDecision: 'cancel' }); expect(html(again)).toContain('>Try cancelling again<')
    // The next answer arrives, but the action itself fails. That is settled, so there is nothing to send again.
    refuse = undefined; await h.controller.supervisorRespond('c1', 'confirm'); await settle()
    const ended = h.store.getSnapshot().supervisor.confirmations[0]!
    expect(ended).toMatchObject({ state: 'failed', message: 'The command failed' }); expect(ended.failedDecision).toBeUndefined()
    expect(html(ended)).not.toMatch(/>Try (?:again|cancelling again)</)
  })

  it('ends a card whose outcome is no longer listed instead of leaving it in progress', async () => {
    let listed = true
    const h = await createLiveMobileHarness(undefined, { start: true, selfUserId: 'u1', handlers: {
      'supervisor.thread.open': () => ({ thread_id: CHAT, busy: false, messages: [], confirmations: listed ? [{ ...card, detail: 'command: echo' }] : [] }),
      'supervisor.confirmation.respond': () => ({ confirmation: { id: 'c1', state: 'confirming' } }),
      'supervisor.action.status': () => ({ __error: { code: 'not_found', message: 'no such confirmation' } }),
    } })
    const shown = () => h.store.getSnapshot().supervisor.confirmations.find(c => c.id === 'c1')
    await h.controller.supervisorOpen(); await settle()
    await h.controller.supervisorRespond('c1', 'confirm'); await settle()
    expect(shown()?.state).toBe('confirming')
    listed = false; await reconnectHarness(h, h.socket); await settle()
    expect(shown()).toMatchObject({ state: 'failed', message: expect.stringContaining('no longer listed') })
  })

  it('keeps a settled card settled when a late answer says it is still in progress', async () => {
    const h = await createLiveMobileHarness(undefined, { start: true, selfUserId: 'u1', handlers: {
      'supervisor.thread.open': () => ({ thread_id: CHAT, busy: false, messages: [], confirmations: [{ ...card, detail: 'command: echo' }] }),
      'supervisor.confirmation.respond': (_params, socket) => {
        socket.event('supervisor.thread_event', { thread_id: CHAT, confirmation: { ...card, state: 'confirmed' } })
        return { confirmation: { id: 'c1', state: 'confirming' } }
      },
    } })
    await h.controller.supervisorOpen(); await settle()
    await h.controller.supervisorRespond('c1', 'confirm'); await settle()
    expect(h.store.getSnapshot().supervisor.confirmations[0]?.state).toBe('confirmed')
  })

  it('keeps a settled card settled through a late error and a status check that no longer lists it', async () => {
    const confirmed = { thread_id: CHAT, confirmation: { ...card, state: 'confirmed' } }
    let listed = true, late = true
    const h = await createLiveMobileHarness(undefined, { start: true, selfUserId: 'u1', handlers: {
      'supervisor.thread.open': () => ({ thread_id: CHAT, busy: false, messages: [], confirmations: listed ? [{ ...card, detail: 'command: echo' }] : [] }),
      'supervisor.confirmation.respond': (_params, socket) => {
        if (!late) return { confirmation: { id: 'c1', state: 'confirming' } }
        socket.event('supervisor.thread_event', confirmed)
        return { __error: { code: 'forbidden', message: 'Too late' } }
      },
      'supervisor.action.status': () => ({ __error: { code: 'not_found', message: 'no such confirmation' } }),
    } })
    const state = () => h.store.getSnapshot().supervisor.confirmations.find(c => c.id === 'c1')?.state
    await h.controller.supervisorOpen(); await settle()
    await h.controller.supervisorRespond('c1', 'confirm'); await settle()
    expect(state()).toBe('confirmed')

    late = false
    await h.controller.supervisorRespond('c1', 'confirm'); await settle()
    expect(state()).toBe('confirming')
    h.socket.event('supervisor.thread_event', confirmed); expect(state()).toBe('confirmed')
    listed = false; await reconnectHarness(h, h.socket); await settle()
    expect(state()).toBe('confirmed')
  })

  it('offers Confirm only when the whole request is on screen and may be approved here', () => {
    const base: SupervisorConfirmation = { id: 'c1', tool: 'workspace.run', summary: 'Run…', targets: [], state: 'pending' }
    const html = (extra: Partial<SupervisorConfirmation>) => renderEl(<ConfirmationCard item={{ ...base, ...extra }} canAct onRespond={() => undefined} />)
    const confirm = /<button[^>]*btn-primary[^>]*>Confirm<\/button>/
    expect(html({ needsDetail: true }).match(confirm)?.[0]).toContain('disabled')
    expect(html({ detail: 'command: ls' })).toContain('command: ls'); expect(html({ detail: 'command: ls' }).match(confirm)?.[0]).not.toContain('disabled')
    expect(html({ localOnly: true })).not.toMatch(confirm); expect(html({ localOnly: true })).toContain('on your computer'); expect(html({ localOnly: true })).toContain('>Cancel<')
  })
})
