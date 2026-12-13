// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { autopilotThreadId } from '../../client/autopilot.js'
import { createHubController } from '../../client/hubController.js'
import { parseAutopilotView } from '../../client/hubParsers.js'
import { createHubStore } from '../../client/hubStore.js'
import { settle, type FakeSocket, type Reply } from './fakes.js'
import { createLiveMobileHarness, makeAutopilotRowWire, makeFakeConnection } from './support/mobileHarness.js'

const ROW = makeAutopilotRowWire({ instruction: '', expires_at: null })
const OWNER_VIEW = { can_edit: true, workspaces: [ROW] }
const NOW_ISO = '2026-10-24T10:00:00.000Z'
type HMap = Record<string, (p: Record<string, unknown>, s: FakeSocket) => Reply>
const liveThread = (handlers: HMap = {}, selfUserId?: string) => createLiveMobileHarness(undefined, { start: true, handlers, ...(selfUserId === undefined ? {} : { selfUserId }) })
const startFake = () => {
  const fake = makeFakeConnection(), store = createHubStore(); createHubController({ connection: fake.connection, store }).start()
  store.dispatch({ type: 'self', userId: 'u1' }); return { fake, store }
}

describe('autopilot thread controller', () => {
  it('uses the id autopilot-<selfUserId>', () => { expect(autopilotThreadId('u1')).toBe('autopilot-u1') })
  it('the owner opens autopilot-<self> and gets its messages and cards', async () => {
    const h = await liveThread({ 'supervisor.thread.open': p => ({ thread_id: p.thread_id, busy: false, messages: [{ id: 'm1', role: 'system', text: 'Autopilot: woke for a question in “Fix”.', at: NOW_ISO }], confirmations: [{ id: 'c1', tool: 'task.start', summary: 'Start', state: 'pending' }, { id: 'c2', tool: 'task.steer', summary: 'Steer', state: 'confirmed', auto: true, confirmed_by: 'Ann' }] }) }, 'u1')
    h.store.dispatch({ type: 'autopilotView', view: parseAutopilotView(OWNER_VIEW)! })
    await h.controller.autopilotThreadOpen()
    expect(h.hub.all('supervisor.thread.open')[0]?.params).toEqual({ thread_id: 'autopilot-u1' })
    const thread = h.store.getSnapshot().autopilotThread
    expect(thread).toMatchObject({ phase: 'ready', threadId: 'autopilot-u1' })
    expect(thread.messages.map(m => m.id)).toEqual(['m1'])
    expect(thread.confirmations.map(c => [c.id, c.state, c.auto === true])).toEqual([['c1', 'pending', false], ['c2', 'confirmed', true]])
    expect([h.store.getSnapshot().supervisor.messages, h.store.getSnapshot().supervisor.confirmations]).toEqual([[], []])
  })
  it('loading Autopilot as the owner with an active workspace opens the thread by itself', async () => {
    const h = await liveThread({ 'supervisor.autopilot.get': () => OWNER_VIEW, 'supervisor.thread.open': p => ({ thread_id: p.thread_id, messages: [], confirmations: [] }) }, 'u1')
    await h.controller.loadAutopilot(); await settle()
    expect(h.hub.all('supervisor.thread.open').map(f => f.params)).toEqual([{ thread_id: 'autopilot-u1' }])
    expect(h.store.getSnapshot().autopilotThread.phase).toBe('ready')
  })
  it('a non-owner never requests the thread', async () => {
    const h = await liveThread({ 'supervisor.autopilot.get': () => ({ can_edit: false, workspaces: [ROW] }), 'supervisor.thread.open': () => ({ thread_id: 'x', messages: [], confirmations: [] }) }, 'u2')
    await h.controller.loadAutopilot(); await h.controller.autopilotThreadOpen(); await settle()
    expect(h.hub.all('supervisor.thread.open')).toHaveLength(0); expect(h.store.getSnapshot().autopilotThread.phase).toBe('idle')
  })
  it('no active workspace means no request; not_found hides the view and is never asked again', async () => {
    const quiet = await liveThread({ 'supervisor.autopilot.get': () => ({ can_edit: true, workspaces: [{ ...ROW, enabled: false, active: false }] }) }, 'u1')
    await quiet.controller.loadAutopilot(); await settle(); expect(quiet.hub.all('supervisor.thread.open')).toHaveLength(0)
    const h = await liveThread({ 'supervisor.autopilot.get': () => OWNER_VIEW, 'supervisor.thread.open': () => ({ __error: { code: 'not_found', message: 'no such thread' } }) }, 'u1')
    await h.controller.loadAutopilot(); await settle(); expect(h.store.getSnapshot().autopilotThread.phase).toBe('hidden')
    await h.controller.loadAutopilot(); await h.controller.autopilotThreadOpen(); await settle(); expect(h.hub.all('supervisor.thread.open')).toHaveLength(1)
  })
  it('routes thread_event and confirmation events by thread_id, never mixing the two threads', () => {
    const { fake, store } = startFake()
    fake.notice('supervisor.thread_event', { thread_id: 'autopilot-u1', message: { id: 'a1', role: 'system', text: 'Autopilot: woke for …', at: NOW_ISO } })
    fake.notice('supervisor.confirmation', { thread_id: 'autopilot-u1', confirmation: { id: 'c1', tool: 'task.start', summary: 'Start', state: 'pending' } })
    fake.notice('supervisor.thread_event', { thread_id: 'autopilot-u1', confirmation: { id: 'c2', tool: 'task.steer', summary: 'Steer', state: 'confirmed', auto: true, confirmed_by: 'Ann' } })
    fake.notice('supervisor.thread_event', { thread_id: 'shared', message: { id: 's1', role: 'user', text: 'hello', at: NOW_ISO } })
    fake.notice('supervisor.confirmation', { thread_id: 'shared', confirmation: { id: 'c9', tool: 'task.stop', summary: 'Stop', state: 'pending' } })
    fake.notice('supervisor.thread_event', { thread_id: 'autopilot-u2', message: { id: 'o1', role: 'system', text: 'not mine', at: NOW_ISO } })
    fake.notice('supervisor.confirmation', { thread_id: 'autopilot-u2', confirmation: { id: 'o2', tool: 'task.stop', summary: 'Stop', state: 'pending' } })
    const { autopilotThread, supervisor } = store.getSnapshot()
    expect([autopilotThread.messages.map(m => m.id), autopilotThread.confirmations.map(c => c.id), supervisor.messages.map(m => m.id), supervisor.confirmations.map(c => c.id)]).toEqual([['a1'], ['c1', 'c2'], ['s1'], ['c9']])
  })
  it('tracks the working flag of the Autopilot thread without touching the shared one', () => {
    const { fake, store } = startFake()
    fake.notice('supervisor.thread_event', { thread_id: 'autopilot-u1', activity: 'working' })
    expect(store.getSnapshot().autopilotThread.working).toBe(true); expect(store.getSnapshot().supervisor.working).toBeFalsy()
    fake.notice('supervisor.thread_event', { thread_id: 'autopilot-u1', activity: 'idle' }); expect(store.getSnapshot().autopilotThread.working).toBe(false)
  })
  it('confirming a card in the Autopilot thread sends that thread_id and updates only that thread', async () => {
    const h = await liveThread({ 'supervisor.confirmation.respond': () => ({ thread_id: 'autopilot-u1', confirmation: { id: 'c1', tool: 'task.start', summary: 'Start', state: 'confirmed' } }) }, 'u1')
    h.store.dispatch({ type: 'autopilotThreadConfirmations', confirmations: [{ id: 'c1', tool: 'task.start', summary: 'Start', targets: [], state: 'pending' }] })
    h.store.dispatch({ type: 'supervisorConfirmations', confirmations: [{ id: 'c1', tool: 'other', summary: 'Shared card with same id', targets: [], state: 'pending' }] })
    await h.controller.autopilotThreadRespond('c1', 'confirm')
    expect(h.hub.all('supervisor.confirmation.respond')[0]?.params).toMatchObject({ confirmation_id: 'c1', decision: 'confirm', thread_id: 'autopilot-u1' })
    expect([h.store.getSnapshot().autopilotThread.confirmations[0]?.state, h.store.getSnapshot().supervisor.confirmations[0]?.state]).toEqual(['confirmed', 'pending'])
  })
  it('shows the Hub\'s "choose a new expiry" refusal and keeps the save visible', async () => {
    const h = await liveThread({ 'supervisor.autopilot.set': () => ({ __error: { code: 'invalid_request', message: 'choose a new expiry' } }) })
    expect(await h.controller.setAutopilot({ workspaceId: 'w1', enabled: true, instruction: '' })).toBe(false)
    expect(h.hub.all('supervisor.autopilot.set')[0]?.params).toEqual({ workspace_id: 'w1', enabled: true, instruction: '' })
    expect(h.store.getSnapshot().autopilot).toMatchObject({ saveError: 'choose a new expiry', unsupported: false })
    expect('savingId' in h.store.getSnapshot().autopilot).toBe(false)
  })
})
