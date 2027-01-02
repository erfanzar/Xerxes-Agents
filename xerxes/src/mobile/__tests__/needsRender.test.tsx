// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import type { HubState } from '../../client/hubStore.js'
import { taskKey } from '../../client/hubTypes.js'
import { createNeedsClient, type NeedItem, type NeedsClient } from '../../client/needs.js'
import type { PendingInteraction } from '../../client/sessionFold.js'
import { NeedSheet } from '../components/NeedRows.js'
import { homeNeeds } from '../needs.js'
import { settle } from './fakes.js'
import { liveState, minutesAgo, stubController, summary } from './helpers.js'
import { plainHtml, render, renderEl } from './renderHelpers.js'
import { createLiveMobileHarness } from './support/mobileHarness.js'

const wire = (id: string, extra: Record<string, unknown> = {}) => ({ id, kind: 'failed', title: `Need ${id}`, since: minutesAgo(5), can_dismiss: true, ...extra })
const item = (id: string, extra: Partial<NeedItem> = {}): NeedItem => ({ id, kind: 'failed', title: `Need ${id}`, since: minutesAgo(5), canDismiss: true, ...extra })
const listOf = async (reply: unknown): Promise<NeedsClient> => {
  const client = createNeedsClient({ allowed: () => true, request: async () => reply })
  await client.load(); return client
}
const page = (state: HubState, needs: NeedsClient): string => plainHtml(render(state, '/', { controller: stubController({ needs }) }))
const main = (html: string): string => html.slice(html.indexOf('<main'), html.indexOf('</main>'))

const ask: PendingInteraction = { id: 'r1', kind: 'permission', toolName: 'exec_command', title: 'Allow this action?', description: '', command: 'rm -rf build', inputs: [], detailsHidden: false, questions: [] }
const waiting = (): HubState => ({
  ...liveState([summary({ id: 's1', title: 'Clean up', status: 'needs_you', pendingCount: 1, interactionIds: ['r1'] })]),
  requests: { [taskKey('w1', 's1')]: { phase: 'ready', signature: '1:r1', items: [ask], complete: true, decisions: {} } },
})
/** The runtime's project IDs differ from the Hub's, as they do in real use. */
const asked = wire('task:local:s1:r1', { kind: 'approval', can_dismiss: false, workspace_id: 'local', task_id: 's1', request_id: 'r1' })

describe('the phone and the shared list', () => {
  it('shows a request once, adds the rest of the list, and counts the same on the tab', async () => {
    const html = page(waiting(), await listOf({ needs: [asked, wire('job', { kind: 'job' }), wire('old', { kind: 'expired', card_id: 'c' })], hidden: [] }))
    expect(html).toContain('>3 need you<'); expect(html).toContain('3<span class="visually-hidden"> waiting for you')
    expect(html.match(/rm -rf build/g)).toHaveLength(1)
    for (const s of ['Need job', 'Need old', 'Expired before you answered', '>Snooze<']) expect(html).toContain(s)
    expect(html).not.toContain('Need task:local')
  })

  it('hides what was snoozed or dismissed on another device, and nothing else', async () => {
    const snoozed = main(page(waiting(), await listOf({ needs: [], hidden: [asked] })))
    expect(snoozed).not.toContain('rm -rf build'); expect(snoozed).toContain('>All clear<')
    // The list has not caught up with this request yet.
    expect(main(page(waiting(), await listOf({ needs: [], hidden: [{ ...asked, request_id: 'r0' }] })))).toContain('rm -rf build')
    const failed = liveState([summary({ id: 'f', title: 'Broken', status: 'failed' })])
    expect(main(page(failed, await listOf({ needs: [], hidden: [] })))).toContain('Broken')
    expect(main(page(failed, await listOf({ needs: [], hidden: [wire('f1', { task_id: 'f' })] })))).not.toContain('Broken')
  })

  it('does not bring back a request that was just answered here', () => {
    const before = waiting(), key = taskKey('w1', 's1')
    const state: HubState = { ...before, tasks: liveState([summary({ id: 's1' })]).tasks, requests: { [key]: { ...before.requests[key]!, items: [], decisions: { r1: { phase: 'resolved', decision: 'once' } } } } }
    expect(homeNeeds(state, { items: [item('a', { kind: 'approval', taskId: 's1', requestId: 'r1' })], hidden: [] }).count).toBe(0)
  })

  it('never says All clear when the list could not be read', async () => {
    const html = main(page(liveState([summary({ id: 'a' })]), await listOf({ broken: true })))
    expect(html).not.toContain('All clear'); expect(html).toContain('Could not check everything that needs you')
  })

  it('does not say All clear before it knows whether this is the owner', () => {
    const unread = createNeedsClient({ allowed: () => false, request: async () => ({}) }), base = liveState([summary({ id: 'a' })])
    const at = (autopilot: Partial<HubState['autopilot']>, watch: Partial<HubState['watch']>): string =>
      main(page({ ...base, autopilot: { ...base.autopilot, ...autopilot }, watch: { ...base.watch, ...watch } }, unread))
    for (const phase of ['loading', 'error'] as const) expect(at({ phase }, { phase })).not.toContain('All clear')
    // Someone who is not the owner has no such list, so there is nothing to wait for.
    expect(at({ phase: 'ready', canEdit: false }, { phase: 'error' })).toContain('>All clear<')
    expect(at({ phase: 'ready', unsupported: true }, { phase: 'ready', unsupported: true })).toContain('>All clear<')
  })

  it('still shows the list when the tasks could not be loaded', async () => {
    const state: HubState = { ...liveState([]), inboxLoaded: false, inboxError: 'Offline' }
    const html = main(page(state, await listOf({ needs: [wire('job', { kind: 'job' })], hidden: [] })))
    expect(html).toContain('>1 needs you<'); expect(html).toContain('Need job')
  })

  it('offers only what can be done with an item', () => {
    const sheet = (need: NeedItem, extra: Partial<Parameters<typeof NeedSheet>[0]> = {}): string =>
      renderEl(<NeedSheet need={need} busy={false} live onChange={async () => true} onClose={() => {}} {...extra} />)
    const expired = sheet(item('e', { kind: 'expired', cardId: 'c', canAskAgain: true }))
    for (const s of ['nothing ran', '>Ask again<', '>Snooze 1 hour<', '>Snooze 1 day<', '>Dismiss<']) expect(expired).toContain(s)
    const card = sheet(item('c', { kind: 'card', cardId: 'c', canDismiss: false }), { open: { label: 'Open the Xerxes chat', go: () => {} } })
    expect(card).toContain('>Open the Xerxes chat<'); expect(card).not.toContain('>Dismiss<'); expect(card).not.toContain('>Ask again<')
    expect(sheet(item('f'), { live: false })).toMatch(/<button[^>]*disabled[^>]*>.*Snooze 1 hour/)
  })

  it('reads the list for the owner, follows its changes, and sends a snooze once', async () => {
    const h = await createLiveMobileHarness(hub => {
      hub.handlers.set('supervisor.thread.open', () => ({ thread_id: 'owner-chat', messages: [], confirmations: [] }))
      hub.handlers.set('supervisor.autopilot.get', () => ({ can_edit: true, workspaces: [] }))
      hub.handlers.set('supervisor.watch.list', () => ({ can_edit: true, watches: [] }))
      hub.handlers.set('supervisor.needs.list', () => ({ needs: [wire('a')], hidden: [] }))
      hub.handlers.set('supervisor.needs.update', () => ({ needs: [], hidden: [wire('a')] }))
    }, { start: true })
    try {
      await h.controller.supervisorOpen(); await settle()
      await h.controller.needs.load()
      expect(h.controller.needs.getSnapshot().items.map(i => i.id)).toEqual(['a'])
      // Something changed on the Mac. The notice carries no data, so the list is read again.
      h.hub.handlers.set('supervisor.needs.list', () => ({ needs: [wire('a'), wire('b')], hidden: [] }))
      h.hub.sockets.at(-1)!.event('supervisor.thread_event', { thread_id: 'owner-chat', needs_changed: true })
      await settle()
      expect(h.controller.needs.getSnapshot().items.map(i => i.id)).toEqual(['a', 'b'])
      expect(await h.controller.needs.update({ id: 'a', action: 'snooze', minutes: 60 })).toBe(true)
      expect(h.hub.all('supervisor.needs.update').map(c => c.params)).toEqual([{ id: 'a', action: 'snooze', minutes: 60 }])
      expect(h.controller.needs.getSnapshot()).toMatchObject({ items: [], hidden: [{ id: 'a' }] })
    } finally { h.controller.dispose() }
  })
})
