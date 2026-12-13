// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { AGENTS_REFRESH_MS, AGENT_DETAIL_REFRESH_MS, createHubController } from '../../client/hubController.js'
import { parseHistoryPage } from '../../client/hubParsers.js'
import { createHubStore, reduceHub, type HubState } from '../../client/hubStore.js'
import { EMPTY_TAIL, foldAll, foldSessionEvent } from '../../client/sessionFold.js'
import { createResumeGate } from '../pwa/resumeGate.js'
import { PUSH_CHANGED_MESSAGE, installServiceWorker, safeTaskPath, type SwClient, type SwScope } from '../pwa/swCore.js'
import { parseRoute } from '../routes.js'
import { batch, ev, goLive, harness, settle, type FakeHub } from './fakes.js'
import { hubEvent, liveState, summary } from './helpers.js'
import { createLiveMobileHarness, reconnectHarness } from './support/mobileHarness.js'

const ORIGIN = 'https://hub.example'
const page = (actions: readonly unknown[]) => ({ history: { actions, before: null, has_more: false } })
const msg = (id: string, role: string, content: string) => ({ id, messages: [{ role, content }], executions: [], thinking: [] })
const selectedState = (): HubState => reduceHub(liveState([summary({ id: 's1', status: 'working' })]), { type: 'select', workspaceId: 'w1', sessionId: 's1' })
const taskHarness = (extra: (hub: FakeHub) => void, start: boolean, summaries = [summary({ id: 's1', status: 'working' })]) => createLiveMobileHarness(hub => {
  hub.handlers.set('hub.events.read', () => ({ watermark: 'live-edge' })); hub.handlers.set('hub.presence.update', () => ({}))
  hub.handlers.set('hub.history', () => page([msg('0:message', 'user', 'q')])); hub.handlers.set('agents.list', () => ({ agents: [] }))
  extra(hub)
}, { start, clock: true, initialState: liveState(summaries) })

describe('P2-1: heartbeat probes do not resync; foreground probes do', () => {
  it('a quiet visible phone re-reads nothing on the heartbeat, and a resync keeps a failed send', async () => {
    const h = harness({ heartbeatMs: 25_000 }); let lists = 0
    h.hub.handlers.set('hub.workspaces.list', () => ({ workspaces: (++lists, []) }))
    const socket = await goLive(h), store = createHubStore(selectedState())
    store.dispatch({ type: 'send', state: { phase: 'failed', message: 'Offline. Nothing was sent.' }, workspaceId: 'w1', sessionId: 's1' })
    const controller = createHubController({ connection: h.conn, store, timers: h.timers, now: () => h.timers.now }); controller.start()
    for (let i = 0; i < 4; i += 1) { h.timers.advance(25_000); await settle() }
    expect(socket.framesFor('hub.hello').length).toBeGreaterThanOrEqual(4); expect(lists).toBe(0)
    await controller.resync(); await settle(); expect([lists, store.getSnapshot().selected?.send.phase]).toEqual([1, 'failed'])
    await reconnectHarness(h, socket); await settle(); expect([lists, store.getSnapshot().selected?.send.phase]).toEqual([2, 'idle']); controller.dispose()
  })
})

describe('P3-9: one foreground resumes once', () => {
  it('drops repeated foreground signals within the interval; the network coming back always runs', () => {
    let clock = 0, runs = 0; const gate = createResumeGate(() => clock, () => { runs += 1 }, 4_000)
    expect([gate.trigger(), gate.trigger()]).toEqual([true, false])
    clock = 3_999; expect(gate.trigger()).toBe(false); clock = 4_000; expect(gate.trigger()).toBe(true); gate.force(); expect(runs).toBe(3)
  })
})

describe('P2-2: streamed text that joined mid-reply', () => {
  it('a live suffix is covered by the stored message once the turn ended: no duplicate', () => {
    let s = reduceHub(selectedState(), { type: 'events', events: [hubEvent('text_part', { text: 'the answer.' }), hubEvent('turn_end', {})] })
    const live = s.selected!.tail.blocks; expect(live).toHaveLength(1)
    s = reduceHub(s, { type: 'historyLoaded', workspaceId: 'w1', sessionId: 's1', page: parseHistoryPage(page([msg('0:message', 'user', 'q'), msg('1:message', 'assistant', 'Here is the answer.')])), throughIds: live.map(b => b.id) })
    expect([s.selected!.tail.blocks, s.selected!.older.filter(b => b.kind === 'assistant').length]).toEqual([[], 1])
  })
  it('history is authoritative after the turn ended, and a block never keeps streaming after a missed turn_end', () => {
    let s = reduceHub(selectedState(), { type: 'events', events: [hubEvent('think_part', { think: 'pondering' }), hubEvent('text_part', { text: 'unrelated words' })] })
    const known = s.selected!.tail.blocks.map(b => b.id)
    s = reduceHub(s, { type: 'events', events: [hubEvent('turn_begin', { user_input: 'next' }), hubEvent('text_part', { text: 'late' })] })
    s = reduceHub({ ...s, selected: { ...s.selected!, tail: { ...s.selected!.tail, status: 'idle' } } }, { type: 'historyLoaded', workspaceId: 'w1', sessionId: 's1', page: parseHistoryPage(page([msg('0:message', 'assistant', 'Stored reply')])), throughIds: known })
    const blocks = s.selected!.tail.blocks
    expect([blocks.some(b => b.kind === 'thinking'), blocks.some(b => b.kind === 'assistant' && b.text === 'unrelated words')]).toEqual([false, false])
    expect(blocks.find(b => b.kind === 'assistant')).toMatchObject({ text: 'late', streaming: false })
  })
  it('mid-turn, a short fragment is not matched to an older answer by containment', () => {
    let s = reduceHub(selectedState(), { type: 'events', events: [hubEvent('text_part', { text: 'yes' })] })
    s = reduceHub(s, { type: 'historyLoaded', workspaceId: 'w1', sessionId: 's1', page: parseHistoryPage(page([msg('0:message', 'assistant', 'Earlier answer: yes, it works.')])), throughIds: s.selected!.tail.blocks.map(b => b.id) })
    expect(s.selected!.tail.blocks).toMatchObject([{ kind: 'assistant', text: 'yes', streaming: true }])
  })
})

describe('P2-5: a complete pending list from the Hub replaces the stale one', () => {
  const req = (id: string) => ({ id, type: 'approval_request', payload: { request_id: id, tool_name: 'exec_command', arguments: { command: `echo ${id}` } } })
  it('drops a card resolved while away, keeps a card that arrived during the read, and merges a partial list', () => {
    let s = reduceHub(selectedState(), { type: 'events', events: [hubEvent('approval_request', req('p1').payload), hubEvent('approval_request', req('p2').payload)] })
    const served = foldAll(EMPTY_TAIL, [req('p2')]).pending
    expect(reduceHub(s, { type: 'pendingRestored', workspaceId: 'w1', sessionId: 's1', pending: served }).selected!.tail.pending.map(i => i.id)).toEqual(['p1', 'p2'])
    s = reduceHub(reduceHub(s, { type: 'events', events: [hubEvent('approval_request', req('p3').payload)] }), { type: 'pendingRestored', workspaceId: 'w1', sessionId: 's1', pending: served, complete: true, throughIds: ['p1', 'p2'] })
    expect([s.selected!.tail.pending.map(i => i.id), s.selected!.pendingChecked]).toEqual([['p2', 'p3'], true])
  })
  it('the controller passes pending_complete through from hub.history', async () => {
    const h = await taskHarness(hub => { hub.handlers.set('hub.history', () => ({ ...page([msg('0:message', 'user', 'q')]), pending_interactions: [], pending_complete: true })) }, true, [summary({ id: 's1', status: 'needs_you', pendingCount: 1 })])
    h.controller.openSession('w1', 's1'); await settle(); await settle()
    h.store.dispatch({ type: 'events', events: [hubEvent('approval_request', req('gone').payload)] })
    expect(h.store.getSnapshot().selected!.tail.pending).toHaveLength(1)
    await h.controller.resync(); await settle(); await settle()
    expect(h.store.getSnapshot().selected!.tail.pending).toEqual([]); h.controller.dispose()
  })
})

describe('P3-2 / P3-8: permission flags and streaming kinds', () => {
  it('a real permission with {} inputs and no description keeps Allow; only the Hub flags hide details', () => {
    expect(foldSessionEvent(EMPTY_TAIL, { id: 'a', type: 'approval_request', payload: { request_id: 'r1', tool_name: 'mcp__x__ping', arguments: {} } }).pending[0]).toMatchObject({ id: 'r1', inputs: [], detailsHidden: false })
    expect([foldSessionEvent(EMPTY_TAIL, { id: 'b', type: 'approval_request', payload: { request_id: 'r2', redacted: true } }).pending[0]?.detailsHidden, foldSessionEvent(EMPTY_TAIL, { id: 'c', type: 'approval_request', payload: { request_id: 'r3', details_hidden: true, description: 'x' } }).pending[0]?.detailsHidden]).toEqual([true, true])
  })
  it('text after thinking ends the thinking block', () => {
    expect(foldAll(EMPTY_TAIL, [{ id: 't', type: 'think_part', payload: { think: 'hmm' } }, { id: 'x', type: 'text_part', payload: { text: 'Answer' } }]).blocks).toMatchObject([{ kind: 'thinking', streaming: false }, { kind: 'assistant', streaming: true }])
  })
})

describe('P3-4: the open agent refreshes at most every 5 s, only while open', () => {
  it('throttles agents.inspect and stops once the sheet closes', async () => {
    const h = await taskHarness(hub => {
      hub.handlers.set('agents.list', () => ({ agents: [{ id: 'a1', name: 'r', title: 'R', status: 'running' }] }))
      hub.handlers.set('agents.inspect', p => ({ agent: { id: p.agent_id, name: 'r', title: 'R', status: 'running' }, steps: [], truncated: false }))
    }, false)
    h.controller.openSession('w1', 's1'); await settle(); await h.controller.inspectAgent('a1')
    const inspects = () => h.hub.all('agents.inspect').length; expect(inspects()).toBe(1)
    let seq = 1; const burst = () => batch(h.socket, 'sub1', [ev(seq++, { type: 'subagent_event', payload: { agent_id: 'a1', event: { type: 'tool_call', payload: {} } } })], `c${seq}`)
    burst(); await settle(); h.timers.advance(AGENTS_REFRESH_MS); await settle(); expect(inspects()).toBe(1)
    burst(); await settle(); h.timers.advance(AGENT_DETAIL_REFRESH_MS - AGENTS_REFRESH_MS); await settle(); expect(inspects()).toBe(2)
    h.controller.closeAgent()
    for (let r = 0; r < 4; r += 1) { burst(); await settle(); h.timers.advance(AGENT_DETAIL_REFRESH_MS); await settle() }
    expect(inspects()).toBe(2); h.controller.dispose()
  })
})

function swRig(existing: unknown = null) {
  const ls = new Map<string, (e: never) => void>(), subscribed: BufferSource[] = [], messages: unknown[] = [], navigated: string[] = []
  const client: SwClient = { url: `${ORIGIN}/`, focus: async () => {}, navigate: async u => { navigated.push(u) }, postMessage: m => { messages.push(m) } }
  const scope: SwScope = {
    location: { origin: ORIGIN }, registration: { showNotification: async () => {}, pushManager: { getSubscription: async () => existing, subscribe: async o => { subscribed.push(o.applicationServerKey); return {} } } },
    clients: { claim: async () => {}, matchAll: async () => [client], openWindow: async () => {} },
    caches: { open: async () => ({ addAll: async () => {}, match: async () => undefined, put: async () => {} }), keys: async () => [], delete: async () => true },
    skipWaiting: async () => {}, addEventListener: (t, l) => { ls.set(t, l as (e: never) => void) },
  }
  installServiceWorker(scope, { version: 'v1', shell: ['/index.html'] })
  const dispatch = async (type: string, event: Record<string, unknown>) => { const waited: Promise<unknown>[] = []; (ls.get(type) as (e: unknown) => void)({ ...event, waitUntil: (p: Promise<unknown>) => { waited.push(p) } }); await Promise.all(waited) }
  return { subscribed, messages, navigated, dispatch }
}

describe('C3: pushsubscriptionchange', () => {
  it('re-subscribes with the old VAPID key and asks open pages to re-register with the Hub', async () => {
    const rig = swRig(), key = new Uint8Array(new ArrayBuffer(3)); key.set([1, 2, 3])
    await rig.dispatch('pushsubscriptionchange', { oldSubscription: { options: { applicationServerKey: key } }, newSubscription: null })
    expect([rig.subscribed, rig.messages]).toEqual([[key], [{ type: PUSH_CHANGED_MESSAGE }]])
  })
  it('does not subscribe twice when the browser already gave a replacement', async () => {
    const rig = swRig({ endpoint: 'https://push.example/new' })
    await rig.dispatch('pushsubscriptionchange', { oldSubscription: { options: { applicationServerKey: new Uint8Array(new ArrayBuffer(1)) } }, newSubscription: { endpoint: 'x' } })
    expect([rig.subscribed, rig.messages]).toEqual([[], [{ type: PUSH_CHANGED_MESSAGE }]])
  })
})

describe('XT-2: notification targets route in the app', () => {
  it('a task push and a XERXES push open URLs the router understands', async () => {
    const taskUrl = `/w/${encodeURIComponent('m-1 ws')}/s/${encodeURIComponent('sess/1')}`, rig = swRig()
    await rig.dispatch('notificationclick', { notification: { close() {}, data: { url: taskUrl } } })
    await rig.dispatch('notificationclick', { notification: { close() {}, data: { url: '/xerxes' } } })
    expect([rig.navigated, parseRoute(rig.navigated[0]!), parseRoute(rig.navigated[1]!), parseRoute(safeTaskPath('/w/a/s/b', ORIGIN))])
      .toEqual([[taskUrl, '/xerxes'], { name: 'task', workspaceId: 'm-1 ws', sessionId: 'sess/1' }, { name: 'xerxes' }, { name: 'task', workspaceId: 'a', sessionId: 'b' }])
  })
})
