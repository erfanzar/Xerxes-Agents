// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it, vi } from 'vitest'

import { createHubController } from '../../client/hubController.js'
import { parseAutopilotView, parseWatchRow, parseWatchView } from '../../client/hubParsers.js'
import { activeWatchRows, autopilotThreadAvailable, createHubStore, initialHubState, isHubOwner, reduceHub, watchKey, watchRowFor } from '../../client/hubStore.js'
import { WATCH_EXPLANATION, activityAgo, anomalyLabel, reviewMinutesOf, reviewText, reviewValueOf, watchCardRows, watchChipText, watchContextPercent, watchFacts, watchReviewOptions, watchStateText } from '../../client/watch.js'
import { settle, type FakeSocket, type Reply } from './fakes.js'
import { createLiveMobileHarness, makeFakeConnection, reconnectHarness } from './support/mobileHarness.js'

export const STATS = {
  since: '2026-10-24T09:00:00.000Z', last_activity_at: '2026-10-24T10:00:00.000Z', status: 'working', turns: 3, tool_calls: 40, tool_failures: 2, errors: 1, edits: 4, files_touched: 3,
  tests: { runs: 3, passed: 10, failed: 2, last: 'fail', last_failing: ['test_autoscale'] }, repeated_call: { name: 'exec_command', count: 4 }, context_tokens: 90_000, max_context: 100_000, total_tokens: 200_000,
  agents: { running: 2, total: 3 }, anomalies: [{ kind: 'loop', since: '2026-10-24T09:55:00.000Z', detail: 'exec_command ×5 in the last 20 calls' }],
  reviews: { wakes_this_hour: 1, last_wake_at: '2026-10-24T09:30:00.000Z' }, summary_line: '4 edits · tests failing (test_autoscale) · 2 agents · active 40 s ago',
}
export const ROW = { workspace_id: 'w1', task_id: 't1', title: 'Fix tests', workspace_label: 'Mac · app', enabled: true, active: true, review_interval_minutes: 15, expires_at: '2026-10-25T00:00:00.000Z', enabled_by: { id: 'u1', name: 'Ann' }, updated_at: '2026-10-24T10:00:00.000Z', stats: STATS }
const BARE_ROW = { ...ROW, task_id: 't2', title: 'Other', enabled: false, active: false, review_interval_minutes: null, expires_at: null, enabled_by: null, updated_at: null, stats: null }
const VIEW = { can_edit: true, watches: [ROW, BARE_ROW] }
const AUTOPILOT_OWNER = { can_edit: true, workspaces: [{ workspace_id: 'w1', label: 'Mac', enabled: false, instruction: '', expires_at: null, enabled_by: null, updated_at: null, active: false }] }
type HMap = Record<string, (p: Record<string, unknown>, s: FakeSocket) => Reply>
const liveWatch = (handlers: HMap = {}, selfUserId?: string) => createLiveMobileHarness(undefined, { start: true, handlers, ...(selfUserId === undefined ? {} : { selfUserId }) })
const startFake = (withView = false) => {
  const fake = makeFakeConnection(), store = createHubStore(), controller = createHubController({ connection: fake.connection, store })
  controller.start(); if (withView) store.dispatch({ type: 'watchView', view: parseWatchView(VIEW)! }); return { fake, store, controller }
}

describe('watch parsers', () => {
  it('reads a full row and a row without stats', () => {
    const row = parseWatchRow(ROW)
    expect(row).toMatchObject({ workspaceId: 'w1', taskId: 't1', title: 'Fix tests', workspaceLabel: 'Mac · app', enabled: true, active: true, reviewIntervalMinutes: 15, expiresAt: '2026-10-25T00:00:00.000Z', enabledBy: { id: 'u1', name: 'Ann' } })
    expect(row?.stats).toMatchObject({ status: 'working', edits: 4, toolCalls: 40, toolFailures: 2, filesTouched: 3, contextTokens: 90_000, maxContext: 100_000, tests: { runs: 3, passed: 10, failed: 2, last: 'fail', lastFailing: ['test_autoscale'] }, repeatedCall: { name: 'exec_command', count: 4 }, agents: { running: 2, total: 3 }, reviews: { wakesThisHour: 1, lastWakeAt: '2026-10-24T09:30:00.000Z' }, anomalies: [{ kind: 'loop', since: '2026-10-24T09:55:00.000Z', detail: 'exec_command ×5 in the last 20 calls' }] })
    expect(parseWatchRow(BARE_ROW)).toMatchObject({ enabled: false, reviewIntervalMinutes: null, expiresAt: null, enabledBy: null, updatedAt: null, stats: null })
  })
  it('accepts null for the nullable stats and a null repeated call', () => {
    expect(parseWatchRow({ ...ROW, stats: { ...STATS, last_activity_at: null, repeated_call: null, context_tokens: null, max_context: null, total_tokens: null, tests: { runs: 0, passed: 0, failed: 0, last: null, last_failing: [] } } })?.stats).toMatchObject({ lastActivityAt: null, repeatedCall: null, contextTokens: null, maxContext: null, totalTokens: null })
  })
  it('rejects a row with a missing or wrongly typed field instead of guessing', () => {
    for (const k of ['workspace_id', 'task_id', 'title', 'workspace_label', 'enabled', 'active', 'review_interval_minutes', 'expires_at', 'enabled_by', 'updated_at', 'stats']) { const c: Record<string, unknown> = { ...ROW }; delete c[k]; expect(parseWatchRow(c), `missing ${k}`).toBeUndefined() }
    for (const bad of [{ ...ROW, enabled: 'yes' }, { ...ROW, active: 1 }, { ...ROW, review_interval_minutes: '15' }, { ...ROW, review_interval_minutes: 2.5 }, { ...ROW, expires_at: 'tomorrow' }, { ...ROW, updated_at: 12 }, { ...ROW, enabled_by: { id: 'u1' } }, { ...ROW, stats: 'ok' }, null, [ROW], 'junk']) expect(parseWatchRow(bad)).toBeUndefined()
  })
  it('rejects the whole row when anything inside stats is malformed', () => {
    for (const p of [{ since: 'never' }, { last_activity_at: 'soon' }, { status: 3 }, { summary_line: null }, { edits: '4' }, { tool_calls: -1 }, { context_tokens: 'many' }, { tests: { ...STATS.tests, last: 'maybe' } }, { tests: { ...STATS.tests, last_failing: [1] } }, { repeated_call: { name: 'x' } }, { agents: { running: 1 } }, { reviews: { wakes_this_hour: 1 } }, { anomalies: 'loop' }]) expect(parseWatchRow({ ...ROW, stats: { ...STATS, ...p } })).toBeUndefined()
  })
  it('accepts only the fixed anomaly kinds and well-formed anomalies', () => {
    for (const kind of ['loop', 'stall', 'test_fail_repeat', 'error_burst', 'context_high', 'goal_blocked']) expect(parseWatchRow({ ...ROW, stats: { ...STATS, anomalies: [{ kind, since: STATS.since, detail: 'd' }] } })?.stats?.anomalies[0]?.kind, kind).toBe(kind)
    for (const a of [{ kind: 'on_fire', since: STATS.since, detail: 'd' }, { kind: 'loop', since: 'x', detail: 'd' }, { kind: 'loop', since: STATS.since }, 'loop']) expect(parseWatchRow({ ...ROW, stats: { ...STATS, anomalies: [a] } })).toBeUndefined()
  })
  it('keeps untrusted text exactly as text', () => {
    const r = parseWatchRow({ ...ROW, title: '<img src=x onerror=alert(1)>', stats: { ...STATS, summary_line: '<b>boom</b>' } })
    expect([r?.title, r?.stats?.summaryLine]).toEqual(['<img src=x onerror=alert(1)>', '<b>boom</b>'])
  })
  it('reads the list answer and rejects it whole when anything is malformed or repeated', () => {
    const view = parseWatchView(VIEW); expect([view?.canEdit, view?.watches.map(r => r.taskId)]).toEqual([true, ['t1', 't2']])
    expect(parseWatchView({ can_edit: false, watches: [] })).toEqual({ canEdit: false, watches: [] })
    for (const bad of [{ watches: [] }, { can_edit: 'yes', watches: [] }, { can_edit: true }, { can_edit: true, watches: [ROW, { ...ROW, task_id: 't9', active: 'x' }] }, { can_edit: true, watches: [ROW, ROW] }, undefined]) expect(parseWatchView(bad)).toBeUndefined()
    expect(parseWatchView({ can_edit: true, watches: [ROW, { ...ROW, workspace_id: 'w2' }] })?.watches).toHaveLength(2)
  })
})

describe('watch helpers', () => {
  const row = parseWatchRow(ROW)!
  it('words the state, chip and review text', () => {
    expect([watchStateText(row), watchStateText({ active: false, enabled: true }), watchStateText({ active: false, enabled: false }), watchChipText([row, { ...row, taskId: 't3' }]), watchChipText([row]), watchChipText([{ ...row, active: false }]), reviewText(null), reviewText(15), anomalyLabel('stall')])
      .toEqual(['Watching', 'Off (expired or the owner changed)', 'Off', 'Watching · 2 tasks', 'Watching · 1 task', undefined, 'No reviews', 'Review every 15 min', 'Stalled'])
    expect(WATCH_EXPLANATION).toContain('no model cost')
  })
  it('offers Off, 5, 15, 30 and 60 minutes and keeps an off-preset saved interval', () => {
    expect([watchReviewOptions(null).map(o => o.value), watchReviewOptions(45).map(o => o.value), reviewValueOf(null), reviewValueOf(30), reviewMinutesOf('off'), reviewMinutesOf('30')])
      .toEqual([['off', '5', '15', '30', '60'], ['off', '5', '15', '30', '45', '60'], 'off', '30', null, 30])
  })
  it('shows a relative time that moves in seconds', () => {
    const now = Date.parse('2026-10-24T10:01:00.000Z')
    for (const [iso, out] of [[null, 'no activity yet'], ['2026-10-24T10:00:58.000Z', 'just now'], ['2026-10-24T10:00:20.000Z', '40 s ago'], ['2026-10-24T09:57:00.000Z', '4 min ago'], ['2026-10-24T07:01:00.000Z', '3 h ago'], ['2026-10-21T10:01:00.000Z', '3 d ago'], ['nope', 'unknown']] as const) expect(activityAgo(iso, now)).toBe(out)
  })
  it('computes context percent only when the window is known', () => {
    expect([watchContextPercent(row.stats!), watchContextPercent({ contextTokens: 5, maxContext: null }), watchContextPercent({ contextTokens: null, maxContext: 10 }), watchContextPercent({ contextTokens: 500, maxContext: 100 })]).toEqual([90, null, null, 100])
  })
  it('lists the counters, marking failures and repeats', () => {
    const facts = watchFacts(row.stats!)
    expect(facts.map(f => f.key)).toEqual(['edits', 'tools', 'failures', 'errors', 'tests', 'agents', 'context', 'repeated'])
    expect(facts.find(f => f.key === 'tests')).toMatchObject({ text: 'tests: 3 runs, 10 passed, 2 failed', tone: 'bad' })
    expect(facts.find(f => f.key === 'context')).toMatchObject({ text: 'context 90%', tone: 'bad' })
    expect([facts.find(f => f.key === 'agents')?.text, facts.find(f => f.key === 'repeated')?.text]).toEqual(['2/3 agents running', 'repeated exec_command ×4'])
    expect(watchFacts({ ...row.stats!, toolFailures: 0, errors: 0, tests: { runs: 0, passed: 0, failed: 0, last: null, lastFailing: [] }, agents: { running: 0, total: 0 }, contextTokens: null, repeatedCall: null }).map(f => f.key)).toEqual(['edits', 'tools'])
  })
  it('orders cards: open problems first, then watched, and drops disabled rows', () => {
    expect(watchCardRows([{ ...row, taskId: 'c', title: 'Lapsed', active: false, stats: { ...row.stats!, anomalies: [] } }, { ...row, taskId: 'a', title: 'Calm', stats: { ...row.stats!, anomalies: [] } }, { ...row, taskId: 'd', title: 'Off', enabled: false, active: false }, { ...row, taskId: 'b', title: 'Zebra loud' }]).map(r => r.taskId)).toEqual(['b', 'a', 'c'])
  })
})

describe('watch reducer', () => {
  it('starts empty, read-only and supported', () => { expect(initialHubState().watch).toEqual({ phase: 'idle', canEdit: false, rows: [], unsupported: false }) })
  it('a view replaces every row and clears errors; a row replaces or appends one', () => {
    let s = reduceHub(reduceHub(reduceHub(initialHubState(), { type: 'watch', patch: { phase: 'error', error: 'boom' } }), { type: 'watch', patch: { saveError: 'nope' } }), { type: 'watchView', view: parseWatchView(VIEW)! })
    expect(s.watch).toMatchObject({ phase: 'ready', canEdit: true }); expect([s.watch.error, s.watch.saveError, s.watch.rows.length]).toEqual([undefined, undefined, 2])
    s = reduceHub(s, { type: 'watchRow', row: parseWatchRow({ ...ROW, active: false, enabled: false })! })
    expect(s.watch.rows.map(r => [r.taskId, r.active])).toEqual([['t1', false], ['t2', false]]); expect(activeWatchRows(s)).toEqual([])
    s = reduceHub(s, { type: 'watchRow', row: parseWatchRow({ ...ROW, task_id: 't9' })! })
    expect([s.watch.rows.map(r => r.taskId), activeWatchRows(s).map(r => r.taskId), watchRowFor(s, 'w1', 't9')?.title, watchRowFor(s, 'w2', 't9')]).toEqual([['t1', 't2', 't9'], ['t9'], 'Fix tests', undefined])
  })
  it('tracks which task is saving and ends the save explicitly', () => {
    const s = reduceHub(reduceHub(initialHubState(), { type: 'watch', patch: { saveError: 'old' } }), { type: 'watch', patch: { savingKey: watchKey('w1', 't1') } })
    expect([s.watch.savingKey, s.watch.saveError, 'savingKey' in reduceHub(s, { type: 'watch', patch: { savingKey: undefined } }).watch]).toEqual([watchKey('w1', 't1'), undefined, false])
  })
})

describe('the Autopilot thread view and watches', () => {
  const owner = (rows: readonly unknown[], autopilotActive = false) =>
    reduceHub(reduceHub(reduceHub(initialHubState(), { type: 'self', userId: 'u1' }), { type: 'autopilotView', view: parseAutopilotView({ can_edit: true, workspaces: [{ ...AUTOPILOT_OWNER.workspaces[0], enabled: autopilotActive, active: autopilotActive }] })! }), { type: 'watchView', view: parseWatchView({ can_edit: true, watches: rows })! })
  it('is offered to the owner when only a watch is active', () => { expect(autopilotThreadAvailable(owner([ROW]))).toBe(true) })
  it('is not offered for a lapsed or stopped watch, or without a known user', () => {
    const { selfUserId: _s, ...withoutSelf } = owner([ROW])
    expect([autopilotThreadAvailable(owner([{ ...ROW, active: false }])), autopilotThreadAvailable(owner([])), autopilotThreadAvailable(withoutSelf)]).toEqual([false, false, false])
  })
  it('is never offered to a person who cannot edit Autopilot, or after the Hub hid it', () => {
    expect([autopilotThreadAvailable(reduceHub(owner([ROW]), { type: 'autopilotView', view: parseAutopilotView({ can_edit: false, workspaces: [] })! })), autopilotThreadAvailable(reduceHub(owner([ROW]), { type: 'autopilotThread', patch: { phase: 'hidden' } }))]).toEqual([false, false])
  })
  it('still follows Autopilot when no watch is on', () => { expect(autopilotThreadAvailable(owner([], true))).toBe(true) })
})

describe('watch controller', () => {
  it('loads the rows from supervisor.watch.list', async () => {
    const h = await liveWatch({ 'supervisor.watch.list': () => VIEW }); await h.controller.loadWatches()
    expect(h.hub.all('supervisor.watch.list')[0]?.params).toEqual({})
    expect(h.store.getSnapshot().watch).toMatchObject({ phase: 'ready', canEdit: true, unsupported: false }); expect(h.store.getSnapshot().watch.rows.map(r => r.taskId)).toEqual(['t1', 't2'])
  })
  it('opening the supervisor thread also loads Watch', async () => {
    const h = await liveWatch({ 'supervisor.thread.open': () => ({ thread_id: 't', messages: [], confirmations: [] }), 'supervisor.config.get': () => ({ status: 'unconfigured', can_edit: true }), 'supervisor.autopilot.get': () => ({ can_edit: false, workspaces: [] }), 'supervisor.watch.list': () => ({ can_edit: false, watches: [ROW] }) })
    await h.controller.supervisorOpen(); await settle()
    expect(h.hub.all('supervisor.watch.list')).toHaveLength(1); expect(h.store.getSnapshot().watch).toMatchObject({ phase: 'ready', canEdit: false }); expect(h.store.getSnapshot().watch.rows).toHaveLength(1)
  })
  it('reloads on reconnect once it has loaded, and not before', async () => {
    const fresh = await liveWatch({ 'supervisor.watch.list': () => VIEW }); await settle(); expect(fresh.hub.all('supervisor.watch.list')).toHaveLength(0)
    const h = await liveWatch({ 'supervisor.watch.list': () => VIEW }); await h.controller.loadWatches(); expect(h.hub.all('supervisor.watch.list')).toHaveLength(1)
    await reconnectHarness(h, h.socket); expect(h.hub.all('supervisor.watch.list').length).toBeGreaterThanOrEqual(2)
  })
  it('saves with the exact wire arguments and applies the returned row', async () => {
    const h = await liveWatch({ 'supervisor.watch.list': () => VIEW, 'supervisor.watch.set': () => ({ watch: { ...BARE_ROW, enabled: true, active: true, review_interval_minutes: 30, expires_at: '2026-10-24T13:00:00.000Z', enabled_by: { id: 'u1', name: 'Ann' }, updated_at: '2026-10-24T12:00:00.000Z' } }) })
    await h.controller.loadWatches()
    expect(await h.controller.setWatch({ workspaceId: 'w1', taskId: 't2', enabled: true, reviewIntervalMinutes: 30, expiresAt: '2026-10-24T13:00:00.000Z' })).toBe(true)
    expect(h.hub.all('supervisor.watch.set')[0]?.params).toEqual({ workspace_id: 'w1', task_id: 't2', enabled: true, review_interval_minutes: 30, expires_at: '2026-10-24T13:00:00.000Z' })
    expect(h.store.getSnapshot().watch.rows.find(r => r.taskId === 't2')).toMatchObject({ enabled: true, active: true, reviewIntervalMinutes: 30 }); expect('savingKey' in h.store.getSnapshot().watch).toBe(false)
  })
  it('omits unchanged fields and sends null to clear', async () => {
    const h = await liveWatch({ 'supervisor.watch.set': () => ({ watch: ROW }) })
    await h.controller.setWatch({ workspaceId: 'w1', taskId: 't1', enabled: false }); await h.controller.setWatch({ workspaceId: 'w1', taskId: 't1', enabled: true, reviewIntervalMinutes: null, expiresAt: null })
    expect(h.hub.all('supervisor.watch.set').map(f => f.params)).toEqual([{ workspace_id: 'w1', task_id: 't1', enabled: false }, { workspace_id: 'w1', task_id: 't1', enabled: true, review_interval_minutes: null, expires_at: null }])
  })
  it('refuses an interval outside 5..120 locally and sends nothing', async () => {
    const h = await liveWatch({ 'supervisor.watch.set': () => ({ watch: ROW }) })
    for (const bad of [4, 121, 7.5, Number.NaN]) expect(await h.controller.setWatch({ workspaceId: 'w1', taskId: 't1', enabled: true, reviewIntervalMinutes: bad })).toBe(false)
    expect(h.hub.all('supervisor.watch.set')).toHaveLength(0); expect(h.store.getSnapshot().watch.saveError).toContain('5')
    expect([await h.controller.setWatch({ workspaceId: 'w1', taskId: 't1', enabled: true, reviewIntervalMinutes: 5 }), await h.controller.setWatch({ workspaceId: 'w1', taskId: 't1', enabled: true, reviewIntervalMinutes: 120 })]).toEqual([true, true])
  })
  it('keeps a refused save visible and never reports success', async () => {
    const h = await liveWatch({ 'supervisor.watch.set': () => ({ __error: { code: 'limit', message: 'At most 50 tasks can be watched.' } }) })
    expect(await h.controller.setWatch({ workspaceId: 'w1', taskId: 't1', enabled: true })).toBe(false)
    expect(h.store.getSnapshot().watch).toMatchObject({ saveError: 'At most 50 tasks can be watched.', unsupported: false }); expect('savingKey' in h.store.getSnapshot().watch).toBe(false)
  })
  it('does not trust an unreadable save answer: it reads back what the Hub holds', async () => {
    const h = await liveWatch({ 'supervisor.watch.set': () => ({ watch: { workspace_id: 'w1', task_id: 't1' } }), 'supervisor.watch.list': () => VIEW })
    expect(await h.controller.setWatch({ workspaceId: 'w1', taskId: 't1', enabled: true })).toBe(false); await settle()
    expect([h.hub.all('supervisor.watch.list').length, h.store.getSnapshot().watch.rows.length]).toEqual([1, 2])
  })
  it('never retries an uncertain write: it asks what the Hub holds instead', async () => {
    const h = await liveWatch({ 'supervisor.watch.set': () => undefined, 'supervisor.watch.list': () => VIEW })
    const p = h.controller.setWatch({ workspaceId: 'w1', taskId: 't1', enabled: true }); await settle(); h.timers.advance(16_000)
    expect(await p).toBe(false); await settle()
    expect([h.hub.all('supervisor.watch.set').length, h.hub.all('supervisor.watch.list').length, 'savingKey' in h.store.getSnapshot().watch, h.store.getSnapshot().watch.rows.length]).toEqual([1, 1, false, 2])
    expect(h.store.getSnapshot().watch.saveError).toContain('Could not confirm')
  })
  it('hides Watch on a Hub that does not know it, and shows a real error otherwise', async () => {
    for (const code of ['unsupported', 'invalid_request']) {
      const old = await liveWatch({ 'supervisor.watch.list': () => ({ __error: { code, message: 'unknown hub method' } }) })
      await old.controller.loadWatches(); expect(old.store.getSnapshot().watch, code).toMatchObject({ phase: 'ready', unsupported: true, rows: [] })
    }
    const broken = await liveWatch({ 'supervisor.watch.list': () => ({ can_edit: true, watches: [{ workspace_id: 'w1' }] }) })
    await broken.controller.loadWatches(); expect(broken.store.getSnapshot().watch).toMatchObject({ phase: 'error', rows: [], unsupported: false })
  })
  it('replaces one row on each supervisor.watch_update, latest wins, without asking again', () => {
    const { fake, store } = startFake(true)
    for (let edits = 5; edits <= 9; edits += 1) fake.notice('supervisor.watch_update', { watch: { ...ROW, stats: { ...STATS, edits, summary_line: `${edits} edits` } } })
    expect(store.getSnapshot().watch.rows.map(r => r.taskId)).toEqual(['t1', 't2']); expect(store.getSnapshot().watch.rows[0]?.stats).toMatchObject({ edits: 9, summaryLine: '9 edits' })
    fake.notice('supervisor.watch_update', { watch: { ...ROW, stats: { ...STATS, anomalies: [] } } })
    expect([store.getSnapshot().watch.rows[0]?.stats?.anomalies, store.getSnapshot().watch.canEdit, fake.requests]).toEqual([[], true, []])
  })
  it('adds a row for a task it has not listed yet', () => { const { fake, store } = startFake(); fake.notice('supervisor.watch_update', { watch: ROW }); expect(store.getSnapshot().watch.rows.map(r => r.taskId)).toEqual(['t1']) })
  it('asks the Hub again when a supervisor.watch_update payload is unreadable', () => {
    const { fake, store } = startFake(); fake.notice('supervisor.watch_update', { watch: { workspace_id: 'w1', task_id: 't1', active: 'maybe' } })
    expect([fake.requests, store.getSnapshot().watch.rows]).toEqual([['supervisor.watch.list'], []])
  })
  it('an unknown anomaly kind in an update counts as unreadable and keeps the old row', () => {
    const { fake, store } = startFake(true)
    fake.notice('supervisor.watch_update', { watch: { ...ROW, stats: { ...STATS, edits: 99, anomalies: [{ kind: 'on_fire', since: STATS.since, detail: 'x' }] } } })
    expect([store.getSnapshot().watch.rows[0]?.stats?.edits, fake.requests]).toEqual([4, ['supervisor.watch.list']])
  })
  it('the owner opens the Autopilot thread by itself when only a watch is active', async () => {
    const h = await liveWatch({ 'supervisor.autopilot.get': () => AUTOPILOT_OWNER, 'supervisor.watch.list': () => ({ can_edit: true, watches: [ROW] }), 'supervisor.thread.open': p => ({ thread_id: p.thread_id, messages: [], confirmations: [] }) }, 'u1')
    await h.controller.loadAutopilot(); await settle(); expect(h.hub.all('supervisor.thread.open')).toHaveLength(0)
    await h.controller.loadWatches(); await settle()
    expect(h.hub.all('supervisor.thread.open').map(f => f.params)).toEqual([{ thread_id: 'autopilot-u1' }]); expect(h.store.getSnapshot().autopilotThread.phase).toBe('ready')
  })
  it('a non-owner with an active watch never requests the thread', async () => {
    const h = await liveWatch({ 'supervisor.autopilot.get': () => ({ can_edit: false, workspaces: [] }), 'supervisor.watch.list': () => ({ can_edit: false, watches: [ROW] }), 'supervisor.thread.open': () => ({ thread_id: 'x', messages: [], confirmations: [] }) }, 'u2')
    await h.controller.loadAutopilot(); await h.controller.loadWatches(); await settle(); expect(h.hub.all('supervisor.thread.open')).toHaveLength(0)
  })
})

describe('re-listing after unreadable watch updates is debounced', () => {
  const unreadable = { watch: { workspace_id: 'w1', task_id: 't1', active: 'maybe' } }
  it('sends the first re-list at once, collapses a burst into one trailing re-list, and never loses the last one', () => {
    vi.useFakeTimers()
    try {
      const { fake, controller } = startFake()
      for (let i = 0; i < 6; i += 1) fake.notice('supervisor.watch_update', unreadable); expect(fake.requests).toEqual(['supervisor.watch.list'])
      vi.advanceTimersByTime(1_999); expect(fake.requests).toHaveLength(1); vi.advanceTimersByTime(1); expect(fake.requests).toHaveLength(2); vi.advanceTimersByTime(1_000); expect(fake.requests).toHaveLength(2)
      fake.notice('supervisor.watch_update', unreadable); expect(fake.requests).toHaveLength(2); vi.advanceTimersByTime(999); expect(fake.requests).toHaveLength(2); vi.advanceTimersByTime(1); expect(fake.requests).toHaveLength(3)
      vi.advanceTimersByTime(10_000); fake.notice('supervisor.watch_update', unreadable); expect(fake.requests).toHaveLength(4); vi.advanceTimersByTime(60_000); expect(fake.requests).toHaveLength(4); controller.dispose()
    } finally { vi.useRealTimers() }
  })
  it('readable updates never re-list, and dispose cancels a pending trailing re-list', () => {
    vi.useFakeTimers()
    try {
      const { fake, controller } = startFake()
      for (let i = 0; i < 5; i += 1) fake.notice('supervisor.watch_update', { watch: ROW }); expect(fake.requests).toEqual([])
      fake.notice('supervisor.watch_update', unreadable); fake.notice('supervisor.watch_update', unreadable); expect(fake.requests).toHaveLength(1)
      controller.dispose(); vi.advanceTimersByTime(10_000); expect(fake.requests).toHaveLength(1)
    } finally { vi.useRealTimers() }
  })
})

describe('the Autopilot thread when the Autopilot list is unknown', () => {
  it('opens for the owner when the Autopilot list failed but an active watch says they own the Hub', async () => {
    const h = await liveWatch({ 'supervisor.autopilot.get': () => ({ __error: { code: 'internal', message: 'boom' } }), 'supervisor.watch.list': () => ({ can_edit: true, watches: [ROW] }), 'supervisor.thread.open': p => ({ thread_id: p.thread_id, messages: [], confirmations: [] }) }, 'u1')
    await h.controller.loadAutopilot(); expect(h.store.getSnapshot().autopilot.phase).toBe('error')
    await h.controller.loadWatches(); await settle()
    expect(h.hub.all('supervisor.thread.open').map(f => f.params)).toEqual([{ thread_id: 'autopilot-u1' }])
    expect([h.store.getSnapshot().autopilotThread.phase, autopilotThreadAvailable(h.store.getSnapshot())]).toEqual(['ready', true])
  })
  it('does the same on a Hub without Autopilot, and when Autopilot was never loaded', () => {
    const s = reduceHub(reduceHub(initialHubState(), { type: 'self', userId: 'u1' }), { type: 'watchView', view: parseWatchView({ can_edit: true, watches: [ROW] })! })
    expect([isHubOwner(s), autopilotThreadAvailable(s), autopilotThreadAvailable(reduceHub(s, { type: 'autopilot', patch: { phase: 'ready', unsupported: true } })), autopilotThreadAvailable(reduceHub(s, { type: 'autopilot', patch: { phase: 'error', error: 'boom' } }))]).toEqual([true, true, true, true])
  })
  it('stays closed for non-owners, for a lapsed watch, and when a loaded Autopilot answer says not owner', () => {
    const base = reduceHub(initialHubState(), { type: 'self', userId: 'u2' }), vw = reduceHub(base, { type: 'watchView', view: parseWatchView({ can_edit: false, watches: [ROW] })! })
    const lapsed = reduceHub(base, { type: 'watchView', view: parseWatchView({ can_edit: true, watches: [{ ...ROW, active: false }] })! })
    const withW = reduceHub(reduceHub(base, { type: 'autopilotView', view: parseAutopilotView({ can_edit: false, workspaces: [] })! }), { type: 'watchView', view: parseWatchView({ can_edit: true, watches: [ROW] })! })
    expect([isHubOwner(vw), autopilotThreadAvailable(vw), autopilotThreadAvailable(lapsed), isHubOwner(withW), autopilotThreadAvailable(withW)]).toEqual([false, false, false, false, false])
  })
  it('a non-owner whose Autopilot list failed and whose watch list is read-only never requests the thread', async () => {
    const h = await liveWatch({ 'supervisor.autopilot.get': () => ({ __error: { code: 'internal', message: 'boom' } }), 'supervisor.watch.list': () => ({ can_edit: false, watches: [ROW] }), 'supervisor.thread.open': () => ({ thread_id: 'x', messages: [], confirmations: [] }) }, 'u2')
    await h.controller.loadAutopilot(); await h.controller.loadWatches(); await settle(); expect(h.hub.all('supervisor.thread.open')).toHaveLength(0)
  })
})

describe('supervisor.watch_update through the real frame parser', () => {
  it('is accepted as a Hub event frame and replaces the row', async () => {
    const h = await liveWatch(); h.store.dispatch({ type: 'watchView', view: parseWatchView(VIEW)! })
    h.socket.event('supervisor.watch_update', { watch: { ...ROW, stats: { ...STATS, edits: 12, summary_line: '12 edits' } } })
    expect(h.errors).toEqual([]); expect(h.store.getSnapshot().watch.rows[0]?.stats).toMatchObject({ edits: 12, summaryLine: '12 edits' }); expect(h.store.getSnapshot().watch.rows.map(r => r.taskId)).toEqual(['t1', 't2'])
  })
  it('an unreadable update that arrives as a real frame triggers one re-list', async () => {
    const h = await liveWatch({ 'supervisor.watch.list': () => VIEW })
    h.socket.event('supervisor.watch_update', { watch: { workspace_id: 'w1', task_id: 't1', active: 'maybe' } }); await settle()
    expect([h.errors, h.hub.all('supervisor.watch.list').length, h.store.getSnapshot().watch.rows.map(r => r.taskId)]).toEqual([[], 1, ['t1', 't2']])
  })
  it('an event type the protocol does not list is still rejected by the parser', async () => {
    const h = await liveWatch(); h.socket.event('supervisor.watch_updated', { watch: ROW })
    expect([h.errors.length, h.store.getSnapshot().watch.rows]).toEqual([1, []])
  })
})
