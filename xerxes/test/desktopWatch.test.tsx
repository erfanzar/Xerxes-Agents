// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { parseAutopilotRow, parseWatchRow } from '../src/client/hubParsers.js'
import { autopilotThreadAvailable, initialHubState, initialSupervisorConfig, watchKey, type AutopilotState, type HubState, type WatchState } from '../src/client/hubStore.js'
import type { TaskSummary, WatchRow } from '../src/client/hubTypes.js'
import { NO_ACTIVITY } from '../src/client/taskTypes.js'
import { WATCH_EXPLANATION, WATCH_READ_ONLY_NOTE } from '../src/client/watch.js'
import { SupervisorView, type SupervisorViewProps } from '../src/desktop/renderer/SupervisorPage.js'
import { WatchEditor } from '../src/desktop/renderer/WatchPanel.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const noop = (): void => {}
const plain = (html: string): string => html.replaceAll('<!-- -->', '')
const watchEditor = (row: WatchRow, o: { live?: boolean; saving?: boolean } = {}): string =>
  plain(renderToStaticMarkup(createElement(WatchEditor, { row, live: o.live ?? true, saving: o.saving ?? false, onSave: async () => true, onDone: noop })))
const notContainsAll = (html: string, items: readonly string[]) => { for (const s of items) expect(html).not.toContain(s) }

const STATS = {
  since: '2026-10-24T09:00:00.000Z', last_activity_at: '2026-10-24T10:00:00.000Z', status: 'working', turns: 3,
  tool_calls: 40, tool_failures: 2, errors: 0, edits: 4, files_touched: 3,
  tests: { runs: 3, passed: 10, failed: 2, last: 'fail', last_failing: ['test_autoscale', 'test_scale_down'] },
  repeated_call: { name: 'exec_command', count: 4 }, context_tokens: 90_000, max_context: 100_000, total_tokens: 200_000,
  agents: { running: 2, total: 3 }, anomalies: [{ kind: 'loop', since: '2026-10-24T09:55:00.000Z', detail: 'exec_command ×5 in the last 20 calls' }],
  reviews: { wakes_this_hour: 1, last_wake_at: null }, summary_line: '4 edits · tests failing (test_autoscale) · 2 agents · active 40 s ago',
}
const watchRow = (patch: Record<string, unknown> = {}): WatchRow => {
  const parsed = parseWatchRow({ workspace_id: 'w1', task_id: 't1', title: 'Fix tests', workspace_label: 'One · app', enabled: true, active: true, review_interval_minutes: 15, expires_at: '2099-01-01T00:00:00.000Z', enabled_by: { id: 'u1', name: 'Ann' }, updated_at: '2026-10-24T10:00:00.000Z', stats: STATS, ...patch })
  if (!parsed) throw new Error('fixture row is malformed')
  return parsed
}
const task = (id: string, title: string, workspaceId = 'w1'): TaskSummary => ({
  workspaceId, id, title, status: 'working', model: '', goalSummary: '', pendingCount: 0, interactionIds: [],
  agents: { total: 0, active: 0 }, updatedAt: '2026-10-24T10:00:00.000Z', stale: false, interrupted: false, activity: NO_ACTIVITY,
})
const hub = (o: { canEdit?: boolean; rows?: WatchRow[]; unsupported?: boolean; tasks?: TaskSummary[]; watch?: Partial<WatchState>; autopilotRows?: boolean } = {}): HubState => {
  const canEdit = o.canEdit ?? true
  const autopilot: AutopilotState = { phase: 'ready', canEdit, unsupported: false, rows: o.autopilotRows === true ? [parseAutopilotRow({ workspace_id: 'w1', label: 'One', enabled: true, instruction: '', expires_at: null, enabled_by: { id: 'u1', name: 'Ann' }, updated_at: null, active: true })!] : [] }
  const tasks: Record<string, TaskSummary> = {}
  for (const t of o.tasks ?? []) tasks[`${t.workspaceId}\u001f${t.id}`] = t
  return {
    ...initialHubState(), connection: { state: 'live' }, selfUserId: 'u1', tasks,
    workspaces: { w1: { id: 'w1', label: 'One', health: 'online', models: [], efforts: [] } }, workspaceOrder: ['w1'],
    supervisor: { phase: 'ready', busy: false, messages: [], confirmations: [] },
    supervisorConfig: { ...initialSupervisorConfig(), phase: 'ready', status: 'configured', canEdit: true, config: { machineId: 'm1', machineLabel: 'Mac', profile: 'work', model: 'model-a', effort: 'high' } },
    autopilot, watch: { phase: 'ready', canEdit, rows: o.rows ?? [], unsupported: o.unsupported ?? false, ...o.watch },
  }
}
const view = (state: HubState, extra: Partial<SupervisorViewProps> = {}): string => plain(renderToStaticMarkup(createElement(SupervisorView, {
  state, hubLabel: 'hub.example.ts.net', now: Date.parse('2026-10-24T10:01:00.000Z'), onSend: async () => true, onRespond: noop, onReopen: noop,
  onOpenSettings: noop, chooserOpen: false, onChooserChange: noop, onChooserShown: noop, onOptions: noop, onSaveModel: async () => true,
  autopilotOpen: false, onAutopilotChange: noop, onSaveAutopilot: async () => true, onRetryAutopilot: noop,
  autopilotThreadOpen: false, onAutopilotThreadChange: noop, onRespondAutopilot: noop,
  watchOpen: false, onWatchChange: noop, onSaveWatch: async () => true, onRetryWatch: noop, ...extra,
})))

test('a watched task shows as a live card: title, workspace, status, summary, counters, review interval', () => {
  const html = view(hub({ rows: [watchRow()] }))
  expectMarkupContainsAll(html, [
    'aria-label="Watching"', 'Fix tests', 'One · app', '>working<', 'last activity', '1 min ago',
    '4 edits · tests failing (test_autoscale) · 2 agents · active 40 s ago', '>4 edits<', '>40 tool calls<', '>2 failed<',
    'tests: 3 runs, 10 passed, 2 failed', '2/3 agents running', 'context 90%', 'repeated exec_command ×4',
    'Failing: test_autoscale, test_scale_down', 'Review every 15 min', 'title="Watch: 1 task"',
  ])
  expect(html).toMatch(/class="xpill" data-tone="warn"[^>]*title="Watch: /)
})

test('anomalies are highlighted chips with their kind and detail', () => {
  const html = view(hub({ rows: [watchRow()] }))
  expectMarkupContainsAll(html, ['has-anomaly', 'Looping', 'exec_command ×5 in the last 20 calls'])
  expect(html).toMatch(/class="watchcard__chip is-anomaly" data-kind="loop"/)
  notContainsAll(view(hub({ rows: [watchRow({ stats: { ...STATS, anomalies: [] } })] })), ['has-anomaly', 'is-anomaly'])
})

test('a watch with no stats yet says it is waiting', () => {
  expect(view(hub({ rows: [watchRow({ stats: null })] }))).toContain('Waiting for the first step of the run')
})

test('text that came from a run is rendered as text, never as HTML', () => {
  const html = view(hub({ rows: [watchRow({ title: '<img src=x onerror=alert(1)>', workspace_label: '<b>ws</b>', stats: { ...STATS, summary_line: '<script>alert(2)</script>', tests: { ...STATS.tests, last_failing: ['<i>test</i>'] }, anomalies: [{ kind: 'stall', since: STATS.since, detail: '<u>stuck</u>' }] } })] }))
  notContainsAll(html, ['<img src=x', '<script', '<b>ws', '<i>test', '<u>stuck'])
  expectMarkupContainsAll(html, ['&lt;img src=x onerror=alert(1)&gt;', '&lt;script&gt;alert(2)&lt;/script&gt;', '&lt;i&gt;test&lt;/i&gt;', '&lt;u&gt;stuck&lt;/u&gt;'])
})

test('a disabled row is not a card, and nothing shows while no watch is on', () => {
  notContainsAll(view(hub({ rows: [watchRow({ enabled: false, active: false })] })), ['aria-label="Watching"', 'Watching ·'])
  expect(view(hub())).not.toContain('class="watchstrip"')
})

test('an enabled watch that is no longer active reads as Off, not Watching', () => {
  const html = view(hub({ canEdit: false, rows: [watchRow({ active: false })] }), { watchOpen: true })
  expect(html).toContain('Off (expired or the owner changed)')
  expect(html).not.toContain('Watching · ')
})

test('the owner gets a Watch button and a panel with review, expiry, save, stop and a task picker', () => {
  const state = hub({ rows: [watchRow()], tasks: [task('t1', 'Fix tests'), task('t2', 'Write docs'), task('t3', 'Refactor')] })
  expect(view(state)).toMatch(/<button[^>]*class="xpill"[^>]*aria-expanded="false"[^>]*title="Watch: /)
  const html = view(state, { watchOpen: true })
  expect(html).toMatch(/class="mtab xcontrols__tab is-on"[^>]*aria-current="page"><span>Watch</)
  expectMarkupContainsAll(html, ['role="dialog"', 'aria-label="Watch"', WATCH_EXPLANATION, 'no model cost', 'role="radiogroup" aria-label="Review interval for the new watch"', '>Edit<', '>Stop watching<', '>Start watching<', ...['Off', '5 min', '15 min', '30 min', '60 min'].map(l => `>${l}<`)])
  notContainsAll(html, [WATCH_READ_ONLY_NOTE, '<select'])
  expectMarkupContainsAll(watchEditor(watchRow()), ['>Save<', ...['Keep current expiry', 'No expiry', '1 hour', '8 hours', '24 hours', '7 days'].map(l => `>${l}<`)])
  const picker = /<div class="xlist__rows" role="radiogroup" aria-label="Task to watch">[\s\S]*?<\/div>/.exec(html)?.[0] ?? ''
  expectMarkupContainsAll(picker, ['>Write docs<', '>Refactor<', '<span class="xlist__hint">One</span>'])
  expect(picker).not.toContain('Fix tests')
  expect(html).toMatch(/<button type="submit"[^>]*disabled=""[^>]*>Start watching</)
  expect(watchKey('w1', 't2')).toBe('w1\u001ft2')
})

test('a non-owner sees the cards and the rows read-only, with no inputs, no Save, no picker', () => {
  const html = view(hub({ canEdit: false, rows: [watchRow()], tasks: [task('t2', 'Write docs')] }), { watchOpen: true })
  expectMarkupContainsAll(html, [WATCH_READ_ONLY_NOTE, 'aria-label="Watching"', 'Turned on by Ann.'])
  const panel = /<section class="xwatch"[\s\S]*?<\/section>/.exec(html)?.[0] ?? ''
  expect(panel).toContain('Turned on by Ann.')
  notContainsAll(panel, ['<select', '<form', '>Save<', '>Stop watching<', 'Start watching'])
})

test('Save is disabled while offline or while that task saves', () => {
  expect(watchEditor(watchRow(), { live: false })).toMatch(/<button[^>]*disabled=""[^>]*>Save</)
  expect(watchEditor(watchRow(), { saving: true })).toMatch(/<button[^>]*disabled=""[^>]*>Saving…</)
  expect(view({ ...hub({ rows: [watchRow()] }), connection: { state: 'reconnecting', attempt: 1 } as HubState['connection'] }, { watchOpen: true })).toMatch(/<button[^>]*disabled=""[^>]*>Stop watching</)
})

test('an expiry that has passed is not offered as Keep and says so', () => {
  const html = watchEditor(watchRow({ expires_at: '2020-01-01T00:00:00.000Z', active: false }))
  expect(html).not.toContain('>Keep current expiry<')
  expect(html).toContain('The previous expiry has passed')
})

test('loading, a retryable read error, a save error and an empty list are all stated', () => {
  expect(view(hub({ watch: { phase: 'loading' } }), { watchOpen: true })).toContain('Reading Watch settings')
  expectMarkupContainsAll(view(hub({ watch: { phase: 'error', error: 'timed out' } }), { watchOpen: true }), ['Could not read Watch: timed out', '>Try again<'])
  expect(view(hub({ rows: [watchRow()], watch: { saveError: 'At most 50 tasks can be watched.' } }), { watchOpen: true })).toContain('At most 50 tasks can be watched.')
  expect(view(hub(), { watchOpen: true })).toContain('No task is being watched.')
  expect(view(hub({ tasks: [] }), { watchOpen: true })).toContain('No task to watch yet.')
})

test('a Hub without Watch has no Watch control, strip or chip', () => {
  const html = view(hub({ unsupported: true, rows: [watchRow()] }), { watchOpen: true })
  expect(html).not.toMatch(/>Watch</)
  notContainsAll(html, ['aria-label="Watch"', 'aria-label="Watching"', 'Watching ·'])
})

test('the owner gets the Autopilot thread switch when only a watch is active', () => {
  const onlyWatch = hub({ rows: [watchRow()] })
  expect(autopilotThreadAvailable(onlyWatch)).toBe(true)
  expect(view(onlyWatch)).toContain('aria-label="Superagent view"')
  for (const s of [hub({ rows: [watchRow({ active: false })] }), hub({ canEdit: false, rows: [watchRow()] })]) {
    expect(autopilotThreadAvailable(s)).toBe(false)
    expect(view(s)).not.toContain('aria-label="Superagent view"')
  }
})
