// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement } from 'react'
import { describe, expect, it } from 'vitest'

import { parseWatchRow } from '../../client/hubParsers.js'
import { watchKey, type HubState, type WatchState } from '../../client/hubStore.js'
import type { WatchRow } from '../../client/hubTypes.js'
import { WATCH_EXPLANATION, WATCH_READ_ONLY_NOTE } from '../../client/watch.js'
import { WatchBody, WatchEditor } from '../components/WatchSheet.js'
import { ServicesProvider } from '../context.js'
import { liveState, summary, withSupervisorConfig } from './helpers.js'
import { makeServices, plainHtml as plain, render, renderEl } from './renderHelpers.js'

const STATS = {
  since: '2026-10-21T11:00:00.000Z', last_activity_at: '2026-10-21T11:59:20.000Z', status: 'working', turns: 3, tool_calls: 40, tool_failures: 2, errors: 0, edits: 4, files_touched: 3,
  tests: { runs: 3, passed: 10, failed: 2, last: 'fail', last_failing: ['test_autoscale'] }, repeated_call: { name: 'exec_command', count: 4 },
  context_tokens: 90_000, max_context: 100_000, total_tokens: 200_000, agents: { running: 2, total: 3 },
  anomalies: [{ kind: 'loop', since: '2026-10-21T11:55:00.000Z', detail: 'exec_command ×5 in the last 20 calls' }],
  reviews: { wakes_this_hour: 1, last_wake_at: null }, summary_line: '4 edits · tests failing (test_autoscale) · 2 agents · active 40 s ago',
}
const row = (patch: Record<string, unknown> = {}): WatchRow => {
  const parsed = parseWatchRow({ workspace_id: 'w1', task_id: 't1', title: 'Fix tests', workspace_label: 'Mac · app', enabled: true, active: true, review_interval_minutes: 15, expires_at: '2099-01-01T00:00:00.000Z', enabled_by: { id: 'u1', name: 'Ann' }, updated_at: '2026-10-21T11:00:00.000Z', stats: STATS, ...patch })
  if (!parsed) throw new Error('fixture row is malformed')
  return parsed
}
const withWatch = (patch: Partial<WatchState>, base: HubState = withSupervisorConfig(liveState(), { status: 'configured', canEdit: true })): HubState =>
  ({ ...base, watch: { phase: 'ready', canEdit: true, rows: [], unsupported: false, ...patch } })
const inApp = (state: HubState, element: ReactElement): string => plain(renderEl(<ServicesProvider services={makeServices(state, '/watch')}>{element}</ServicesProvider>))
const list = (state: HubState): string => inApp(state, <WatchBody />)
const editor = (r: WatchRow, state: HubState = withWatch({ rows: [r] })): string => inApp(state, <WatchEditor row={r} onClose={() => undefined} />)

describe('Watch around the app', () => {
  it('lists Watch under You with a count, and opens read-only for a non-owner', () => {
    const you = plain(render(withWatch({ rows: [row()] }), '/you'))
    expect(you).toContain('>Watch<'); expect(you).toContain('>Watching · 1 task<')
    expect(plain(render(withWatch({ canEdit: false, rows: [row()] }), '/watch'))).toContain(WATCH_READ_ONLY_NOTE)
  })
  it('puts the problem it found on the running task itself', () => {
    const base = liveState([summary({ id: 't1', title: 'Fix tests', status: 'working' })])
    for (const path of ['/', '/tasks']) {
      expect(plain(render(withWatch({ rows: [row()] }, base), path))).toContain('<span class="is-bad">Looping</span>')
      expect(plain(render(withWatch({ rows: [row({ stats: { ...STATS, anomalies: [] } })] }, base), path))).not.toContain('Looping')
    }
  })
  it('shows nothing for a disabled row, and nothing at all on a Hub without Watch', () => {
    expect(plain(render(withWatch({ rows: [row({ enabled: false, active: false })] }), '/you'))).not.toContain('Watching ·')
    expect(list(withWatch({ rows: [row({ enabled: false, active: false })] }))).not.toContain('aria-label="Watched tasks"')
    const old = plain(render(withWatch({ unsupported: true, rows: [row()] }), '/you'))
    for (const s of ['>Watch<', 'Watching ·']) expect(old).not.toContain(s)
  })
  it('offers the Autopilot thread to the owner when only a watch is active', () => {
    const owner: HubState = { ...withWatch({ rows: [row()] }), selfUserId: 'u1' }
    expect(plain(render({ ...owner, autopilot: { phase: 'ready', canEdit: true, rows: [], unsupported: false } }, '/xerxes'))).toContain('Autopilot thread')
    expect(plain(render({ ...owner, autopilot: { phase: 'ready', canEdit: false, rows: [], unsupported: false } }, '/xerxes'))).not.toContain('Autopilot thread')
  })
})

describe('Watch page', () => {
  const tasks = (status: 'working' | 'idle') => withSupervisorConfig(liveState([summary({ id: 't1', title: 'Fix tests' }), summary({ id: 't2', title: 'Write docs', status })]), { status: 'configured', canEdit: true })
  it('lists watched tasks with their health and offers a switch for each other task', () => {
    const html = list(withWatch({ rows: [row()] }, tasks('working')))
    for (const s of ['aria-label="Watched tasks"', '<span class="is-bad">Looping</span> · Mac · app', '>Running tasks<', 'aria-label="Watch Write docs"', WATCH_EXPLANATION]) expect(html).toContain(s)
    expect(html).not.toContain('aria-label="Watch Fix tests"'); expect(html).not.toContain(WATCH_READ_ONLY_NOTE)
    const idle = list(withWatch({ rows: [row({ stats: { ...STATS, anomalies: [] } })] }, tasks('idle')))
    expect(idle).toContain('Active 40 s ago'); expect(idle).toContain('Choose another task'); expect(idle).not.toContain('>Running tasks<')
  })
  it('offers a non-owner nothing to switch', () => {
    const html = list(withWatch({ canEdit: false, rows: [row()] }, tasks('working')))
    expect(html).toContain(WATCH_READ_ONLY_NOTE); expect(html).not.toContain('role="switch"')
  })
  it('states loading, a retryable error and an empty list', () => {
    expect(list(withWatch({ phase: 'loading' }, tasks('idle')))).toContain('Reading Watch settings')
    const error = list(withWatch({ phase: 'error', error: 'timed out' }, tasks('idle')))
    expect(error).toContain('Could not read Watch: timed out'); expect(error).toContain('Try again')
    expect(list(withWatch({ rows: [] }, tasks('idle')))).toContain('No task is being watched.')
    expect(list(withWatch({ rows: [] }, liveState([])))).toContain('No task to watch yet.')
  })
})

describe('Watch editor', () => {
  it('shows how the run is doing and how it is watched', () => {
    const html = editor(row())
    for (const s of ['working · last activity 40 s ago', '4 edits · tests failing (test_autoscale) · 2 agents · active 40 s ago', '>4 edits<', '>40 tool calls<', 'tests: 3 runs, 10 passed, 2 failed', '2/3 agents running', 'context 90%', 'Failing: test_autoscale', 'chip chip-anomaly', 'data-kind="loop"', 'exec_command ×5 in the last 20 calls']) expect(html).toContain(s)
    for (const label of ['Only when something looks wrong', 'Every 5 min', 'Every 15 min', 'Every 30 min', 'Every 60 min', 'Keep current expiry', 'No expiry', '1 hour', '8 hours', '24 hours', '7 days', 'Save', 'Stop watching']) expect(html).toContain(`>${label}<`)
    expect(editor(row({ stats: null }))).toContain('Waiting for the first step of the run')
  })
  it('renders text from a run as text, never as HTML', () => {
    const html = editor(row({ title: '<img src=x onerror=alert(1)>', stats: { ...STATS, summary_line: '<script>alert(2)</script>', tests: { ...STATS.tests, last_failing: ['<i>t</i>'] }, anomalies: [{ kind: 'stall', since: STATS.since, detail: '<u>stuck</u>' }] } }))
    for (const bad of ['<img', '<script', '<i>t', '<u>stuck']) expect(html).not.toContain(bad)
    expect(html).toContain('&lt;img src=x onerror=alert(1)&gt;'); expect(html).toContain('&lt;script&gt;alert(2)&lt;/script&gt;')
  })
  it('is read-only for a non-owner', () => {
    const html = editor(row(), withWatch({ canEdit: false, rows: [row()] }))
    expect(html).toContain('Review every 15 min · Turned on by Ann.')
    for (const s of ['<select', '>Save<', '>Stop watching<']) expect(html).not.toContain(s)
  })
  it('disables Save while offline and while that task saves', () => {
    expect(editor(row(), { ...withWatch({ rows: [row()] }), connection: { state: 'reconnecting' } as HubState['connection'] })).toMatch(/<button type="submit"[^>]*disabled/)
    const saving = editor(row(), withWatch({ rows: [row()], savingKey: watchKey('w1', 't1') }))
    expect(saving).toContain('Saving…'); expect(saving).toMatch(/<button type="submit"[^>]*disabled/)
  })
  it('does not offer Keep for an expiry that has passed', () => {
    const html = editor(row({ expires_at: '2020-01-01T00:00:00.000Z', active: false }))
    expect(html).not.toContain('>Keep current expiry<'); expect(html).toContain('The previous expiry has passed')
  })
})
