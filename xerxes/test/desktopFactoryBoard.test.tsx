// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'
import type { FactoryBoardRow } from '../src/client/factoryBoard.js'
import * as board from '../src/desktop/renderer/FactoryBoard.js'
import { FactoryBoard, RequestDraft, splitRequests } from '../src/desktop/renderer/FactoryBoard.js'
import { Store } from '../src/desktop/renderer/store.js'

const sample = (status: FactoryBoardRow['status'], stage: FactoryBoardRow['stage'], title: string): FactoryBoardRow => ({
  id: title, sessionId: `owner-${title}`, title, stage, status, revision: 3, message: '', repairs: 0, updatedAt: 76_000, startedAt: 1_000,
  passed: 2, total: 3, reviewsDone: 1, reviewsTotal: 2,
})
const render = (rows: FactoryBoardRow[], truncated = false, error = '', storageScope = '') => renderToStaticMarkup(<FactoryBoard active snap={{
  ...new Store().getSnapshot(), connection: 'online', sessionKey: 'local', currentId: 'viewer', cwd: '/repo', storageScope, personalizationSupported: true,
  factory: { selected: true, run: null, busy: false, error: '' }, factoryBoard: { open: true, rows, truncated, error },
}} />)

const jobs = [
  sample('applied', 'handoff', 'Shipped'), sample('ready', 'brief', 'Brief'), sample('blocked', 'verify', 'Resolve'),
  sample('ready', 'handoff', 'Deliver'), sample('running', 'review', 'Reviewing cart'),
  { ...sample('queued', 'build', 'Fix total'), waitingFor: 'Resolve' },
]

test('Jobs renders one ordered list of thread buttons, with next action, stage and elapsed time', () => {
  const html = render(jobs, true)
  expect(html).toContain('<h1>Jobs</h1>')
  expect(html).toContain('1 working · 2 need you · 1 ready')
  expect(html).toContain('New job')
  expect(html.match(/<ul\b/g)).toHaveLength(1)
  const jobRows = html.split('class="factory-board__job"').slice(1)
  expect(jobRows).toHaveLength(6)
  expect(jobRows.map(row => row.match(/data-group="([^"]+)"/)?.[1])).toEqual(['Needs you', 'Needs you', 'Working', 'Ready', 'Queued', 'Done'])
  expect(jobRows[0]).toContain('Review brief')
  expect(jobRows[1]).toContain('Resolve')
  expect(jobRows[2]).toContain('Reviewing cart')
  expect(jobRows[2]?.match(/data-state="(?:complete|current|upcoming)"/g)).toEqual([
    'data-state="complete"', 'data-state="complete"', 'data-state="complete"', 'data-state="current"', 'data-state="upcoming"',
  ])
  expect(jobRows[3]).toContain('Review changes')
  expect(jobRows[4]).toContain('Waiting for Resolve')
  expect(jobRows[5]).toContain('1m 15s')
  for (const text of ['2/3 checks', '1/2 reviews', 'recent jobs', 'Insights', 'Filter jobs', 'Sort by elapsed time']) expect(html).toContain(text)
  for (const filter of ['All', 'Active', 'Needs you', 'Ready', 'Done']) expect(html).toMatch(new RegExp(`aria-pressed="${filter === 'All'}">${filter}<`))
  expect(html).not.toMatch(/>(?:Apply|Start|Pause)<\/button>|<aside/)
})

test('Jobs combines status and search, clearing returns all, and elapsed order leaves unknowns last', () => {
  const snap = new Store().getSnapshot()
  const all = board.factoryBoardJobs(jobs, snap, 76_000)
  const titles = (filter: Parameters<typeof board.selectFactoryJobs>[1], query = '') =>
    board.selectFactoryJobs(all, filter, query, 'status').map(job => job.row.title)
  expect(titles('Active')).toEqual(['Reviewing cart', 'Fix total'])
  expect(titles('Active', '  resolve  ')).toEqual(['Fix total'])
  expect(titles('Needs you', 'ready')).toEqual([])
  expect(titles('Ready')).toEqual(['Deliver'])
  expect(titles('Done')).toEqual(['Shipped'])
  expect(titles('All')).toHaveLength(6)
  const { startedAt: _started, ...unknown } = sample('applied', 'handoff', 'Time not recorded')
  const timed = board.factoryBoardJobs([unknown, { ...jobs[0]!, updatedAt: 20_000 }, { ...jobs[1]!, updatedAt: 70_000 }], snap, 76_000)
  expect(board.selectFactoryJobs(timed, 'All', '', 'elapsed').map(job => job.row.title)).toEqual(['Brief', 'Shipped', 'Time not recorded'])
})

test('Jobs distinguishes empty and unavailable boards and disables opening stale rows', () => {
  expect(render([sample('paused', 'build', 'Private job')], false, '', 'ssh:remote')).toBe('')
  const empty = render([])
  expect(empty).toContain('No jobs yet')
  expect(empty).toContain('New job')
  expect(empty).toContain('Back to thread')
  const failed = render([jobs[0]!], false, 'Jobs unavailable')
  expect(failed).toContain('role="alert"')
  expect(failed).toContain('Retry')
  expect(failed).not.toContain('No jobs yet')
  expect(failed).toMatch(/<button[^>]*class="factory-board__job"[^>]*disabled/)
  const title = '<script>unsafe</script>' + 'a'.repeat(120)
  expect(render([sample('paused', 'build', title)])).toContain('&lt;script&gt;')
})

test('elapsed time and stage labels agree with the open job, and tool IDs stay out of the status column', () => {
  const html = render([{ ...sample('ready', 'handoff', 'Review me'), stats: { calls: 4, workers: 2, checks: 1,
    waitMs: 30_000, elapsedMs: 45_000, complete: false, interventions: 0, inputTokens: 0, outputTokens: 0 } },
    { ...sample('running', 'verify', 'Refund case'), message: 'verifier · exec_command' }])
  expect(html).toContain('1m 15s')
  expect(html).toContain('>Apply</span>')
  expect(html).toContain('>Verify</span>')
  expect(html).not.toContain('exec_command')
})

test('Jobs offers an unsent Darius draft for blank requests and each unchecked item', () => {
  const draft = (text: string) => renderToStaticMarkup(<RequestDraft snap={new Store().getSnapshot()} text={text} setText={() => {}} />)
  const blank = draft('')
  expect(blank).toContain('New request')
  expect(blank).toContain('unsent Darius Immortals draft')
  expect(blank).toMatch(/<textarea[^>]*autofocus=""[^>]*rows="5"/)
  expect(blank).toMatch(/<button type="button" class="btn">Open draft<\/button>/)
  const html = draft('- [ ] Fix totals\n- [x] Done\n- [ ] Fix hover')
  expect(html).toContain('- [ ] Fix totals\n- [x] Done\n- [ ] Fix hover')
  expect(html).toContain('separate Darius Immortals draft')
  expect(html).toContain('Open draft 1: Fix totals')
  expect(html).toContain('Open draft 2: Fix hover')
  expect(html).not.toMatch(/Code thread|Code draft|Choose Darius|type="submit"/)
})

test('split preview only proposes nonempty unchecked requests, preserving ordinary punctuation', () => {
  expect(splitRequests(' - [ ] Fix totals\r\n* [x] Already done\n\n2. Add search\nC++: docs\n- [ ] ')).toEqual(['Fix totals', 'Add search', 'C++: docs'])
  expect(splitRequests('1) First\n• Second\n[ ] Third\n[X] Done')).toEqual(['First', 'Second', 'Third'])
})
