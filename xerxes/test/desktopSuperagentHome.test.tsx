// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'
import { cronInEnglish } from '../src/desktop/renderer/desktopRpc.js'
import type { DesktopDotEntry, DesktopInboxEntry, DesktopJobEntry } from '../src/desktop/renderer/localSuperagentClient.js'
import type { NeedItem, NeedsView } from '../src/client/needs.js'
import { homeHeadline, NeedRow, superagentOverview, SuperagentHome, type HomeData } from '../src/desktop/renderer/SuperagentHome.js'
import { upcoming } from '../src/desktop/renderer/SuperagentLedger.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const noop = (): void => {}
const now = Date.parse('2026-12-22T12:00:00Z')
const at = (minutes: number): string => new Date(now + minutes * 60_000).toISOString()
const mail = (id: string, extra: Partial<DesktopInboxEntry> = {}): DesktopInboxEntry =>
  ({ id, sourceKind: 'main', sourceName: 'superagent', kind: 'finding', priority: 'normal', title: `Mail ${id}`, body: '', read: false, createdAt: at(-60), ...extra })
const job = (id: string, status: string, extra: Partial<DesktopJobEntry> = {}): DesktopJobEntry => ({ id, title: `Job ${id}`, status, updatedAt: at(-60), ...extra })
const dot = (id: string, extra: Partial<DesktopDotEntry> = {}): DesktopDotEntry =>
  ({ id, name: `Dot ${id}`, role: 'Check', status: 'active', depth: 1, silentTicks: 0, wakeCount: 0, memoryCount: 0, createdAt: at(-9999), ...extra })
const none: HomeData = { inbox: [], jobs: [], dots: [], schedules: [] }
const home = (data: Partial<HomeData>, extra: Partial<Parameters<typeof SuperagentHome>[0]> = {}): string => renderToStaticMarkup(
  <SuperagentHome {...none} {...data} now={now} loading={false} errors={[]} activity={null} approvals={0} cards={null} needsModel={false} onChooseModel={noop} onOpen={noop} onRefresh={noop} {...extra} />)

test('the overview lists what needs you, and an old failure stops asking', () => {
  const o = superagentOverview({
    ...none,
    inbox: [mail('decision', { kind: 'decision' }), mail('error', { kind: 'error' }), mail('report'), mail('seen', { kind: 'alert', read: true })],
    jobs: [job('stuck', 'escalated'), job('failed', 'failed'), job('old', 'failed', { updatedAt: at(-5 * 1440) }), job('undated', 'failed', { updatedAt: undefined } as never), job('run', 'running', { workspaceLabel: 'local' }), job('done', 'completed')],
  }, now)
  expect(o.needs.map(r => [r.id, r.tone])).toEqual([['inbox:decision', 'needs'], ['inbox:error', 'failed'], ['job:stuck', 'needs'], ['job:failed', 'failed']])
  expect(o.running.map(r => [r.id, r.detail])).toEqual([['job:run', 'This computer']])
  expect(o.fresh.map(r => [r.id, r.detail])).toEqual([['inbox:report', 'Superagent']])
})

test('what runs next is sorted, and paused or past checks are left out', () => {
  const o = superagentOverview({
    ...none,
    dots: [dot('late', { nextWakeAt: at(90) }), dot('paused', { status: 'paused', nextWakeAt: at(5) }), dot('past', { nextWakeAt: at(-30) })],
    schedules: [{ id: 'soon', cron: '0 * * * *', prompt: '', enabled: true, nextRunAt: at(10) }, { id: 'off', cron: '0 * * * *', prompt: 'Off', enabled: false, nextRunAt: at(1) }],
  }, now)
  expect(o.next.map(r => [r.id, r.item, r.title])).toEqual([['schedule:soon', 'soon', 'Scheduled check'], ['dot:late', 'late', 'Dot late']])
  expect(upcoming(now + 10_000, now)).toBe('Now')
  expect(upcoming(now + 10 * 60_000, now)).toBe('In 10 min')
})

test('the headline never says nothing needs you before it knows', () => {
  const empty = superagentOverview(none, now), idle = { approvals: 0, working: false, loading: false, failed: false }
  expect(homeHeadline(empty, idle).title).toBe('Nothing needs you')
  expect(homeHeadline(empty, { ...idle, loading: true }).title).toBe('Checking your work…')
  expect(homeHeadline(empty, { ...idle, failed: true }).title).toBe('Some of your work could not be checked')
  expect(homeHeadline(empty, { ...idle, approvals: 1, loading: true }).title).toBe('1 thing needs you')
  expect(homeHeadline(superagentOverview({ ...none, jobs: [job('a', 'escalated'), job('b', 'running')] }, now), { ...idle, approvals: 1, working: true }))
    .toEqual({ title: '2 things need you', note: 'Superagent is working, 1 job running' })
})

test('Home shows four rows per lane, then how many there are', () => {
  const html = home({ inbox: Array.from({ length: 6 }, (_, i) => mail(String(i))) })
  expectMarkupContainsAll(html, ['Mail 3', 'Show all 6'])
  for (const s of ['Mail 4', 'Get started']) expect(html).not.toContain(s)
})

const need = (id: string, extra: Partial<NeedItem> = {}): NeedItem => ({ id, kind: 'failed', title: `Need ${id}`, since: at(-60), canDismiss: true, ...extra })
const view = (items: readonly NeedItem[], extra: Partial<NeedsView> = {}): NeedsView => ({ phase: 'ready', items, hidden: [], ...extra })
const opened = (n: NeedItem, openable = true): string => renderToStaticMarkup(
  <NeedRow open row={superagentOverview(none, now, [n]).needs[0]!} need={n} busy={false} onOpen={noop} onChangeNeed={noop} onOpenSatrap={noop} openTaskOf={() => openable ? noop : undefined} />)

test('Home shows the list the runtime keeps, without repeating a card that is already shown in full', () => {
  const html = home({ inbox: [mail('old', { kind: 'decision' })] }, { approvals: 1, shownCards: new Set(['c1']), needs: view([
    need('shown', { kind: 'card', cardId: 'c1' }), need('satrap', { kind: 'card', cardId: 'c2', dotId: 'd1' }), need('task', { taskId: 't' }),
  ]) })
  expectMarkupContainsAll(html, ['3 things need you', 'Need satrap', 'Need task'])
  for (const s of ['Need shown', 'Mail old']) expect(html).not.toContain(s)
  // An older runtime keeps no list, so the inbox and jobs are used as before.
  expect(home({ inbox: [mail('old', { kind: 'decision' })] }, { needs: view([], { phase: 'unsupported' }) })).toContain('Mail old')
  expectMarkupContainsAll(home({}, { needs: view([need('a')], { changeError: 'That change did not go through.' }) }), ['role="alert"', 'That change did not go through.'])
  // The same when the only item is a card shown in full, or nothing is left on the list.
  const shown = home({}, { approvals: 1, shownCards: new Set(['c1']), needs: view([need('shown', { kind: 'card', cardId: 'c1' })], { changeError: 'That change did not go through.' }) })
  expectMarkupContainsAll(shown, ['role="alert"', 'That change did not go through.'])
  expect(home({}, { needs: view([], { changeError: 'This was already handled, so nothing changed.' }) })).toContain('already handled')
})

test('each thing that needs you offers only what can be done with it', () => {
  const question = opened(need('q', { kind: 'question', taskId: 't', canDismiss: false, recommended: 'Weekly' }))
  expectMarkupContainsAll(question, ['Recommended answer: ', 'Weekly', '>Open task<', '>Snooze 1 hour<', '>Snooze 1 day<'])
  for (const s of ['>Dismiss<', '>Ask again<']) expect(question).not.toContain(s)
  expectMarkupContainsAll(opened(need('e', { kind: 'expired', cardId: 'c', canAskAgain: true, detail: 'repo' })), ['Nothing ran', '>Ask again<', '>Dismiss<'])
  expect(opened(need('screen', { kind: 'expired', cardId: 'c' }))).not.toContain('>Ask again<')
  expect(opened(need('s', { kind: 'card', cardId: 'c', dotId: 'd', canDismiss: false }))).toContain('>Open Satrap<')
  const away = opened(need('far', { taskId: 't' }), false)
  expect(away).toContain('This window cannot open the task'); expect(away).not.toContain('>Open task<')
})

test('a quiet Home suggests a start; loading, errors and a missing model do not', () => {
  expectMarkupContainsAll(home({}), ['Get started', 'Hand over a job', 'Set up a Satrap', 'Watch a source'])
  expect(home({}, { loading: true })).not.toContain('Get started')
  const failed = home({}, { errors: ['Offline'] })
  expectMarkupContainsAll(failed, ['role="alert"', 'Offline', 'Try again'])
  expect(failed).not.toContain('Get started')
  const model = home({}, { needsModel: true })
  expectMarkupContainsAll(model, ['Choose a model to start', '>Choose model<'])
  expect(model).not.toContain('Get started')
})

test('interval schedules read as words, and anything unusual stays exact', () => {
  expect(['0 * * * *', '*/30 * * * *', '*/1 * * * *', '0 */2 * * *', '0 9 * * *', '5 * * * *', '*/5 9 * * *'].map(cronInEnglish))
    .toEqual(['Every hour', 'Every 30 minutes', 'Every minute', 'Every 2 hours', 'Every day at 09:00', '5 * * * *', '*/5 9 * * *'])
})
