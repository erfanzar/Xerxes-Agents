// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it } from 'vitest'
import { backgroundDockStateLabel, backgroundDockSummary, backgroundDockTone, formatClockTimestamp, selectDockBackgroundTasks } from '../lib/backgroundDock.js'
import { planComposerStatusBar } from '../opentui/appChrome.js'
import type { ActivityRow } from '../opentui/useActivity.js'

const makeRow = (patch: Partial<ActivityRow> = {}): ActivityRow => ({
  id: 'sh-1', kind: 'shell', title: 'gh release create v0.8.73 --title v0.8.73', detail: '/repo', state: 'running',
  startedAt: new Date(2026, 11, 8, 22, 37, 3).getTime(), endedAt: null, action: 'stop', scope: 'session', ...patch,
})
const planBar = (width: number) => planComposerStatusBar({
  width, mode: { label: 'auto', tone: 'warn' }, model: 'claude-sonnet-4-6', reasoning: 'high', subagentLabel: '',
  taskLabel: '1 task(s) · /activity', ctxLabel: '12% ctx', busy: false, busyLeftFull: 'esc to cancel', busyLeftShort: 'esc to cancel',
})

it('formats local 24h [HH:MM:SS] timestamps and ignores null/invalid values', () => {
  expect(formatClockTimestamp(new Date(2026, 11, 8, 9, 5, 3).getTime())).toBe('[09:05:03]')
  for (const v of [null, undefined, 0]) expect(formatClockTimestamp(v)).toBe('')
})

it('orders active tasks ahead of recent completions, classifies tones, and caps rows', () => {
  const now = new Date(2026, 11, 8, 22, 40, 0).getTime()
  const finished = makeRow({ id: 'sh-done', title: 'bun test', state: 'completed', startedAt: now - 15_000, endedAt: now - 3_000 })
  const selected = selectDockBackgroundTasks([
    makeRow({ id: 'sh-old', title: 'bun run build', startedAt: now - 20_000 }),
    makeRow({ id: 'sh-expired', title: 'old command', state: 'completed', startedAt: now - 90_000, endedAt: now - 60_000 }),
    finished, makeRow({ id: 'sh-new', title: 'gh release create v0.8.73', startedAt: now - 5_000 }),
    makeRow({ id: 'sh-fail', title: 'docker build .', state: 'failed', startedAt: now - 12_000, endedAt: now - 2_000 }),
  ], now, 3)
  expect(selected).toMatchObject({ activeCount: 2, hiddenCount: 1 })
  expect(selected.visible.map(i => i.id)).toEqual(['sh-new', 'sh-old', 'sh-fail'])
  expect(selected.visible[0]).toMatchObject({ stateLabel: 'running', tone: 'active' })
  expect(selected.visible[2]).toMatchObject({ stateLabel: 'failed', tone: 'failed' })
  expect([backgroundDockTone(finished), backgroundDockStateLabel(finished)]).toEqual(['done', 'done'])
  expect(backgroundDockSummary(makeRow({ title: '  gh   release\ncreate  ' }))).toBe('gh release create')
})

it('includes taskLabel in planComposerStatusBar and sheds cleanly on narrow terminals', () => {
  expect(planBar(120)).toMatchObject({ showTasks: true, showCtx: true })
  expect(planBar(36)).toMatchObject({ showCtx: false, showTasks: false, showModel: true })
})
