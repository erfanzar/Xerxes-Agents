// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { describe, expect, it } from 'vitest'

import {
  backgroundDockStateLabel,
  backgroundDockSummary,
  backgroundDockTone,
  formatClockTimestamp,
  selectDockBackgroundTasks
} from '../lib/backgroundDock.js'
import { planComposerStatusBar } from '../opentui/appChrome.js'
import type { ActivityRow } from '../opentui/useActivity.js'

const makeRow = (patch: Partial<ActivityRow> = {}): ActivityRow => ({
  id: 'sh-1',
  kind: 'shell',
  title: 'gh release create v0.8.73 --title v0.8.73',
  detail: '/repo',
  state: 'running',
  startedAt: new Date(2026, 11, 8, 22, 37, 3).getTime(),
  endedAt: null,
  action: 'stop',
  scope: 'session',
  ...patch
})

describe('backgroundDock', () => {
  it('formats local 24h [HH:MM:SS] timestamps and ignores null/invalid values', () => {
    const ts = new Date(2026, 11, 8, 9, 5, 3).getTime()
    expect(formatClockTimestamp(ts)).toBe('[09:05:03]')
    expect(formatClockTimestamp(null)).toBe('')
    expect(formatClockTimestamp(undefined)).toBe('')
    expect(formatClockTimestamp(0)).toBe('')
  })

  it('orders active tasks ahead of recent completions, classifies tones, and caps rows', () => {
    const now = new Date(2026, 11, 8, 22, 40, 0).getTime()
    const runningOld = makeRow({ id: 'sh-old', title: 'bun run build', startedAt: now - 20_000 })
    const runningNew = makeRow({ id: 'sh-new', title: 'gh release create v0.8.73', startedAt: now - 5_000 })
    const finishedRecent = makeRow({ id: 'sh-done', title: 'bun test', state: 'completed', startedAt: now - 15_000, endedAt: now - 3_000 })
    const failedRecent = makeRow({ id: 'sh-fail', title: 'docker build .', state: 'failed', startedAt: now - 12_000, endedAt: now - 2_000 })
    const expired = makeRow({ id: 'sh-expired', title: 'old command', state: 'completed', startedAt: now - 90_000, endedAt: now - 60_000 })

    const selected = selectDockBackgroundTasks([runningOld, expired, finishedRecent, runningNew, failedRecent], now, 3)
    expect(selected.activeCount).toBe(2)
    expect(selected.hiddenCount).toBe(1)
    expect(selected.visible.map(item => item.id)).toEqual(['sh-new', 'sh-old', 'sh-fail'])
    expect(selected.visible[0]!.stateLabel).toBe('running')
    expect(selected.visible[0]!.tone).toBe('active')
    expect(selected.visible[2]!.stateLabel).toBe('failed')
    expect(selected.visible[2]!.tone).toBe('failed')
    expect(backgroundDockTone(finishedRecent)).toBe('done')
    expect(backgroundDockStateLabel(finishedRecent)).toBe('done')
    expect(backgroundDockSummary(makeRow({ title: '  gh   release\ncreate  ' }))).toBe('gh release create')
  })

  it('includes taskLabel in planComposerStatusBar and sheds cleanly on narrow terminals', () => {
    const wide = planComposerStatusBar({
      width: 120,
      mode: { label: 'auto', tone: 'warn' },
      model: 'claude-sonnet-4-6',
      reasoning: 'high',
      subagentLabel: '',
      taskLabel: '1 task(s) · /activity',
      ctxLabel: '12% ctx',
      busy: false,
      busyLeftFull: 'esc to cancel',
      busyLeftShort: 'esc to cancel'
    })
    expect(wide.showTasks).toBe(true)
    expect(wide.showCtx).toBe(true)

    const narrow = planComposerStatusBar({
      width: 36,
      mode: { label: 'auto', tone: 'warn' },
      model: 'claude-sonnet-4-6',
      reasoning: 'high',
      subagentLabel: '',
      taskLabel: '1 task(s) · /activity',
      ctxLabel: '12% ctx',
      busy: false,
      busyLeftFull: 'esc to cancel',
      busyLeftShort: 'esc to cancel'
    })
    expect(narrow.showCtx).toBe(false)
    expect(narrow.showTasks).toBe(false)
    expect(narrow.showModel).toBe(true)
  })
})
