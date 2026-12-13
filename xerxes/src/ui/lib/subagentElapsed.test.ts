// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it } from 'vitest'
import type { SubagentProgress } from '../types.js'
import { fmtDuration, fmtTokens, subagentElapsedSeconds } from './subagentElapsed.js'

const base: SubagentProgress = { depth: 0, goal: 'runtime', id: 'a1', index: 0, notes: [], parentId: null, startedAt: 1000, status: 'running', taskCount: 1, thinking: [], toolCount: 0, tools: [] }

it.each([
  ['keeps running agents live', {}, 3500, 2.5],
  ['freezes completed agents with recorded duration', { durationSeconds: 4, status: 'completed' as const }, 100_000, 4],
  ['does not keep aging terminal agents without duration', { status: 'completed' as const }, 100_000, null],
])('subagentElapsedSeconds: %s', (_n, patch, now, want) => expect(subagentElapsedSeconds({ ...base, ...patch }, now)).toBe(want))

it('formats compact token counts', () => {
  for (const [n, want] of [[0, '0'], [542, '542'], [1200, '1.2k'], [12_000, '12k'], [Number.NaN, '0']] as const) expect(fmtTokens(n)).toBe(want)
})
it('formats seconds, minutes, and compound durations', () => {
  for (const [s, want] of [[0, '0s'], [42.4, '42s'], [60, '1m'], [95, '1m 35s']] as const) expect(fmtDuration(s)).toBe(want)
})
