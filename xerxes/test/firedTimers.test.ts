// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { describedTimerSeconds, firedTimerEnd, TIMER_FIRING_GRACE_MS, UNKNOWN_TIMER_MS } from '../src/client/firedTimers.js'

test('an overdue one-shot timer settles at its due time; pending, repeating and finished ones are left alone', () => {
  const due = Date.parse('2026-12-29T10:00:00Z'), timer = { kind: 'schedule', state: 'scheduled', nextRunAt: new Date(due).toISOString() }
  expect(firedTimerEnd(timer, due - 1)).toBeUndefined()
  expect(firedTimerEnd(timer, due + TIMER_FIRING_GRACE_MS)).toBeUndefined()
  expect(firedTimerEnd(timer, due + TIMER_FIRING_GRACE_MS + 1)).toBe(due)
  const late = due + 3_600_000
  expect(firedTimerEnd({ ...timer, cronExpression: '*/5 * * * *' }, late)).toBeUndefined()
  expect(firedTimerEnd({ ...timer, state: 'cancelled' }, late)).toBeUndefined()
  expect(firedTimerEnd({ ...timer, kind: 'shell' }, late)).toBeUndefined()
  expect(firedTimerEnd({ ...timer, nextRunAt: null }, late)).toBeUndefined()
  expect(firedTimerEnd({ ...timer, nextRunAt: 'soon' }, late)).toBeUndefined()
})

test('an Antigravity timer with no due time settles from its description, or after an hour when it has none', () => {
  expect(describedTimerSeconds('Timer: 1m 30s, Prompt: Check')).toBe(90)
  expect(describedTimerSeconds('Timer: 2h, Prompt: Check')).toBe(7200)
  for (const text of ['Harvest 3m, then stop', 'Timer: soon, Prompt: x', undefined]) expect(describedTimerSeconds(text)).toBeUndefined()
  const startedAt = Date.parse('2026-12-29T10:00:00Z'), timer = { kind: 'schedule', state: 'scheduled', source: 'antigravity', nextRunAt: null, startedAt, title: 'Timer: 4m, Prompt: Check' }
  const due = startedAt + 240_000
  expect(firedTimerEnd(timer, due + TIMER_FIRING_GRACE_MS)).toBeUndefined()
  expect(firedTimerEnd(timer, due + TIMER_FIRING_GRACE_MS + 1)).toBe(due)
  const plain = { ...timer, title: 'Check the job' }
  expect(firedTimerEnd(plain, startedAt + UNKNOWN_TIMER_MS)).toBeUndefined()
  expect(firedTimerEnd(plain, startedAt + UNKNOWN_TIMER_MS + TIMER_FIRING_GRACE_MS + 1)).toBe(startedAt + UNKNOWN_TIMER_MS)
  expect(firedTimerEnd({ ...plain, source: 'xerxes' }, startedAt + 10 * UNKNOWN_TIMER_MS)).toBeUndefined()
  expect(firedTimerEnd({ ...plain, cronExpression: '0 9 * * *' }, startedAt + 10 * UNKNOWN_TIMER_MS)).toBeUndefined()
})
