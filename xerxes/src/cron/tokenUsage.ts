// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { isRecord } from '../core/parse.js'
import type { ModelCallUsage } from '../llms/callBudget.js'

export interface ScheduleTokenUsage { version: 1; attempt: number; usage: ModelCallUsage }
const EMPTY: ModelCallUsage = { input_tokens: 0, output_tokens: 0, measured_calls: 0, settled_calls: 0, pending_calls: 0, complete: true }
const COUNTERS = ['input_tokens', 'output_tokens', 'measured_calls', 'settled_calls', 'pending_calls'] as const
const nonNegInt = (v: unknown): v is number => typeof v === 'number' && Number.isSafeInteger(v) && v >= 0

export function readScheduleTokenUsage(value: unknown): ScheduleTokenUsage | undefined {
  if (value === undefined) return
  if (!isRecord(value)) throw new Error('Invalid cumulative schedule token usage')
  const u = value.usage as ModelCallUsage | undefined
  if (value.version !== 1 || !nonNegInt(value.attempt) || !u || !COUNTERS.every(k => nonNegInt(u[k])) || typeof u.complete !== 'boolean' || u.measured_calls > u.settled_calls || !Number.isSafeInteger(u.input_tokens + u.output_tokens) || (u.complete && (u.pending_calls !== 0 || u.measured_calls !== u.settled_calls))) {
    throw new Error('Invalid cumulative schedule token usage')
  }
  return { version: 1, attempt: value.attempt, usage: { ...u } }
}
export function scheduleTokenState(value: unknown, attempts: number): { used: number; complete: boolean } {
  const total = readScheduleTokenUsage(value)
  return { used: total ? total.usage.input_tokens + total.usage.output_tokens : 0, complete: total ? total.attempt === attempts && total.usage.complete : attempts === 0 }
}
/** Each checkpoint replaces the current attempt contribution, never adds it twice. */
export function beginScheduleTokenUsage(value: unknown, attempt: number): (current: ModelCallUsage) => ScheduleTokenUsage {
  const prev = readScheduleTokenUsage(value)
  if (!nonNegInt(attempt) || attempt < 1 || (prev && prev.attempt >= attempt)) throw new Error('Stale schedule token accounting attempt')
  const base = prev?.usage ?? EMPTY, priorComplete = prev ? prev.attempt === attempt - 1 && base.complete : attempt === 1
  return current => {
    readScheduleTokenUsage({ version: 1, attempt, usage: current })
    const sum = (k: typeof COUNTERS[number]) => { const n = base[k] + current[k]; if (!nonNegInt(n)) throw new Error('Cumulative schedule token usage overflow'); return n }
    return readScheduleTokenUsage({ version: 1, attempt, usage: { input_tokens: sum('input_tokens'), output_tokens: sum('output_tokens'), measured_calls: sum('measured_calls'), settled_calls: sum('settled_calls'), pending_calls: sum('pending_calls'), complete: priorComplete && current.complete } })!
  }
}
