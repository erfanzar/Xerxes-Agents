// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'

export const TURN_STOP_REASONS = ['aborted', 'completed', 'context_overflow', 'objective_guard_exhausted',
  'objective_verified', 'output_limit', 'provider_failed', 'tool_budget_exhausted', 'turn_failed', 'unconfigured_tools'] as const
export type TurnOutcomeReason = typeof TURN_STOP_REASONS[number]
export interface TurnOutcome { readonly version: 1; readonly reason: TurnOutcomeReason; readonly turn_id?: string }

const outcomes = new WeakMap<object, TurnOutcome>()
const OUTCOME_KEYS = new Set(['version', 'reason', 'turn_id'])
const LABELS: Record<TurnOutcomeReason, string> = {
  completed: 'completed', objective_verified: 'completed', aborted: 'interrupted',
  provider_failed: 'failed · provider request', turn_failed: 'failed',
  context_overflow: 'stopped · context full', output_limit: 'stopped · output limit',
  tool_budget_exhausted: 'stopped · tool budget', objective_guard_exhausted: 'stopped · objective needs attention',
  unconfigured_tools: 'stopped · tool unavailable',
}

export const turnOutcomeReason = (v: unknown): TurnOutcomeReason | undefined =>
  typeof v === 'string' && (TURN_STOP_REASONS as readonly string[]).includes(v) ? v as TurnOutcomeReason : undefined

export function readTurnOutcome(value: unknown): TurnOutcome | undefined {
  if (!isRecord(value)) return
  const reason = turnOutcomeReason(value.reason), id = value.turn_id
  if (id !== undefined && (typeof id !== 'string' || !/^[a-f0-9]{8,64}$/.test(id))) return
  if (value.version === 1 && reason && Object.keys(value).every(k => OUTCOME_KEYS.has(k))) {
    return { version: 1, reason, ...(typeof id === 'string' ? { turn_id: id } : {}) }
  }
}

export function setTurnOutcome(message: object, reason: TurnOutcomeReason, turnId?: string): void {
  outcomes.set(message, { version: 1, reason, ...(turnId && /^[a-f0-9]{8,64}$/.test(turnId) ? { turn_id: turnId } : {}) })
}
export const getTurnOutcome = (message: object): TurnOutcome | undefined => outcomes.get(message)
export function copyTurnOutcome<T extends object>(source: object, target: T): T {
  const o = outcomes.get(source); if (o) outcomes.set(target, o); return target
}
export function restoreTurnOutcome<T extends object>(source: Record<string, unknown>, message: T): T {
  const o = readTurnOutcome(source.turn_outcome); if (o) outcomes.set(message, o); return message
}
export const turnOutcomeLabel = (reason?: TurnOutcomeReason): string => (reason ? LABELS[reason] : undefined) ?? 'ended · outcome unknown'
