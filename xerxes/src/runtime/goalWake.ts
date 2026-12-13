// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'

export const GOAL_WAKE_KEY = 'goal_wake'
export const GOAL_WAKE_VERSION = 1
export const GOAL_REARM_AFTER_RESTART_KEY = 'goal_rearm_after_restart'

const MAX_ID_CHARS = 200, MAX_REASON_CHARS = 2_000
const UUID_V4 = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i
const WAKE_KEYS = new Set(['version', 'id', 'sessionId', 'goalId', 'revision', 'state', 'queuedAt', 'startedAt', 'settledAt', 'ownerId', 'round', 'reason'])
const WAKE_STATES = new Set<string>(['queued', 'running', 'settled', 'interrupted', 'cancelled'])

export type GoalWakeState = 'queued' | 'running' | 'settled' | 'interrupted' | 'cancelled'
export type GoalWakeErrorCode = 'GOAL_WAKE_INVALID' | 'GOAL_WAKE_NOT_FOUND' | 'GOAL_WAKE_STALE' | 'GOAL_WAKE_TRANSITION'
export interface GoalWake {
  readonly version: 1; readonly id: string; readonly sessionId: string; readonly goalId: string
  readonly revision: number; readonly state: GoalWakeState; readonly queuedAt: number
  readonly startedAt?: number; readonly settledAt?: number; readonly ownerId?: string; readonly round?: number; readonly reason?: string
}
export class GoalWakeError extends Error {
  constructor(message: string, readonly code: GoalWakeErrorCode) { super(message); this.name = 'GoalWakeError' }
}

const err = (code: GoalWakeErrorCode, msg: string) => new GoalWakeError(msg, code)
const inv = (msg: string) => err('GOAL_WAKE_INVALID', msg)
const saveWake = (meta: Record<string, unknown>, next: GoalWake): GoalWake => ((meta[GOAL_WAKE_KEY] = next), { ...next })
const settleWake = (meta: Record<string, unknown>, current: GoalWake, state: 'settled' | 'interrupted' | 'cancelled', reason: string | undefined, now: number): GoalWake =>
  saveWake(meta, { ...current, state, settledAt: requireInt(now, 'settledAt', 0), ...(reason === undefined ? {} : { reason: requireReason(reason) }) })

export function readGoalWake(metadata: Readonly<Record<string, unknown>>, sessionId: string): GoalWake | undefined {
  const raw = metadata[GOAL_WAKE_KEY]
  if (raw === undefined) return undefined
  const wake = validateWake(raw)
  if (wake.sessionId !== requireId(sessionId, 'sessionId')) throw inv('wake sessionId does not match the requested session')
  return { ...wake }
}

export function queueGoalWake(metadata: Record<string, unknown>, sessionId: string, goalId: string, revision: number, now: number): GoalWake {
  const session = requireId(sessionId, 'sessionId'), goal = requireId(goalId, 'goalId')
  const nextRevision = requireInt(revision, 'revision', 1), queuedAt = requireInt(now, 'queuedAt', 0)
  const current = readGoalWake(metadata, session)
  if (current?.state === 'queued') {
    if (current.goalId === goal && current.revision === nextRevision) return current
    throw err('GOAL_WAKE_TRANSITION', 'cannot replace a queued wake')
  }
  if (current?.state === 'running') throw err('GOAL_WAKE_TRANSITION', 'cannot replace a running wake')
  return saveWake(metadata, { version: GOAL_WAKE_VERSION, id: crypto.randomUUID(), sessionId: session, goalId: goal, revision: nextRevision, state: 'queued', queuedAt })
}

export function claimGoalWake(metadata: Record<string, unknown>, sessionId: string, id: string, ownerId: string, round: number, now: number): GoalWake {
  const current = requireCurrent(metadata, sessionId, id)
  if (current.state !== 'queued') throw err('GOAL_WAKE_TRANSITION', `cannot claim wake in state "${current.state}"`)
  return saveWake(metadata, { ...current, state: 'running', ownerId: requireId(ownerId, 'ownerId'), round: requireInt(round, 'round', 1), startedAt: requireInt(now, 'startedAt', 0) })
}

export function finishGoalWake(metadata: Record<string, unknown>, sessionId: string, id: string, ownerId: string, state: 'settled' | 'interrupted', reason: string | undefined, now: number): GoalWake {
  const current = requireCurrent(metadata, sessionId, id)
  if (current.state !== 'running') throw err('GOAL_WAKE_TRANSITION', `cannot finish wake in state "${current.state}"`)
  if (current.ownerId !== requireId(ownerId, 'ownerId')) throw err('GOAL_WAKE_STALE', 'wake owner does not match')
  return settleWake(metadata, current, state, reason, now)
}

export function cancelGoalWake(metadata: Record<string, unknown>, sessionId: string, id: string, reason: string | undefined, now: number): GoalWake {
  const current = requireCurrent(metadata, sessionId, id)
  if (current.state !== 'queued') throw err('GOAL_WAKE_TRANSITION', `cannot cancel wake in state "${current.state}"`)
  return settleWake(metadata, current, 'cancelled', reason, now)
}

export function recoverGoalWake(metadata: Record<string, unknown>, sessionId: string, ownerId: string, now: number): GoalWake | undefined {
  const current = readGoalWake(metadata, sessionId)
  if (!current || current.state !== 'running' || current.ownerId === requireId(ownerId, 'ownerId')) return current
  return settleWake(metadata, current, 'interrupted', 'wake owner was not present after restart', now)
}

function requireCurrent(metadata: Record<string, unknown>, sessionId: string, id: string): GoalWake {
  const current = readGoalWake(metadata, sessionId)
  if (!current) throw err('GOAL_WAKE_NOT_FOUND', 'no goal wake is queued')
  if (current.id !== requireId(id, 'id')) throw err('GOAL_WAKE_STALE', 'wake id does not match')
  return current
}

function validateWake(value: unknown): GoalWake {
  if (!isRecord(value)) throw inv('goal_wake must be an object')
  if (Object.keys(value).some(k => !WAKE_KEYS.has(k))) throw inv('goal_wake contains unknown fields')
  if (value.version !== GOAL_WAKE_VERSION) throw inv('goal_wake version is unsupported')
  if (typeof value.id !== 'string' || !UUID_V4.test(value.id)) throw inv('id must be a UUID')
  const sessionId = requireId(value.sessionId, 'sessionId', true), goalId = requireId(value.goalId, 'goalId', true)
  const revision = requireInt(value.revision, 'revision', 1), queuedAt = requireInt(value.queuedAt, 'queuedAt', 0)
  if (typeof value.state !== 'string' || !WAKE_STATES.has(value.state)) throw inv('goal_wake state is unsupported')
  const state = value.state as GoalWakeState
  const startedAt = opt(value.startedAt, v => requireInt(v, 'startedAt', 0)), settledAt = opt(value.settledAt, v => requireInt(v, 'settledAt', 0))
  const ownerId = opt(value.ownerId, v => requireId(v, 'ownerId')), round = opt(value.round, v => requireInt(v, 'round', 1)), reason = opt(value.reason, requireReason)
  if (state === 'queued' && (startedAt !== undefined || settledAt !== undefined || ownerId !== undefined || round !== undefined || reason !== undefined)) throw inv('queued wake has terminal or running fields')
  if (state === 'running' && (startedAt === undefined || ownerId === undefined || round === undefined || settledAt !== undefined || reason !== undefined)) throw inv('running wake fields are incomplete')
  if ((state === 'settled' || state === 'interrupted') && (startedAt === undefined || settledAt === undefined || ownerId === undefined || round === undefined)) throw inv('finished wake fields are incomplete')
  if (state === 'cancelled' && (settledAt === undefined || startedAt !== undefined || ownerId !== undefined || round !== undefined)) throw inv('cancelled wake fields are invalid')
  return {
    version: 1, id: value.id, sessionId, goalId, revision, state, queuedAt,
    ...(startedAt === undefined ? {} : { startedAt }), ...(settledAt === undefined ? {} : { settledAt }),
    ...(ownerId === undefined ? {} : { ownerId }), ...(round === undefined ? {} : { round }), ...(reason === undefined ? {} : { reason }),
  }
}

const opt = <T>(v: unknown, fn: (x: unknown) => T): T | undefined => (v === undefined ? undefined : fn(v))
function requireId(v: unknown, field: string, strict = false): string {
  const s = typeof v === 'string' ? v.trim() : ''
  if (!s || s.length > MAX_ID_CHARS || (strict && s !== v)) throw inv(`${field} must be a non-empty bounded string`)
  return s
}
function requireInt(v: unknown, field: string, min: 0 | 1): number {
  if (typeof v !== 'number' || !Number.isSafeInteger(v) || v < min) throw inv(`${field} must be a ${min === 1 ? 'positive' : 'non-negative'} safe integer`)
  return v
}
function requireReason(v: unknown): string {
  const s = typeof v === 'string' ? v.trim() : ''
  if (!s || s.length > MAX_REASON_CHARS) throw inv('reason must be non-empty and bounded')
  return s
}
