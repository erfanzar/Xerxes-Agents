// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { compactObj, intNum, isPlainObject, trimStr } from '../../client/wireSchema.js'

export interface GoalEvidence { kind: 'tool' | 'user-decision'; toolCallId?: string; decisionId?: string; summary: string; recordedAt: number }
export interface GoalCriterion { id: string; description: string; evidence?: GoalEvidence }
export interface InspectedGoal {
  id: string; revision: number; objective: string; currentMilestone?: string; phase: string
  roundsStarted: number; maxGoalRounds: number; maxDurationMs?: number; maxTotalTokens?: number
  createdAt?: number; blockedReason?: { code: string; message: string }; criteria: GoalCriterion[]; activation?: 'armed' | 'disarmed'
}
export interface GoalContinuation {
  version: 1; id: string; sessionId: string; goalId: string; revision: number
  state: 'queued' | 'running' | 'settled' | 'interrupted' | 'cancelled'; queuedAt: number
  startedAt?: number; settledAt?: number; ownerId?: string; round?: number; reason?: string
}
export interface GoalTokenUsage { inputTokens: number; outputTokens: number; measuredCalls: number; settledCalls: number; pendingCalls: number; complete: boolean }
export interface GoalInspection { sessionId: string; goal: InspectedGoal | null; tokenUsage: GoalTokenUsage | null; continuation: GoalContinuation | null }

const CONT_STATES = new Set(['queued', 'running', 'settled', 'interrupted', 'cancelled'])
const nonBlank = (v: unknown): v is string => typeof v === 'string' && v.trim().length > 0
const safeInt = (v: unknown, min = 0): v is number => intNum(v, min) !== undefined

export function parseGoalInspection(value: unknown, expectedSessionId: string): GoalInspection {
  if (!isPlainObject(value)) throw new Error('Invalid goal inspection response')
  if (value.ok !== true || value.session_id !== expectedSessionId) throw new Error(typeof value.error === 'string' ? value.error : 'Invalid goal inspection response')

  let tokenUsage: GoalTokenUsage | null = null
  if (value.token_usage !== undefined && value.token_usage !== null) {
    if (!isPlainObject(value.token_usage)) throw new Error('Invalid goal inspection token usage')
    const u = value.token_usage
    const fields = ['inputTokens', 'outputTokens', 'measuredCalls', 'settledCalls', 'pendingCalls'] as const
    if (fields.some(f => !safeInt(u[f], 0)) || typeof u.complete !== 'boolean') throw new Error('Invalid goal inspection token usage')
    const inputTokens = u.inputTokens as number, outputTokens = u.outputTokens as number
    if (inputTokens > Number.MAX_SAFE_INTEGER - outputTokens) throw new Error('Invalid goal inspection token usage')
    tokenUsage = { inputTokens, outputTokens, measuredCalls: u.measuredCalls as number, settledCalls: u.settledCalls as number, pendingCalls: u.pendingCalls as number, complete: u.complete }
  }

  let continuation: GoalContinuation | null = null
  if (value.continuation !== undefined && value.continuation !== null) {
    if (!isPlainObject(value.continuation)) throw new Error('Invalid goal continuation')
    const c = value.continuation
    if (c.version !== 1 || !nonBlank(c.id) || c.sessionId !== expectedSessionId || !nonBlank(c.goalId) || !safeInt(c.revision, 1)
      || typeof c.state !== 'string' || !CONT_STATES.has(c.state) || !safeInt(c.queuedAt, 0)
      || (c.startedAt !== undefined && !safeInt(c.startedAt, 0)) || (c.settledAt !== undefined && !safeInt(c.settledAt, 0))
      || (c.ownerId !== undefined && !nonBlank(c.ownerId)) || (c.round !== undefined && !safeInt(c.round, 1))
      || (c.reason !== undefined && !nonBlank(c.reason))) throw new Error('Invalid goal continuation')
    continuation = {
      version: 1, id: c.id, sessionId: expectedSessionId, goalId: c.goalId, revision: c.revision,
      state: c.state as GoalContinuation['state'], queuedAt: c.queuedAt,
      ...compactObj({ startedAt: c.startedAt as number | undefined, settledAt: c.settledAt as number | undefined, ownerId: c.ownerId as string | undefined, round: c.round as number | undefined, reason: c.reason as string | undefined }),
    }
  }

  if (value.goal === null) return { sessionId: expectedSessionId, goal: null, tokenUsage, continuation: null }
  if (!isPlainObject(value.goal)) throw new Error('Invalid goal inspection goal')
  const g = value.goal
  if (!nonBlank(g.id) || !safeInt(g.revision, 1) || typeof g.objective !== 'string' || typeof g.phase !== 'string'
    || !safeInt(g.roundsStarted, 0) || !safeInt(g.maxGoalRounds, 1)) throw new Error('Invalid goal inspection goal')
  const hasDuration = g.maxDurationMs !== undefined
  if (hasDuration && (!safeInt(g.maxDurationMs, 1) || !safeInt(g.createdAt, 0) || g.createdAt > Number.MAX_SAFE_INTEGER - g.maxDurationMs)) {
    throw new Error('Invalid goal inspection time limit')
  }
  if (g.maxTotalTokens !== undefined && !safeInt(g.maxTotalTokens, 1)) throw new Error('Invalid goal inspection token limit')
  if (g.activation !== undefined && g.activation !== 'armed' && g.activation !== 'disarmed') throw new Error('Invalid goal inspection activation')
  if (g.currentMilestone !== undefined && (!nonBlank(g.currentMilestone) || g.currentMilestone.length > 1_000)) throw new Error('Invalid goal inspection milestone')

  const criteria: GoalCriterion[] = []
  if (g.criteria !== undefined) {
    if (!Array.isArray(g.criteria) || g.criteria.length > 128) throw new Error('Invalid goal inspection criteria')
    for (const item of g.criteria) {
      if (!isPlainObject(item) || !nonBlank(item.id) || !nonBlank(item.description)) throw new Error('Invalid goal inspection criterion')
      let evidence: GoalEvidence | undefined
      if (item.evidence !== undefined) {
        if (!isPlainObject(item.evidence)) throw new Error('Invalid goal inspection evidence')
        const ev = item.evidence, userDec = ev.kind === 'user-decision'
        if ((ev.kind !== undefined && ev.kind !== 'user-decision' && ev.kind !== 'tool-result')
          || (userDec ? 'toolCallId' in ev : 'decisionId' in ev)
          || !nonBlank(ev.summary) || typeof ev.recordedAt !== 'number' || !Number.isFinite(ev.recordedAt) || ev.recordedAt < 0
          || (userDec ? !nonBlank(ev.decisionId) : !nonBlank(ev.toolCallId))) throw new Error('Invalid goal inspection evidence')
        evidence = userDec
          ? { kind: 'user-decision', decisionId: ev.decisionId as string, summary: ev.summary, recordedAt: ev.recordedAt }
          : { kind: 'tool', toolCallId: ev.toolCallId as string, summary: ev.summary, recordedAt: ev.recordedAt }
      }
      criteria.push({ id: item.id, description: item.description, ...(evidence ? { evidence } : {}) })
    }
  }

  let blockedReason: InspectedGoal['blockedReason']
  if (g.blockedReason !== undefined) {
    if (!isPlainObject(g.blockedReason) || !trimStr(g.blockedReason.code) || !trimStr(g.blockedReason.message)) throw new Error('Invalid goal inspection blocker')
    blockedReason = { code: g.blockedReason.code as string, message: g.blockedReason.message as string }
  }

  return {
    sessionId: expectedSessionId,
    goal: {
      id: g.id, revision: g.revision, objective: g.objective, phase: g.phase,
      roundsStarted: g.roundsStarted, maxGoalRounds: g.maxGoalRounds, criteria,
      ...compactObj({
        currentMilestone: g.currentMilestone as string | undefined,
        maxDurationMs: hasDuration ? (g.maxDurationMs as number) : undefined,
        createdAt: hasDuration ? (g.createdAt as number) : undefined,
        maxTotalTokens: g.maxTotalTokens as number | undefined,
        blockedReason,
        activation: g.activation as 'armed' | 'disarmed' | undefined,
      }),
    },
    tokenUsage,
    continuation: continuation && continuation.goalId === g.id ? continuation : null,
  }
}
