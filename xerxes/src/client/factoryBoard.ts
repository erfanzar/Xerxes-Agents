// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { FACTORY_MAX_CHECKS, isFactoryIssue, isFactoryStats, type FactoryIssue, type FactoryRun, type FactoryStats } from './factory.js'
import { isPlainObject } from './wireSchema.js'

export const FACTORY_BOARD_LIMIT = 100

export interface FactoryBoardRow {
  readonly id: string
  readonly sessionId: string
  readonly title: string
  readonly stage: FactoryRun['stage']
  readonly status: FactoryRun['status']
  readonly revision: number
  readonly updatedAt: number
  readonly startedAt?: number
  readonly message: string
  readonly repairs: number
  readonly waitingFor?: string
  readonly passed: number
  readonly total: number
  readonly reviewsDone: number
  readonly reviewsTotal: number
  readonly stats?: FactoryStats
  readonly issues?: readonly FactoryIssue[]
  readonly workflowVersion?: string
  readonly handoffAt?: number
}

const count = (v: unknown): v is number => typeof v === 'number' && Number.isSafeInteger(v) && v >= 0
const runId = (v: unknown): v is string => typeof v === 'string' && /^[a-zA-Z0-9_-]{1,128}$/.test(v)
const stageName = (v: unknown): v is FactoryRun['stage'] => typeof v === 'string' && ['brief', 'build', 'verify', 'review', 'handoff'].includes(v)
const statusName = (v: unknown): v is FactoryRun['status'] => typeof v === 'string' && ['queued', 'running', 'ready', 'paused', 'blocked', 'stopped', 'applying', 'applied'].includes(v)

// A worker's message may contain an error, tool input or integration handle.
// Use the same fixed copy on both sides of the wire, even for old checkpoints.
function statusMessage(stage: FactoryRun['stage'], status: FactoryRun['status']): string {
  switch (status) {
    case 'running': return { brief: 'Drafting brief', build: 'Building', verify: 'Running checks', review: 'Reviewing changes', handoff: 'Preparing handoff' }[stage]
    case 'ready': return stage === 'brief' ? 'Review brief' : 'Review changes'
    case 'queued': return 'Queued'
    case 'applying': return 'Applying changes'
    case 'applied': return 'Applied'
    case 'paused': return 'Paused'
    case 'stopped': return 'Stopped'
    case 'blocked': return 'Needs attention'
  }
}

function parseStats(value: unknown): FactoryStats | undefined {
  if (!isPlainObject(value)) return
  const { elapsedMs, waitMs, calls, inputTokens, outputTokens, complete, interventions, checks, workers, estimatedUsd } = value
  const stats = { elapsedMs, waitMs, calls, inputTokens, outputTokens, complete, interventions, checks, workers,
    ...(estimatedUsd === undefined ? {} : { estimatedUsd }) }
  return isFactoryStats(stats) ? stats : undefined
}

function parseRow(value: unknown): FactoryBoardRow | undefined {
  if (!isPlainObject(value)) return
  const { id, sessionId, title, stage, status, revision, updatedAt, startedAt, repairs, waitingFor, passed, total,
    reviewsDone, reviewsTotal, workflowVersion, handoffAt, issues } = value
  const stats = parseStats(value.stats)
  if (!runId(id) || typeof sessionId !== 'string' || !/^[a-zA-Z0-9_-]{1,256}$/.test(sessionId)
    || typeof value.message !== 'string' || value.message.length > 1600
    || typeof title !== 'string' || !title.trim() || title.length > 160 || /[\p{Cc}\p{Cf}\p{Cs}\p{Zl}\p{Zp}]/u.test(title)
    || !stageName(stage) || !statusName(status) || !count(revision) || !revision || !count(updatedAt) || !count(repairs)
    || !count(passed) || !count(total) || passed > total || total > FACTORY_MAX_CHECKS
    || !count(reviewsDone) || !count(reviewsTotal) || reviewsDone > reviewsTotal || reviewsTotal > 4
    || (startedAt !== undefined && !count(startedAt)) || (handoffAt !== undefined && !count(handoffAt))
    || (waitingFor !== undefined && (!runId(waitingFor) || waitingFor === id))
    || (workflowVersion !== undefined && (typeof workflowVersion !== 'string' || !/^[\w.-]{1,128}$/.test(workflowVersion)))
    || (value.stats !== undefined && !stats)
    || (issues !== undefined && (!Array.isArray(issues) || issues.length > 8 || !issues.every(isFactoryIssue) || new Set(issues).size !== issues.length))) return
  return { id, sessionId, title, stage, status, revision, updatedAt, repairs, message: statusMessage(stage, status),
    passed, total, reviewsDone, reviewsTotal,
    ...(stats ? { stats } : {}), ...(issues === undefined ? {} : { issues: [...issues] }),
    ...(startedAt === undefined ? {} : { startedAt }), ...(waitingFor === undefined ? {} : { waitingFor }),
    ...(workflowVersion === undefined ? {} : { workflowVersion }), ...(handoffAt === undefined ? {} : { handoffAt }) }
}

export function parseFactoryBoard(value: unknown): FactoryBoardRow[] | undefined {
  if (!Array.isArray(value) || value.length > FACTORY_BOARD_LIMIT) return
  const rows: FactoryBoardRow[] = [], seen = new Set<string>()
  for (const item of value) {
    const row = parseRow(item)
    if (!row || seen.has(row.sessionId)) return
    seen.add(row.sessionId)
    rows.push(row)
  }
  return rows
}
