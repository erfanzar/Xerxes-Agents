// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { FACTORY_MAX_CHECKS } from './factory.js'

export interface FactoryReplayResult {
  readonly status: 'complete' | 'incomplete' | 'cancelled'
  readonly elapsedMs: number
  readonly tokens: null
  readonly costUsd: null
  /** Zero-based check indexes flagged before brief approval. Both workflows still gate writes. */
  readonly detected: readonly number[]
  readonly reason?: 'budget' | 'policy' | 'cancelled' | 'error'
}

export interface FactoryComparison {
  readonly version: string
  readonly authorizedAt: number
  readonly metric: 'unavailable-checks-before-approval'
  readonly variable: 'runner-preflight'
  readonly checkCount: number
  readonly caseCount: number
  readonly baseline: FactoryReplayResult
  readonly candidate: FactoryReplayResult
  /** Baseline detections lost in the candidate. Only comparable for two completed variants. */
  readonly regressions: readonly number[]
}

const record = (value: unknown): value is Record<string, unknown> => !!value && typeof value === 'object' && !Array.isArray(value)
const integer = (n: unknown, min = 0): n is number => typeof n === 'number' && Number.isSafeInteger(n) && n >= min

export function validReplayDetections(value: unknown, count: number): value is readonly number[] {
  if (!Array.isArray(value) || value.length > count) return false
  let last = -1
  for (const n of value) {
    if (!integer(n) || n >= count || n <= last) return false
    last = n
  }
  return true
}

function result(value: unknown, count: number): value is FactoryReplayResult {
  if (!record(value) || !Object.keys(value).every(key => ['status', 'elapsedMs', 'tokens', 'costUsd', 'detected', 'reason'].includes(key))
    || !integer(value.elapsedMs) || value.tokens !== null || value.costUsd !== null || !validReplayDetections(value.detected, count)) return false
  if (value.status === 'complete') return !('reason' in value)
  if (value.detected.length) return false
  if (value.status === 'cancelled') return value.reason === 'cancelled'
  return value.status === 'incomplete' && (value.reason === 'budget' || value.reason === 'policy' || value.reason === 'error')
}

export function replayRegressions(baseline: FactoryReplayResult, candidate: FactoryReplayResult): readonly number[] {
  return baseline.status === 'complete' && candidate.status === 'complete'
    ? baseline.detected.filter(index => !candidate.detected.includes(index)) : []
}

export function parseFactoryComparison(value: unknown): FactoryComparison | undefined {
  if (!record(value) || Object.keys(value).length !== 9 || typeof value.version !== 'string' || !value.version.trim()
    || value.version.includes('\0') || value.version.length > 128 || !integer(value.authorizedAt, 1)
    || value.metric !== 'unavailable-checks-before-approval' || value.variable !== 'runner-preflight'
    || !integer(value.checkCount, 1) || value.checkCount > FACTORY_MAX_CHECKS || !integer(value.caseCount, 1) || value.caseCount > 128
    || !result(value.baseline, value.checkCount) || !result(value.candidate, value.checkCount)
    || !validReplayDetections(value.regressions, value.checkCount)) return
  const { version, authorizedAt, metric, variable, checkCount, caseCount, baseline, candidate, regressions } = value
  const lost = replayRegressions(baseline, candidate)
  if (lost.length !== regressions.length || lost.some((n, i) => n !== regressions[i])) return
  return { version, authorizedAt, metric, variable, checkCount, caseCount, baseline, candidate, regressions }
}
