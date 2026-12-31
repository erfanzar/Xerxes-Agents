// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { FactoryIssue } from './factory.js'
import type { FactoryBoardRow } from './factoryBoard.js'
import { isPlainObject } from './wireSchema.js'

export const FACTORY_RECIPES = ['earlyPreflight', 'fullReview'] as const
export type FactoryRecipe = typeof FACTORY_RECIPES[number]
export const FACTORY_RECIPE_VERSION = 1
const SAMPLE_LIMIT = 50

export interface FactoryPreferences {
  readonly revision: string
  readonly concurrency: 1 | 2
  readonly earlyPreflight: boolean
  readonly fullReview: boolean
}
export interface FactoryProposal {
  readonly id: string
  readonly version: typeof FACTORY_RECIPE_VERSION
  readonly recipe: FactoryRecipe
  readonly count: number
  readonly examples: readonly Pick<FactoryBoardRow, 'id' | 'sessionId' | 'revision'>[]
}
export interface FactoryInsightResult {
  readonly preferences: FactoryPreferences
  readonly proposals: readonly FactoryProposal[]
}
export type FactoryPreferenceChange =
  | { kind: 'concurrency'; value: 1 | 2 }
  | { kind: 'adopt' | 'dismiss'; recipe: FactoryRecipe; proposalId: string }
  | { kind: 'rollback'; recipe: FactoryRecipe }
export type FactoryInsightRequest = { action: 'insights' } | { action: 'preference'; revision: string; change: FactoryPreferenceChange }

export const isFactoryDigest = (value: unknown): value is string => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value)
const isRecipe = (value: unknown): value is FactoryRecipe => FACTORY_RECIPES.some(recipe => recipe === value)
const identifier = (value: unknown): value is string => typeof value === 'string' && /^[a-zA-Z0-9_-]{1,256}$/.test(value)
const exactly = (object: Record<string, unknown>, ...keys: string[]): boolean => Object.keys(object).length === keys.length && keys.every(k => Object.hasOwn(object, k))

export function isFactoryPreferences(value: unknown): value is FactoryPreferences {
  return isPlainObject(value) && exactly(value, 'revision', 'concurrency', ...FACTORY_RECIPES) && isFactoryDigest(value.revision) &&
    (value.concurrency === 1 || value.concurrency === 2) && FACTORY_RECIPES.every(key => typeof value[key] === 'boolean')
}

export function isFactoryInsightRequest(value: unknown): value is FactoryInsightRequest {
  if (!isPlainObject(value)) return false
  if (value.action === 'insights') return exactly(value, 'action')
  const { change } = value
  if (value.action !== 'preference' || !exactly(value, 'action', 'revision', 'change') || !isFactoryDigest(value.revision) || !isPlainObject(change)) return false
  if (change.kind === 'concurrency') return exactly(change, 'kind', 'value') && (change.value === 1 || change.value === 2)
  if (!isRecipe(change.recipe)) return false
  if (change.kind === 'rollback') return exactly(change, 'kind', 'recipe')
  return (change.kind === 'adopt' || change.kind === 'dismiss') && exactly(change, 'kind', 'recipe', 'proposalId') && isFactoryDigest(change.proposalId)
}

function isProposal(value: unknown): value is FactoryProposal {
  if (!isPlainObject(value) || !exactly(value, 'id', 'recipe', 'version', 'count', 'examples') || !isFactoryDigest(value.id) ||
      value.version !== FACTORY_RECIPE_VERSION || !isRecipe(value.recipe) || typeof value.count !== 'number' || !Number.isSafeInteger(value.count) ||
      value.count < 2 || value.count > SAMPLE_LIMIT || !Array.isArray(value.examples) || value.examples.length !== Math.min(value.count, 3)) return false
  const ids = new Set<string>()
  for (const item of value.examples) {
    if (!isPlainObject(item) || !exactly(item, 'id', 'sessionId', 'revision') || !identifier(item.id) || !identifier(item.sessionId) || ids.has(item.id) ||
        typeof item.revision !== 'number' || !Number.isSafeInteger(item.revision) || item.revision < 1) return false
    ids.add(item.id)
  }
  return true
}

export function isFactoryInsights(value: unknown): value is FactoryInsightResult {
  if (!isPlainObject(value) || !exactly(value, 'preferences', 'proposals') || !isFactoryPreferences(value.preferences) ||
      !Array.isArray(value.proposals) || value.proposals.length > FACTORY_RECIPES.length) return false
  const seen = new Set<FactoryRecipe>()
  for (const p of value.proposals) {
    if (!isProposal(p) || seen.has(p.recipe) || value.preferences[p.recipe]) return false
    seen.add(p.recipe)
  }
  return true
}

/** Same bounded window for summaries and suggestions. A checkpoint is not a new job. */
export function factorySample(rows: readonly FactoryBoardRow[]): FactoryBoardRow[] {
  const unique = new Map<string, FactoryBoardRow>()
  for (const row of rows) {
    const prev = unique.get(row.id)
    if (!prev || prev.revision < row.revision || (prev.revision === row.revision && prev.updatedAt < row.updatedAt)) unique.set(row.id, row)
  }
  return [...unique.values()].sort((a, b) => b.updatedAt - a.updatedAt || (a.id < b.id ? -1 : 1)).slice(0, SAMPLE_LIMIT)
}

export const FACTORY_RECIPE_ISSUES: Readonly<Record<FactoryRecipe, readonly FactoryIssue[]>> = {
  earlyPreflight: ['runner'], fullReview: ['check', 'code', 'security', 'ui', 'ux', 'escalated'],
}
export function factoryRecipeMatches(recipe: FactoryRecipe, row: FactoryBoardRow): boolean {
  return FACTORY_RECIPE_ISSUES[recipe].some(issue => row.issues?.includes(issue))
}

export function factoryMetrics(rows: readonly FactoryBoardRow[]) {
  const sample = factorySample(rows)
  let handoffs = 0, firstPass = 0, timed = 0, elapsed = 0, repairs = 0, calls = 0, interventions = 0
  let missingStats = 0, incompleteUsage = 0, unpriced = 0, estimatedUsd: number | null = null
  for (const row of sample) {
    const { startedAt, handoffAt, stats } = row
    if (handoffAt !== undefined || (row.stage === 'handoff' && ['ready', 'applying', 'applied'].includes(row.status))) {
      handoffs++
      if (!row.repairs) firstPass++
      // updatedAt and elapsedMs also cover later work, discussion and delivery.
      if (startedAt !== undefined && handoffAt !== undefined && handoffAt >= startedAt) {
        elapsed += handoffAt - startedAt
        timed++
      }
    }
    repairs += row.repairs
    if (!stats) { missingStats++; continue }
    calls += stats.calls
    interventions += stats.interventions
    if (!stats.complete) incompleteUsage++
    else if (stats.estimatedUsd === undefined) unpriced++
    else estimatedUsd = (estimatedUsd ?? 0) + stats.estimatedUsd
  }
  const known = sample.length > missingStats
  return { jobs: sample.length, oldest: sample.at(-1)?.updatedAt, newest: sample[0]?.updatedAt,
    handoffs, firstPass, timed, meanHandoffMs: timed ? elapsed / timed : null, repairs,
    calls: known ? calls : null, interventions: known ? interventions : null, missingStats, incompleteUsage, unpriced, estimatedUsd }
}
