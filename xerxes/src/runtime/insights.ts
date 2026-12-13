// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { numberValue } from '../core/parse.js'

export interface CostEventLike {
  readonly cacheCreationTokens?: number; readonly cacheReadTokens?: number
  readonly cache_creation_tokens?: number; readonly cache_read_tokens?: number
  readonly costUsd?: number; readonly cost_usd?: number
  readonly in_tokens?: number; readonly inputTokens?: number; readonly label?: string
  readonly model: string; readonly out_tokens?: number; readonly outputTokens?: number; readonly timestamp: string
}
export interface ModelInsights { readonly costUsd: number; readonly events: number; readonly inputTokens: number; readonly outputTokens: number }
export interface DayInsights { readonly costUsd: number; readonly events: number }
export interface InsightsReport {
  readonly byDay: Readonly<Record<string, DayInsights>>; readonly byLabel: Readonly<Record<string, number>>
  readonly byModel: Readonly<Record<string, ModelInsights>>; readonly cacheHitRate: number
  readonly projectedMonthlyCost: number; readonly totalCacheCreationTokens: number; readonly totalCacheReadTokens: number
  readonly totalCostUsd: number; readonly totalEvents: number; readonly totalInputTokens: number; readonly totalOutputTokens: number
}
export interface BuildInsightsOptions { readonly days?: number; readonly now?: Date | (() => Date) }

function freezeBuckets<T extends object>(source: Readonly<Record<string, T>>): Readonly<Record<string, Readonly<T>>> {
  const out: Record<string, Readonly<T>> = {}
  for (const [k, v] of Object.entries(source)) out[k] = Object.freeze({ ...v })
  return Object.freeze(out)
}

export function buildInsightsReport(events: Iterable<CostEventLike>, options: BuildInsightsOptions = {}): InsightsReport {
  const now = typeof options.now === 'function' ? options.now() : (options.now ?? new Date())
  if (!(now instanceof Date) || Number.isNaN(now.valueOf())) throw new RangeError('now must be a valid Date')
  if (options.days !== undefined && (!Number.isFinite(options.days) || options.days < 0)) throw new RangeError('days must be non-negative')
  const horizonMs = options.days && options.days > 0 ? now.valueOf() - options.days * 86_400_000 : undefined
  const byModel: Record<string, { costUsd: number; events: number; inputTokens: number; outputTokens: number }> = {}
  const byDay: Record<string, { costUsd: number; events: number }> = {}
  const byLabel: Record<string, number> = {}
  let totalEvents = 0, totalCostUsd = 0, totalInputTokens = 0, totalOutputTokens = 0, totalCacheReadTokens = 0, totalCacheCreationTokens = 0

  for (const e of events) {
    const parsed = new Date(e.timestamp)
    const ts = Number.isNaN(parsed.valueOf()) ? now : parsed
    if (horizonMs !== undefined && ts.valueOf() < horizonMs) continue
    const costUsd = numberValue(e.costUsd ?? e.cost_usd)
    const inTok = numberValue(e.inputTokens ?? e.in_tokens)
    const outTok = numberValue(e.outputTokens ?? e.out_tokens)
    const cacheRead = numberValue(e.cacheReadTokens ?? e.cache_read_tokens)
    const cacheCreate = numberValue(e.cacheCreationTokens ?? e.cache_creation_tokens)
    totalEvents += 1; totalCostUsd += costUsd; totalInputTokens += inTok; totalOutputTokens += outTok
    totalCacheReadTokens += cacheRead; totalCacheCreationTokens += cacheCreate

    const m = (byModel[e.model] ??= { events: 0, costUsd: 0, inputTokens: 0, outputTokens: 0 })
    m.events += 1; m.costUsd += costUsd; m.inputTokens += inTok; m.outputTokens += outTok
    const d = (byDay[ts.toISOString().slice(0, 10)] ??= { events: 0, costUsd: 0 })
    d.events += 1; d.costUsd += costUsd
    if (e.label) byLabel[e.label] = (byLabel[e.label] ?? 0) + 1
  }

  const served = totalInputTokens + totalCacheReadTokens
  const dayCount = Object.keys(byDay).length
  return Object.freeze({
    totalEvents, totalCostUsd, totalInputTokens, totalOutputTokens, totalCacheReadTokens, totalCacheCreationTokens,
    byModel: freezeBuckets(byModel), byDay: freezeBuckets(byDay), byLabel: Object.freeze({ ...byLabel }),
    cacheHitRate: served ? totalCacheReadTokens / served : 0,
    projectedMonthlyCost: dayCount ? (totalCostUsd / dayCount) * 30 : 0,
  })
}

export const buildReport = buildInsightsReport

export function formatInsightsReport(report: InsightsReport): string {
  const fmt = (n: number) => n.toLocaleString('en-US')
  const lines = [
    '# Xerxes Insights', '', `Events: ${report.totalEvents}`, `Total cost: $${report.totalCostUsd.toFixed(4)}`,
    `Input tokens: ${fmt(report.totalInputTokens)}`, `Output tokens: ${fmt(report.totalOutputTokens)}`,
    `Cache read tokens: ${fmt(report.totalCacheReadTokens)}`, `Cache hit rate: ${(report.cacheHitRate * 100).toFixed(1)}%`,
    `Projected monthly cost: $${report.projectedMonthlyCost.toFixed(2)}`,
  ]
  const models = Object.entries(report.byModel).sort(([, a], [, b]) => b.costUsd - a.costUsd)
  if (models.length) {
    lines.push('\n## Top models', ...models.map(([m, s]) => `- ${m}: $${s.costUsd.toFixed(4)} (${s.events} events, ${fmt(s.inputTokens)} in / ${fmt(s.outputTokens)} out)`))
  }
  return lines.join('\n')
}

export const formatReport = formatInsightsReport
