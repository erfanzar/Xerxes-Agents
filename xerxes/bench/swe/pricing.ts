// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Pricing table and the pre-sweep cost estimate. Prices are USD per 1M tokens. */

import type { TokenUsage } from './types.js'

export interface ModelPrice {
  readonly input: number
  readonly output: number
  readonly cacheRead: number
  readonly cacheWrite: number
  /** Public pricing page the numbers were read from. */
  readonly source?: string
  /** Date (YYYY-MM-DD) the source was last checked. */
  readonly checkedAt?: string
}

export const FREE_PRICE: ModelPrice = Object.freeze({ input: 0, output: 0, cacheRead: 0, cacheWrite: 0 })

const CHECKED_AT = '2026-12-17'

/**
 * Starting table for Tier 2 "cheap API model" sweeps. Every entry was read from the cited public
 * pricing page on `checkedAt`; models whose price could not be confirmed there were removed, and
 * the proxy refuses unpriced models (fail closed). Where a page gives several rates, the HIGHEST
 * applicable one is used so the --max-usd cap can only over-estimate spend. Prices change: recheck
 * the source (or pass --price) before spending. Keys are matched against the request's `model`
 * field: exact match first, then the longest key that prefixes it.
 */
export const DEFAULT_PRICING: Readonly<Record<string, ModelPrice>> = Object.freeze({
  // Peak rates (off-peak is half). A cache miss is billed at the input rate; no separate write fee.
  'deepseek-flash': { input: 0.3, output: 1.2, cacheRead: 0.006, cacheWrite: 0.3, source: 'https://api-docs.deepseek.com/quick_start/pricing', checkedAt: CHECKED_AT },
  // cacheWrite is the 5-minute write rate.
  'claude-haiku-4-5': { input: 1, output: 5, cacheRead: 0.1, cacheWrite: 1.25, source: 'https://platform.claude.com/docs/en/about-claude/pricing', checkedAt: CHECKED_AT },
  // Standard tier. No write price is listed (automatic caching), so writes are priced at input.
  'gpt-4.1-mini': { input: 0.4, output: 1.6, cacheRead: 0.1, cacheWrite: 0.4, source: 'https://developers.openai.com/api/docs/pricing.md', checkedAt: CHECKED_AT },
  // International, <=256K input. Output uses the thinking-mode rate ($4; non-thinking is $1.2). The
  // qwen-plus row is not marked as cache-discounted, so cache reads/writes are priced at input.
  'qwen-plus': { input: 0.4, output: 4, cacheRead: 0.4, cacheWrite: 0.4, source: 'https://www.alibabacloud.com/help/en/model-studio/model-pricing', checkedAt: CHECKED_AT },
})

export type PriceLookup = (model: string) => ModelPrice | undefined

export function priceLookup(table: Readonly<Record<string, ModelPrice>>, override?: ModelPrice): PriceLookup {
  return model => {
    if (override !== undefined) return override
    const exact = table[model]
    if (exact !== undefined) return exact
    const bare = model.includes('/') ? model.slice(model.lastIndexOf('/') + 1) : model
    const keys = Object.keys(table).filter(k => bare === k || bare.startsWith(k)).sort((a, b) => b.length - a.length)
    return keys[0] === undefined ? undefined : table[keys[0]]
  }
}

export function costUsd(usage: TokenUsage, price: ModelPrice): number {
  return (usage.inputTokens * price.input + usage.outputTokens * price.output
    + usage.cacheReadTokens * price.cacheRead + usage.cacheWriteTokens * price.cacheWrite) / 1_000_000
}

/** `--price in,out[,cacheRead[,cacheWrite]]` (USD per 1M tokens). */
export function parsePrice(text: string): ModelPrice {
  const parts = text.split(',').map(p => Number(p.trim()))
  if (parts.length < 2 || parts.length > 4 || parts.some(n => !Number.isFinite(n) || n < 0)) {
    throw new Error(`--price must be "input,output[,cacheRead[,cacheWrite]]" USD per 1M tokens: ${text}`)
  }
  const [input = 0, output = 0, cacheRead = input, cacheWrite = input] = parts
  return { input, output, cacheRead, cacheWrite }
}

export interface EstimateInput {
  readonly tasks: number
  readonly seeds: number
  readonly arms: number
  /** Hard per-run cap enforced by the proxy. */
  readonly maxCallsPerRun: number
  /** Expected calls per run (typical runs stop before the cap). */
  readonly expectedCallsPerRun: number
  readonly avgPromptTokensPerCall: number
  readonly avgOutputTokensPerCall: number
  /** Fraction of prompt tokens served from the provider cache (0..1). */
  readonly cacheHitRate: number
  readonly price: ModelPrice
  readonly maxUsd: number
}

export interface Estimate {
  readonly runs: number
  readonly costPerCallUsd: number
  readonly expectedUsd: number
  readonly worstCaseUsd: number
  /** What the proxy will actually let through: min(worstCase, maxUsd) plus at most one in-flight call per run. */
  readonly cappedUsd: number
}

/**
 * cost/call = P*(1-h)*pIn + P*h*pCacheRead + O*pOut          (all /1e6)
 * expected  = tasks*seeds*arms * expectedCalls * cost/call
 * worst     = tasks*seeds*arms * maxCalls      * cost/call
 */
export function estimateSweepCost(input: EstimateInput): Estimate {
  const runs = input.tasks * input.seeds * input.arms
  const h = Math.min(1, Math.max(0, input.cacheHitRate))
  const p = input.avgPromptTokensPerCall
  const costPerCallUsd = (p * (1 - h) * input.price.input + p * h * input.price.cacheRead + input.avgOutputTokensPerCall * input.price.output) / 1_000_000
  const expectedUsd = runs * input.expectedCallsPerRun * costPerCallUsd
  const worstCaseUsd = runs * input.maxCallsPerRun * costPerCallUsd
  return { runs, costPerCallUsd, expectedUsd, worstCaseUsd, cappedUsd: Math.min(worstCaseUsd, input.maxUsd + costPerCallUsd) }
}

export function formatEstimate(input: EstimateInput, estimate: Estimate): string {
  const usd = (n: number): string => `$${n.toFixed(n < 1 ? 4 : 2)}`
  return [
    `runs: ${input.tasks} tasks x ${input.seeds} seeds x ${input.arms} arms = ${estimate.runs}`,
    `per call: ${input.avgPromptTokensPerCall} prompt tok (cache hit ${Math.round(input.cacheHitRate * 100)}%) + ${input.avgOutputTokensPerCall} output tok = ${usd(estimate.costPerCallUsd)}`,
    `expected (${input.expectedCallsPerRun} calls/run): ${usd(estimate.expectedUsd)}`,
    `worst case (${input.maxCallsPerRun} calls/run cap): ${usd(estimate.worstCaseUsd)}`,
    `hard cap (--max-usd ${input.maxUsd}): spend stops at about ${usd(estimate.cappedUsd)}`,
  ].join('\n')
}
