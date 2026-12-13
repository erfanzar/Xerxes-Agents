// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import { isRecord } from '../core/parse.js'

export interface AdvisorConfig {
  readonly profile?: string; readonly model?: string; readonly maxCalls: number; readonly maxUsd: number
  readonly autoOnCheckFail: boolean; readonly timeoutMs: number; readonly maxInputChars: number
}
export type AdvisorCallCheck = { readonly ok: true } | { readonly ok: false; readonly reason: string }
export interface AdvisorUsageRecord { readonly inputTokens: number; readonly outputTokens: number; readonly costUsd?: number; readonly failed?: boolean }
export interface AdvisorBudgetSnapshot {
  readonly maxCalls: number; readonly maxUsd: number; readonly calls: number; readonly failedCalls: number
  readonly callsLeft: number; readonly inputTokens: number; readonly outputTokens: number
  readonly spentUsd: number; readonly unknownCostCalls: number; readonly costComplete: boolean
}

export const ADVISOR_DEFAULT_MAX_CALLS = 5
export const ADVISOR_DEFAULT_MAX_USD = 1
export const ADVISOR_DEFAULT_TIMEOUT_MS = 120_000
export const ADVISOR_DEFAULT_MAX_INPUT_CHARS = 40_000
export const ADVISOR_PROFILE_ENV = 'XERXES_ADVISOR_PROFILE'

function optText(src: Record<string, unknown>, key: string): string | undefined {
  const v = src[key]
  if (v === undefined || v === null) return undefined
  if (typeof v !== 'string') throw new ValidationError(`advisor.${key}`, 'must be a string', v)
  const trimmed = v.trim()
  if (!trimmed) throw new ValidationError(`advisor.${key}`, 'must not be empty', v)
  return trimmed
}

function intSetting(src: Record<string, unknown>, key: string, fallback: number, min: number, max: number): number {
  const v = src[key]
  if (v === undefined || v === null) return fallback
  if (typeof v !== 'number' || !Number.isInteger(v)) throw new ValidationError(`advisor.${key}`, 'must be an integer', v)
  if (v < min || v > max) throw new ValidationError(`advisor.${key}`, `must be between ${min} and ${max}`, v)
  return v
}

function usdSetting(src: Record<string, unknown>, key: string, fallback: number): number {
  const v = src[key]
  if (v === undefined || v === null) return fallback
  if (typeof v !== 'number' || !Number.isFinite(v)) throw new ValidationError(`advisor.${key}`, 'must be a number', v)
  if (v <= 0 || v > 1000) throw new ValidationError(`advisor.${key}`, 'must be greater than 0 and at most 1000', v)
  return v
}

export function parseAdvisorConfig(runtime: Record<string, unknown>, env: Record<string, string | undefined>): AdvisorConfig {
  const raw = runtime.advisor
  if (raw !== undefined && raw !== null && !isRecord(raw)) throw new ValidationError('advisor', 'must be an object', raw)
  const src = isRecord(raw) ? raw : {}
  const profile = env[ADVISOR_PROFILE_ENV]?.trim() || optText(src, 'profile')
  const model = optText(src, 'model')
  const auto = src.auto_on_check_fail
  if (auto !== undefined && auto !== null && typeof auto !== 'boolean') throw new ValidationError('advisor.auto_on_check_fail', 'must be a boolean', auto)
  return {
    ...(profile === undefined ? {} : { profile }),
    ...(model === undefined ? {} : { model }),
    maxCalls: intSetting(src, 'max_calls', ADVISOR_DEFAULT_MAX_CALLS, 1, 100),
    maxUsd: usdSetting(src, 'max_usd', ADVISOR_DEFAULT_MAX_USD),
    autoOnCheckFail: auto ?? false,
    timeoutMs: intSetting(src, 'timeout_ms', ADVISOR_DEFAULT_TIMEOUT_MS, 1000, 600_000),
    maxInputChars: intSetting(src, 'max_input_chars', ADVISOR_DEFAULT_MAX_INPUT_CHARS, 2000, 200_000),
  }
}

export class AdvisorBudget {
  private calls = 0
  private failedCalls = 0
  private inputTokens = 0
  private outputTokens = 0
  private spentUsd = 0
  private unknownCostCalls = 0

  constructor(private readonly limits: Pick<AdvisorConfig, 'maxCalls' | 'maxUsd'>) {}

  canCall(): AdvisorCallCheck {
    if (this.calls >= this.limits.maxCalls) return { ok: false, reason: `advisor call limit reached (${this.calls} of ${this.limits.maxCalls} used)` }
    if (this.spentUsd >= this.limits.maxUsd) return { ok: false, reason: `advisor spend limit reached ($${this.spentUsd.toFixed(4)} of $${this.limits.maxUsd} used)` }
    return { ok: true }
  }

  record(usage: AdvisorUsageRecord): void {
    for (const [f, v] of [['inputTokens', usage.inputTokens], ['outputTokens', usage.outputTokens]] as const) {
      if (!Number.isFinite(v) || v < 0) throw new ValidationError(f, 'must be a non-negative finite number', v)
    }
    if (usage.costUsd !== undefined && (!Number.isFinite(usage.costUsd) || usage.costUsd < 0)) {
      throw new ValidationError('costUsd', 'must be a non-negative finite number or absent', usage.costUsd)
    }
    this.calls += 1; this.inputTokens += usage.inputTokens; this.outputTokens += usage.outputTokens
    if (usage.failed) { this.failedCalls += 1; return }
    if (usage.costUsd === undefined) this.unknownCostCalls += 1
    else this.spentUsd += usage.costUsd
  }

  callsLeft(): number { return this.canCall().ok ? this.limits.maxCalls - this.calls : 0 }

  snapshot(): AdvisorBudgetSnapshot {
    return {
      maxCalls: this.limits.maxCalls, maxUsd: this.limits.maxUsd, calls: this.calls, failedCalls: this.failedCalls,
      callsLeft: this.callsLeft(), inputTokens: this.inputTokens, outputTokens: this.outputTokens,
      spentUsd: this.spentUsd, unknownCostCalls: this.unknownCostCalls, costComplete: this.unknownCostCalls === 0,
    }
  }
}
