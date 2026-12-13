// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import { isRecord } from '../core/parse.js'
import { modelCard, type ReplyBudget } from '../llms/modelCards.js'

export type { ReplyBudget } from '../llms/modelCards.js'

export const DEFAULT_REPLY_BUDGET: ReplyBudget = Object.freeze({ maxReasoningTokens: 8_192, maxSeconds: 600 })
const KNOWN_KEYS = new Set(['max_reasoning_tokens', 'max_seconds'])

function intSetting(src: Record<string, unknown>, key: string, fallback: number, min: number, max: number): number {
  const v = src[key]
  if (v === undefined || v === null) return fallback
  if (typeof v !== 'number' || !Number.isInteger(v)) throw new ValidationError(`reply_budget.${key}`, 'must be an integer', v)
  if (v < min || v > max) throw new ValidationError(`reply_budget.${key}`, `must be between ${min} and ${max}`, v)
  return v
}

export function resolveReplyBudget(runtime: Record<string, unknown>, model: string): ReplyBudget | null {
  const raw = runtime.reply_budget
  const card = modelCard(model).replyBudget
  if (raw === undefined || raw === null) return card ?? null
  if (raw === false || raw === 'off') return null
  const base = card ?? DEFAULT_REPLY_BUDGET
  if (raw === true || raw === 'on') return base
  if (!isRecord(raw)) throw new ValidationError('reply_budget', "must be 'off', 'on', or an object with max_reasoning_tokens and max_seconds", raw)
  for (const key of Object.keys(raw)) if (!KNOWN_KEYS.has(key)) throw new ValidationError(`reply_budget.${key}`, 'unknown setting', raw[key])
  return Object.freeze({
    maxReasoningTokens: intSetting(raw, 'max_reasoning_tokens', base.maxReasoningTokens, 256, 1_000_000),
    maxSeconds: intSetting(raw, 'max_seconds', base.maxSeconds, 10, 86_400),
  })
}
