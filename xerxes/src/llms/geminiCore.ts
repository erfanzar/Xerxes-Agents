// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { finiteNumber } from '../core/parse.js'
import type { ToolChoice } from '../types/toolCalls.js'

export const GEMINI_SKIP_SIGNATURE = 'skip_thought_signature_validator'

const JSON_SCHEMA_META_KEYS = new Set(['$schema', '$id', '$anchor', '$dynamicAnchor', '$vocabulary', '$comment', '$defs', 'definitions'])
const THINKING_LEVELS: Readonly<Record<string, 'MINIMAL' | 'LOW' | 'MEDIUM' | 'HIGH'>> = {
  minimal: 'MINIMAL', low: 'LOW', medium: 'MEDIUM', high: 'HIGH', xhigh: 'HIGH', max: 'HIGH',
}

export const sanitizeSurrogates = (value: string): string =>
  value.replace(/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g, '')

export const isValidThoughtSignature = (sig: string | undefined): sig is string =>
  Boolean(sig && sig.length % 4 === 0 && /^[A-Za-z0-9+/]+={0,2}$/.test(sig))

export function inlineDataFromDataUrl(value: string, strictBase64 = false): { readonly data: string; readonly mimeType: string } | undefined {
  const m = (strictBase64 ? /^data:([^;,]+);base64,([A-Za-z0-9+/=\r\n]+)$/ : /^data:([^;,]+);base64,([\s\S]+)$/i).exec(value)
  const mimeType = m?.[1], data = m?.[2]?.replace(/\s/g, '')
  return mimeType && data ? { mimeType, data } : undefined
}

export function sanitizeForOpenApi(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(sanitizeForOpenApi)
  if (typeof value !== 'object' || value === null) return value
  const result: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(value as Record<string, unknown>)) if (!JSON_SCHEMA_META_KEYS.has(k)) result[k] = sanitizeForOpenApi(v)
  return result
}

export function geminiToolChoiceConfig(choice: ToolChoice | undefined): { functionCallingConfig: { mode: 'ANY' | 'AUTO' | 'NONE' } } | undefined {
  const mode = choice === 'any' ? 'ANY' : choice === 'auto' ? 'AUTO' : choice === 'none' ? 'NONE' : undefined
  return mode ? { functionCallingConfig: { mode } } : undefined
}

export const geminiThinkingLevel = (effort: string | undefined): 'MINIMAL' | 'LOW' | 'MEDIUM' | 'HIGH' | undefined =>
  effort ? THINKING_LEVELS[effort.trim().toLowerCase()] : undefined

export function geminiDisabledThinkingConfig(modelId: string): Record<string, unknown> {
  const id = modelId.toLowerCase()
  if (/gemini-3(?:\.\d+)?-pro/.test(id)) return { thinkingLevel: 'LOW' }
  if (/gemini-3(?:\.\d+)?-flash/.test(id) || id === 'gemini-flash-latest' || id === 'gemini-flash-lite-latest') return { thinkingLevel: 'MINIMAL' }
  return { thinkingBudget: 0 }
}

export function parseRetryAfterHeader(value: string | null, now = Date.now()): number | undefined {
  if (value === null) return undefined
  const norm = value.trim()
  if (/^\d+(?:\.\d+)?$/.test(norm)) return finiteNumber(Number(norm))
  const retryAt = Date.parse(norm)
  return Number.isFinite(retryAt) ? Math.max(0, Math.ceil((retryAt - now) / 1_000)) : undefined
}
