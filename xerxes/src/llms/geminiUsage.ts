// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { asRecord } from '../core/parse.js'
export const GEMINI_LIMITS_URL = 'https://aistudio.google.com/rate-limit'
export type GeminiLimitKind = 'per-minute' | 'per-day' | 'other'
export interface GeminiLimitHit { readonly at: number; readonly kind: GeminiLimitKind; readonly quotaId?: string; readonly limit?: string; readonly model?: string; readonly retryAt?: number }
export const geminiKeyId = (apiKey: string): string => createHash('sha256').update(apiKey.trim()).digest('hex').slice(0, 16)
export const pacificDay = (now: number): string =>
  new Intl.DateTimeFormat('en-CA', { timeZone: 'America/Los_Angeles', year: 'numeric', month: '2-digit', day: '2-digit' }).format(new Date(now))

export function parseGeminiQuotaError(body: string, now: number, model?: string): GeminiLimitHit {
  let details: unknown[] = []
  try { const d = asRecord(asRecord(JSON.parse(body))?.error)?.details; if (Array.isArray(d)) details = d } catch { /* not JSON */ }
  let quotaId: string | undefined, limit: string | undefined, quotaModel: string | undefined, retryAt: number | undefined
  for (const raw of details) {
    const detail = asRecord(raw) ?? {}, type = typeof detail['@type'] === 'string' ? detail['@type'] : ''
    if (type.endsWith('QuotaFailure') && Array.isArray(detail.violations)) {
      const v = asRecord(detail.violations[0]) ?? {}, dim = asRecord(v.quotaDimensions)
      if (typeof v.quotaId === 'string') quotaId = v.quotaId
      if (typeof v.quotaValue === 'string' || typeof v.quotaValue === 'number') limit = String(v.quotaValue)
      if (typeof dim?.model === 'string') quotaModel = dim.model
    }
    if (type.endsWith('RetryInfo') && typeof detail.retryDelay === 'string') {
      const sec = Number(/^(\d+(?:\.\d+)?)s$/.exec(detail.retryDelay.trim())?.[1])
      if (Number.isFinite(sec)) retryAt = now + sec * 1000
    }
  }
  const kind: GeminiLimitKind = /perday/i.test(quotaId ?? '') ? 'per-day' : /perminute/i.test(quotaId ?? '') ? 'per-minute' : 'other'
  const named = quotaModel ?? model
  return { at: now, kind, ...(quotaId ? { quotaId } : {}), ...(limit ? { limit } : {}), ...(named ? { model: named } : {}), ...(retryAt ? { retryAt } : {}) }
}

export class GeminiUsageLedger {
  private readonly calls = new Map<string, { day: string; count: number }>()
  private readonly hits = new Map<string, GeminiLimitHit>()
  constructor(private readonly now: () => number = Date.now) {}
  recordCall(keyId: string): void { const day = pacificDay(this.now()), c = this.calls.get(keyId); this.calls.set(keyId, c?.day === day ? { day, count: c.count + 1 } : { day, count: 1 }) }
  recordLimit(keyId: string, body: string, model?: string): void { this.hits.set(keyId, parseGeminiQuotaError(body, this.now(), model)) }
  facts(keyId: string): { label: string; value: string }[] {
    const now = this.now(), today = pacificDay(now), calls = this.calls.get(keyId), hit = this.hits.get(keyId)
    const rows = [{ label: 'Requests today (Xerxes)', value: `${calls?.day === today ? calls.count : 0} since midnight Pacific` }]
    if (hit && pacificDay(hit.at) === today) {
      const what = hit.kind === 'per-day' ? 'Daily limit' : hit.kind === 'per-minute' ? 'Per-minute limit' : 'Rate limit'
      const scope = [hit.model, hit.limit ? `limit ${hit.limit}` : ''].filter(Boolean).join(', ')
      const time = new Date(hit.at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
      const when = hit.kind === 'per-day' ? 'resets at midnight Pacific' : hit.retryAt && hit.retryAt > now ? `retry in ${Math.ceil((hit.retryAt - now) / 1000)}s` : 'cleared'
      rows.push({ label: 'Last limit hit', value: `${what}${scope ? ` (${scope})` : ''} at ${time} · ${when}` })
    }
    return [...rows, { label: 'Your limits', value: GEMINI_LIMITS_URL }]
  }
}
export const geminiUsageLedger = new GeminiUsageLedger()
