// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { fmtK } from '../lib/text.js'
import type { Theme } from '../theme.js'
import type { Usage } from '../types.js'

export const CTX_METER_CELLS = 5
export const CTX_METER_FILLED = '▰'
export const CTX_METER_EMPTY = '▱'

export function ctxBarColor(pct: number | undefined, t: Theme) {
  if (pct == null) return t.color.muted
  if (pct >= 95) return t.color.statusCritical
  if (pct > 80) return t.color.statusBad
  return pct >= 50 ? t.color.statusWarn : t.color.statusGood
}

export function ctxMeterBar(pct: number | undefined, cells = CTX_METER_CELLS): string {
  const safe = Math.trunc(cells)
  if (!Number.isFinite(safe) || safe <= 0) return ''
  if (pct == null || !Number.isFinite(pct)) return CTX_METER_EMPTY.repeat(safe)
  const clamped = Math.max(0, Math.min(100, pct))
  const filled = clamped <= 0 ? 0 : clamped >= 100 ? safe : Math.min(safe, Math.max(1, Math.round((clamped / 100) * safe)))
  return CTX_METER_FILLED.repeat(filled) + CTX_METER_EMPTY.repeat(safe - filled)
}

export const usageCounts = (usage: Usage): { max: number; used: number } => ({
  max: usage.context_max ?? 0,
  used: usage.context_used ?? usage.total ?? 0
})

const shortModelLabel = (model: string) =>
  model.split('/').pop()!.replace(/^(?:claude|anthropic)[-_]/, '').replace(/[-_]/g, ' ').replace(/\b(\d+)\s+(\d+)\b/g, '$1.$2').trim()

export const modelLabel = (model: string, effort?: string, fast?: boolean) =>
  [shortModelLabel(model), String(effort ?? '').trim().toLowerCase(), fast ? 'fast' : ''].filter(Boolean).join(' ')

const WRITE_POLICY_LABELS: Readonly<Record<string, string>> = {
  plan: 'plan only, no writes', manual: 'writes need approval', auto: 'writes approved in repo'
}

export const writePolicyLabel = (permissionMode?: string): string =>
  (permissionMode ? WRITE_POLICY_LABELS[permissionMode] : undefined) ?? 'writes apply without asking'

export const statusIdentity = (model: string, mode?: string, effort?: string, fast?: boolean) =>
  `${modelLabel(model, effort, fast) || 'model unset'} · ${mode || 'code'}`

export function sessionDisplayTitle(sessionTitle?: null | string, max = 72): string {
  const value = String(sessionTitle ?? '').replace(/\s+/g, ' ').trim()
  const title = value && !/^tui:[0-9a-f]+$/i.test(value) ? value : ''
  return title.length > max ? `${title.slice(0, Math.max(1, max - 1)).trimEnd()}…` : title
}

export function tokenBreakdown(usage: Usage): string {
  const parts: string[] = []
  if (usage.input) parts.push(`${fmtK(usage.input)} in`)
  if (usage.output) parts.push(`${fmtK(usage.output)} out`)
  if (usage.cache_read) parts.push(`${fmtK(usage.cache_read)} cached`)
  return parts.join(' · ')
}

export function telemetryDuration(ms: number): string {
  const totalSeconds = Math.max(0, Math.round(ms / 1000)), minutes = Math.trunc(totalSeconds / 60), seconds = totalSeconds % 60
  return minutes > 0 ? `${minutes}m${String(seconds).padStart(2, '0')}s` : `${seconds}s`
}

export function sessionTelemetryLine(usage: Usage): string {
  const turns = usage.turns ?? 0, steps = (usage.llm_steps ?? 0) + (usage.tool_steps ?? 0), parts: string[] = []
  if (turns > 0) parts.push(`${turns} turn${turns === 1 ? '' : 's'}`)
  if (steps > 0) parts.push(`${fmtK(steps)} steps`)
  if (usage.llm_ms) parts.push(`LLM ${telemetryDuration(usage.llm_ms)}`)
  if (usage.tool_ms) parts.push(`tools ${telemetryDuration(usage.tool_ms)}`)
  if (usage.ttft_avg_ms) parts.push(`TTFT ${(usage.ttft_avg_ms / 1000).toFixed(1)}s`)
  if (usage.tok_per_sec) parts.push(`${Math.round(usage.tok_per_sec)} tok/s`)
  if (usage.cache_hit_rate !== undefined) parts.push(`cache ${Math.round(usage.cache_hit_rate * 100)}%`)
  if (usage.input) parts.push(`${fmtK(usage.input)} in`)
  if (usage.output) parts.push(`${fmtK(usage.output)} out`)
  return parts.join(' · ')
}
