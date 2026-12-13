// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { lruGet, lruSet, stableLocaleJson } from './shared.js'
import { computeTextStats, messageTokenStats, pooledTokenCounter, SmartTokenCounter, tokensFromStats, type TokenTextStats } from './tokenCounter.js'

export interface WindowUsageOptions {
  readonly model: string; readonly systemPrompt?: string; readonly tokenCounter?: SmartTokenCounter
  readonly toolSchemas?: readonly Readonly<Record<string, unknown>>[]
}
export interface PromptCalibration { readonly ratio: number; project(estimate: number, observedPromptTokens?: number): number }
export const CONTEXT_CALIBRATION_METADATA_KEY = 'context_calibration'

interface ToolSchemasEntry { readonly refs: readonly Readonly<Record<string, unknown>>[]; readonly json: string; stats?: TokenTextStats }
const toolSchemasCache = new WeakMap<readonly Readonly<Record<string, unknown>>[], ToolSchemasEntry>()
const systemPromptStatsCache = new Map<string, TokenTextStats>()
const MAX_SYS_CACHE = 32
const MAX_CACHED_SYS_CHARS = 524_288

function cachedToolSchemas(toolSchemas: readonly Readonly<Record<string, unknown>>[]): ToolSchemasEntry {
  const hit = toolSchemasCache.get(toolSchemas)
  if (hit && hit.refs.length === toolSchemas.length) {
    let same = true
    for (let i = 0; i < hit.refs.length; i += 1) if (hit.refs[i] !== toolSchemas[i]) { same = false; break }
    if (same) return hit
  }
  const entry: ToolSchemasEntry = { refs: toolSchemas.slice(), json: '[available tool schemas]\n' + stableLocaleJson(toolSchemas) }
  toolSchemasCache.set(toolSchemas, entry)
  return entry
}

function cachedSysStats(systemPrompt: string): TokenTextStats {
  const hit = lruGet(systemPromptStatsCache, systemPrompt, MAX_SYS_CACHE)
  if (hit) return hit
  const stats = computeTextStats(`system: ${systemPrompt}`, 0)
  if (systemPrompt.length <= MAX_CACHED_SYS_CHARS) lruSet(systemPromptStatsCache, systemPrompt, stats, MAX_SYS_CACHE)
  return stats
}

export function requestScaffoldingMessages(options: Pick<WindowUsageOptions, 'systemPrompt' | 'toolSchemas'> = {}): Array<Record<string, unknown>> {
  const messages: Array<Record<string, unknown>> = []
  if (options.systemPrompt) messages.push({ role: 'system', content: options.systemPrompt })
  if (options.toolSchemas?.length) messages.push({ role: 'system', content: cachedToolSchemas(options.toolSchemas).json })
  return messages
}

export const estimateRequestOverheadTokens = (options: WindowUsageOptions): number => estimateContextTokens([], options)

export function estimateContextTokens(messages: readonly Readonly<Record<string, unknown>>[], options: WindowUsageOptions): number {
  const hasSys = Boolean(options.systemPrompt)
  const hasTools = Boolean(options.toolSchemas?.length)
  const total = (hasSys ? 1 : 0) + (hasTools ? 1 : 0) + messages.length
  if (!total) return 0

  const custom = options.tokenCounter
  if (custom && custom.countTokens !== SmartTokenCounter.prototype.countTokens) {
    const req = [...requestScaffoldingMessages(options), ...messages]
    try { return Math.max(0, custom.countTokens(req)) } catch { return fallbackCount(req) }
  }

  try {
    const provider = (custom ?? pooledTokenCounter(options.model)).provider
    let len = total - 1; let lex = 0; let cjk = 0; let ncLen = len; let ncLex = 0; let images = 0
    if (hasSys) {
      const s = cachedSysStats(options.systemPrompt!)
      len += s.len; lex += s.lex; cjk += s.cjk; ncLen += s.ncLen; ncLex += s.ncLex; images += s.images
    }
    if (hasTools) {
      const e = cachedToolSchemas(options.toolSchemas!)
      const s = (e.stats ??= computeTextStats(`system: ${e.json}`, 0))
      len += s.len; lex += s.lex; cjk += s.cjk; ncLen += s.ncLen; ncLex += s.ncLex; images += s.images
    }
    for (let i = 0; i < messages.length; i += 1) {
      const s = messageTokenStats(messages[i]!)
      len += s.len; lex += s.lex; cjk += s.cjk; ncLen += s.ncLen; ncLex += s.ncLex; images += s.images
    }
    return Math.max(0, tokensFromStats(len, lex, cjk, ncLen, ncLex, images, provider))
  } catch {
    return fallbackCount([...requestScaffoldingMessages(options), ...messages])
  }
}

const clampRatio = (r: number): number => !Number.isFinite(r) || r <= 0 ? 1 : Math.min(4, Math.max(0.5, r))

export function promptCalibration(initialRatio = 1): PromptCalibration {
  let ratio = clampRatio(initialRatio)
  let sent: number | undefined
  return {
    get ratio() { return ratio },
    project(estimate, observed) {
      if (observed !== undefined && observed > 0 && sent !== undefined && sent > 0) ratio = clampRatio(observed / sent)
      sent = estimate
      return Math.ceil(estimate * ratio)
    },
  }
}

export function contextCalibrationRatio(metadata: Readonly<Record<string, unknown>>, model: string): number {
  const v = metadata[CONTEXT_CALIBRATION_METADATA_KEY]
  if (!v || typeof v !== 'object' || Array.isArray(v)) return 1
  const { model: measured, ratio } = v as Record<string, unknown>
  return measured === model && typeof ratio === 'number' && Number.isFinite(ratio) && ratio > 0 ? clampRatio(ratio) : 1
}

function fallbackCount(messages: readonly Readonly<Record<string, unknown>>[]): number {
  const text = messages.map(m => `${String(m.role ?? '')}: ${typeof m.content === 'string' ? m.content : m.content == null ? '' : stableLocaleJson(m.content)}`).join('\n')
  return Math.max(0, Math.floor(text.length / 4))
}
