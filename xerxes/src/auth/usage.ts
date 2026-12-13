// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError } from '../core/errors.js'
import { asRecord, errorMessage, finiteNumber, optionalString } from '../core/parse.js'
import { AnthropicOAuthSession } from './anthropicOAuth.js'
import { claudeCodeLogin } from './claudeCodeLogin.js'
import { codexAuthHeaders, CodexSession } from './codexAuth.js'
import { KimiCodingOAuthSession } from './kimiCodingOAuth.js'

export const CLAUDE_USAGE_URL = 'https://api.anthropic.com/api/oauth/usage'
export const CODEX_USAGE_URL = 'https://chatgpt.com/backend-api/wham/usage'
export const KIMI_USAGE_URL = 'https://api.kimi.com/coding/v1/usages'
export const ZAI_USAGE_URL = 'https://api.z.ai/api/monitor/usage/quota/limit'
export const MAX_USAGE_RESPONSE_BYTES = 262144
export const SUBSCRIPTION_USAGE_PROVIDERS = ['claude', 'codex', 'kimi', 'zai'] as const
export type SubscriptionUsageProvider = (typeof SUBSCRIPTION_USAGE_PROVIDERS)[number]
export const PROVIDER_ALIASES: Readonly<Record<string, SubscriptionUsageProvider>> = {
  anthropic: 'claude', claude: 'claude', 'claude-code': 'claude', chatgpt: 'codex', codex: 'codex', 'openai-codex': 'codex',
  kimi: 'kimi', 'kimi-code': 'kimi', bigmodel: 'zai', zai: 'zai', 'zai-coding': 'zai', 'zai-coding-cn': 'zai', zhipu: 'zai',
}

export type UsageFetch = (url: string, init?: RequestInit) => Promise<Response>
export interface UsageWindow { readonly label: string; readonly usedPercent: number; readonly resetsAt?: number; readonly resetAfterSeconds?: number; readonly detail?: string }
export interface ProviderUsageReport { readonly provider: string; readonly planType?: string; readonly windows: readonly UsageWindow[]; readonly fetchedAt: number }
export interface UsageRequestOptions {
  readonly claudeCodeLogin?: typeof claudeCodeLogin; readonly strictUnits?: boolean
  readonly fetchImplementation?: UsageFetch; readonly environment?: Readonly<Record<string, string | undefined>>; readonly signal?: AbortSignal
}
export interface DiscoverUsageOptions { readonly keyLabels?: Readonly<Record<string, string>>; readonly zaiUnits?: boolean }
export interface SubscriptionUsageError { readonly provider: SubscriptionUsageProvider; readonly message: string }
export interface SubscriptionUsageCollection { readonly errors: readonly SubscriptionUsageError[]; readonly reports: readonly ProviderUsageReport[] }
export interface UsageProfile { readonly name: string; readonly provider: string; readonly api_key: string; readonly base_url: string; readonly model: string }

const rec = (v: unknown): Record<string, unknown> => asRecord(v) ?? {}
const clampPct = (v: number): number => Math.max(0, Math.min(100, v))
const pctFromFrac = (v: number): number => (v <= 1 ? v * 100 : v)
const numberish = (v: unknown): number | undefined => finiteNumber(typeof v === 'string' && v.trim() !== '' ? Number(v) : v)
const firstNumber = (r: Record<string, unknown>, keys: readonly string[]): number | undefined => { for (const k of keys) { const n = numberish(r[k]); if (n !== undefined) return n }; return undefined }
const epochMs = (v: unknown): number | undefined => {
  if (typeof v === 'string') { const p = Date.parse(v); return Number.isNaN(p) ? undefined : p }
  const n = finiteNumber(v)
  return n === undefined ? undefined : n < 10_000_000_000 ? n * 1_000 : n
}

async function fetchJson(provider: string, url: string, headers: Record<string, string>, options: UsageRequestOptions): Promise<Record<string, unknown>> {
  options.signal?.throwIfAborted()
  const deadline = new AbortController()
  const timer = setTimeout(() => deadline.abort(new Error('Usage request timed out')), 10_000); timer.unref?.()
  const signal = options.signal ? AbortSignal.any([options.signal, deadline.signal]) : deadline.signal
  try {
    let response: Response
    try { response = await (options.fetchImplementation ?? (globalThis.fetch as UsageFetch))(url, { headers, method: 'GET', redirect: 'error', signal }) }
    catch (error) {
      if (signal.aborted) throw error
      const cause = (error as { cause?: { code?: unknown; message?: unknown } } | undefined)?.cause
      const detail = typeof cause?.code === 'string' ? cause.code : typeof cause?.message === 'string' ? cause.message : ''
      throw new Error(`Could not reach ${new URL(url).host} for ${provider} usage${detail ? ` (${detail})` : ''}. Check the network and try again.`, { cause: error })
    }
    signal.throwIfAborted()
    if (!response.ok) { await response.body?.cancel(); throw new ConfigurationError(provider, `${provider} usage request failed (${response.status})`) }
    if (Number(response.headers.get('content-length')) > MAX_USAGE_RESPONSE_BYTES) { await response.body?.cancel(); throw new Error('Usage response exceeds size limit') }
    if (!response.body) throw new Error('Usage response has no body')
    const reader = response.body.getReader(), decoder = new TextDecoder('utf-8', { fatal: true })
    let bytes = 0, text = ''
    const abort = () => { void reader.cancel(signal.reason).catch(() => {}) }
    signal.addEventListener('abort', abort, { once: true })
    try {
      signal.throwIfAborted()
      for (;;) {
        const chunk = await reader.read()
        signal.throwIfAborted()
        if (chunk.done) break
        bytes += chunk.value.byteLength
        if (bytes > MAX_USAGE_RESPONSE_BYTES) throw new Error('Usage response exceeds size limit')
        text += decoder.decode(chunk.value, { stream: true })
      }
      text += decoder.decode()
    } catch (e) { try { await reader.cancel(e) } catch { /* preserve */ }; throw e }
    finally { signal.removeEventListener('abort', abort); reader.releaseLock() }
    signal.throwIfAborted()
    return rec(JSON.parse(text))
  } finally { clearTimeout(timer) }
}

function claudeWindow(key: string, body: Record<string, unknown>, label: string, detail?: string): UsageWindow | undefined {
  const win = rec(body[key]), util = finiteNumber(win.utilization)
  if (util === undefined) return undefined
  const resetsAt = epochMs(win.resets_at)
  return { label, usedPercent: clampPct(util), ...(resetsAt !== undefined ? { resetsAt } : {}), ...(detail ? { detail } : {}) }
}

export function windowNameForSeconds(seconds: number): string {
  const hours = seconds / 3_600
  if (Math.abs(hours - 24) < 0.5) return 'daily'
  if (Math.abs(hours - 168) < 1) return 'weekly'
  if (hours >= 27 * 24 && hours <= 31 * 24) return 'monthly'
  if (hours < 48 && Number.isInteger(Math.round(hours * 100) / 100)) return `${Math.round(hours)}-hour`
  return hours < 48 ? `${Math.round(seconds / 60)}-minute` : `${Math.round(hours / 24)}-day`
}

const TIME_UNIT_SECONDS: Readonly<Record<string, number>> = { SECOND: 1, MINUTE: 60, HOUR: 3_600, DAY: 86_400, WEEK: 604_800, MONTH: 2_592_000 }
const ZAI_UNIT_SECONDS: Readonly<Record<number, number>> = { 3: 3_600, 4: 86_400, 5: 2_592_000, 6: 604_800 }

function windowSeconds(record: Record<string, unknown>, zaiUnits: boolean): number | undefined {
  const win = rec(record.window), duration = numberish(win.duration ?? record.duration)
  const unit = optionalString(win.timeUnit ?? record.timeUnit ?? win.time_unit ?? record.time_unit)?.toUpperCase()
  if (duration !== undefined && unit) { const scale = Object.entries(TIME_UNIT_SECONDS).find(([n]) => unit.includes(n))?.[1]; if (scale) return duration * scale }
  const explicit = firstNumber(record, ['limit_window_seconds', 'window_seconds', 'windowSeconds', 'period_seconds'])
  if (explicit !== undefined) return explicit
  if (zaiUnits) { const scale = ZAI_UNIT_SECONDS[numberish(record.unit) ?? -1], count = numberish(record.number); if (scale && count) return scale * count }
  return undefined
}

const labelFromKey = (key: string): string | undefined => {
  const n = key.toLowerCase()
  return /(^|_)(5h|five_?hour|5_?hour)s?($|_)/.test(n) || n.endsWith('5h') ? '5-hour'
    : /7d|seven_?day|week/.test(n) ? 'weekly' : /(^|_)(1d|24h|day|daily)($|_)/.test(n) ? 'daily' : /month/.test(n) ? 'monthly' : undefined
}

function quotaWindow(record: Record<string, unknown>, key: string, options: DiscoverUsageOptions): UsageWindow | undefined {
  const counts = Object.keys(rec(record.detail)).length ? rec(record.detail) : record
  const explicit = firstNumber(counts, ['used_percent', 'usedPercent', 'used_percentage', 'utilization', 'percentage', 'percent'])
  const ratio = firstNumber(counts, ['used_ratio', 'usedRatio']), limit = firstNumber(counts, ['limit', 'total', 'quota', 'max'])
  const remaining = firstNumber(counts, ['remaining', 'left', 'available'])
  const used = firstNumber(counts, ['used', 'consumed', 'currentValue', 'current_value']) ?? (limit !== undefined && remaining !== undefined ? limit - remaining : undefined)
  const percent = explicit ?? (ratio !== undefined ? pctFromFrac(ratio) : undefined) ?? (limit !== undefined && limit > 0 && used !== undefined ? (used / limit) * 100 : undefined)
  if (percent === undefined) return undefined
  const seconds = windowSeconds(record, options.zaiUnits === true)
  const named = [record.name, record.title, record.label, record.scope].map(optionalString).find(t => t && !/^[A-Z0-9_]+$/.test(t))
  const label = options.keyLabels?.[key] ?? named ?? (seconds !== undefined ? windowNameForSeconds(seconds) : undefined) ?? labelFromKey(key)
  if (!label) return undefined
  const resetsAt = epochMs(counts.reset_at ?? counts.resetAt ?? counts.reset_time ?? counts.resetTime ?? counts.resets_at ?? counts.resetsAt ?? counts.nextResetTime ?? counts.next_reset_time ?? counts.next_reset_at)
  const resetAfterSeconds = firstNumber(counts, ['reset_after_seconds', 'reset_in', 'resetIn', 'resets_in_seconds'])
  const left = remaining ?? (limit !== undefined && used !== undefined ? limit - used : undefined)
  return {
    label, usedPercent: clampPct(percent),
    ...(resetsAt !== undefined ? { resetsAt } : resetAfterSeconds !== undefined ? { resetAfterSeconds } : {}),
    ...(left !== undefined && left >= 0 && limit !== undefined ? { detail: `${left} remaining` } : {}),
  }
}

export function discoverUsageWindows(body: unknown, options: DiscoverUsageOptions = {}): UsageWindow[] {
  const windows: UsageWindow[] = [], seen = new Set<string>()
  const visit = (value: unknown, key: string, depth: number) => {
    if (depth > 5) return
    if (Array.isArray(value)) { for (const item of value) visit(item, key, depth + 1); return }
    const r = asRecord(value)
    if (!r) return
    const win = quotaWindow(r, key, options)
    if (win) { const id = win.label.toLowerCase(); if (!seen.has(id)) { seen.add(id); windows.push(win) }; return }
    for (const [child, nested] of Object.entries(r)) visit(nested, child, depth + 1)
  }
  visit(body, '', 0)
  return windows
}

export async function fetchClaudeUsage(accessToken: string, options: UsageRequestOptions = {}): Promise<ProviderUsageReport> {
  const body = await fetchJson('claude', options.environment?.XERXES_CLAUDE_USAGE_URL?.trim() || CLAUDE_USAGE_URL, { Authorization: `Bearer ${accessToken}`, 'anthropic-beta': 'oauth-2025-04-20' }, options)
  const windows = [claudeWindow('five_hour', body, '5-hour'), claudeWindow('seven_day', body, 'weekly'), claudeWindow('seven_day_opus', body, 'weekly', 'opus'), claudeWindow('seven_day_sonnet', body, 'weekly', 'sonnet')].filter((w): w is UsageWindow => w !== undefined)
  if (!windows.length && !options.strictUnits) windows.push(...discoverUsageWindows(body))
  if (!windows.length) throw new ConfigurationError('claude', 'Claude usage response carried no recognized windows. If the endpoint moved, set XERXES_CLAUDE_USAGE_URL.')
  return { provider: 'claude', windows, fetchedAt: Date.now() }
}

function codexWindow(win: Record<string, unknown>, fallbackLabel: string, detail?: string, strict = false): UsageWindow | undefined {
  const pct = finiteNumber(win.used_percent)
  if (strict && Object.keys(win).length && (pct === undefined || pct < 0 || pct > 100)) throw new ConfigurationError('codex', 'Invalid explicit usage percentage')
  if (pct === undefined) return undefined
  const s = finiteNumber(win.limit_window_seconds), resetAfterSeconds = finiteNumber(win.reset_after_seconds), resetsAt = epochMs(win.reset_at)
  return {
    label: s === 18_000 ? '5-hour' : s === 604_800 ? 'weekly' : fallbackLabel, usedPercent: clampPct(pct),
    ...(resetsAt !== undefined ? { resetsAt } : {}), ...(resetAfterSeconds !== undefined ? { resetAfterSeconds } : {}), ...(detail ? { detail } : {}),
  }
}

export async function fetchCodexUsage(headers: Record<string, string>, options: UsageRequestOptions = {}): Promise<ProviderUsageReport> {
  const body = await fetchJson('codex', options.environment?.XERXES_CODEX_USAGE_URL?.trim() || CODEX_USAGE_URL, headers, options)
  const strict = options.strictUnits, windows: UsageWindow[] = []
  const pushPair = (rl: Record<string, unknown>, detail?: string) => {
    for (const w of [codexWindow(rec(rl.primary_window), strict ? 'primary' : '5-hour', detail, strict), codexWindow(rec(rl.secondary_window), strict ? 'secondary' : 'weekly', detail, strict)]) if (w) windows.push(w)
  }
  pushPair(rec(body.rate_limit))
  for (const entry of Array.isArray(body.additional_rate_limits) ? body.additional_rate_limits : []) { const r = rec(entry); pushPair(rec(r.rate_limit), optionalString(r.limit_name)) }
  if (!windows.length && !strict) windows.push(...discoverUsageWindows(body.rate_limit ?? body))
  if (!windows.length) throw new ConfigurationError('codex', 'Codex usage response carried no rate-limit windows. If the endpoint moved, set XERXES_CODEX_USAGE_URL.')
  const planType = optionalString(body.plan_type)
  return { provider: 'codex', ...(planType ? { planType } : {}), windows, fetchedAt: Date.now() }
}

export async function fetchKimiUsage(accessToken: string, options: UsageRequestOptions = {}): Promise<ProviderUsageReport> {
  const body = await fetchJson('kimi', options.environment?.XERXES_KIMI_USAGE_URL?.trim() || KIMI_USAGE_URL, { Authorization: `Bearer ${accessToken}` }, options)
  const strict = options.strictUnits === true, known: UsageWindow[] = []
  for (const row of Array.isArray(body.usages) ? body.usages : Array.isArray(body.data) ? body.data : []) {
    const r = rec(row), explicitPct = finiteNumber(r.used_percent)
    if (strict && (explicitPct === undefined || explicitPct < 0 || explicitPct > 100)) throw new ConfigurationError('kimi', 'Usage row has no valid explicit percentage')
    const used = explicitPct ?? finiteNumber(r.percentage), scope = (optionalString(r.scope) ?? optionalString(r.type) ?? '').toLowerCase()
    if (used === undefined || !scope) continue
    const resetsAt = epochMs(r.reset_at ?? r.resets_at)
    known.push({ label: strict ? scope : scope.includes('week') ? 'weekly' : scope.includes('5') ? '5-hour' : scope, usedPercent: clampPct(explicitPct !== undefined ? used : pctFromFrac(used)), ...(resetsAt !== undefined ? { resetsAt } : {}) })
  }
  for (const [k, label] of [['five_hour', '5-hour'], ['weekly', 'weekly'], ['seven_day', 'weekly']] as const) {
    if (strict && body[k] !== undefined) { const p = finiteNumber(rec(body[k]).utilization); if (p === undefined || p < 0 || p > 100) throw new ConfigurationError('kimi', 'Usage window has no valid percentage') }
    const win = claudeWindow(k, body, label); if (win) known.push(win)
  }
  const windows = known.length || strict ? known : discoverUsageWindows(body, { keyLabels: { usage: 'weekly' } })
  if (!windows.length) throw new ConfigurationError('kimi', 'Kimi usage response carried no recognized windows. If the endpoint moved, set XERXES_KIMI_USAGE_URL.')
  const planType = optionalString(body.plan) ?? optionalString(body.plan_type) ?? optionalString(body.membership)
  return { provider: 'kimi', ...(planType ? { planType } : {}), windows, fetchedAt: Date.now() }
}

export async function fetchZaiUsage(apiKey: string, options: UsageRequestOptions & { readonly host?: 'cn' | 'global' } = {}): Promise<ProviderUsageReport> {
  const fallback = options.host === 'cn' ? ZAI_USAGE_URL.replace('api.z.ai', 'open.bigmodel.cn') : ZAI_USAGE_URL
  const body = await fetchJson('zai', options.environment?.XERXES_ZAI_USAGE_URL?.trim() || fallback, { Authorization: `Bearer ${apiKey}` }, options)
  const limits = Array.isArray(rec(body.data).limits) ? rec(body.data).limits as unknown[] : []
  const windows: UsageWindow[] = limits.flatMap((limit): UsageWindow[] => {
    const r = rec(limit), used = finiteNumber(r.percentage)
    if (options.strictUnits && (used === undefined || used < 0 || used > 100)) throw new ConfigurationError('zai', 'Usage window has no valid percentage')
    if (used === undefined) return []
    const type = optionalString(r.type) ?? 'quota', seconds = windowSeconds(r, true)
    const label = options.strictUnits ? type.toLowerCase() : seconds !== undefined ? windowNameForSeconds(seconds)
      : type === 'TOKENS_LIMIT' ? (finiteNumber(r.unit) === 5 ? '5-hour' : 'weekly') : type === 'TIME_LIMIT' ? '5-hour' : type.toLowerCase()
    const nextReset = epochMs(r.nextResetTime), remaining = finiteNumber(r.remaining)
    return [{ label, usedPercent: clampPct(used), ...(nextReset !== undefined ? { resetsAt: nextReset } : {}), detail: options.strictUnits ? type.toLowerCase() : remaining !== undefined ? `${remaining} remaining` : type.toLowerCase() }]
  })
  if (!windows.length && !options.strictUnits) windows.push(...discoverUsageWindows(body, { zaiUnits: true }))
  if (!windows.length) throw new ConfigurationError('zai', 'Z.ai usage response carried no quota limits. If the endpoint moved, set XERXES_ZAI_USAGE_URL.')
  return { provider: 'zai', windows, fetchedAt: Date.now() }
}

export async function collectSubscriptionUsage(provider?: string, options: UsageRequestOptions & { readonly profiles?: readonly UsageProfile[] } = {}): Promise<SubscriptionUsageCollection> {
  const normalized = provider?.trim().toLowerCase()
  const targets = normalized ? [PROVIDER_ALIASES[normalized] ?? (() => { throw new ConfigurationError('usage', `unknown usage provider '${provider}'; expected one of ${SUBSCRIPTION_USAGE_PROVIDERS.join(', ')}`) })()] : [...SUBSCRIPTION_USAGE_PROVIDERS]
  const reports: ProviderUsageReport[] = [], errors: SubscriptionUsageError[] = []
  await Promise.all(targets.map(async t => { try { reports.push(await fetchSubscriptionUsage(t, options)) } catch (e) { errors.push({ provider: t, message: errorMessage(e) }) } }))
  const order = new Map(SUBSCRIPTION_USAGE_PROVIDERS.map((n, i) => [n, i]))
  reports.sort((a, b) => (order.get(a.provider as SubscriptionUsageProvider) ?? 0) - (order.get(b.provider as SubscriptionUsageProvider) ?? 0))
  errors.sort((a, b) => (order.get(a.provider) ?? 0) - (order.get(b.provider) ?? 0))
  return { errors, reports }
}

export async function fetchSubscriptionUsage(provider: SubscriptionUsageProvider, options: UsageRequestOptions & { readonly profiles?: readonly UsageProfile[] }): Promise<ProviderUsageReport> {
  const env = options.environment ?? process.env, profile = (options.profiles ?? []).find(p => PROVIDER_ALIASES[p.provider] === provider)
  const req = { ...options, environment: env }
  if (provider === 'claude') {
    if (profile?.provider === 'claude-code') {
      const login = await (options.claudeCodeLogin ?? claudeCodeLogin)({ environment: env })
      const report = await fetchClaudeUsage(login.accessToken, req)
      return login.subscriptionType && !report.planType ? { ...report, planType: login.subscriptionType } : report
    }
    return fetchClaudeUsage((await new AnthropicOAuthSession({ environment: env }).credential(options.signal)).access, req)
  }
  if (provider === 'codex') return fetchCodexUsage(codexAuthHeaders(await new CodexSession({ environment: env }).credential(options.signal)), req)
  if (provider === 'kimi') {
    const token = profile?.api_key?.trim() || env.KIMI_CODE_API_KEY?.trim() || (await new KimiCodingOAuthSession({ environment: env }).credential(options.signal)).access
    return fetchKimiUsage(token, req)
  }
  const apiKey = profile?.api_key?.trim() || env.ZHIPU_API_KEY?.trim() || env.ZAI_API_KEY?.trim()
  if (!apiKey) throw new ConfigurationError('zai', 'No Z.ai API key found. Add a zai-coding profile or set ZHIPU_API_KEY.')
  const isCn = profile?.base_url.includes('bigmodel.cn') || env.XERXES_ZAI_USAGE_URL?.includes('bigmodel.cn')
  return fetchZaiUsage(apiKey, { ...req, host: isCn ? 'cn' : 'global' })
}

export function formatUsageReport(report: ProviderUsageReport, now = Date.now()): string {
  const name = report.provider[0]!.toUpperCase() + report.provider.slice(1)
  const windows = report.windows.map(w => {
    const reset = w.resetsAt !== undefined ? `resets ${new Date(w.resetsAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`
      : w.resetAfterSeconds !== undefined ? `resets in ${Math.max(1, Math.round((w.resetAfterSeconds - Math.max(0, now - report.fetchedAt) / 1_000) / 60))}m` : undefined
    return `${w.label}${w.detail ? ` ${w.detail}` : ''} ${Math.round(w.usedPercent)}%${reset ? ` (${reset})` : ''}`
  })
  return `${name}${report.planType ? ` (${report.planType})` : ''} — ${windows.join(', ')}`
}
