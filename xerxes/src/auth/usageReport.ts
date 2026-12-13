// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'

import { profileLabel } from '../bridge/profiles.js'
import { ConfigurationError } from '../core/errors.js'
import { asRecord, errorMessage, finiteNumber } from '../core/parse.js'
import { geminiKeyId, geminiUsageLedger, type GeminiUsageLedger } from '../llms/geminiUsage.js'
import { ProviderAccountRegistry } from './providerAccountRegistry.js'
import {
  fetchSubscriptionUsage, PROVIDER_ALIASES,
  type ProviderUsageReport, type SubscriptionUsageProvider, type UsageFetch, type UsageProfile, type UsageRequestOptions, type UsageWindow,
} from './usage.js'

export interface UsageFact { readonly label: string; readonly value: string }
export type ApiBalanceSource = 'openrouter' | 'deepseek' | 'moonshot'
export type UsageSource = SubscriptionUsageProvider | ApiBalanceSource
export interface UsageProfileEntry {
  readonly profile: string; readonly label: string; readonly provider: string; readonly model: string; readonly active: boolean
  readonly source?: UsageSource; readonly status: 'ok' | 'unsupported' | 'error'; readonly plan?: string
  readonly windows: readonly UsageWindow[]; readonly balance?: string; readonly facts?: readonly UsageFact[]
  readonly message?: string; readonly fetchedAt?: number
}
export interface BuildUsageReportOptions extends UsageRequestOptions {
  readonly cache?: UsageReportCache; readonly refresh?: boolean; readonly fetchUsage?: typeof fetchSubscriptionUsage
  readonly fetchBalance?: typeof fetchApiBalance; readonly accountUsage?: (id: string, options: UsageRequestOptions) => Promise<ProviderUsageReport>
  readonly geminiLedger?: GeminiUsageLedger; readonly hideWhenSignedOut?: ReadonlySet<string>
}

const SOURCE_NAMES: Readonly<Record<UsageSource, string>> = { claude: 'Claude', codex: 'ChatGPT', kimi: 'Kimi Code', zai: 'Z.ai', openrouter: 'OpenRouter', deepseek: 'DeepSeek', moonshot: 'Moonshot' }
const API_BALANCE_SOURCES = new Set<UsageSource>(['openrouter', 'deepseek', 'moonshot'])
const MAX_CACHE_ENTRIES = 256
const hostOf = (url: string): string => { try { return new URL(url).hostname.toLowerCase() } catch { return '' } }
const numberOf = (v: unknown): number | undefined => finiteNumber(typeof v === 'string' ? Number(v) : v)
const money = (amount: number, currency: string): string => { const s = currency === 'USD' ? '$' : currency === 'CNY' ? '¥' : ''; return s ? `${s}${amount.toFixed(2)}` : `${amount.toFixed(2)} ${currency}` }

export const usageSourceName = (source: UsageSource): string => SOURCE_NAMES[source]

export function usageSourceFor(provider: string, baseUrl = ''): UsageSource | undefined {
  const host = hostOf(baseUrl)
  if (host.endsWith('openrouter.ai')) return 'openrouter'
  if (host.endsWith('deepseek.com')) return 'deepseek'
  if (/(^|\.)moonshot\.(ai|cn)$/.test(host)) return 'moonshot'
  const name = provider.trim().toLowerCase()
  return name === 'openrouter' || name === 'deepseek' ? name : name.startsWith('moonshot') ? 'moonshot' : PROVIDER_ALIASES[name]
}

async function getJson(url: string, apiKey: string, options: UsageRequestOptions): Promise<Record<string, unknown>> {
  const deadline = AbortSignal.timeout(10_000)
  const signal = options.signal ? AbortSignal.any([options.signal, deadline]) : deadline
  const response = await (options.fetchImplementation ?? (globalThis.fetch as UsageFetch))(url, {
    headers: { Authorization: `Bearer ${apiKey}`, Accept: 'application/json' }, method: 'GET', redirect: 'error', signal,
  })
  if (!response.ok) {
    await response.body?.cancel()
    throw new Error(response.status === 401 || response.status === 403 ? `The provider rejected this key (${response.status}).` : `Usage request failed (${response.status}).`)
  }
  return asRecord(await response.json()) ?? {}
}

type SourceReport = ProviderUsageReport & { readonly balance?: string; readonly facts?: readonly UsageFact[] }

export async function fetchApiBalance(source: ApiBalanceSource, profile: UsageProfile, options: UsageRequestOptions = {}): Promise<SourceReport> {
  const apiKey = profile.api_key?.trim()
  if (!apiKey) throw new Error('This profile has no API key saved.')
  const fetchedAt = Date.now()
  if (source === 'openrouter') {
    const [key, credits] = await Promise.all([
      getJson('https://openrouter.ai/api/v1/key', apiKey, options),
      getJson('https://openrouter.ai/api/v1/credits', apiKey, options).catch(() => undefined),
    ])
    const data = asRecord(key.data), account = asRecord(credits?.data)
    const used = numberOf(data?.usage) ?? 0, limit = numberOf(data?.limit), purchased = numberOf(account?.total_credits), consumed = numberOf(account?.total_usage)
    const remaining = purchased !== undefined && consumed !== undefined ? Math.max(0, purchased - consumed) : undefined
    const facts: UsageFact[] = []
    if (remaining !== undefined) facts.push({ label: 'Credit left', value: `${money(remaining, 'USD')} of ${money(purchased!, 'USD')}` })
    for (const [f, l] of [['usage_daily', 'Spent today'], ['usage_weekly', 'This week'], ['usage_monthly', 'This month']] as const) { const a = numberOf(data?.[f]); if (a !== undefined) facts.push({ label: l, value: money(a, 'USD') }) }
    facts.push({ label: 'All time (this key)', value: money(used, 'USD') })
    if (consumed !== undefined && Math.abs(consumed - used) >= 0.005) facts.push({ label: 'All time (account)', value: money(consumed, 'USD') })
    return {
      provider: source, fetchedAt, ...(data?.is_free_tier === true ? { planType: 'free tier' } : {}), facts,
      windows: limit && limit > 0 ? [{ label: 'Key limit', usedPercent: Math.min(100, (used / limit) * 100), detail: `${money(used, 'USD')} of ${money(limit, 'USD')}` }] : [],
      balance: limit && limit > 0 ? `${money(Math.max(0, limit - used), 'USD')} left` : remaining !== undefined ? `${money(remaining, 'USD')} left` : `${money(used, 'USD')} spent`,
    }
  }
  if (source === 'deepseek') {
    const body = await getJson('https://api.deepseek.com/user/balance', apiKey, options)
    const parts = (Array.isArray(body.balance_infos) ? body.balance_infos : []).map(i => { const r = asRecord(i), a = numberOf(r?.total_balance); return a === undefined ? '' : money(a, String(r?.currency ?? 'USD')) }).filter(Boolean)
    if (!parts.length) throw new Error('DeepSeek returned no balance for this key.')
    return { provider: source, fetchedAt, windows: [], balance: `${parts.join(' + ')} left` }
  }
  const cn = hostOf(profile.base_url).endsWith('moonshot.cn')
  const available = numberOf(asRecord((await getJson(`https://api.moonshot.${cn ? 'cn' : 'ai'}/v1/users/me/balance`, apiKey, options)).data)?.available_balance)
  if (available === undefined) throw new Error('Moonshot returned no balance for this key.')
  return { provider: source, fetchedAt, windows: [], balance: `${money(available, cn ? 'CNY' : 'USD')} left` }
}

export class UsageReportCache {
  private readonly entries = new Map<string, { readonly at: number; readonly result: Promise<SourceReport> }>()
  constructor(private readonly ttlMs = 60_000, private readonly now: () => number = Date.now) {}

  get(key: string, load: () => Promise<SourceReport>, refresh = false): Promise<SourceReport> {
    const now = this.now(), hit = this.entries.get(key)
    if (hit && !refresh && now - hit.at < this.ttlMs) return hit.result
    if (this.entries.size >= MAX_CACHE_ENTRIES) {
      for (const [k, v] of this.entries) if (now - v.at >= this.ttlMs) this.entries.delete(k)
      if (this.entries.size >= MAX_CACHE_ENTRIES) { const oldest = this.entries.keys().next().value; if (oldest !== undefined) this.entries.delete(oldest) }
    }
    const result = load()
    this.entries.set(key, { at: now, result })
    void result.catch(() => { if (this.entries.get(key)?.result === result) this.entries.delete(key) })
    return result
  }
}

export async function buildUsageReport(
  profiles: ReadonlyArray<UsageProfile & { readonly active?: boolean; readonly oauth_account_id?: string }>,
  options: BuildUsageReportOptions = {},
): Promise<UsageProfileEntry[]> {
  const fetchUsage = options.fetchUsage ?? fetchSubscriptionUsage, fetchBalance = options.fetchBalance ?? fetchApiBalance
  const accountUsage = options.accountUsage ?? ((id: string, req: UsageRequestOptions) => new ProviderAccountRegistry().subscriptionUsage(id, req))
  const pending = new Map<string, Promise<SourceReport>>()
  const entries = await Promise.all(profiles.map(async (profile): Promise<UsageProfileEntry | null> => {
    const base = { profile: profile.name, label: profileLabel(profile.name), provider: profile.provider, model: profile.model, active: profile.active === true }
    if (profile.provider.trim().toLowerCase() === 'gemini' && profile.api_key?.trim()) {
      return { ...base, status: 'ok', windows: [], facts: (options.geminiLedger ?? geminiUsageLedger).facts(geminiKeyId(profile.api_key)), fetchedAt: Date.now() }
    }
    const source = usageSourceFor(profile.provider, profile.base_url)
    if (!source) return { ...base, status: 'unsupported', windows: [], message: 'This provider does not publish usage limits or a balance Xerxes can read.' }
    const accountId = profile.oauth_account_id
    const cred = accountId ? `account:${accountId}` : profile.api_key?.trim() ? createHash('sha256').update(profile.api_key.trim()).digest('hex').slice(0, 16) : 'session'
    const key = `${source}:${cred}:${profile.base_url ?? ''}`
    const load = (): Promise<SourceReport> => accountId ? accountUsage(accountId, options)
      : API_BALANCE_SOURCES.has(source) ? fetchBalance(source as ApiBalanceSource, profile, options)
      : fetchUsage(source as SubscriptionUsageProvider, { ...options, profiles: [profile] })
    try {
      let request = pending.get(key)
      if (!request) { request = options.cache ? options.cache.get(key, load, options.refresh) : load(); pending.set(key, request) }
      const r = await request
      return {
        ...base, source, status: 'ok', windows: r.windows, fetchedAt: r.fetchedAt,
        ...(r.planType ? { plan: r.planType } : {}), ...(r.balance ? { balance: r.balance } : {}), ...(r.facts?.length ? { facts: r.facts } : {}),
      }
    } catch (error) {
      if (error instanceof ConfigurationError && !base.active && options.hideWhenSignedOut?.has(profile.name)) return null
      const msg = errorMessage(error).replace(/^(?:Configuration|Provider|Client) [\w.-]+: /, '').trim()
      const rej = /usage request failed \((401|403)\)/i.exec(msg)
      return { ...base, source, status: 'error', windows: [], message: rej ? `The provider rejected the saved key or sign-in (${rej[1]}).` : msg || 'Usage lookup failed.' }
    }
  }))
  const rank = (e: UsageProfileEntry) => (e.active ? 0 : 2) + (e.status === 'ok' ? 0 : e.status === 'error' ? 1 : 2) * 0.1
  return entries.filter((e): e is UsageProfileEntry => e !== null).sort((a, b) => rank(a) - rank(b) || a.profile.localeCompare(b.profile))
}

export { resetIn } from './usageView.js'
