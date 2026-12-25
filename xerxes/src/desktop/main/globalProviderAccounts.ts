// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash, randomUUID } from 'node:crypto'

import { ProviderAccountRegistry, type OAuthAccountKind, type ProviderSyncPayload } from '../../auth/providerAccountRegistry.js'
import { errorMessage, isRecord } from '../../core/parse.js'
import { nativeGeminiBaseUrl } from '../../llms/gemini.js'
import { AgyCredentialTransfer, type AgyInspectOptions, type AgyRemoteSyncPayload } from './agyCredentials.js'
import type { RemoteTarget } from './remote.js'
import { remoteProfileReceipt, spawnSecretWriter, type RemoteProviderSyncInput } from './remoteCredentials.js'

type Call = (method: string, params: Record<string, unknown>) => Promise<Record<string, unknown>>
type LoginCall = (method: string, params: Record<string, unknown>, onAuthorizationUrl: (url: string) => void, signal?: AbortSignal) => Promise<Record<string, unknown>>
interface SyncReview { readonly id: string; readonly accountId: string; readonly target: string; readonly expiresAt: number }

const counter = (v: unknown): v is number => typeof v === 'number' && Number.isSafeInteger(v) && v >= 0
const price = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v) && v >= 0
const accountIdentity = (p: ProviderSyncPayload): string => createHash('sha256').update(JSON.stringify([
  p.kind, p.profile.provider, p.profile.base_url, p.profile.api_key, p.profile.oauth_account_id, p.profile.isolated_auth,
  ...(p.kind === 'api_key' ? [] : [p.accountId, p.credential]),
])).digest('hex')

const COUNTER_FIELDS = ['calls', 'input_tokens', 'output_tokens', 'cache_read_tokens', 'cache_write_tokens'] as const

function recordedAccountUsage(report: Record<string, unknown>, profile: string): Record<string, unknown> {
  const unavailable = { status: 'unavailable', profile }
  if (report.ok === false || !Array.isArray(report.models)) return unavailable
  const models: Record<string, unknown>[] = [], totals = { calls: 0, input_tokens: 0, output_tokens: 0, cache_read_tokens: 0, cache_write_tokens: 0 }
  let cost = 0, priced = true
  for (const row of report.models) {
    if (!isRecord(row) || row.profile !== profile) continue
    if (typeof row.model !== 'string' || COUNTER_FIELDS.some(f => !counter(row[f]))) return unavailable
    const counts = { calls: row.calls as number, input_tokens: row.input_tokens as number, output_tokens: row.output_tokens as number, cache_read_tokens: row.cache_read_tokens as number, cache_write_tokens: row.cache_write_tokens as number }
    for (const f of COUNTER_FIELDS) { totals[f] += counts[f]; if (!counter(totals[f])) return unavailable }
    if (price(row.cost_usd)) cost += row.cost_usd; else priced = false
    models.push({ model: row.model, ...counts, ...(price(row.cost_usd) ? { cost_usd: row.cost_usd } : {}) })
  }
  return { status: 'available', source: 'usage.report', profile, since: counter(report.models_since) ? report.models_since : null, ...totals, models, ...(models.length && priced && price(cost) ? { cost_usd: cost } : {}) }
}

export function providerAccountUsageWire(report: unknown): Record<string, unknown> {
  if (!isRecord(report)) return { status: 'unknown', reason: 'Usage is unavailable.' }
  if (typeof report.status === 'string') return report
  if (!Array.isArray(report.windows) || !report.windows.length) return { status: 'unknown', reason: 'The provider reported no usage windows.' }
  const windows = report.windows.map(row => {
    if (!isRecord(row) || typeof row.label !== 'string' || typeof row.usedPercent !== 'number' || !Number.isFinite(row.usedPercent)) throw new Error('Invalid provider usage window')
    return {
      label: row.label, used_percent: row.usedPercent,
      resets_at: typeof row.resetsAt === 'number' && Number.isFinite(row.resetsAt) ? new Date(row.resetsAt).toISOString() : null,
      reset_after_seconds: typeof row.resetAfterSeconds === 'number' && Number.isFinite(row.resetAfterSeconds) ? row.resetAfterSeconds : null,
      detail: typeof row.detail === 'string' ? row.detail : null,
    }
  })
  return { status: 'available', windows, observed_at: typeof report.fetchedAt === 'number' && Number.isFinite(report.fetchedAt) ? new Date(report.fetchedAt).toISOString() : null }
}

export type SyncStage = 'transfer' | 'receipt' | 'identity' | 'reload'
const STAGE_HINTS: Record<SyncStage, string> = {
  transfer: 'transfer: the credential transfer did not complete', receipt: 'receipt: the remote host replied without a valid receipt',
  identity: 'identity: the remote host acknowledged a different profile', reload: 'reload: the remote runtime did not confirm the reload',
}

export class GlobalProviderAccounts {
  private review: SyncReview | undefined
  private readonly syncedAccounts = new Map<string, string>()
  private recordedReport: Promise<Record<string, unknown>> | undefined
  private readonly agyTransfer: AgyCredentialTransfer

  constructor(
    private readonly registry: ProviderAccountRegistry, private readonly remote: RemoteTarget | undefined,
    private readonly call: Call, private readonly loginCall: LoginCall, private readonly now: () => number = Date.now,
    private readonly writer?: (payload: RemoteProviderSyncInput) => Promise<string>,
    agyOptions?: { readonly inspect?: AgyInspectOptions; readonly writer?: (payload: AgyRemoteSyncPayload) => Promise<string> },
  ) { this.agyTransfer = new AgyCredentialTransfer(remote, { registry, ...(agyOptions?.inspect ?? {}) }, now, agyOptions?.writer) }

  async agyStatus(): Promise<Record<string, unknown>> { return { ok: true, ...(await this.agyTransfer.status()) } }
  reviewAgySync(mode?: unknown, accountId?: string): Promise<Record<string, unknown>> { return this.agyTransfer.reviewSync(mode, accountId) }
  confirmAgySync(reviewId: string, confirm: boolean): Promise<Record<string, unknown>> { return this.agyTransfer.confirmSync(reviewId, confirm) }

  async list(): Promise<Record<string, unknown>> {
    const [accounts, providers] = await Promise.all([this.registry.list(), this.call('provider_list', {})])
    const rows = providers.ok !== false && Array.isArray(providers.profiles) ? providers.profiles.filter(isRecord) : []
    const listed = await Promise.all(accounts.map(async account => {
      let available = account.provider === 'gemini'
        ? rows.some(r => r.name === account.profileName && r.provider === 'gemini' && typeof r.base_url === 'string' && nativeGeminiBaseUrl(r.base_url) === 'https://generativelanguage.googleapis.com/v1beta')
        : rows.some(r => r.name === account.profileName)
      if (available && this.remote) {
        const confirmed = this.syncedAccounts.get(account.id); available = false
        if (confirmed !== undefined) try { available = confirmed === accountIdentity(await this.registry.syncPayload(account.id)) } catch {}
      }
      return { ...account, available }
    }))
    return { accounts: listed, can_sync: Boolean(this.remote), destination: this.remote?.target ?? null }
  }

  async login(kind: OAuthAccountKind, label: string, onAuthorizationUrl: (url: string) => void = () => {}, signal?: AbortSignal): Promise<Record<string, unknown>> {
    const account = await this.registry.prepare(kind, label)
    try {
      const result = await this.loginCall('provider_account.login', { account_id: account.id }, onAuthorizationUrl, signal)
      if (result.ok === false) throw new Error(typeof result.error === 'string' ? result.error : 'OAuth sign-in failed')
      const registered = (await this.registry.list()).find(r => r.id === account.id)
      if (!registered) throw new Error('Provider account sign-in did not complete')
      return { account: registered, usage: await this.registry.usage(account.id).catch(e => ({ status: 'unknown', reason: errorMessage(e) })) }
    } catch (error) {
      try { await this.registry.discard(account.id) } catch (cleanup) { throw new AggregateError([error, cleanup], 'Sign-in failed and its temporary files could not be removed') }
      throw error
    }
  }

  async createGemini(label: string, apiKey: string, model: string): Promise<Record<string, unknown>> {
    return { ok: true, account: await this.registry.createGemini(label, apiKey, model) }
  }

  private async requireRemoteAccountIsolation(): Promise<void> {
    if (!this.remote) return
    const msg = 'Provider account isolation is unavailable; update remote runtime to 0.8.35 or later before syncing or selecting accounts'
    let status: Record<string, unknown>
    try { status = await this.call('runtime.status', {}) } catch { throw new Error(msg) }
    if (status.ok === false || status.provider_account_isolation_v1_supported !== true) throw new Error(msg)
  }

  async activate(accountId: string, sessionKey: string): Promise<Record<string, unknown>> {
    const account = (await this.registry.list()).find(r => r.id === accountId)
    if (!account) throw new Error('Provider account not found')
    if (!sessionKey.trim()) throw new Error('An idle conversation is required')
    await this.requireRemoteAccountIsolation()
    if (this.remote || account.provider === 'gemini') {
      const label = account.provider === 'gemini' ? 'Gemini account' : 'Provider account'
      let listed: Record<string, unknown>
      try { listed = await this.list() } catch { throw new Error(`Could not check ${label} availability on this workspace`) }
      if (!Array.isArray(listed.accounts) || !listed.accounts.some(r => isRecord(r) && r.id === accountId && r.available === true)) {
        throw new Error(`${label} is not available on this workspace; review Sync to SSH first for a remote workspace`)
      }
      try {
        if ((await this.call('provider_select', { name: account.profileName, session_key: sessionKey })).ok === false) throw new Error('selection failed')
        return { ok: true }
      } catch { throw new Error(`Could not switch ${label}; ensure the conversation is idle and the saved profile is available`) }
    }
    return this.call('provider_select', { name: account.profileName, session_key: sessionKey })
  }

  async usage(accountId: string): Promise<unknown> {
    const account = (await this.registry.list()).find(r => r.id === accountId)
    if (!account) throw new Error('Provider account not found')
    const quota = providerAccountUsageWire(await this.registry.usage(accountId))
    if (account.provider !== 'gemini') return quota
    const pending = (this.recordedReport ??= Promise.resolve().then(() => this.call('usage.report', { refresh: false })))
    let recorded: Record<string, unknown>
    try { recorded = recordedAccountUsage(await pending, account.profileName) }
    catch { recorded = { status: 'unavailable', profile: account.profileName } }
    finally { if (this.recordedReport === pending) this.recordedReport = undefined }
    return { ...quota, recorded }
  }

  reviewSync(accountId: string): Record<string, unknown> {
    if (!this.remote) throw new Error('Open an SSH workspace to synchronize accounts')
    const id = randomUUID(), expiresAt = this.now() + 300_000
    this.review = { id, accountId, target: this.remote.target, expiresAt }
    return { review: id, account_id: accountId, destination: this.remote.target, expires_at: expiresAt }
  }

  async confirmSync(reviewId: string, confirm: boolean): Promise<Record<string, unknown>> {
    const review = this.review
    if (!this.remote || !confirm || !review || review.id !== reviewId || review.target !== this.remote.target || review.expiresAt < this.now()) {
      throw new Error('Account sync review expired; review it again')
    }
    this.review = undefined; return this.pushToRemote(review.accountId)
  }

  async relogin(accountId: string, onAuthorizationUrl: (url: string) => void = () => {}, signal?: AbortSignal): Promise<Record<string, unknown>> {
    const account = (await this.registry.list()).find(r => r.id === accountId)
    if (!account) throw new Error('Provider account not found')
    if (account.kind === 'api_key') throw new Error('Only a Claude or Codex sign-in can be renewed; edit an API key instead')
    const result = await this.loginCall('provider_account.login', { account_id: accountId }, onAuthorizationUrl, signal)
    if (result.ok === false) throw new Error(typeof result.error === 'string' ? result.error : 'OAuth sign-in failed')
    if (!this.remote) return { ok: true, synced: null }
    let held = false
    try {
      const providers = await this.call('provider_list', {})
      held = providers.ok !== false && Array.isArray(providers.profiles) && providers.profiles.some(r => isRecord(r) && r.name === account.profileName)
    } catch {}
    if (!held) return { ok: true, synced: null }
    try { await this.pushToRemote(accountId); return { ok: true, synced: this.remote.target } }
    catch (error) { return { ok: true, synced: null, sync_error: error instanceof Error ? error.message : 'Sync failed' } }
  }

  private async pushToRemote(accountId: string): Promise<Record<string, unknown>> {
    const remote = this.remote
    if (!remote) throw new Error('Open an SSH workspace to synchronize accounts')
    this.syncedAccounts.delete(accountId); await this.requireRemoteAccountIsolation()
    let stage: SyncStage = 'transfer'
    try {
      const payload = await this.registry.syncPayload(accountId), identity = accountIdentity(payload)
      const receipt = this.writer ? await this.writer(payload) : await spawnSecretWriter(remote, payload, new AbortController().signal)
      stage = 'receipt'; const profile = remoteProfileReceipt(receipt)
      stage = 'identity'; if (profile !== payload.profile.name) throw new Error('Remote credential receiver acknowledged a different profile')
      stage = 'reload'; if ((await this.call('runtime.reload', {})).ok === false) throw new Error('Remote profile reload failed')
      this.syncedAccounts.set(accountId, identity)
      return { ok: true, profile, destination: remote.target }
    } catch { throw new Error(`Provider account sync was not acknowledged (${STAGE_HINTS[stage]}); review the transfer again before retrying`) }
  }

  async remove(accountId: string): Promise<Record<string, unknown>> {
    await this.registry.remove(accountId); this.syncedAccounts.delete(accountId); return { ok: true }
  }
}
