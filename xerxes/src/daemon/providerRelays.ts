// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomBytes } from 'node:crypto'
import type { ProfileStore, ProviderProfile } from '../bridge/profiles.js'
import type { LlmClient } from '../llms/client.js'
import { DEFAULT_MAX_OUTPUT_TOKENS, isOpenAiOutputTokenProvider } from '../llms/outputTokens.js'
import { resolveProvider, type ProviderName } from '../llms/providerRegistry.js'
import { nativeSamplingDefaults } from '../llms/samplingDefaults.js'
import { resolveTurnThinking } from '../runtime/thinkingLevels.js'
import { LocalProviderEndpoint } from '../security/localProviderEndpoint.js'
import { LocalProviderRelay, LocalProviderRelayError, type LocalProviderDefaults, type LocalProviderGrant, type LocalProviderGrantView, type RelayPeer } from '../security/localProviderRelay.js'
import { providerRouteIdentity } from './agentProvider.js'
import { profileAcceptsModel } from './sessionProvider.js'

interface OwnedRelay { readonly owner: object; readonly peer: RelayPeer; readonly token: string; readonly endpoint: LocalProviderEndpoint }
interface RetiredRelay { readonly owner: object; readonly view: LocalProviderGrantView }
export type RelayClientFactory = (model: string, profile: ProviderProfile) => LlmClient

const MAX_RETIRED = 128
const SETUP_NOTES: Partial<Record<ProviderName, string>> = {
  'claude-code': 'Claude Code runs on this computer as a model only, with its own tools off, and controls output length. Request, concurrency and expiry limits still apply.',
  'openai-codex': 'Codex subscription controls output length. Explicit consent to provider-controlled output is required; request, concurrency and expiry limits still apply.',
}
const providerControlsOutput = (p: ProviderName | undefined): boolean => p === 'openai-codex' || p === 'claude-code'
const isSafeStr = (v: unknown): v is string => typeof v === 'string' && v.length <= 4096 && !/[\x00-\x1f\x7f]/.test(v)
const relayProvider = (p: ProviderProfile, model: string): ProviderName | undefined => { try { return resolveProvider(model, { provider: p.provider, base_url: p.base_url }) } catch { return undefined } }

function defaultRelayClient(model: string, profile: ProviderProfile): LlmClient {
  let inner: LlmClient | undefined
  return {
    async *stream(req, sig) {
      if (!inner) {
        const [{ createLlmClient }, { profileSessionOptions }] = await Promise.all([import('../llms/client.js'), import('../auth/profileSessionOptions.js')])
        inner = createLlmClient(model, { provider: profile.provider, api_key: profile.api_key, base_url: profile.base_url }, profileSessionOptions(profile))
      }
      yield* inner.stream(req, sig)
    },
    async close() { await inner?.close?.() },
  }
}

export class DaemonProviderRelays {
  private readonly authority = new LocalProviderRelay()
  private readonly relays = new Map<string, OwnedRelay>()
  private readonly retired = new Map<string, RetiredRelay>()
  constructor(private readonly profiles: Pick<ProfileStore, 'get' | 'list'>, private readonly client: RelayClientFactory = defaultRelayClient) {}

  inventory() {
    return this.profiles.list().filter(p => p.model.trim() !== '').map(p => {
      const provider = relayProvider(p, p.model)
      const setup = provider === undefined ? 'Correct the provider route in this local profile before sharing it.' : SETUP_NOTES[provider]
      return {
        name: p.name, provider: p.provider, model: p.model, supported: provider !== undefined,
        output_limit_mode: providerControlsOutput(provider) ? 'provider-controlled' : 'request-bound',
        credential_source: p.api_key ? 'local saved profile' : 'local provider authentication or environment',
        readiness: 'configured; not verified with a provider call', ...(setup ? { setup } : {}),
      }
    })
  }

  authorize(owner: object, params: Record<string, unknown>) {
    this.retireSettled()
    if (params.consent !== true || !isSafeStr(params.destination) || !isSafeStr(params.workspace) || !isSafeStr(params.profile) || !isSafeStr(params.model)
      || typeof params.expires_at !== 'number' || typeof params.max_requests !== 'number'
      || (params.max_output_tokens !== null && typeof params.max_output_tokens !== 'number') || typeof params.max_concurrent !== 'number') {
      throw new LocalProviderRelayError('invalid_request')
    }
    const policy: LocalProviderGrant = { profile: params.profile, model: params.model, expiresAt: params.expires_at, maxRequests: params.max_requests, maxOutputTokens: params.max_output_tokens, maxConcurrent: params.max_concurrent }
    const profile = this.profiles.get(policy.profile)
    const provider = profile && profileAcceptsModel(profile, policy.model) ? relayProvider(profile, policy.model) : undefined
    if (!profile || provider === undefined) throw new LocalProviderRelayError('route_mismatch')
    if (providerControlsOutput(provider) && policy.maxOutputTokens !== null) throw new LocalProviderRelayError('output_limit_unsupported')
    if (policy.maxOutputTokens === null && (!providerControlsOutput(provider) || params.consent_provider_controlled_output !== true)) throw new LocalProviderRelayError('invalid_request')
    const identity = providerRouteIdentity(policy.model, { provider: profile.provider, baseUrl: profile.base_url })
    const defaults = profileDefaults(profile), peer = Object.freeze({ destination: params.destination, workspace: params.workspace })
    const granted = this.authority.authorize(peer, policy, () => {
      const cur = this.profiles.get(policy.profile)
      const routeIdentity = cur && profileAcceptsModel(cur, policy.model) ? providerRouteIdentity(policy.model, { provider: cur.provider, baseUrl: cur.base_url }) : ''
      if (!cur || routeIdentity !== identity) throw new LocalProviderRelayError('route_changed')
      return { routeIdentity, defaults, client: this.client(policy.model, cur) }
    }, identity)
    const id = randomBytes(16).toString('hex')
    this.relays.set(id, { owner, peer, token: granted.token, endpoint: new LocalProviderEndpoint(this.authority, peer, granted.token) })
    return { id, ...granted.view }
  }

  async next(owner: object, id: unknown, frame: unknown) {
    this.retireSettled()
    const ret = this.retiredFor(owner, id)
    if (ret) return { error: ret.view.status === 'expired' ? 'grant_expired' : 'grant_revoked' }
    try { return await this.owned(owner, id).endpoint.handle(frame) } finally { this.retireSettled() }
  }

  status(owner: object, id: unknown) {
    this.retireSettled()
    const ret = this.retiredFor(owner, id)
    if (ret) return { ...ret.view }
    const r = this.owned(owner, id); return this.authority.inspect(r.peer, r.token)
  }

  hasLiveGrants(): boolean {
    this.retireSettled()
    return [...this.relays.values()].some(r => { const v = this.authority.inspect(r.peer, r.token); return v.status === 'active' || v.activeRequests > 0 })
  }

  revoke(owner: object, id: unknown): void {
    this.retireSettled()
    if (this.retiredFor(owner, id)) return
    const r = this.owned(owner, id)
    this.authority.revoke(r.peer, r.token); r.endpoint.close('grant_revoked'); this.retireSettled()
  }

  disconnect(owner: object): void {
    for (const [id, r] of this.relays) if (r.owner === owner) { r.endpoint.close(); this.authority.release(r.peer, r.token); this.relays.delete(id) }
    for (const [id, r] of this.retired) if (r.owner === owner) this.retired.delete(id)
  }

  close(): void { for (const r of this.relays.values()) r.endpoint.close(); this.relays.clear(); this.retired.clear(); this.authority.close() }

  private retiredFor(owner: object, id: unknown): RetiredRelay | undefined {
    const r = typeof id === 'string' ? this.retired.get(id) : undefined
    if (r && r.owner !== owner) throw new LocalProviderRelayError('grant_unavailable')
    return r
  }

  private retireSettled(): void {
    for (const [id, r] of this.relays) {
      const view = this.authority.inspect(r.peer, r.token)
      if ((view.status !== 'revoked' && view.status !== 'expired') || view.activeRequests > 0) continue
      r.endpoint.close(view.status === 'expired' ? 'grant_expired' : 'grant_revoked')
      this.authority.release(r.peer, r.token); this.relays.delete(id)
      this.retired.set(id, { owner: r.owner, view: Object.freeze({ ...view }) })
      while (this.retired.size > MAX_RETIRED) this.retired.delete(this.retired.keys().next().value!)
    }
  }

  private owned(owner: object, id: unknown): OwnedRelay {
    const r = typeof id === 'string' ? this.relays.get(id) : undefined
    if (!r || r.owner !== owner) throw new LocalProviderRelayError('grant_unavailable')
    return r
  }
}

function profileDefaults(profile: ProviderProfile): LocalProviderDefaults {
  const s = profile.sampling
  const num = (k: string, min: number, max = Infinity, int = false): number | undefined => {
    const v = s[k]
    if (v === undefined) return undefined
    if (typeof v !== 'number' || !Number.isFinite(v) || v < min || v > max || (int && !Number.isSafeInteger(v))) throw new LocalProviderRelayError('invalid_request')
    return v
  }
  const budgetTokens = num('thinking_budget', 1, Infinity, true), openAi = isOpenAiOutputTokenProvider(relayProvider(profile, profile.model) ?? '')
  const maxTokens = openAi && s.max_tokens === -1 ? undefined : num('max_tokens', 1, Infinity, true) ?? (openAi ? DEFAULT_MAX_OUTPUT_TOKENS : undefined)
  const topP = num('top_p', 0, 1), native = nativeSamplingDefaults(profile.model || undefined, { provider: profile.provider, baseUrl: profile.base_url })
  const temperature = num('temperature', 0, 2) ?? native.temperature, topK = num('top_k', 0, Infinity, true) ?? native.top_k
  const thinking = resolveTurnThinking({ prompt: '', ultraMode: false, defaults: {
    ...(typeof s.thinking === 'boolean' ? { enabled: s.thinking } : {}), ...(budgetTokens === undefined ? {} : { budgetTokens }),
    ...(typeof s.reasoning_effort === 'string' ? { effort: s.reasoning_effort } : {}),
  } })
  return Object.freeze({
    ...(maxTokens === undefined ? {} : { maxTokens }), ...(temperature === undefined ? {} : { temperature }),
    ...(topK === undefined ? {} : { topK }), ...(topP === undefined ? {} : { topP }),
    ...(typeof s.service_tier === 'string' && ['auto', 'default', 'flex', 'priority'].includes(s.service_tier) ? { serviceTier: s.service_tier } : {}),
    ...(thinking ? { thinking: Object.freeze({ ...(thinking.budgetTokens === undefined ? {} : { budgetTokens: thinking.budgetTokens }), effort: thinking.effort }) } : {}),
  })
}
