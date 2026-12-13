// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomUUID } from 'node:crypto'

import { errorMessage, isRecord } from '../../core/parse.js'
import { shareableLocalProfiles, type ShareableLocalProfile } from '../../protocol/shareableLocalProfiles.js'
import { createLocalProviderBroker, requestLocalProviderBroker, type LocalProviderBroker } from '../../ui/lib/localProviderBroker.js'

type Rpc = (method: string, params: Record<string, unknown>) => Promise<Record<string, unknown>>
interface Review { id: string; sessionKey: string; profiles: readonly ShareableLocalProfile[] }
interface Access { brokers: LocalProviderBroker[]; bindings: string[]; expiresAt: number; profiles: string[] }
export interface RelayActivity {
  readonly requests: number; readonly inFlight: number; readonly profile?: string
  readonly model?: string; readonly lastAt?: number; readonly lastError?: string
}
interface ActivityState { requests: number; inFlight: Set<string>; profile?: string; model?: string; lastAt?: number; lastError?: string }
export type FollowResult = { readonly status: 'bound' } | { readonly status: 'skipped' | 'failed'; readonly reason: string }

const SIGN_IN_CREDENTIAL = 'local provider authentication or environment'
const RENEW_BEFORE_MS = 10 * 60_000, FOLLOW_MINUTES = 480, MAX_ACTIVITY = 128
const RESTORE_BACKOFF_MS = [1_000, 2_000, 4_000, 8_000, 15_000]
const rec = (v: unknown): Record<string, unknown> => (isRecord(v) ? v : {})
const capMap = <K, V>(m: Map<K, V>, max: number) => { while (m.size > max) m.delete(m.keys().next().value!) }
const capSet = <T>(s: Set<T>, max: number) => { while (s.size > max) s.delete(s.values().next().value!) }
const savedRoute = (s: Record<string, unknown>): { profile: string; model: string } | undefined => { const r = rec(s.local_provider_route); return typeof r.profile === 'string' && typeof r.model === 'string' ? { profile: r.profile, model: r.model } : undefined }
const working = (s: Record<string, unknown>): boolean => s.status !== 'idle' || Boolean(s.active_turn_id) || (Array.isArray(s.subagent_snapshots) && s.subagent_snapshots.some(r => ['working', 'running', 'starting', 'waiting'].includes(String(rec(r).status))))
const isExternalAcp = (s: Record<string, unknown>): boolean => {
  const a = rec(s.acp_binding), sv = rec(s.saved_acp_binding), hasId = (x: Record<string, unknown>) => typeof x.agent_id === 'string' && x.agent_id !== '' && x.transport !== 'native'
  return (a.connected === true && a.transport !== 'native') || hasId(a) || hasId(sv)
}

/** Main-process authority for local-provider relaying to an SSH workspace. */
export class DesktopProviderForwarding {
  private readonly routes = new Map<string, LocalProviderBroker>(); private readonly sessions = new Map<string, Access>()
  private readonly bindingOwners = new Map<string, { sessionKey: string; profile: string }>(); private readonly revoked = new Set<string>()
  private readonly activity = new Map<string, ActivityState>(); private readonly chosen = new Map<string, string>()
  private readonly hostOwn = new Map<string, { profile: string; model: string }>(); private readonly pinnedLocal = new Set<string>()
  private review: Review | undefined; private lifetime = new AbortController(); private generation = 0
  private busy = false; private following: Promise<FollowResult> | undefined; private restoreTimer: ReturnType<typeof setTimeout> | undefined
  private restoreAttempt = 0; private restoreFailure: string | undefined; private followAgain = false
  private renewal: ReturnType<typeof setTimeout> | undefined; private changed: (() => void) | undefined

  constructor(
    private readonly local: Rpc, private readonly remote: Rpc, private readonly destination: string,
    private readonly workspace: string, private readonly preferred?: () => Promise<string | undefined>,
  ) {}

  async inspect() {
    const res = await this.remote('session.status', { history_limit: 0 }), s = rec(res.session)
    if (res.provider_binding_session_guard_supported !== true) throw new Error('Update the SSH runtime when idle to enable local provider access, then reconnect.')
    if (res.ok !== true || typeof s.key !== 'string' || s.cwd !== this.workspace) throw new Error('Open the SSH conversation before choosing its provider source.')
    const profiles = shareableLocalProfiles(await this.local('provider.relay.inventory', {}))
    const review = (this.review = { id: randomUUID(), sessionKey: s.key, profiles }), access = this.sessions.get(s.key), route = savedRoute(s)
    return {
      ok: true, review: review.id, destination: this.destination, workspace: this.workspace, sessionKey: s.key,
      profiles, running: working(s) || res.provider_binding_busy === true, externalAcp: isExternalAcp(s),
      remoteProfile: s.profile_name, model: s.model, turns: typeof s.turn_count === 'number' ? s.turn_count : undefined,
      source: s.local_provider_label ? (access && Date.now() < access.expiresAt && res.provider_binding_lost !== true ? 'local' : 'local-unavailable') : 'remote',
      expiresAt: access?.expiresAt, sharedProfiles: access?.profiles ?? [], ...(route ? { savedRoute: route } : {}),
    }
  }

  async authorize(params: Record<string, unknown>) {
    if (this.busy) throw new Error('Provider setup is already in progress.')
    const review = this.review
    if (!review || params.review !== review.id || params.consent !== true) throw new Error('Review this conversation’s provider source again before sharing.')
    const names = params.profiles
    if (!Array.isArray(names) || !names.length || names.length > 32 || new Set(names).size !== names.length || !names.includes(params.profile)) throw new Error('Choose a primary profile and up to 32 local profiles.')
    const profiles = [params.profile, ...names.filter(n => n !== params.profile)].map(n => review.profiles.find(p => p.name === n))
    if (profiles.some(p => !p?.supported)) throw new Error('A selected provider cannot be forwarded. Review its setup guidance.')
    if (profiles.some(p => p!.providerControlledOutput) && params.providerControlledOutput !== true) throw new Error('Acknowledge provider-controlled output for the selected subscription providers.')
    const minutes = params.minutes
    if (!Number.isSafeInteger(minutes) || (minutes as number) < 1 || (minutes as number) > 480) throw new Error('Choose an access duration from 1 to 480 minutes.')
    this.busy = true; this.review = undefined
    const signal = this.lifetime.signal, brokers: LocalProviderBroker[] = []
    try {
      const status = await this.remote('session.status', { history_limit: 0 }), current = rec(status.session)
      const restoring = params.restore === true && status.provider_binding_lost === true
      if (current.key !== review.sessionKey || current.cwd !== this.workspace || (!restoring && (working(current) || status.provider_binding_busy === true))) throw new Error('The conversation changed or is working. Review setup when it is idle.')
      if (!this.sessions.has(review.sessionKey) && this.sessions.size >= 128) throw new Error('This window already shares providers with 128 tasks. Revoke unused access first.')
      const fresh = shareableLocalProfiles(await this.local('provider.relay.inventory', {}))
      if (profiles.some(p => !fresh.some(v => JSON.stringify(v) === JSON.stringify(p)))) throw new Error('Local provider configuration changed. Review it again.')
      const restoreModel = restoring && typeof params.restoreModel === 'string' && params.restoreModel.trim() ? params.restoreModel.trim() : undefined
      const modelOf = (p: ShareableLocalProfile, i: number) => (i === 0 && restoreModel ? restoreModel : p.model)
      const expiresAt = Date.now() + (minutes as number) * 60_000
      for (const [i, p] of profiles.entries()) {
        signal.throwIfAborted()
        brokers.push(await createLocalProviderBroker(this.local, {
          consent: true, destination: this.destination, workspace: this.workspace, profile: p!.name, model: modelOf(p!, i),
          expires_at: expiresAt, max_requests: 10_000, max_concurrent: 16, max_output_tokens: p!.providerControlledOutput ? null : 32_768,
          ...(p!.providerControlledOutput ? { consent_provider_controlled_output: true } : {}),
        }, signal))
      }
      signal.throwIfAborted()
      const choices = profiles.map((p, i) => ({ source: 'local workstation (this desktop window)', profile: p!.name, model: modelOf(p!, i), ...(brokers[i]!.capabilities ? { capabilities: brokers[i]!.capabilities } : {}) }))
      const bound = await this.remote('provider.remote.bind', { consent: true, restorable: true, session_key: review.sessionKey, ...choices[0], ...(choices.length > 1 ? { alternatives: choices.slice(1) } : {}) })
      const marker = rec(bound.binding), markers = [marker, ...(Array.isArray(marker.alternatives) ? marker.alternatives.map(rec) : [])]
      if (bound.ok !== true || markers.length !== choices.length || markers.some((v, i) => v.workspace !== this.workspace || v.profile !== choices[i]!.profile || v.model !== choices[i]!.model || typeof v.binding !== 'string' || !/^[a-f0-9]{32}$/.test(v.binding))) {
        throw new Error('The remote runtime could not bind local providers. Update it when idle, then review setup again.')
      }
      signal.throwIfAborted()
      const prev = this.sessions.get(review.sessionKey), bindings = markers.map(v => String(v.binding)), bindingSet = new Set(bindings)
      bindings.forEach((b, i) => { this.routes.set(b, brokers[i]!); this.bindingOwners.set(b, { sessionKey: review.sessionKey, profile: profiles[i]!.name }) })
      this.sessions.set(review.sessionKey, { brokers, bindings, expiresAt, profiles: profiles.map(p => p!.name) }); this.changed?.()
      if (prev) {
        for (const b of prev.bindings) if (!bindingSet.has(b)) { this.routes.delete(b); this.bindingOwners.delete(b) }
        await Promise.all(prev.brokers.map(b => b.close().catch(() => undefined)))
      }
      return { ok: true }
    } catch (error) { await Promise.all(brokers.map(b => b.close())); throw error } finally { this.busy = false }
  }

  follow(): Promise<FollowResult> {
    if (this.following) { this.followAgain = true; return this.following }
    const gen = this.generation
    return (this.following = this.followOnce().then(result => {
      if (gen !== this.generation) return result
      clearTimeout(this.restoreTimer)
      if (result.status === 'failed') {
        this.restoreFailure = result.reason
        this.restoreTimer = setTimeout(() => { void this.follow() }, RESTORE_BACKOFF_MS[Math.min(this.restoreAttempt++, RESTORE_BACKOFF_MS.length - 1)]!); this.restoreTimer.unref?.()
      } else { this.restoreAttempt = 0; this.restoreFailure = undefined }
      this.changed?.(); return result
    }).finally(() => {
      this.following = undefined
      if (this.followAgain && gen === this.generation) { this.followAgain = false; void this.follow() }
      else if (gen !== this.generation) this.followAgain = false
    }))
  }

  private async followOnce(): Promise<FollowResult> {
    if (!this.preferred) return { status: 'skipped', reason: 'automatic provider access is off' }
    try {
      const review = await this.inspect()
      if (review.externalAcp) return { status: 'skipped', reason: 'this conversation uses an external ACP runtime on the host' }
      if (review.source !== 'remote' && !review.running && !this.pinnedLocal.has(review.sessionKey)) {
        const sr = review.savedRoute, name = sr?.profile ?? this.chosen.get(review.sessionKey) ?? await this.preferred()
        const model = sr && sr.profile === name ? sr.model : (review.profiles.find(p => p.name === name)?.model ?? '')
        if (name && await this.useHostSignIn(review.sessionKey, { name, model }, true)) {
          this.chosen.delete(review.sessionKey); await this.revokeSession(review.sessionKey)
          return { status: 'skipped', reason: `the host has its own ${name} sign-in` }
        }
      }
      if (review.source === 'local' && (review.expiresAt ?? 0) - Date.now() > RENEW_BEFORE_MS) { this.scheduleRenewal(review.expiresAt!); return { status: 'skipped', reason: 'already following' } }
      const followsHere = review.source !== 'remote'
      let primary: ShareableLocalProfile | undefined
      if (followsHere) {
        const chosen = review.savedRoute?.profile ?? this.chosen.get(review.sessionKey) ?? await this.preferred()
        primary = review.profiles.find(p => p.name === chosen && p.supported)
        if (!primary) return { status: 'skipped', reason: 'the profile this conversation used is no longer shareable from this computer' }
      } else {
        if (review.turns !== 0) return { status: 'skipped', reason: "this conversation uses the host's providers" }
        const name = await this.preferred()
        primary = review.profiles.find(p => p.name === name)
        if (!primary?.supported || primary.credentialSource !== SIGN_IN_CREDENTIAL) return { status: 'skipped', reason: "this computer's active profile is copied to the host" }
      }
      const restore = followsHere && review.running
      if (review.running && !restore) return { status: 'skipped', reason: 'the conversation is working' }
      if (!followsHere && await this.useHostSignIn(review.sessionKey, primary)) return { status: 'skipped', reason: `the host has its own ${primary.name} sign-in` }
      await this.bindPrimary(review, primary, restore, restore && review.savedRoute?.profile === primary.name ? review.savedRoute.model : undefined)
      return { status: 'bound' }
    } catch (error) { return { status: 'failed', reason: errorMessage(error) } }
  }
  async useLocal(name: unknown): Promise<{ ok: true }> {
    if (typeof name !== 'string' || !name) throw new Error('Choose a provider profile to run on this computer.')
    const review = await this.inspect()
    if (review.externalAcp) throw new Error('External ACP conversations run directly on the host and cannot use local Mac provider relaying.')
    const primary = review.profiles.find(p => p.name === name)
    if (!primary) {
      const inv = rec(await this.local('provider.relay.inventory', {}))
      const row = (Array.isArray(inv.profiles) ? inv.profiles : []).map(rec).find(c => c.name === name)
      if (row && !(typeof row.model === 'string' && row.model.trim())) throw new Error(`The ${name} profile on this computer has no model chosen yet. Pick a model in Models & Providers, then choose Use via Mac again.`)
      throw new Error(`This computer has no ${name} profile to share. Set it up in a local workspace's Models & Providers settings.`)
    }
    if (!primary.supported) throw new Error(primary.setup || `${name} cannot run through this computer.`)
    if (review.running) throw new Error('This task or its agents are working. Wait until they finish before changing its provider.')
    await this.bindPrimary(review, primary); this.pinnedLocal.add(review.sessionKey); capSet(this.pinnedLocal, MAX_ACTIVITY); return { ok: true }
  }
  async useHost(name: unknown): Promise<{ ok: true }> {
    if (typeof name !== 'string' || !name) throw new Error('Choose a provider profile to run on the host.')
    const review = await this.inspect()
    if (review.running) throw new Error('This task or its agents are working. Wait until they finish before changing its provider.')
    const model = (review.savedRoute?.profile === name ? review.savedRoute.model : undefined) ?? review.profiles.find(p => p.name === name)?.model ?? ''
    if (!(await this.useHostSignIn(review.sessionKey, { name, model }, review.source !== 'remote'))) throw new Error(`The host has no working ${name} sign-in, or its runtime is too old to switch. Sign in on the host or update its runtime, then try again.`)
    this.pinnedLocal.delete(review.sessionKey); this.chosen.delete(review.sessionKey); await this.revokeSession(review.sessionKey); return { ok: true }
  }
  private async useHostSignIn(sessionKey: string, primary: { readonly name: string; readonly model: string }, fromRelay = false): Promise<boolean> {
    let listed: Record<string, unknown>
    try { listed = await this.remote('provider_list', { with_readiness: true }) } catch { return false }
    if (listed.ok !== true || listed.readiness_supported !== true || !Array.isArray(listed.profiles)) return false
    const profiles = listed.profiles.map(rec)
    let row = profiles.find(v => v.name === primary.name && v.signs_in === true && v.ready === true)
    if (!row) {
      const sameName = profiles.find(v => v.name === primary.name)
      const inferred = (typeof sameName?.provider === 'string' && sameName.provider.trim().toLowerCase()) || (primary.name === 'codex' || primary.name.startsWith('codex-') ? 'openai-codex' : '') || (primary.name === 'claude-code' || primary.name.startsWith('claude-') ? 'claude-code' : '')
      if (inferred) {
        const cands = profiles.filter(v => typeof v.provider === 'string' && v.provider.trim().toLowerCase() === inferred && v.signs_in === true && v.ready === true)
        row = cands.find(v => v.active === true) ?? cands[0]
      }
    }
    const model = row && typeof row.name === 'string' && row.name ? (primary.model || (typeof row.model === 'string' ? row.model : '')) : ''
    if (!row || !model) return false
    try {
      const set = await this.remote('set_model', { model, provider_profile: row.name, session_key: sessionKey, ...(fromRelay ? { host_credentials: true } : {}) })
      if (set.ok !== true || (fromRelay && set.host_credentials !== true)) return false
    } catch { return false }
    this.hostOwn.set(sessionKey, { profile: String(row.name), model }); capMap(this.hostOwn, MAX_ACTIVITY); this.changed?.(); return true
  }
  private async bindPrimary(review: Awaited<ReturnType<DesktopProviderForwarding['inspect']>>, primary: ShareableLocalProfile, restore = false, restoreModel?: string): Promise<void> {
    this.hostOwn.delete(review.sessionKey)
    const profiles = [primary, ...review.profiles.filter(p => p.supported && p.name !== primary.name)].slice(0, 32)
    await this.authorize({ consent: true, restore, ...(restoreModel ? { restoreModel } : {}), review: review.review, profiles: profiles.map(p => p.name), profile: primary.name, minutes: FOLLOW_MINUTES, providerControlledOutput: profiles.some(p => p.providerControlledOutput) })
    this.chosen.set(review.sessionKey, primary.name); capMap(this.chosen, MAX_ACTIVITY); this.scheduleRenewal(Date.now() + FOLLOW_MINUTES * 60_000)
  }
  private scheduleRenewal(expiresAt: number) { clearTimeout(this.renewal); this.renewal = setTimeout(() => { void this.follow() }, Math.max(1000, expiresAt - Date.now() - RENEW_BEFORE_MS + 1000)); this.renewal.unref?.() }
  relay(binding: string, frame: Readonly<Record<string, unknown>>, signal: AbortSignal): Promise<unknown> {
    const broker = this.routes.get(binding)
    if (!broker) return Promise.resolve({ error: this.revoked.has(binding) ? 'grant_revoked' : 'grant_unavailable' })
    const owner = this.bindingOwners.get(binding), id = typeof frame.id === 'string' ? frame.id : ''
    const state = owner ? this.activityOf(owner.sessionKey) : undefined
    if (state && frame.op === 'next' && isRecord(frame.request)) {
      state.requests += 1; state.inFlight.add(id); state.lastAt = Date.now(); state.profile = owner!.profile
      if (typeof frame.request.model === 'string') state.model = frame.request.model
      this.changed?.()
    }
    const settle = (err?: string) => { if (!state || !state.inFlight.delete(id)) return; if (err) state.lastError = err; this.changed?.() }
    if (frame.op === 'cancel') settle()
    return requestLocalProviderBroker(broker.path, frame, signal).then(reply => {
      const v = rec(reply); if (typeof v.error === 'string') settle(v.error); else if (v.done === true) settle(); return reply
    }, err => { settle(errorMessage(err)); throw err })
  }
  onChange(listener: () => void): void { this.changed = listener }
  hasActiveGrants(): boolean { return this.sessions.size > 0 }
  activityFor(sessionKey: string): RelayActivity & { readonly live: boolean; readonly expiresAt?: number; readonly profiles: readonly string[] } {
    const s = this.activity.get(sessionKey), a = this.sessions.get(sessionKey), profile = s?.profile ?? a?.profiles[0]
    return {
      live: Boolean(a && Date.now() < a.expiresAt), profiles: a?.profiles ?? [], ...(a ? { expiresAt: a.expiresAt } : {}),
      requests: s?.requests ?? 0, inFlight: s?.inFlight.size ?? 0, ...(profile ? { profile } : {}),
      ...(s?.model ? { model: s.model } : {}), ...(s?.lastAt ? { lastAt: s.lastAt } : {}), ...(s?.lastError ? { lastError: s.lastError } : {}),
    }
  }
  async current() {
    const res = await this.remote('session.status', { history_limit: 0 }), session = rec(res.session)
    if (res.ok !== true || typeof session.key !== 'string') return { ok: true, bound: false }
    if (isExternalAcp(session)) return { ok: true, bound: false, sessionKey: session.key, destination: this.destination }
    const bound = typeof session.local_provider_label === 'string' && session.local_provider_label !== ''
    const activity = this.activityFor(session.key), route = savedRoute(session), host = this.hostOwn.get(session.key), remoteProfile = typeof session.profile_name === 'string' ? session.profile_name : ''
    if (!bound && host) {
      if (!remoteProfile || remoteProfile === host.profile) return { ok: true, bound: false, sessionKey: session.key, destination: this.destination, onHost: host }
      this.hostOwn.delete(session.key)
    }
    return {
      ok: true, bound, sessionKey: session.key, destination: this.destination, ...activity,
      ...(!activity.profile && route ? { profile: route.profile, model: route.model } : {}),
      ...(bound && !activity.live ? { reconnecting: true, ...(this.restoreFailure ? { lastFailure: this.restoreFailure } : {}) } : {}),
    }
  }
  private activityOf(k: string): ActivityState { let s = this.activity.get(k); if (!s) { s = { requests: 0, inFlight: new Set() }; this.activity.set(k, s); capMap(this.activity, MAX_ACTIVITY) }; return s }
  async revoke(sessionKey: unknown) {
    if (typeof sessionKey !== 'string') throw new Error('Choose a conversation before revoking access.')
    for (const b of this.sessions.get(sessionKey)?.bindings ?? []) this.revoked.add(b)
    capSet(this.revoked, 1024); await this.revokeSession(sessionKey); return { ok: true }
  }
  private async revokeSession(key: string) {
    const access = this.sessions.get(key); if (!access) return
    this.sessions.delete(key)
    for (const b of access.bindings) { this.routes.delete(b); this.bindingOwners.delete(b) }
    this.activity.get(key)?.inFlight.clear(); this.changed?.(); await Promise.all(access.brokers.map(b => b.close()))
  }
  async disconnect() {
    this.generation += 1; this.followAgain = false; clearTimeout(this.restoreTimer); this.restoreTimer = undefined
    clearTimeout(this.renewal); this.renewal = undefined; this.review = undefined; this.lifetime.abort(); this.lifetime = new AbortController()
    await Promise.all([...this.sessions.keys()].map(k => this.revokeSession(k)))
  }
}
