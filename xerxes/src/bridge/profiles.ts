// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomUUID } from 'node:crypto'
import { chmodSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'

import { ValidationError } from '../core/errors.js'
import { xerxesHome } from '../daemon/paths.js'
import type { DataTrust } from '../security/boundaryTypes.js'
import { modelsDev, reportedModelCapability, type LiveCost, type LiveReasoning } from '../llms/modelsDev.js'
import { modelCard } from '../llms/modelCards.js'

export const CLAUDE_CODE_PROFILE_NAME = 'claude-code'
/**
 * The built-in Claude Code profile's id before it was renamed. Saved
 * sessions, `profiles.json`, and muscle memory (`/provider cc`) still carry
 * it, so it resolves to the current id everywhere a profile is named.
 */
export const LEGACY_CLAUDE_CODE_PROFILE_NAME = 'cc'

/** The stored id a profile name refers to: the renamed built-in, or the name itself. */
export function canonicalProfileName(name: string): string {
  const clean = name.trim()
  return clean === LEGACY_CLAUDE_CODE_PROFILE_NAME ? CLAUDE_CODE_PROFILE_NAME : clean
}

/** Friendly display names; legacy saved ids stay unchanged. */
export function profileLabel(name: string): string {
  if (canonicalProfileName(name) === CLAUDE_CODE_PROFILE_NAME) return 'Claude Code'
  return name === 'bonsai-local' ? 'local-model' : name
}

export const CODEX_PROFILE_NAME = 'codex'
export const CODEX_PROFILE_BASE_URL = 'https://chatgpt.com/backend-api/codex'

export const SAMPLING_PARAMS = new Set([
  'temperature', 'top_p', 'top_k', 'max_tokens', 'frequency_penalty', 'presence_penalty', 'repetition_penalty', 'min_p',
  'thinking', 'reasoning_effort', 'thinking_budget', 'service_tier',
])

export interface ProviderModelCapabilities {
  /** Provider-reported context window. */
  readonly context_limit?: number
  /** Provider-reported maximum output tokens. */
  readonly max_output_tokens?: number
  /** The provider's own name for the model. */
  readonly display_name?: string
  /** How the provider says the model reasons (see `LiveReasoning`). */
  readonly reasoning?: {
    readonly supported: boolean
    readonly can_disable: boolean
    readonly efforts: readonly string[]
    readonly default_effort?: string
  }
  /** Provider-published prices, USD per million tokens. */
  readonly cost?: { readonly input?: number; readonly output?: number; readonly cache_read?: number; readonly cache_write?: number }
}

export interface ProviderModelOverride {
  readonly context_limit?: number
  readonly max_output_tokens?: number
}

export interface ModelCapabilityUpdates {
  /** null clears the user override and reveals provider/catalog metadata. */
  readonly contextLimit?: number | null
  /** null clears the user override and reveals provider/catalog metadata. */
  readonly maxOutputTokens?: number | null
}

export type ModelCapabilitySource = 'catalog' | 'override' | 'provider' | 'unknown'

export interface ResolvedModelCapabilities {
  readonly contextLimit?: number
  readonly contextSource: ModelCapabilitySource
  readonly maxOutputTokens?: number
  readonly outputSource: ModelCapabilitySource
}

export interface ProviderProfile {
  readonly api_key: string
  readonly base_url: string
  readonly model: string
  /** Live provider metadata cached by exact model id; never filled from static tables. */
  readonly model_capabilities?: Record<string, ProviderModelCapabilities>
  /** User-edited model capacities, kept separate from discovered metadata. */
  readonly model_overrides?: Record<string, ProviderModelOverride>
  readonly name: string
  readonly provider: string
  readonly sampling: Record<string, unknown>
  /**
   * Where this profile may send data. Unset means derived from base_url
   * (`deriveDataTrust` in security/dataBoundary.ts): loopback or a unix
   * socket is local, anything else cloud.
   */
  readonly data_trust?: DataTrust
  /** Prompt profile for turns on this profile; wins over runtime.prompt_profile. */
  readonly prompt_profile?: ProfilePromptProfile
  /** A dedicated API-key account must never borrow an ambient credential. */
  readonly isolated_auth?: boolean
  /** Isolated OAuth account id; credentials live under provider-accounts/<id>. */
  readonly oauth_account_id?: string
  /** Route OpenAI-compatible requests to `/responses` instead of `/chat/completions`. */
  readonly responses_api?: boolean
}

export type ProfilePromptProfile = 'lean' | 'full'

const DATA_TRUSTS: readonly DataTrust[] = ['local', 'cloud']
const PROMPT_PROFILES: readonly ProfilePromptProfile[] = ['lean', 'full']

interface ProfilesDocument {
  active: string | null
  profiles: Record<string, ProviderProfile>
}

export interface SaveProfileInput {
  readonly apiKey: string
  readonly baseUrl: string
  readonly model: string
  readonly name: string
  readonly provider?: string
  readonly sampling?: Record<string, unknown>
  readonly setActive?: boolean
  /** Explicit data trust; kept from the saved profile only while its connection is unchanged. */
  readonly dataTrust?: DataTrust
  /** Prompt profile; kept from the saved profile when omitted. */
  readonly promptProfile?: ProfilePromptProfile
  /** Bind authentication to this profile rather than provider environment variables. */
  readonly isolatedAuth?: boolean
  /** Link this profile to an isolated OAuth account. */
  readonly oauthAccountId?: string
  /** Route OpenAI-compatible requests to `/responses` instead of `/chat/completions`. */
  readonly responsesApi?: boolean
}

/** Compatibility store for `$XERXES_HOME/profiles.json`. */
export class ProfileStore {
  readonly filePath: string

  constructor(filePath = join(xerxesHome(), 'profiles.json')) {
    this.filePath = filePath
  }

  list(): Array<ProviderProfile & { readonly active: boolean }> {
    const document = this.load()
    const profiles = this.merged(document)
    const active = this.activeName(document, profiles)
    return Object.entries(profiles).map(([name, profile]) => ({ ...profile, active: name === active }))
  }

  active(): ProviderProfile | undefined {
    const document = this.load()
    const profiles = this.merged(document)
    return profiles[this.activeName(document, profiles)]
  }

  /**
   * The profile this store's owner explicitly chose, if it still exists.
   * Undefined means nothing was ever chosen and active() is only the built-in
   * fallback — on an SSH host that fallback usually has no models.
   */
  chosenActive(): string | undefined {
    const document = this.load()
    return document.active && Object.hasOwn(this.merged(document), document.active) ? document.active : undefined
  }

  /** Resolve one exact profile without changing the process-wide active selection. */
  get(name: string): ProviderProfile | undefined {
    const exact = name.trim()
    if (!exact) {
      return undefined
    }
    const profiles = this.merged(this.load())
    if (Object.hasOwn(profiles, exact)) return profiles[exact]
    const clean = canonicalProfileName(exact)
    return Object.hasOwn(profiles, clean) ? profiles[clean] : undefined
  }

  save(input: SaveProfileInput): ProviderProfile {
    input = { ...input, name: canonicalProfileName(input.name) }
    const document = this.load()
    const existing = Object.hasOwn(document.profiles, input.name) ? document.profiles[input.name] : undefined
    const baseUrl = input.baseUrl.replace(/\/+$/, '')
    const provider = input.provider?.trim().toLowerCase().replace('claude_code', 'claude-code') || guessProvider(baseUrl)
    const sameConnection = existing !== undefined
      && existing.base_url === baseUrl
      && existing.provider === provider
    if (input.dataTrust !== undefined && !DATA_TRUSTS.includes(input.dataTrust)) {
      throw new ValidationError('data_trust', 'must be local or cloud', input.dataTrust)
    }
    if (input.promptProfile !== undefined && !PROMPT_PROFILES.includes(input.promptProfile)) {
      throw new ValidationError('prompt_profile', 'must be lean or full', input.promptProfile)
    }
    // An explicit trust describes one endpoint: a profile moved to another URL
    // must not keep a stale `local` label.
    const dataTrust = input.dataTrust ?? (sameConnection ? existing.data_trust : undefined)
    const promptProfile = input.promptProfile ?? existing?.prompt_profile
    const oauthAccountId = input.oauthAccountId ?? (sameConnection ? existing.oauth_account_id : undefined)
    const responsesApi = input.responsesApi ?? (sameConnection ? existing.responses_api : undefined)
    const profile: ProviderProfile = {
      name: input.name,
      base_url: baseUrl,
      api_key: input.apiKey,
      model: input.model,
      model_capabilities: sameConnection ? existing.model_capabilities ?? {} : {},
      model_overrides: sameConnection ? existing.model_overrides ?? {} : {},
      provider,
      sampling: input.sampling ?? existing?.sampling ?? {},
      ...(dataTrust === undefined ? {} : { data_trust: dataTrust }),
      ...(promptProfile === undefined ? {} : { prompt_profile: promptProfile }),
      ...(input.isolatedAuth ?? existing?.isolated_auth ? { isolated_auth: true } : {}),
      ...(oauthAccountId === undefined ? {} : { oauth_account_id: oauthAccountId }),
      ...(responsesApi === undefined ? {} : { responses_api: responsesApi }),
    }
    document.profiles[input.name] = profile
    if (input.setActive ?? true) {
      document.active = input.name
    }
    this.write(document)
    return profile
  }

  updateSampling(name: string, updates: Record<string, unknown>): ProviderProfile | undefined {
    name = canonicalProfileName(name)
    const document = this.load()
    const profile = this.ensureWritable(document, name)
    if (!profile) {
      return undefined
    }
    const sampling = { ...profile.sampling }
    for (const [key, value] of Object.entries(updates)) {
      if (!SAMPLING_PARAMS.has(key)) {
        continue
      }
      if (value === null || value === undefined) {
        delete sampling[key]
      } else {
        sampling[key] = value
      }
    }
    const updated = { ...profile, sampling }
    document.profiles[name] = updated
    this.write(document)
    return updated
  }

  updateActiveModel(model: string): ProviderProfile | undefined {
    const document = this.load()
    const active = this.activeName(document, this.merged(document))
    const profile = this.ensureWritable(document, active)
    if (!profile) {
      return undefined
    }
    const updated = { ...profile, model }
    document.profiles[active] = updated
    this.write(document)
    return updated
  }

  /** Replace provider metadata while preserving separately stored user overrides. */
  replaceModelCapabilities(
    name: string,
    capabilities: Readonly<Record<string, ProviderModelCapabilities>>,
  ): ProviderProfile | undefined {
    name = canonicalProfileName(name)
    const document = this.load()
    const profile = this.ensureWritable(document, name)
    if (!profile) return undefined
    const modelCapabilities: Record<string, ProviderModelCapabilities> = Object.create(null)
    for (const [model, value] of Object.entries(capabilities)) {
      const id = model.trim()
      if (!id || id.length > 512) continue
      const contextLimit = positiveInteger(value.context_limit)
      const maxOutputTokens = positiveInteger(value.max_output_tokens)
      const displayName = typeof value.display_name === 'string' && value.display_name.trim() ? value.display_name.trim() : undefined
      const reasoning = storedReasoning(value.reasoning)
      const cost = storedCost(value.cost)
      const declaredCapability = value.context_limit !== undefined || value.max_output_tokens !== undefined
      if (declaredCapability && contextLimit === undefined && maxOutputTokens === undefined && !displayName && !reasoning && !cost) continue
      modelCapabilities[id] = {
        ...(contextLimit === undefined ? {} : { context_limit: contextLimit }),
        ...(maxOutputTokens === undefined ? {} : { max_output_tokens: maxOutputTokens }),
        ...(displayName ? { display_name: displayName } : {}),
        ...(reasoning ? { reasoning } : {}),
        ...(cost ? { cost } : {}),
      }
    }
    const updated = { ...profile, model_capabilities: modelCapabilities }
    document.profiles[name] = updated
    this.write(document)
    return updated
  }

  /** Set or clear user capacity overrides for one cached model. */
  updateModelCapabilities(
    name: string,
    model: string,
    updates: ModelCapabilityUpdates,
  ): ProviderProfile | undefined {
    name = canonicalProfileName(name)
    const document = this.load()
    const profile = this.ensureWritable(document, name)
    const id = model.trim()
    if (!profile || !id || id.length > 512) return undefined
    const modelOverrides = { ...profile.model_overrides }
    const existing: MutableModelOverride = { ...(modelOverrides[id] ?? {}) }
    applyCapabilityOverride(existing, 'context_limit', updates.contextLimit)
    applyCapabilityOverride(existing, 'max_output_tokens', updates.maxOutputTokens)
    if (Object.keys(existing).length === 0) delete modelOverrides[id]
    else modelOverrides[id] = existing
    const updated = { ...profile, model_overrides: modelOverrides }
    document.profiles[name] = updated
    this.write(document)
    return updated
  }

  /**
   * Change only the provider and/or model of one saved profile. Every other
   * field (endpoint, key, sampling, capability caches, user overrides, trust,
   * account link) is kept, unlike save(), which rebuilds the profile. One
   * synchronous read-modify-write: no await between the read and the rename.
   */
  updateConnection(name: string, changes: { readonly provider?: string; readonly model?: string }): ProviderProfile | undefined {
    name = canonicalProfileName(name)
    const document = this.load()
    const existing = Object.hasOwn(document.profiles, name) ? document.profiles[name] : undefined
    if (!existing) return undefined
    const updated: ProviderProfile = {
      ...existing,
      ...(changes.provider ? { provider: changes.provider } : {}),
      ...(changes.model ? { model: changes.model } : {}),
    }
    document.profiles[name] = updated
    this.write(document)
    return updated
  }

  delete(name: string): boolean {
    name = canonicalProfileName(name)
    const document = this.load()
    if (!Object.hasOwn(document.profiles, name)) {
      return false
    }
    delete document.profiles[name]
    if (document.active === name) {
      document.active = null
    }
    this.write(document)
    return true
  }

  setActive(name: string): boolean {
    name = canonicalProfileName(name)
    const document = this.load()
    if (!Object.hasOwn(this.merged(document), name)) {
      return false
    }
    document.active = name
    this.write(document)
    return true
  }

  /**
   * Whether someone chose the active profile. On a fresh install nothing is
   * saved and the built-in Claude Code profile is active only as a fallback —
   * which must not quietly start spending a Claude plan.
   */
  activeIsExplicit(): boolean {
    const document = this.load()
    return Boolean(document.active && Object.hasOwn(this.merged(document), document.active))
  }

  private activeName(document: ProfilesDocument, profiles: Record<string, ProviderProfile>): string {
    return document.active && Object.hasOwn(profiles, document.active) ? document.active : CLAUDE_CODE_PROFILE_NAME
  }

  private builtinProfiles(): Record<string, ProviderProfile> {
    const profiles: Record<string, ProviderProfile> = Object.create(null)
    profiles[CLAUDE_CODE_PROFILE_NAME] = {
      name: CLAUDE_CODE_PROFILE_NAME,
      base_url: 'claude-code://local',
      api_key: '',
      // No built-in model: the first one Claude Code reports is taken when
      // the profile is chosen (see selectProvider).
      model: '',
      model_capabilities: {},
      provider: 'claude-code',
      sampling: {},
    }
    // Subscription-backed like Claude Code: the credential is an OAuth session rather
    // than a stored key, so the profile carries no api_key and is listed
    // whether or not the user has signed in yet. Selecting it without a
    // session fails with the sign-in command instead of hiding the option.
    profiles[CODEX_PROFILE_NAME] = {
      name: CODEX_PROFILE_NAME,
      base_url: CODEX_PROFILE_BASE_URL,
      api_key: '',
      // No built-in model: the first one the plan's Codex catalog lists is
      // taken when the profile is chosen.
      model: '',
      model_capabilities: {},
      provider: 'openai-codex',
      sampling: {},
    }
    return profiles
  }

  private ensureWritable(document: ProfilesDocument, name: string): ProviderProfile | undefined {
    const existing = Object.hasOwn(document.profiles, name) ? document.profiles[name] : undefined
    if (existing) {
      return existing
    }
    const builtins = this.builtinProfiles()
    const builtin = Object.hasOwn(builtins, name) ? builtins[name] : undefined
    if (!builtin) {
      return undefined
    }
    const copy = { ...builtin, sampling: { ...builtin.sampling } }
    document.profiles[name] = copy
    return copy
  }

  private load(): ProfilesDocument {
    try {
      const parsed: unknown = JSON.parse(readFileSync(this.filePath, 'utf8'))
      if (isRecord(parsed)) {
        const profiles: Record<string, ProviderProfile> = Object.create(null)
        if (isRecord(parsed.profiles)) {
          for (const [name, value] of Object.entries(parsed.profiles)) {
            const profile = providerProfile(value)
            if (profile) profiles[name] = profile
          }
        }
        // A store written before the rename keeps the built-in under `cc`.
        // Carry it (and the selection) to the current id; the next write
        // persists that. A user profile that merely happens to be called
        // `cc` but is not Claude Code is left alone.
        const legacy = profiles[LEGACY_CLAUDE_CODE_PROFILE_NAME]
        const renamed = legacy?.provider === 'claude-code'
        if (renamed) {
          delete profiles[LEGACY_CLAUDE_CODE_PROFILE_NAME]
          if (!Object.hasOwn(profiles, CLAUDE_CODE_PROFILE_NAME)) profiles[CLAUDE_CODE_PROFILE_NAME] = { ...legacy, name: CLAUDE_CODE_PROFILE_NAME }
        }
        const active = typeof parsed.active === 'string' ? parsed.active : null
        return {
          active: renamed && active === LEGACY_CLAUDE_CODE_PROFILE_NAME ? CLAUDE_CODE_PROFILE_NAME : active,
          profiles,
        }
      }
    } catch {
      // Corrupt/missing stores intentionally start empty, matching Python behavior.
    }
    return { active: null, profiles: Object.create(null) }
  }

  private merged(document: ProfilesDocument): Record<string, ProviderProfile> {
    const profiles: Record<string, ProviderProfile> = Object.create(null)
    for (const [name, profile] of Object.entries(this.builtinProfiles())) {
      profiles[name] = profile
    }
    for (const [name, profile] of Object.entries(document.profiles)) {
      profiles[name] = profile
    }
    return profiles
  }

  private write(document: ProfilesDocument): void {
    mkdirSync(dirname(this.filePath), { recursive: true, mode: 0o700 })
    // Temp file plus same-directory rename so a profile store containing API
    // keys is never left half-written.
    const temporary = `${this.filePath}.${process.pid}.${randomUUID()}.tmp`
    try {
      writeFileSync(temporary, `${JSON.stringify(document, null, 2)}\n`, { encoding: 'utf8', mode: 0o600 })
      renameSync(temporary, this.filePath)
      // `mode` only applies when writeFileSync creates the file. Repair older
      // profile stores that may have inherited a permissive process umask.
      chmodSync(this.filePath, 0o600)
    } finally {
      rmSync(temporary, { force: true })
    }
  }
}

function storedReasoning(value: unknown): ProviderModelCapabilities['reasoning'] {
  if (!isRecord(value) || typeof value.supported !== 'boolean') return undefined
  const efforts = Array.isArray(value.efforts) ? value.efforts.filter((effort): effort is string => typeof effort === 'string' && effort.trim() !== '') : []
  const defaultEffort = typeof value.default_effort === 'string' && efforts.includes(value.default_effort) ? value.default_effort : undefined
  return { supported: value.supported, can_disable: value.can_disable === true, efforts, ...(defaultEffort ? { default_effort: defaultEffort } : {}) }
}

function storedCost(value: unknown): ProviderModelCapabilities['cost'] {
  if (!isRecord(value)) return undefined
  const price = (field: unknown) => typeof field === 'number' && Number.isFinite(field) && field >= 0 ? field : undefined
  const cost = {
    ...(price(value.input) === undefined ? {} : { input: price(value.input)! }),
    ...(price(value.output) === undefined ? {} : { output: price(value.output)! }),
    ...(price(value.cache_read) === undefined ? {} : { cache_read: price(value.cache_read)! }),
    ...(price(value.cache_write) === undefined ? {} : { cache_write: price(value.cache_write)! }),
  }
  return Object.keys(cost).length ? cost : undefined
}

/** A model's provider-reported reasoning, as stored on its profile. */
/** The prices the provider reported for a model, as the request builders read them. */
export function reportedModelCost(profile: ProviderProfile | undefined, model: string): LiveCost | undefined {
  const stored = modelRecord(profile?.model_capabilities, model)?.cost
  if (!stored) return undefined
  const cost: LiveCost = {
    ...(stored.input === undefined ? {} : { input: stored.input }),
    ...(stored.output === undefined ? {} : { output: stored.output }),
    ...(stored.cache_read === undefined ? {} : { cacheRead: stored.cache_read }),
    ...(stored.cache_write === undefined ? {} : { cacheWrite: stored.cache_write }),
  }
  return Object.keys(cost).length ? cost : undefined
}

export function reportedModelReasoning(profile: ProviderProfile | undefined, model: string): LiveReasoning | undefined {
  const stored = modelRecord(profile?.model_capabilities, model)?.reasoning
  return stored ? { supported: stored.supported, canDisable: stored.can_disable, efforts: stored.efforts, ...(stored.default_effort ? { defaultEffort: stored.default_effort } : {}) } : undefined
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function providerProfile(value: unknown): ProviderProfile | undefined {
  if (!isRecord(value)
    || typeof value.name !== 'string'
    || typeof value.base_url !== 'string'
    || typeof value.api_key !== 'string'
    || typeof value.model !== 'string'
    || typeof value.provider !== 'string'
    || !isRecord(value.sampling)) return undefined
  const modelCapabilities: Record<string, ProviderModelCapabilities> = Object.create(null)
  if (isRecord(value.model_capabilities)) {
    for (const [model, raw] of Object.entries(value.model_capabilities)) {
      if (!isRecord(raw)) continue
      const id = model.trim()
      if (!id || id.length > 512) continue
      const contextLimit = positiveInteger(raw.context_limit)
      const maxOutputTokens = positiveInteger(raw.max_output_tokens)
      const displayName = typeof raw.display_name === 'string' && raw.display_name.trim() ? raw.display_name.trim() : undefined
      const reasoning = storedReasoning(raw.reasoning)
      const cost = storedCost(raw.cost)
      // `{}` means "the provider listed this id" and is kept; an entry that
      // had fields but none of them valid is dropped.
      if (Object.keys(raw).length > 0 && contextLimit === undefined && maxOutputTokens === undefined && !displayName && !reasoning && !cost) continue
      modelCapabilities[id] = {
        ...(contextLimit === undefined ? {} : { context_limit: contextLimit }),
        ...(maxOutputTokens === undefined ? {} : { max_output_tokens: maxOutputTokens }),
        ...(displayName ? { display_name: displayName } : {}),
        ...(reasoning ? { reasoning } : {}),
        ...(cost ? { cost } : {}),
      }
    }
  }
  const modelOverrides: Record<string, ProviderModelOverride> = Object.create(null)
  if (isRecord(value.model_overrides)) {
    for (const [model, raw] of Object.entries(value.model_overrides)) {
      if (!isRecord(raw)) continue
      const id = model.trim()
      if (!id || id.length > 512) continue
      const contextLimit = positiveInteger(raw.context_limit)
      const maxOutputTokens = positiveInteger(raw.max_output_tokens)
      if (contextLimit === undefined && maxOutputTokens === undefined) continue
      modelOverrides[id] = {
        ...(contextLimit === undefined ? {} : { context_limit: contextLimit }),
        ...(maxOutputTokens === undefined ? {} : { max_output_tokens: maxOutputTokens }),
      }
    }
  }
  return {
    api_key: value.api_key,
    base_url: value.base_url,
    model: value.model,
    model_capabilities: modelCapabilities,
    model_overrides: modelOverrides,
    name: value.name,
    provider: value.provider,
    sampling: value.sampling,
    ...storedDataTrust(value.data_trust),
    // A malformed present isolation marker must not enable ambient fallback.
    ...(value.isolated_auth === undefined ? {} : { isolated_auth: value.isolated_auth !== false }),
    ...(typeof value.oauth_account_id === 'string' && /^[a-f0-9-]{36}$/.test(value.oauth_account_id) ? { oauth_account_id: value.oauth_account_id } : {}),
    ...(typeof value.prompt_profile === 'string' && PROMPT_PROFILES.includes(value.prompt_profile as ProfilePromptProfile)
      ? { prompt_profile: value.prompt_profile as ProfilePromptProfile }
      : {}),
    ...(typeof value.responses_api === 'boolean' ? { responses_api: value.responses_api } : {}),
  }
}

/**
 * A stored trust label. A present but unrecognized value fails closed to
 * `cloud` rather than being dropped, since dropping it could let a loopback
 * URL derive `local` for a profile the user meant to mark otherwise.
 */
function storedDataTrust(value: unknown): { readonly data_trust?: DataTrust } {
  if (value === undefined || value === null) return {}
  return { data_trust: value === 'local' ? 'local' : 'cloud' }
}

function positiveInteger(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0 ? value : undefined
}

type MutableModelOverride = {
  -readonly [Key in keyof ProviderModelOverride]: ProviderModelOverride[Key]
}

function applyCapabilityOverride(
  capabilities: MutableModelOverride,
  key: keyof ProviderModelOverride,
  value: number | null | undefined,
): void {
  if (value === undefined) return
  if (value === null) {
    delete capabilities[key]
    return
  }
  const normalized = positiveInteger(value)
  if (normalized === undefined) throw new Error(`${key} must be a positive safe integer or null`)
  capabilities[key] = normalized
}

function modelRecord<Value>(
  records: Readonly<Record<string, Value>> | undefined,
  model: string,
): Value | undefined {
  const configured = model.trim()
  if (!configured || !records) return undefined
  if (Object.hasOwn(records, configured)) return records[configured]
  const slash = configured.indexOf('/')
  if (slash < 0) return undefined
  const suffix = configured.slice(slash + 1)
  return Object.hasOwn(records, suffix) ? records[suffix] : undefined
}

/** Resolve a user override over provider-reported context metadata. */
export function profileContextLimit(profile: ProviderProfile | undefined, model: string): number | undefined {
  const override = modelRecord(profile?.model_overrides, model)
  const capabilities = modelRecord(profile?.model_capabilities, model)
  return override?.context_limit ?? capabilities?.context_limit
}

/** Resolve a user override over provider-reported output metadata. */
export function profileMaxOutputTokens(profile: ProviderProfile | undefined, model: string): number | undefined {
  const override = modelRecord(profile?.model_overrides, model)
  const capabilities = modelRecord(profile?.model_capabilities, model)
  return override?.max_output_tokens ?? capabilities?.max_output_tokens
}

/** Resolve editable profile metadata over Pi's catalog, preserving unknown. */
export function resolvedProfileModelCapabilities(
  profile: ProviderProfile | undefined,
  model: string,
): ResolvedModelCapabilities {
  const override = modelRecord(profile?.model_overrides, model)
  const cached = modelRecord(profile?.model_capabilities, model)
  // What the provider stated while serving this model (Claude Code reports
  // its window on every reply), then what models.dev says (Kimi Code's approach).
  const live = profile?.provider ? reportedModelCapability(profile.provider, model) : undefined
  const catalog = modelsDev.find({ model, ...(profile?.provider ? { provider: profile.provider } : {}), ...(profile?.base_url ? { baseUrl: profile.base_url } : {}) })
  const contextLimit = override?.context_limit ?? cached?.context_limit ?? live?.contextLimit ?? catalog?.contextLimit
  // Last: the ceiling the model's maker runs its own agent setup with. Without
  // one, a local engine lets a runaway reply run until the turn's time limit.
  const catalogOutput = catalog?.maxOutputTokens ?? modelCard(model).maxOutputTokens
  const maxOutputTokens = override?.max_output_tokens ?? cached?.max_output_tokens ?? live?.maxOutputTokens ?? catalogOutput
  return {
    ...(contextLimit === undefined ? {} : { contextLimit }),
    contextSource: override?.context_limit !== undefined
      ? 'override'
      : cached?.context_limit !== undefined || live?.contextLimit !== undefined
        ? 'provider'
        : catalog?.contextLimit !== undefined
          ? 'catalog'
          : 'unknown',
    ...(maxOutputTokens === undefined ? {} : { maxOutputTokens }),
    outputSource: override?.max_output_tokens !== undefined
      ? 'override'
      : cached?.max_output_tokens !== undefined || live?.maxOutputTokens !== undefined
        ? 'provider'
        : catalogOutput !== undefined
          ? 'catalog'
          : 'unknown',
  }
}

export function resolvedProfileContextLimit(profile: ProviderProfile | undefined, model: string): number | undefined {
  return resolvedProfileModelCapabilities(profile, model).contextLimit
}

export function resolvedProfileMaxOutputTokens(profile: ProviderProfile | undefined, model: string): number | undefined {
  return resolvedProfileModelCapabilities(profile, model).maxOutputTokens
}

function guessProvider(baseUrl: string): string {
  const url = baseUrl.toLowerCase()
  if (url.startsWith('claude-code://')) {
    return 'claude-code'
  }
  // Check Google's actual host before the `/openai` compatibility path.
  try {
    if (new URL(baseUrl).hostname === 'generativelanguage.googleapis.com') return 'gemini'
  } catch {
    // Invalid/legacy endpoints keep the existing generic inference below.
  }
  if (url.includes('openrouter.ai')) {
    return 'openrouter'
  }
  if (url.includes('openai')) {
    return 'openai'
  }
  if (url.includes('anthropic')) {
    return 'anthropic'
  }
  if (url.includes('localhost') || url.includes('127.0.0.1')) {
    return url.includes('11434') ? 'ollama' : 'local'
  }
  if (url.includes('deepseek')) {
    return 'deepseek'
  }
  if (url.includes('together')) {
    return 'together'
  }
  if (url.includes('groq')) {
    return 'groq'
  }
  if (url.includes('kimi.com/coding')) {
    return 'kimi-code'
  }
  if (url.includes('kimi') || url.includes('moonshot')) {
    return 'kimi'
  }
  if (url.includes('minimax') || url.includes('minimaxi')) {
    return 'minimax'
  }
  if (url.includes('z.ai') || url.includes('zhipu') || url.includes('bigmodel')) {
    return 'zhipu'
  }
  return 'custom'
}

/** Providers whose credential is a sign-in on the machine itself, not a key a profile can carry. */
const SIGN_IN_PROVIDERS = new Set(['claude-code', 'openai-codex'])
/** True when a profile's credential is a sign-in on each machine, so it cannot be copied to another. */
export function signsInPerMachine(provider: string): boolean {
  return SIGN_IN_PROVIDERS.has(provider.trim().toLowerCase())
}
const MAX_IMPORTED_PROFILES = 64
const PROFILE_NAME = /^[A-Za-z0-9._-]{1,64}$/

export interface ProfileImportOutcome {
  readonly imported: readonly string[]
  /** Profiles copied earlier whose key changed on the sending machine. */
  readonly updated: readonly string[]
  readonly skipped: readonly { readonly name: string; readonly reason: string }[]
}

/**
 * Copy key-based profiles into this store, as the desktop does from the Mac to
 * an SSH workspace host so its providers work there too. A name the store
 * already has keeps the host's own model and tuned limits, because the desktop
 * sends its profiles on every connect; only a new key for the same provider and
 * endpoint is taken, so a key rotated on the Mac does not leave the host on a
 * revoked one. A different endpoint under the same name is the host's own and
 * is left alone. The store's active selection is left alone.
 * Sign-in providers are skipped: their credential lives in the other
 * machine's keychain or login file, and the host has to sign in itself.
 */
export function importProfiles(store: ProfileStore, candidates: unknown): ProfileImportOutcome {
  const imported: string[] = []
  const updated: string[] = []
  const skipped: { name: string; reason: string }[] = []
  if (!Array.isArray(candidates)) return { imported, updated, skipped: [{ name: '', reason: 'profiles must be a list' }] }
  for (const value of candidates.slice(0, MAX_IMPORTED_PROFILES)) {
    const name = isRecord(value) && typeof value.name === 'string' ? value.name.trim() : ''
    if (!isRecord(value) || !PROFILE_NAME.test(name)) {
      skipped.push({ name, reason: 'invalid profile name' })
      continue
    }
    const provider = typeof value.provider === 'string' ? value.provider.trim().toLowerCase() : ''
    const baseUrl = typeof value.base_url === 'string' ? value.base_url.trim() : ''
    const apiKey = typeof value.api_key === 'string' ? value.api_key : ''
    const model = typeof value.model === 'string' ? value.model.trim() : ''
    if (SIGN_IN_PROVIDERS.has(provider)) {
      skipped.push({ name, reason: 'signs in on each machine' })
      continue
    }
    if (!apiKey.trim()) {
      skipped.push({ name, reason: 'no key to copy' })
      continue
    }
    if (!/^https?:\/\/[^\s/]+/i.test(baseUrl)) {
      skipped.push({ name, reason: 'invalid base_url' })
      continue
    }
    const existing = store.get(name)
    if (existing) {
      const sameEndpoint = existing.base_url === baseUrl.replace(/\/+$/, '') && (!provider || existing.provider === provider)
      if (sameEndpoint && existing.api_key !== apiKey) {
        store.save({ name, baseUrl: existing.base_url, apiKey, model: existing.model, provider: existing.provider, setActive: false })
        updated.push(name)
      } else {
        skipped.push({ name, reason: sameEndpoint ? 'already on host' : 'host uses a different endpoint' })
      }
      continue
    }
    store.save({
      name,
      baseUrl,
      apiKey,
      model,
      ...(provider ? { provider } : {}),
      ...(typeof value.responses_api === 'boolean' ? { responsesApi: value.responses_api } : {}),
      ...(isRecord(value.sampling) ? { sampling: value.sampling } : {}),
      setActive: false,
    })
    imported.push(name)
  }
  for (const value of candidates.slice(MAX_IMPORTED_PROFILES)) {
    skipped.push({ name: isRecord(value) && typeof value.name === 'string' ? value.name : '', reason: 'too many profiles' })
  }
  return { imported, updated, skipped }
}
