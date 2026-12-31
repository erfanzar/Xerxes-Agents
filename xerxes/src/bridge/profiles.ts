// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomUUID } from 'node:crypto'
import { chmodSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'

import { ValidationError } from '../core/errors.js'
import { xerxesHome } from '../daemon/paths.js'
import type { DataTrust } from '../security/boundaryTypes.js'
import { modelsDev, reportDynamicTools, reportedModelCapability, reportImageInput, type LiveCost, type LiveReasoning } from '../llms/modelsDev.js'
import { modelCard } from '../llms/modelCards.js'

export const CLAUDE_CODE_PROFILE_NAME = 'claude-code'
export const LEGACY_CLAUDE_CODE_PROFILE_NAME = 'cc'
export const CODEX_PROFILE_NAME = 'codex'
export const CODEX_PROFILE_BASE_URL = 'https://chatgpt.com/backend-api/codex'
export const canonicalProfileName = (name: string): string => { const c = name.trim(); return c === LEGACY_CLAUDE_CODE_PROFILE_NAME ? CLAUDE_CODE_PROFILE_NAME : c }
export const profileLabel = (name: string): string => canonicalProfileName(name) === CLAUDE_CODE_PROFILE_NAME ? 'Claude Code' : name === 'bonsai-local' ? 'local-model' : name

export const SAMPLING_PARAMS = new Set([
  'temperature', 'top_p', 'top_k', 'max_tokens', 'frequency_penalty', 'presence_penalty', 'repetition_penalty', 'min_p',
  'thinking', 'reasoning_effort', 'thinking_budget', 'service_tier',
])

export interface ProviderModelCapabilities {
  readonly context_limit?: number; readonly max_output_tokens?: number; readonly display_name?: string
  /** What the server's model list states; absent means unknown. */
  readonly image_input?: boolean
  /** The server reads tool definitions sent mid-conversation, so loading a tool keeps its cached prompt. */
  readonly dynamic_tools?: boolean
  readonly reasoning?: { readonly supported: boolean; readonly can_disable: boolean; readonly efforts: readonly string[]; readonly default_effort?: string }
  readonly cost?: { readonly input?: number; readonly output?: number; readonly cache_read?: number; readonly cache_write?: number }
}
export interface ProviderModelOverride { readonly context_limit?: number; readonly max_output_tokens?: number }
export interface ModelCapabilityUpdates { readonly contextLimit?: number | null; readonly maxOutputTokens?: number | null }
export type ModelCapabilitySource = 'catalog' | 'override' | 'provider' | 'unknown'
export interface ResolvedModelCapabilities { readonly contextLimit?: number; readonly contextSource: ModelCapabilitySource; readonly maxOutputTokens?: number; readonly outputSource: ModelCapabilitySource }
export type ProfilePromptProfile = 'lean' | 'full'

export interface ProviderProfile {
  readonly api_key: string; readonly base_url: string; readonly model: string
  readonly model_capabilities?: Record<string, ProviderModelCapabilities>; readonly model_overrides?: Record<string, ProviderModelOverride>
  readonly name: string; readonly provider: string; readonly sampling: Record<string, unknown>
  readonly data_trust?: DataTrust; readonly prompt_profile?: ProfilePromptProfile
  readonly isolated_auth?: boolean; readonly oauth_account_id?: string; readonly responses_api?: boolean
}
export interface SaveProfileInput {
  readonly apiKey: string; readonly baseUrl: string; readonly model: string; readonly name: string
  readonly provider?: string; readonly sampling?: Record<string, unknown>; readonly setActive?: boolean
  readonly dataTrust?: DataTrust; readonly promptProfile?: ProfilePromptProfile
  readonly isolatedAuth?: boolean; readonly oauthAccountId?: string; readonly responsesApi?: boolean
}
export interface ProfileImportOutcome {
  readonly imported: readonly string[]; readonly updated: readonly string[]
  readonly skipped: readonly { readonly name: string; readonly reason: string }[]
}
/** The model a person picked last in a chat. It can belong to another profile than the active one. */
export interface LastModel { readonly profile: string; readonly model: string }
interface ProfilesDocument { active: string | null; last?: LastModel; profiles: Record<string, ProviderProfile> }

const DATA_TRUSTS: readonly DataTrust[] = ['local', 'cloud']
const PROMPT_PROFILES: readonly ProfilePromptProfile[] = ['lean', 'full']
const SIGN_IN_PROVIDERS = new Set(['claude-code', 'openai-codex'])
const MAX_IMPORTED_PROFILES = 64
const PROFILE_NAME = /^[A-Za-z0-9._-]{1,64}$/
const BUILTIN_PROFILES: Readonly<Record<string, ProviderProfile>> = Object.assign(Object.create(null), {
  [CLAUDE_CODE_PROFILE_NAME]: { name: CLAUDE_CODE_PROFILE_NAME, base_url: 'claude-code://local', api_key: '', model: '', model_capabilities: {}, provider: 'claude-code', sampling: {} },
  [CODEX_PROFILE_NAME]: { name: CODEX_PROFILE_NAME, base_url: CODEX_PROFILE_BASE_URL, api_key: '', model: '', model_capabilities: {}, provider: 'openai-codex', sampling: {} },
})
const PROVIDER_PATTERNS: readonly (readonly [RegExp, string])[] = [
  [/openrouter\.ai/, 'openrouter'], [/openai/, 'openai'], [/anthropic/, 'anthropic'], [/deepseek/, 'deepseek'],
  [/together/, 'together'], [/groq/, 'groq'], [/kimi\.com\/coding/, 'kimi-code'], [/kimi|moonshot/, 'kimi'],
  [/minimaxi?/, 'minimax'], [/z\.ai|zhipu|bigmodel/, 'zhipu'],
]

export class ProfileStore {
  readonly filePath: string
  constructor(filePath = join(xerxesHome(), 'profiles.json')) { this.filePath = filePath }

  list(): Array<ProviderProfile & { readonly active: boolean }> {
    const doc = this.load(), profiles = this.merged(doc), active = this.activeName(doc, profiles)
    return Object.entries(profiles).map(([name, profile]) => ({ ...profile, active: name === active }))
  }

  active(): ProviderProfile | undefined {
    const doc = this.load(), profiles = this.merged(doc)
    return profiles[this.activeName(doc, profiles)]
  }

  chosenActive(): string | undefined {
    const doc = this.load()
    return doc.active && Object.hasOwn(this.merged(doc), doc.active) ? doc.active : undefined
  }

  get(name: string): ProviderProfile | undefined {
    const exact = name.trim()
    if (!exact) return undefined
    const profiles = this.merged(this.load())
    if (Object.hasOwn(profiles, exact)) return profiles[exact]
    const clean = canonicalProfileName(exact)
    return Object.hasOwn(profiles, clean) ? profiles[clean] : undefined
  }

  save(input: SaveProfileInput): ProviderProfile {
    const name = canonicalProfileName(input.name)
    const doc = this.load()
    const existing = Object.hasOwn(doc.profiles, name) ? doc.profiles[name] : undefined
    const baseUrl = input.baseUrl.replace(/\/+$/, '')
    const provider = input.provider?.trim().toLowerCase().replace('claude_code', 'claude-code') || guessProvider(baseUrl)
    const sameConn = existing !== undefined && existing.base_url === baseUrl && existing.provider === provider
    if (input.dataTrust !== undefined && !DATA_TRUSTS.includes(input.dataTrust)) throw new ValidationError('data_trust', 'must be local or cloud', input.dataTrust)
    if (input.promptProfile !== undefined && !PROMPT_PROFILES.includes(input.promptProfile)) throw new ValidationError('prompt_profile', 'must be lean or full', input.promptProfile)
    const dataTrust = input.dataTrust ?? (sameConn ? existing.data_trust : undefined)
    const promptProfile = input.promptProfile ?? existing?.prompt_profile
    const oauthAccountId = input.oauthAccountId ?? (sameConn ? existing.oauth_account_id : undefined)
    const responsesApi = input.responsesApi ?? (sameConn ? existing.responses_api : undefined)
    const profile: ProviderProfile = {
      name, base_url: baseUrl, api_key: input.apiKey, model: input.model, provider,
      model_capabilities: sameConn ? existing.model_capabilities ?? {} : {},
      model_overrides: sameConn ? existing.model_overrides ?? {} : {},
      sampling: input.sampling ?? existing?.sampling ?? {},
      ...(dataTrust === undefined ? {} : { data_trust: dataTrust }),
      ...(promptProfile === undefined ? {} : { prompt_profile: promptProfile }),
      ...(input.isolatedAuth ?? existing?.isolated_auth ? { isolated_auth: true } : {}),
      ...(oauthAccountId === undefined ? {} : { oauth_account_id: oauthAccountId }),
      ...(responsesApi === undefined ? {} : { responses_api: responsesApi }),
    }
    doc.profiles[name] = profile
    if (input.setActive ?? true) { doc.active = name; delete doc.last }
    this.write(doc)
    return profile
  }

  updateSampling(name: string, updates: Record<string, unknown>): ProviderProfile | undefined {
    return this.mutateWritable(name, (profile) => {
      const sampling = { ...profile.sampling }
      for (const [k, v] of Object.entries(updates)) {
        if (!SAMPLING_PARAMS.has(k)) continue
        if (v === null || v === undefined) delete sampling[k]; else sampling[k] = v
      }
      return { ...profile, sampling }
    })
  }

  updateActiveModel(model: string): ProviderProfile | undefined {
    const doc = this.load()
    const active = this.activeName(doc, this.merged(doc))
    const profile = this.ensureWritable(doc, active)
    if (!profile) return undefined
    const updated = { ...profile, model }
    doc.profiles[active] = updated
    delete doc.last
    this.write(doc)
    return updated
  }

  replaceModelCapabilities(name: string, capabilities: Readonly<Record<string, ProviderModelCapabilities>>): ProviderProfile | undefined {
    return this.mutateWritable(name, p => ({ ...p, model_capabilities: parseCapabilitiesMap(capabilities, false) }))
  }

  updateModelCapabilities(name: string, model: string, updates: ModelCapabilityUpdates): ProviderProfile | undefined {
    const id = model.trim()
    if (!id || id.length > 512) return undefined
    return this.mutateWritable(name, (profile) => {
      const modelOverrides = { ...profile.model_overrides }
      const existing: { context_limit?: number; max_output_tokens?: number } = { ...(modelOverrides[id] ?? {}) }
      applyCapabilityOverride(existing, 'context_limit', updates.contextLimit)
      applyCapabilityOverride(existing, 'max_output_tokens', updates.maxOutputTokens)
      if (Object.keys(existing).length === 0) delete modelOverrides[id]
      else modelOverrides[id] = existing
      return { ...profile, model_overrides: modelOverrides }
    })
  }

  updateConnection(name: string, changes: { readonly provider?: string; readonly model?: string }): ProviderProfile | undefined {
    const canonical = canonicalProfileName(name)
    const doc = this.load()
    const existing = Object.hasOwn(doc.profiles, canonical) ? doc.profiles[canonical] : undefined
    if (!existing) return undefined
    const updated: ProviderProfile = { ...existing, ...(changes.provider ? { provider: changes.provider } : {}), ...(changes.model ? { model: changes.model } : {}) }
    doc.profiles[canonical] = updated
    this.write(doc)
    return updated
  }

  delete(name: string): boolean {
    const canonical = canonicalProfileName(name)
    const doc = this.load()
    if (!Object.hasOwn(doc.profiles, canonical)) return false
    delete doc.profiles[canonical]
    if (doc.active === canonical) doc.active = null
    if (doc.last?.profile === canonical) delete doc.last
    this.write(doc)
    return true
  }

  setActive(name: string): boolean {
    const canonical = canonicalProfileName(name)
    const doc = this.load()
    if (!Object.hasOwn(this.merged(doc), canonical)) return false
    doc.active = canonical
    delete doc.last
    this.write(doc)
    return true
  }

  /** The newest choice wins, so choosing a new active provider or its model clears this. */
  lastModel(): LastModel | undefined {
    const doc = this.load()
    return doc.last && Object.hasOwn(this.merged(doc), doc.last.profile) ? doc.last : undefined
  }

  rememberModel(profile: string, model: string): void {
    const doc = this.load()
    if (doc.last?.profile === profile && doc.last.model === model || !Object.hasOwn(this.merged(doc), profile)) return
    this.write({ ...doc, last: { profile, model } })
  }

  activeIsExplicit(): boolean { return this.chosenActive() !== undefined }

  private mutateWritable(name: string, updater: (profile: ProviderProfile) => ProviderProfile): ProviderProfile | undefined {
    const canonical = canonicalProfileName(name), doc = this.load()
    const profile = this.ensureWritable(doc, canonical)
    if (!profile) return undefined
    const updated = updater(profile)
    doc.profiles[canonical] = updated
    this.write(doc)
    return updated
  }

  private activeName(doc: ProfilesDocument, profiles: Record<string, ProviderProfile>): string {
    return doc.active && Object.hasOwn(profiles, doc.active) ? doc.active : CLAUDE_CODE_PROFILE_NAME
  }

  private ensureWritable(doc: ProfilesDocument, name: string): ProviderProfile | undefined {
    if (Object.hasOwn(doc.profiles, name)) return doc.profiles[name]
    const builtin = Object.hasOwn(BUILTIN_PROFILES, name) ? BUILTIN_PROFILES[name] : undefined
    if (!builtin) return undefined
    const copy = { ...builtin, sampling: { ...builtin.sampling } }
    doc.profiles[name] = copy
    return copy
  }

  private load(): ProfilesDocument {
    try {
      const parsed: unknown = JSON.parse(readFileSync(this.filePath, 'utf8'))
      if (isRecord(parsed)) {
        const profiles: Record<string, ProviderProfile> = Object.create(null)
        if (isRecord(parsed.profiles)) {
          for (const [name, value] of Object.entries(parsed.profiles)) {
            const p = providerProfile(value); if (p) profiles[name] = p
          }
        }
        const legacy = profiles[LEGACY_CLAUDE_CODE_PROFILE_NAME]
        const renamed = legacy?.provider === 'claude-code'
        if (renamed) {
          delete profiles[LEGACY_CLAUDE_CODE_PROFILE_NAME]
          if (!Object.hasOwn(profiles, CLAUDE_CODE_PROFILE_NAME)) profiles[CLAUDE_CODE_PROFILE_NAME] = { ...legacy, name: CLAUDE_CODE_PROFILE_NAME }
        }
        const active = typeof parsed.active === 'string' ? parsed.active : null
        const last = isRecord(parsed.last) && typeof parsed.last.profile === 'string' && typeof parsed.last.model === 'string' && parsed.last.model
          ? { profile: canonicalProfileName(parsed.last.profile), model: parsed.last.model } : undefined
        return { ...(last ? { last } : {}), active: renamed && active === LEGACY_CLAUDE_CODE_PROFILE_NAME ? CLAUDE_CODE_PROFILE_NAME : active, profiles }
      }
    } catch { /* corrupt/missing stores start empty */ }
    return { active: null, profiles: Object.create(null) }
  }

  private merged(doc: ProfilesDocument): Record<string, ProviderProfile> {
    return Object.assign(Object.create(null), BUILTIN_PROFILES, doc.profiles) as Record<string, ProviderProfile>
  }

  private write(doc: ProfilesDocument): void {
    mkdirSync(dirname(this.filePath), { recursive: true, mode: 0o700 })
    const temporary = `${this.filePath}.${process.pid}.${randomUUID()}.tmp`
    try {
      writeFileSync(temporary, `${JSON.stringify(doc, null, 2)}\n`, { encoding: 'utf8', mode: 0o600 })
      renameSync(temporary, this.filePath)
      chmodSync(this.filePath, 0o600)
    } finally { rmSync(temporary, { force: true }) }
  }
}

/** Restore what each server's model list said, so the first request after a restart is built like the ones before it. */
export function reportStoredServerFlags(profiles: readonly ProviderProfile[]): void {
  for (const profile of profiles) {
    for (const [model, stored] of Object.entries(profile.model_capabilities ?? {})) {
      if (stored.image_input !== undefined) reportImageInput(profile.base_url, model, stored.image_input)
      if (stored.dynamic_tools !== undefined) reportDynamicTools(profile.base_url, model, stored.dynamic_tools)
    }
  }
}

function parseCapabilitiesMap(rawMap: Readonly<Record<string, unknown>>, rejectAnyNonEmptyInvalid: boolean): Record<string, ProviderModelCapabilities> {
  const result: Record<string, ProviderModelCapabilities> = Object.create(null)
  for (const [model, raw] of Object.entries(rawMap)) {
    const id = model.trim()
    if (!isRecord(raw) || !id || id.length > 512) continue
    const cl = positiveInteger(raw.context_limit), mo = positiveInteger(raw.max_output_tokens)
    const dn = typeof raw.display_name === 'string' && raw.display_name.trim() ? raw.display_name.trim() : undefined
    const reasoning = storedReasoning(raw.reasoning), cost = storedCost(raw.cost)
    const image = typeof raw.image_input === 'boolean' ? raw.image_input : undefined
    const dynamicTools = typeof raw.dynamic_tools === 'boolean' ? raw.dynamic_tools : undefined
    const invalidOnly = rejectAnyNonEmptyInvalid ? Object.keys(raw).length > 0 : raw.context_limit !== undefined || raw.max_output_tokens !== undefined
    if (invalidOnly && cl === undefined && mo === undefined && !dn && !reasoning && !cost && image === undefined && dynamicTools === undefined) continue
    result[id] = {
      ...(cl === undefined ? {} : { context_limit: cl }), ...(mo === undefined ? {} : { max_output_tokens: mo }),
      ...(dn ? { display_name: dn } : {}), ...(reasoning ? { reasoning } : {}), ...(cost ? { cost } : {}),
      ...(image === undefined ? {} : { image_input: image }), ...(dynamicTools === undefined ? {} : { dynamic_tools: dynamicTools }),
    }
  }
  return result
}

function storedReasoning(v: unknown): ProviderModelCapabilities['reasoning'] {
  if (!isRecord(v) || typeof v.supported !== 'boolean') return undefined
  const efforts = Array.isArray(v.efforts) ? v.efforts.filter((e): e is string => typeof e === 'string' && e.trim() !== '') : []
  const def = typeof v.default_effort === 'string' && efforts.includes(v.default_effort) ? v.default_effort : undefined
  return { supported: v.supported, can_disable: v.can_disable === true, efforts, ...(def ? { default_effort: def } : {}) }
}

function storedCost(v: unknown): ProviderModelCapabilities['cost'] {
  if (!isRecord(v)) return undefined
  const cost: Record<string, number> = {}
  for (const f of ['input', 'output', 'cache_read', 'cache_write'] as const) {
    const x = v[f]; if (typeof x === 'number' && Number.isFinite(x) && x >= 0) cost[f] = x
  }
  return Object.keys(cost).length ? cost : undefined
}

export function reportedModelCost(profile: ProviderProfile | undefined, model: string): LiveCost | undefined {
  const s = modelRecord(profile?.model_capabilities, model)?.cost
  if (!s) return undefined
  const cost: LiveCost = {
    ...(s.input === undefined ? {} : { input: s.input }), ...(s.output === undefined ? {} : { output: s.output }),
    ...(s.cache_read === undefined ? {} : { cacheRead: s.cache_read }), ...(s.cache_write === undefined ? {} : { cacheWrite: s.cache_write }),
  }
  return Object.keys(cost).length ? cost : undefined
}

export function reportedModelReasoning(profile: ProviderProfile | undefined, model: string): LiveReasoning | undefined {
  const s = modelRecord(profile?.model_capabilities, model)?.reasoning
  return s ? { supported: s.supported, canDisable: s.can_disable, efforts: s.efforts, ...(s.default_effort ? { defaultEffort: s.default_effort } : {}) } : undefined
}

function providerProfile(v: unknown): ProviderProfile | undefined {
  if (!isRecord(v) || typeof v.name !== 'string' || typeof v.base_url !== 'string' || typeof v.api_key !== 'string'
    || typeof v.model !== 'string' || typeof v.provider !== 'string' || !isRecord(v.sampling)) return undefined
  const model_capabilities = isRecord(v.model_capabilities) ? parseCapabilitiesMap(v.model_capabilities, true) : Object.create(null) as Record<string, ProviderModelCapabilities>
  const model_overrides: Record<string, ProviderModelOverride> = Object.create(null)
  if (isRecord(v.model_overrides)) {
    for (const [m, raw] of Object.entries(v.model_overrides)) {
      const id = m.trim()
      if (!isRecord(raw) || !id || id.length > 512) continue
      const cl = positiveInteger(raw.context_limit), mo = positiveInteger(raw.max_output_tokens)
      if (cl !== undefined || mo !== undefined) model_overrides[id] = { ...(cl === undefined ? {} : { context_limit: cl }), ...(mo === undefined ? {} : { max_output_tokens: mo }) }
    }
  }
  return {
    api_key: v.api_key, base_url: v.base_url, model: v.model, model_capabilities, model_overrides, name: v.name, provider: v.provider, sampling: v.sampling,
    ...(v.data_trust === undefined || v.data_trust === null ? {} : { data_trust: v.data_trust === 'local' ? 'local' as const : 'cloud' as const }),
    ...(v.isolated_auth === undefined ? {} : { isolated_auth: v.isolated_auth !== false }),
    ...(typeof v.oauth_account_id === 'string' && /^[a-f0-9-]{36}$/.test(v.oauth_account_id) ? { oauth_account_id: v.oauth_account_id } : {}),
    ...(typeof v.prompt_profile === 'string' && PROMPT_PROFILES.includes(v.prompt_profile as ProfilePromptProfile) ? { prompt_profile: v.prompt_profile as ProfilePromptProfile } : {}),
    ...(typeof v.responses_api === 'boolean' ? { responses_api: v.responses_api } : {}),
  }
}

function applyCapabilityOverride(caps: { context_limit?: number; max_output_tokens?: number }, key: keyof ProviderModelOverride, value: number | null | undefined): void {
  if (value === undefined) return
  if (value === null) { delete caps[key]; return }
  const n = positiveInteger(value)
  if (n === undefined) throw new Error(`${key} must be a positive safe integer or null`)
  caps[key] = n
}

function modelRecord<Value>(records: Readonly<Record<string, Value>> | undefined, model: string): Value | undefined {
  const configured = model.trim()
  if (!configured || !records) return undefined
  if (Object.hasOwn(records, configured)) return records[configured]
  const slash = configured.indexOf('/')
  return slash < 0 ? undefined : Object.hasOwn(records, configured.slice(slash + 1)) ? records[configured.slice(slash + 1)] : undefined
}

export const profileContextLimit = (p: ProviderProfile | undefined, m: string): number | undefined =>
  modelRecord(p?.model_overrides, m)?.context_limit ?? modelRecord(p?.model_capabilities, m)?.context_limit
export const profileMaxOutputTokens = (p: ProviderProfile | undefined, m: string): number | undefined =>
  modelRecord(p?.model_overrides, m)?.max_output_tokens ?? modelRecord(p?.model_capabilities, m)?.max_output_tokens

const pickSource = (o?: number, p?: number, c?: number): ModelCapabilitySource =>
  o !== undefined ? 'override' : p !== undefined ? 'provider' : c !== undefined ? 'catalog' : 'unknown'

export function resolvedProfileModelCapabilities(profile: ProviderProfile | undefined, model: string): ResolvedModelCapabilities {
  const override = modelRecord(profile?.model_overrides, model), cached = modelRecord(profile?.model_capabilities, model)
  const live = profile?.provider ? reportedModelCapability(profile.provider, model) : undefined
  const catalog = modelsDev.find({ model, ...(profile?.provider ? { provider: profile.provider } : {}), ...(profile?.base_url ? { baseUrl: profile.base_url } : {}) })
  const pCtx = cached?.context_limit ?? live?.contextLimit, pOut = cached?.max_output_tokens ?? live?.maxOutputTokens
  const cOut = catalog?.maxOutputTokens ?? modelCard(model).maxOutputTokens
  const contextLimit = override?.context_limit ?? pCtx ?? catalog?.contextLimit
  const maxOutputTokens = override?.max_output_tokens ?? pOut ?? cOut
  return {
    ...(contextLimit === undefined ? {} : { contextLimit }), contextSource: pickSource(override?.context_limit, pCtx, catalog?.contextLimit),
    ...(maxOutputTokens === undefined ? {} : { maxOutputTokens }), outputSource: pickSource(override?.max_output_tokens, pOut, cOut),
  }
}

export const resolvedProfileContextLimit = (p: ProviderProfile | undefined, m: string): number | undefined => resolvedProfileModelCapabilities(p, m).contextLimit
export const resolvedProfileMaxOutputTokens = (p: ProviderProfile | undefined, m: string): number | undefined => resolvedProfileModelCapabilities(p, m).maxOutputTokens
export const signsInPerMachine = (provider: string): boolean => SIGN_IN_PROVIDERS.has(provider.trim().toLowerCase())

function guessProvider(baseUrl: string): string {
  const url = baseUrl.toLowerCase()
  if (url.startsWith('claude-code://')) return 'claude-code'
  try { if (new URL(baseUrl).hostname === 'generativelanguage.googleapis.com') return 'gemini' } catch { /* ignore */ }
  if (url.includes('localhost') || url.includes('127.0.0.1')) return url.includes('11434') ? 'ollama' : 'local'
  for (const [re, provider] of PROVIDER_PATTERNS) if (re.test(url)) return provider
  return 'custom'
}

export function importProfiles(store: ProfileStore, candidates: unknown): ProfileImportOutcome {
  const imported: string[] = [], updated: string[] = [], skipped: { name: string; reason: string }[] = []
  if (!Array.isArray(candidates)) return { imported, updated, skipped: [{ name: '', reason: 'profiles must be a list' }] }
  for (const value of candidates.slice(0, MAX_IMPORTED_PROFILES)) {
    const name = isRecord(value) && typeof value.name === 'string' ? value.name.trim() : ''
    if (!isRecord(value) || !PROFILE_NAME.test(name)) { skipped.push({ name, reason: 'invalid profile name' }); continue }
    const provider = typeof value.provider === 'string' ? value.provider.trim().toLowerCase() : ''
    const baseUrl = typeof value.base_url === 'string' ? value.base_url.trim() : ''
    const apiKey = typeof value.api_key === 'string' ? value.api_key : ''
    const model = typeof value.model === 'string' ? value.model.trim() : ''
    if (SIGN_IN_PROVIDERS.has(provider)) { skipped.push({ name, reason: 'signs in on each machine' }); continue }
    if (!apiKey.trim()) { skipped.push({ name, reason: 'no key to copy' }); continue }
    if (!/^https?:\/\/[^\s/]+/i.test(baseUrl)) { skipped.push({ name, reason: 'invalid base_url' }); continue }
    const existing = store.get(name)
    if (existing) {
      const same = existing.base_url === baseUrl.replace(/\/+$/, '') && (!provider || existing.provider === provider)
      if (same && existing.api_key !== apiKey) {
        store.save({ name, baseUrl: existing.base_url, apiKey, model: existing.model, provider: existing.provider, setActive: false })
        updated.push(name)
      } else skipped.push({ name, reason: same ? 'already on host' : 'host uses a different endpoint' })
      continue
    }
    store.save({
      name, baseUrl, apiKey, model, setActive: false, ...(provider ? { provider } : {}),
      ...(typeof value.responses_api === 'boolean' ? { responsesApi: value.responses_api } : {}),
      ...(isRecord(value.sampling) ? { sampling: value.sampling } : {}),
    })
    imported.push(name)
  }
  for (const v of candidates.slice(MAX_IMPORTED_PROFILES)) skipped.push({ name: isRecord(v) && typeof v.name === 'string' ? v.name : '', reason: 'too many profiles' })
  return { imported, updated, skipped }
}

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const positiveInteger = (v: unknown): number | undefined => typeof v === 'number' && Number.isSafeInteger(v) && v > 0 ? v : undefined
