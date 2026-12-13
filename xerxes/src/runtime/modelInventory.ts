// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { unknownProfileQuota, type ProfileQuota } from '../auth/profileUsage.js'

export interface InventoryProfile { name: string; provider: string; model: string; active: boolean }
export interface InventoryModel { id: string; context_limit?: number; max_output_tokens?: number; context_source?: string; output_source?: string }
export interface InventoryReasoning {
  efforts: readonly string[]; source: 'provider_reported' | 'bundled_catalog' | 'provider_fallback' | 'unknown'
  shape: 'effort' | 'toggle' | 'inherent'; defaultEffort?: string
}
export interface ModelInventoryPort {
  quota?(profile: string, signal?: AbortSignal): Promise<ProfileQuota>
  routingNotes?(): readonly { provider_profile: string; model: string; note: string; revision: number }[]
  profiles(): InventoryProfile[]
  discover(profile: string): Promise<{ models: InventoryModel[]; source: string; warning?: string }>
  reasoning(profile: string, model: string): Promise<InventoryReasoning>
}

export function unavailableAgentProfile(name: string, model: string, profiles: readonly Pick<InventoryProfile, 'name' | 'provider' | 'model'>[]): Error {
  const matches = profiles.filter(p => p.model === model).slice(0, 8)
  const hint = matches.length ? ` Configured profiles for this model on the execution host: ${matches.map(p => JSON.stringify(p.name)).join(', ')}.` : ''
  return new Error(`Agent provider profile unavailable: ${JSON.stringify(name)}.${hint} Use list_available_models with provider_profile omitted to discover this session's choices, then retry with the exact provider_profile and model. No fallback provider was selected.`)
}

export async function modelInventory(port: ModelInventoryPort, params: Record<string, unknown>, signal?: AbortSignal) {
  signal?.throwIfAborted()
  const offset = params.offset ?? 0, limit = params.limit ?? 20
  if (typeof offset !== 'number' || !Number.isSafeInteger(offset) || offset < 0 || typeof limit !== 'number' || !Number.isSafeInteger(limit) || limit < 1 || limit > 50) {
    throw new Error('Inventory offset must be nonnegative; limit must be 1–50')
  }
  for (const key of ['provider_profile', 'query', 'revision']) {
    if (params[key] !== undefined && (typeof params[key] !== 'string' || (params[key] as string).length > 512)) throw new Error(`Invalid inventory ${key}`)
  }
  if (params.include_usage !== undefined && typeof params.include_usage !== 'boolean') throw new Error('Invalid include_usage')
  const profileName = (params.provider_profile as string | undefined)?.trim() || undefined
  if (params.include_usage === true && profileName === undefined) throw new Error('Usage lookup requires provider_profile')
  const profiles = [...port.profiles()].sort((a, b) => a.name.localeCompare(b.name))
  const query = (params.query as string | undefined)?.toLowerCase() ?? ''
  const notes = port.routingNotes?.() ?? []
  const guidance = (profile: string, model?: string) => {
    const selected = notes.filter(n => n.provider_profile === profile && (n.model === '' || n.model === model) && n.note)
    return selected.length ? { routing_notes: selected.map(n => ({ scope: n.model ? 'model' : 'provider', note: n.note, source: 'user_preference', revision: n.revision })) } : {}
  }
  let entries: Record<string, unknown>[], source = 'configured_profiles', warning: string | undefined
  if (profileName !== undefined) {
    const profile = profiles.find(v => v.name === profileName)
    if (!profile) throw new Error('Unknown provider profile')
    const catalog = await port.discover(profile.name)
    signal?.throwIfAborted()
    source = catalog.source; warning = catalog.warning
    entries = [...new Map(catalog.models.map(m => [m.id, m])).values()]
      .filter(m => m.id.toLowerCase().includes(query)).sort((a, b) => a.id.localeCompare(b.id))
      .map(m => ({
        provider_profile: profile.name, provider: profile.provider, model: m.id, ...guidance(profile.name, m.id), spawn_supported: true,
        context_window: m.context_limit ?? null, max_output_tokens: m.max_output_tokens ?? null,
        context_source: m.context_source ?? 'unknown', output_source: m.output_source ?? 'unknown',
      }))
    for (const entry of entries) {
      signal?.throwIfAborted()
      const reasoning = entry.spawn_supported ? await port.reasoning(profileName, entry.model as string) : undefined
      entry.reasoning_efforts = reasoning?.efforts ?? []
      entry.reasoning_source = reasoning?.source ?? 'unavailable'
      entry.reasoning_shape = reasoning?.shape ?? null
      entry.default_reasoning_effort = reasoning?.defaultEffort ?? null
    }
  } else {
    entries = profiles.filter(p => `${p.name} ${p.provider} ${p.model}`.toLowerCase().includes(query)).map(p => ({
      provider_profile: p.name, provider: p.provider, configured_model: p.model, active: p.active, ...guidance(p.name), spawn_supported: true,
    }))
  }
  signal?.throwIfAborted()
  const revision = Bun.hash(JSON.stringify({ profileName, query, source, warning, entries })).toString(16)
  if (offset > 0 && params.revision !== revision) {
    throw new Error('Inventory changed or revision missing. Retry with offset: 0 and omit revision; then use the returned revision and next_offset for subsequent pages.')
  }
  const page = entries.slice(offset, offset + limit)
  const quota = params.include_usage === true && profileName !== undefined && port.quota
    ? await port.quota(profileName, signal)
    : unknownProfileQuota('Subscription usage was not requested or no adapter is available.')
  signal?.throwIfAborted()
  const observedAt = new Date().toISOString()
  const configuredProviders = new Set(profiles.map(p => p.provider)).size
  const response = () => ({
    ok: true, mode: profileName === undefined ? 'providers' : 'models', configured_profiles: profiles.length,
    configured_providers: configuredProviders, observed_at: observedAt, source, ...(warning ? { warning } : {}), revision,
    total: entries.length, next_offset: offset + page.length < entries.length ? offset + page.length : null, entries: page, quota,
    guidance: "Pass each entry's provider_profile with its model, and pick reasoning_effort from its reasoning_efforts; configured_model is only the profile default. Configuration and catalog discovery do not guarantee model access. Context capacity is not subscription allowance.",
  })
  while (Buffer.byteLength(JSON.stringify(response()), 'utf8') > 60_000) {
    if (page.length <= 1) throw new Error('Inventory entry or metadata exceeds the response size limit')
    page.pop()
  }
  return response()
}
