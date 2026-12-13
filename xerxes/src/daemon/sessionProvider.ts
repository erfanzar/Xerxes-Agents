// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { canonicalProfileName, type ProfileStore, type ProviderProfile } from '../bridge/profiles.js'
import { claudeCodeCatalog } from '../llms/claudeCodeCatalog.js'
import { bareModel, resolveProvider } from '../llms/providerRegistry.js'

const SUBSCRIPTION_PROVIDERS = new Set(['claude-code', 'kimi-code', 'openai-codex'])

export function profileAcceptsModel(profile: ProviderProfile, model: string, mode: 'explicit' | 'claim' = 'explicit'): boolean {
  if (!SUBSCRIPTION_PROVIDERS.has(profile.provider)) return true
  const bare = bareModel(model)
  if (profile.provider === 'claude-code') return /^claude[-_]code\//i.test(model) || Boolean(claudeCodeCatalog.find(bare))
  const listed = Object.keys(profile.model_capabilities ?? {})
  if (listed.length) return listed.includes(model) || listed.includes(bare)
  return mode === 'explicit' || model === profile.model || bare === bareModel(profile.model)
}

export function sessionProvider(profiles: Pick<ProfileStore, 'get' | 'list' | 'active'>, session: { metadata: Record<string, unknown> }, model: string): ProviderProfile | undefined {
  const pinned = session.metadata.provider_profile
  if (typeof pinned === 'string' && pinned) {
    const profile = profiles.get(pinned)
    if (!profile || !profileAcceptsModel(profile, model)) throw new Error(`Provider profile ${pinned} cannot serve ${model}. Use /model to select its provider and model together.`)
    return profile
  }
  const all = profiles.list()
  if (!all.some(p => p.provider !== 'claude-code')) return undefined
  const owner = profileOwningModel(all, model)
  if (owner && profileAcceptsModel(owner, model, 'claim')) { session.metadata.provider_profile = owner.name; return owner }
  let inferred = ''
  try { inferred = resolveProvider(model) } catch { /* Custom model name. */ }
  const compatible = all.filter(p => profileAcceptsModel(p, model, 'claim'))
  const native = compatible.filter(p => p.provider === inferred || (inferred === 'openai' && p.provider === 'openai-codex'))
  const known = native.length ? native : compatible.filter(p => p.model === model || Object.hasOwn(p.model_capabilities ?? {}, model))
  const active = profiles.active()
  const profile = known.find(p => p.name === active?.name) ?? (known.length === 1 ? known[0] : undefined)
    ?? (!known.length && active && profileAcceptsModel(active, model, 'claim') && (!inferred || active.provider === 'openai') ? active : undefined)
  if (!profile && all.length) throw new Error(`No unambiguous provider profile for ${model}. Use /model to select its provider and model together.`)
  if (profile) session.metadata.provider_profile = profile.name
  return profile
}

export function profileOwningModel(profiles: readonly ProviderProfile[], model: string): ProviderProfile | undefined {
  const slash = model.indexOf('/')
  const prefix = slash > 0 ? canonicalProfileName(model.slice(0, slash).toLowerCase()) : ''
  const owners = profiles.filter(p => (prefix && (p.name.toLowerCase() === prefix || p.provider.toLowerCase() === prefix)) || p.model === model || Object.hasOwn(p.model_capabilities ?? {}, model))
  return owners.length === 1 ? owners[0] : undefined
}

export function agentProvider(profiles: Pick<ProfileStore, 'get' | 'list' | 'active'>, session: { metadata: Record<string, unknown> }, model: string): ProviderProfile | undefined {
  const pinned = typeof session.metadata.provider_profile === 'string' ? profiles.get(session.metadata.provider_profile) : undefined
  const listed = pinned ? Object.keys(pinned.model_capabilities ?? {}) : []
  if (pinned && (pinned.model === model || listed.includes(model) || !listed.length)) return sessionProvider(profiles, session, model)
  const owner = profileOwningModel(profiles.list(), model)
  return owner && profileAcceptsModel(owner, model) ? owner : sessionProvider(profiles, session, model)
}
