// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ProviderProfile } from '../bridge/profiles.js'

const INLINE_CATALOG_LIMIT = 12

export function renderDelegationModels(
  profiles: readonly (ProviderProfile & { readonly active?: boolean })[],
  currentProfile?: string,
): string {
  const lines: string[] = []
  const price = (v: number | undefined): string => v === undefined ? '?' : String(v >= 1 ? Math.round(v * 100) / 100 : Math.round(v * 1000) / 1000)
  const describe = (p: ProviderProfile, m: string): string => {
    const c = p.model_capabilities?.[m]?.cost
    const i = typeof c?.input === 'number' ? c.input : undefined
    const o = typeof c?.output === 'number' ? c.output : undefined
    return i === undefined && o === undefined ? m : `${m} ($${price(i)}/$${price(o)})`
  }
  for (const profile of profiles) {
    const reported = Object.keys(profile.model_capabilities ?? {})
    const models = reported.length ? reported : profile.model ? [profile.model] : []
    if (!models.length) continue
    const marker = profile.name === currentProfile ? ' (this conversation)' : ''
    lines.push(models.length > INLINE_CATALOG_LIMIT
      ? `- ${profile.name}${marker}: ${models.length} models${profile.model ? `; saved model ${describe(profile, profile.model)}` : ''}. Search them with list_available_models.`
      : `- ${profile.name}${marker}: ${models.map(m => describe(profile, m)).join(', ')}`)
  }
  if (!lines.length) return ''
  return [
    '# Models for delegated agents',
    'Pick a model per agent (with profile when it lives on another provider than this conversation). Use a fast, cheap one for mechanical reading, search, extraction and classification, and a strong one for judgement, subtle verification and synthesis. Prices are USD per million input/output tokens where published.',
    ...lines,
  ].join('\n')
}
