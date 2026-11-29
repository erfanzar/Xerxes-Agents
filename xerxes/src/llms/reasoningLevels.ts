// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { modelCard } from './modelCards.js'
import { modelsDev, type LiveReasoning } from './modelsDev.js'
import type { ProviderName } from './providerRegistry.js'

export type ReasoningShape = 'effort' | 'inherent' | 'toggle'
export interface ReasoningLevel { readonly description?: string; readonly effort: string }
export interface ReasoningLevelSet {
  readonly defaultEffort: string | undefined; readonly levels: readonly ReasoningLevel[]; readonly shape: ReasoningShape
  readonly source: 'fallback' | 'provider'; readonly provenance?: 'provider_reported' | 'bundled_catalog' | 'provider_fallback'
  readonly canDisable?: boolean
}

export const REASONING_OFF = 'off'
export const REASONING_ON = 'on'

export function liveReasoningLevels(reasoning: LiveReasoning | undefined, source: 'provider' | 'catalog'): ReasoningLevelSet | undefined {
  if (!reasoning) return undefined
  const provenance = source === 'provider' ? 'provider_reported' as const : 'bundled_catalog' as const
  if (!reasoning.supported) return { defaultEffort: undefined, levels: [], shape: 'inherent', source: 'provider', provenance, canDisable: false }
  if (reasoning.efforts.length) {
    return {
      defaultEffort: reasoning.defaultEffort && reasoning.efforts.includes(reasoning.defaultEffort) ? reasoning.defaultEffort : undefined,
      levels: reasoning.efforts.map(effort => ({ effort })), shape: 'effort', source: 'provider', provenance, canDisable: reasoning.canDisable,
    }
  }
  return reasoning.canDisable
    ? { defaultEffort: undefined, levels: [{ effort: REASONING_ON }], shape: 'toggle', source: 'provider', provenance, canDisable: true }
    : { defaultEffort: undefined, levels: [], shape: 'inherent', source: 'provider', provenance, canDisable: false }
}

export const reasoningUnreported = (set: ReasoningLevelSet): boolean => set.source === 'fallback' && set.provenance === 'provider_fallback'
export const fallbackReasoningLevels = (_providerName?: ProviderName): ReasoningLevelSet =>
  ({ defaultEffort: undefined, levels: [], shape: 'inherent', source: 'fallback', provenance: 'provider_fallback', canDisable: false })
export const providerReasoningLevels = (levels: readonly ReasoningLevel[], defaultEffort: string | undefined): ReasoningLevelSet =>
  ({ defaultEffort, levels, shape: 'effort', source: 'provider', provenance: 'provider_reported' })

export function catalogReasoningLevels(model: string, providerName: ProviderName | undefined, baseUrl?: string): ReasoningLevelSet | undefined {
  if (!model.trim()) return undefined
  return liveReasoningLevels(modelsDev.find({ model, ...(providerName ? { provider: providerName } : {}), ...(baseUrl ? { baseUrl } : {}) })?.reasoning, 'catalog')
}

/**
 * A model whose card publishes separate thinking and thinking-off sampling
 * (Bonsai) has a thinking switch even when its local server reports nothing:
 * on/off, sent as its chat-template flag. Undefined for other models.
 *
 * The switch starts on: these chat templates think unless told not to, so an
 * unset effort already runs with thinking. Reporting "off" for it made the
 * picker read Off while the model reasoned.
 */
export function cardReasoningLevels(model: string): ReasoningLevelSet | undefined {
  const sampling = modelCard(model).sampling
  if (!sampling?.thinking || !sampling.instruct) return undefined
  const toggle = liveReasoningLevels({ supported: true, canDisable: true, efforts: [] }, 'catalog')
  return toggle ? { ...toggle, defaultEffort: REASONING_ON } : undefined
}

/**
 * The set with its default taken from the profile's own sampling, which is
 * what an unset effort runs with: `reasoning_effort` when the model offers it,
 * else `thinking: true` / `false` as the on/off switch. A value the model does
 * not offer leaves the set as it was.
 */
export function withConfiguredDefault(
  set: ReasoningLevelSet,
  sampling: Readonly<Record<string, unknown>> | undefined,
): ReasoningLevelSet {
  if (!sampling) return set
  const selectable = selectableEfforts(set)
  const effort = typeof sampling.reasoning_effort === 'string' ? resolveEffort(set, sampling.reasoning_effort) : undefined
  const configured = effort !== undefined && selectable.includes(effort)
    ? effort
    : sampling.thinking === true && selectable.includes(REASONING_ON)
      ? REASONING_ON
      : sampling.thinking === false && selectable.includes(REASONING_OFF)
        ? REASONING_OFF
        : undefined
  return configured === undefined || configured === set.defaultEffort ? set : { ...set, defaultEffort: configured }
}

export function selectableEfforts(set: ReasoningLevelSet): readonly string[] {
  if (set.shape === 'inherent') return []
  const efforts = set.levels.map(l => l.effort)
  return set.canDisable === false ? efforts : [REASONING_OFF, ...efforts]
}

export function resolveEffort(set: ReasoningLevelSet, requested: string): string | undefined {
  const clean = requested.trim().toLowerCase()
  if (!clean) return undefined
  if (reasoningUnreported(set)) return requested.trim()
  if (set.shape === 'inherent') return undefined
  if (clean === REASONING_OFF) return set.canDisable === false ? undefined : REASONING_OFF
  return set.levels.find(l => l.effort.toLowerCase() === clean)?.effort
}

export const isGradedEffort = (effort: string | undefined): boolean => {
  if (!effort) return false
  const clean = effort.trim().toLowerCase()
  return clean !== REASONING_OFF && clean !== REASONING_ON
}

export function reasoningShapeNote(set: ReasoningLevelSet): string {
  if (set.shape === 'toggle') return 'this provider only switches thinking on or off'
  if (set.source !== 'provider') return 'nothing reports reasoning controls for this model; the provider decides'
  if (set.shape === 'inherent') return set.levels.length ? 'this provider selects reasoning by model; there is nothing to set' : 'this model decides its own reasoning; there is nothing to set'
  return set.provenance === 'bundled_catalog' ? 'from models.dev for this model' : 'reported by the provider for this model'
}
