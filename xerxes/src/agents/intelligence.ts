// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'

export const AGENT_INTELLIGENCE_LEVELS = ['light', 'balanced', 'smart'] as const
export type AgentIntelligence = typeof AGENT_INTELLIGENCE_LEVELS[number]
export interface AgentTierSettings { readonly model: string; readonly provider_profile?: string; readonly reasoning_effort?: string }
export interface AgentIntelligenceConfig {
  readonly default?: AgentIntelligence | 'inherit'
  readonly light?: string | AgentTierSettings
  readonly balanced?: string | AgentTierSettings
  readonly smart?: string | AgentTierSettings
}

const TIER_KEYS = new Set(['model', 'provider_profile', 'reasoning_effort'])

export function parseAgentIntelligence(value: unknown): AgentIntelligence | undefined {
  if (value === undefined) return undefined
  if ((AGENT_INTELLIGENCE_LEVELS as readonly unknown[]).includes(value)) return value as AgentIntelligence
  throw new ValidationError('intelligence', 'must be light, balanced, or smart', value)
}

export function parseAgentIntelligenceConfig(value: unknown): AgentIntelligenceConfig {
  if (value === undefined) return Object.freeze({})
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw new ValidationError('agent_intelligence', 'must be an object with default, light, balanced, or smart', value)
  }
  const config: { default?: AgentIntelligence | 'inherit'; light?: string | AgentTierSettings; balanced?: string | AgentTierSettings; smart?: string | AgentTierSettings } = {}
  for (const [key, entry] of Object.entries(value)) {
    if (key === 'default') {
      const level = entry === 'inherit' ? 'inherit' : parseAgentIntelligence(entry)
      if (level === undefined) throw new ValidationError('agent_intelligence.default', 'must be inherit, light, balanced, or smart', entry)
      config.default = level
    } else if ((AGENT_INTELLIGENCE_LEVELS as readonly string[]).includes(key)) {
      if (typeof entry === 'string' && entry.trim()) config[key as AgentIntelligence] = entry.trim()
      else if (entry && typeof entry === 'object' && !Array.isArray(entry)) {
        const f = entry as Record<string, unknown>
        if (Object.keys(f).some(k => !TIER_KEYS.has(k)) || typeof f.model !== 'string' || !f.model.trim()) {
          throw new ValidationError(`agent_intelligence.${key}`, 'requires model and optional provider_profile/reasoning_effort', entry)
        }
        for (const field of ['provider_profile', 'reasoning_effort'] as const) {
          if (f[field] !== undefined && (typeof f[field] !== 'string' || !f[field].trim())) {
            throw new ValidationError(`agent_intelligence.${key}.${field}`, 'must be a non-empty string', f[field])
          }
        }
        config[key as AgentIntelligence] = Object.freeze({
          model: f.model.trim(),
          ...(typeof f.provider_profile === 'string' ? { provider_profile: f.provider_profile.trim() } : {}),
          ...(typeof f.reasoning_effort === 'string' ? { reasoning_effort: f.reasoning_effort.trim() } : {}),
        })
      } else throw new ValidationError(`agent_intelligence.${key}`, 'must be a model name or tier settings', entry)
    } else throw new ValidationError(`agent_intelligence.${key}`, 'unknown setting', entry)
  }
  if (config.default && config.default !== 'inherit' && !config[config.default]) {
    throw new ValidationError('agent_intelligence.default', 'requires a model mapping for its tier', config.default)
  }
  return Object.freeze(config)
}

export function resolveAgentIntelligenceModel(config: AgentIntelligenceConfig, intelligence?: AgentIntelligence, model?: string): string | undefined {
  return resolveAgentIntelligenceSettings(config, intelligence, model)?.model
}

export function resolveAgentIntelligenceTier(config: AgentIntelligenceConfig, intelligence?: AgentIntelligence): AgentTierSettings | undefined {
  const level = intelligence ?? config.default
  if (!level || level === 'inherit') return undefined
  const selected = config[level]
  return !selected ? undefined : typeof selected === 'string' ? { model: selected } : selected
}

export function resolveAgentIntelligenceSettings(config: AgentIntelligenceConfig, intelligence?: AgentIntelligence, model?: string): AgentTierSettings | undefined {
  if (model?.trim()) return { model: model.trim() }
  const level = intelligence ?? config.default
  if (!level || level === 'inherit') return undefined
  const selected = config[level]
  if (!selected) throw new ValidationError('intelligence', `configure runtime.agent_intelligence.${level} with a model name, or pass model explicitly`, level)
  return typeof selected === 'string' ? { model: selected } : selected
}
