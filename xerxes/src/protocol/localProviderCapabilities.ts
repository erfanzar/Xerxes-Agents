// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'

export interface LocalProviderCapabilities {
  readonly version: 1; readonly model: string
  readonly reasoning: { readonly shape: 'effort' | 'toggle' | 'inherent'; readonly efforts: readonly string[]; readonly canDisable: boolean; readonly provenance: 'provider_reported' | 'bundled_catalog' | 'provider_fallback' }
}
const invalid = () => new Error('Invalid local provider capability snapshot. Review local setup before retrying.')

export function parseLocalProviderCapabilities(value: unknown, model: string): LocalProviderCapabilities | undefined {
  if (value === undefined) return undefined
  if (!isRecord(value) || value.version !== 1 || value.model !== model || !model.trim() || model.length > 512 || /[\x00-\x1f\x7f]/.test(model)
    || Object.keys(value).some(k => k !== 'version' && k !== 'model' && k !== 'reasoning') || !isRecord(value.reasoning)) throw invalid()
  const r = value.reasoning
  if (!['effort', 'toggle', 'inherent'].includes(String(r.shape)) || typeof r.canDisable !== 'boolean'
    || !['provider_reported', 'bundled_catalog', 'provider_fallback'].includes(String(r.provenance))
    || Object.keys(r).some(k => k !== 'shape' && k !== 'efforts' && k !== 'canDisable' && k !== 'provenance')
    || !Array.isArray(r.efforts) || r.efforts.length > 16
    || r.efforts.some(e => typeof e !== 'string' || !/^[a-z][a-z0-9_-]{0,31}$/.test(e) || e === 'off')
    || new Set(r.efforts).size !== r.efforts.length
    || (r.shape === 'inherent' && (r.efforts.length > 0 || r.canDisable))
    || (r.shape === 'toggle' && (r.efforts.length !== 1 || r.efforts[0] !== 'on'))
    || (r.shape === 'effort' && (!r.efforts.length || r.efforts.includes('on')))) throw invalid()
  return Object.freeze({ version: 1, model, reasoning: Object.freeze({
    shape: r.shape as LocalProviderCapabilities['reasoning']['shape'], efforts: Object.freeze([...r.efforts] as string[]),
    canDisable: r.canDisable, provenance: r.provenance as LocalProviderCapabilities['reasoning']['provenance'],
  }) })
}
