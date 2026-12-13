// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'

export type ContextDeltaLayer = 'interaction-mode' | 'model' | 'permission' | 'reasoning'
export interface ContextDelta { readonly at: number; readonly layer: ContextDeltaLayer; readonly value: string }

const CONTEXT_DELTAS_KEY = 'context_deltas'
export const MAX_CONTEXT_DELTAS = 16

const LAYER_LABELS: Record<ContextDeltaLayer, string> = {
  'interaction-mode': 'interaction mode', model: 'model', permission: 'permission mode', reasoning: 'reasoning effort',
}

const isContextDelta = (v: unknown): v is ContextDelta =>
  isRecord(v) && typeof v.at === 'number' && Number.isFinite(v.at) && typeof v.value === 'string' && typeof v.layer === 'string' && v.layer in LAYER_LABELS

export const readContextDeltas = (metadata: Readonly<Record<string, unknown>>): readonly ContextDelta[] => {
  const raw = metadata[CONTEXT_DELTAS_KEY]
  return Array.isArray(raw) ? raw.filter(isContextDelta) : []
}

export function appendContextDelta(metadata: Record<string, unknown>, delta: ContextDelta): void {
  metadata[CONTEXT_DELTAS_KEY] = [...readContextDeltas(metadata), delta].slice(-MAX_CONTEXT_DELTAS)
}

export function mergeContextDeltas(first: Readonly<Record<string, unknown>>, second: Readonly<Record<string, unknown>>): readonly ContextDelta[] {
  const unique = new Map<string, ContextDelta>()
  for (const d of [...readContextDeltas(first), ...readContextDeltas(second)]) unique.set(`${d.at}\0${d.layer}\0${d.value}`, d)
  return [...unique.values()].sort((a, b) => a.at - b.at).slice(-MAX_CONTEXT_DELTAS)
}

export function takeContextDeltas(metadata: Record<string, unknown>): readonly ContextDelta[] {
  const drained = readContextDeltas(metadata)
  if (drained.length) delete metadata[CONTEXT_DELTAS_KEY]
  return drained
}

export const renderContextDeltas = (deltas: readonly ContextDelta[]): string =>
  deltas.length ? ['[Context updated]', ...deltas.map(d => `- ${LAYER_LABELS[d.layer]}: ${d.value}`)].join('\n') : ''

export const contextDeltaFor = (previous: string | undefined, next: string, now: number, layer: ContextDeltaLayer): ContextDelta | undefined =>
  previous === next ? undefined : { at: now, layer, value: next }
