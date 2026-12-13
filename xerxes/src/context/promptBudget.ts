// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { SystemPromptSegment } from '../streaming/promptCaching.js'

export interface PromptSize { readonly chars: number; readonly estimatedTokens: number }
export interface LayerMeasurement extends PromptSize { readonly name: string }
export interface PromptMeasurement { readonly layers: readonly LayerMeasurement[]; readonly total: PromptSize }
export interface PromptBudgetOptions { readonly total?: number; readonly layers?: Readonly<Record<string, number>> }
export interface PromptBudgetOverage extends PromptSize { readonly layer: string; readonly budget: number; readonly reason: string }
export interface PromptBudgetReport extends PromptMeasurement { readonly ok: boolean; readonly overages: readonly PromptBudgetOverage[] }

export const DEFAULT_PROMPT_BUDGETS: { readonly total: number; readonly layers: Readonly<Record<string, number>> } = Object.freeze({
  total: 24_000,
  layers: Object.freeze({ bootstrap: 12_000, tool_guidance: 6_000, memory: 4_000, deferred_catalog: 2_000 }),
})

const BUDGET_REASONS: Readonly<Record<string, string>> = Object.freeze({
  total: 'The always-on prompt needs to leave room for conversation, tool results and the model reply on every turn.',
  bootstrap: 'Workspace instructions and skill discovery should orient the model without crowding out the current task.',
  tool_guidance: 'Always-on tool guidance should stay concise because tool schemas already carry their detailed contracts.',
  memory: 'Snapshot memory should supply selective durable facts rather than consume the space needed for the current conversation.',
  deferred_catalog: 'The deferred tool catalog is a discovery index; full tool details can be loaded on demand instead of repeated every turn.',
})

export function measureLayers(segments: readonly SystemPromptSegment[]): PromptMeasurement {
  const len = segments.length
  const layers: LayerMeasurement[] = new Array(len)
  let chars = len > 1 ? (len - 1) * 2 : 0
  for (let i = 0; i < len; i += 1) {
    const seg = segments[i]!
    const c = seg.text.length
    chars += c
    layers[i] = { name: seg.name, chars: c, estimatedTokens: Math.ceil(c / 4) }
  }
  return { layers, total: { chars, estimatedTokens: Math.ceil(chars / 4) } }
}

export function evaluateBudget(measure: PromptMeasurement, options: PromptBudgetOptions = {}): PromptBudgetReport {
  const totalBudget = options.total ?? DEFAULT_PROMPT_BUDGETS.total
  if (options.total !== undefined) validateBudget(totalBudget, 'total')
  let layerBudgets = DEFAULT_PROMPT_BUDGETS.layers
  if (options.layers !== undefined) {
    for (const [name, budget] of Object.entries(options.layers)) validateBudget(budget, name)
    layerBudgets = { ...DEFAULT_PROMPT_BUDGETS.layers, ...options.layers }
  }
  const overages: PromptBudgetOverage[] = []
  for (let i = 0; i < measure.layers.length; i += 1) {
    const l = measure.layers[i]!
    const budget = Object.hasOwn(layerBudgets, l.name) ? layerBudgets[l.name] : undefined
    if (budget !== undefined && l.estimatedTokens > budget) {
      overages.push({
        layer: l.name, chars: l.chars, estimatedTokens: l.estimatedTokens, budget,
        reason: (Object.hasOwn(BUDGET_REASONS, l.name) ? BUDGET_REASONS[l.name] : undefined)
          ?? `The always-on ${l.name} layer should stay within its configured share so other context has room on every turn.`,
      })
    }
  }
  if (measure.total.estimatedTokens > totalBudget) {
    overages.push({ layer: 'total', ...measure.total, budget: totalBudget, reason: BUDGET_REASONS.total! })
  }
  return { ok: overages.length === 0, total: measure.total, layers: measure.layers, overages }
}

function validateBudget(value: number, layer: string): void {
  if (!Number.isFinite(value) || value < 0) {
    throw new RangeError(`Prompt budget for '${layer}' must be a finite, non-negative estimated token count`)
  }
}
