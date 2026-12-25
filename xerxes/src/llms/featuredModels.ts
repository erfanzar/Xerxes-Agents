// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'

/**
 * The cloud models someone new to Xerxes picks from, by their real names,
 * before any source is connected: the newest model of each family from the
 * well-known makers. Read from models.dev when it is reachable; the list below
 * is what it said when this file was last updated, for a first start offline.
 */

export interface FeaturedModel { readonly id: string; readonly name: string; readonly family: string; readonly released: string }
export interface FeaturedMaker { readonly id: string; readonly name: string; readonly models: readonly FeaturedModel[] }

const MAKERS: ReadonlyArray<readonly [id: string, name: string]> = [
  ['anthropic', 'Anthropic'], ['openai', 'OpenAI'], ['google', 'Google'], ['xai', 'xAI'], ['deepseek', 'DeepSeek'],
  ['moonshotai', 'Moonshot AI'], ['zai', 'Z.ai'], ['alibaba', 'Alibaba'], ['mistral', 'Mistral'],
]
/** Models some makers' lists also carry from others, and builds made for one industry, one test or one snapshot. */
const VARIANT = /healthcare|legal|preview|experimental|\bexp\b|latest|highspeed|flashx|prime|vision|image|audio|live|omni|codex|code\b|chat\b|deep.?research|computer.?use|daybreak|cyber|\d{4}$/i
const OWN_FAMILY: Readonly<Record<string, RegExp>> = { alibaba: /^qwen/, mistral: /^(?:mistral|magistral|ministral)/, zai: /^glm/, moonshotai: /^kimi/ }
const DAY_MS = 24 * 60 * 60_000, MAX_AGE_MS = 400 * DAY_MS, FLAGSHIP_AGE_MS = 200 * DAY_MS
/** A short list: the full range of the makers most people start with, and one leading model from each of the others. */
const SHOWN: Readonly<Record<string, number>> = { anthropic: 4, openai: 4, google: 2 }

const text = (v: unknown): string => typeof v === 'string' ? v.trim() : ''

export function featuredFromModelsDev(document: unknown): FeaturedMaker[] {
  if (!isRecord(document)) return []
  return MAKERS.flatMap(([id, name]) => {
    const provider = document[id], models = isRecord(provider) && isRecord(provider.models) ? Object.values(provider.models) : []
    const rows = models.flatMap(raw => {
      if (!isRecord(raw) || raw.tool_call !== true) return []
      const outputs = isRecord(raw.modalities) && Array.isArray(raw.modalities.output) ? raw.modalities.output : ['text']
      const model = { id: text(raw.id), name: text(raw.name), family: text(raw.family), released: text(raw.release_date) }
      if (outputs.length !== 1 || outputs[0] !== 'text' || !model.id || !model.name || !model.family || !/^\d{4}-\d{2}/.test(model.released)) return []
      if (VARIANT.test(model.id) || VARIANT.test(model.name) || (OWN_FAMILY[id] && !OWN_FAMILY[id].test(model.family))) return []
      const cost = isRecord(raw.cost) && typeof raw.cost.output === 'number' ? raw.cost.output : 0
      return [{ model, cost }]
    }).sort((a, b) => b.model.released.localeCompare(a.model.released) || b.cost - a.cost)
    const newest = Date.parse(rows[0]?.model.released ?? ''), seen = new Set<string>(), shown = SHOWN[id]
    const families = rows.filter(({ model }) => {
      if (seen.has(model.family) || newest - Date.parse(model.released) > (shown ? MAX_AGE_MS : FLAGSHIP_AGE_MS)) return false
      seen.add(model.family); return true
    })
    // With room for one, a maker's top model says more than its latest small one; the price tells them apart.
    const picked = (shown ? families.slice(0, shown) : [...families].sort((a, b) => b.cost - a.cost).slice(0, 1)).map(({ model }) => model)
    return picked.length ? [{ id, name, models: picked }] : []
  })
}

const model = (id: string, name: string, family: string, released: string): FeaturedModel => ({ id, name, family, released })

export const BUILTIN_FEATURED: readonly FeaturedMaker[] = [
  { id: 'anthropic', name: 'Anthropic', models: [
    model('claude-opus-5-6', 'Claude Opus 5.6', 'claude-opus', '2026-12-21'), model('claude-sonnet-5-6', 'Claude Sonnet 5.6', 'claude-sonnet', '2026-12-21'),
    model('claude-fable-5-2', 'Claude Fable 5.2', 'claude-fable', '2026-11-09'), model('claude-haiku-5-5', 'Claude Haiku 5.5', 'claude-haiku', '2026-10-07'),
  ] },
  { id: 'openai', name: 'OpenAI', models: [
    model('gpt-6.3-astra', 'GPT-6.3 Astra', 'gpt-astra', '2026-12-11'), model('gpt-6.2-sol', 'GPT-6.2 Sol', 'gpt-sol', '2026-11-17'),
    model('gpt-6.1-terra', 'GPT-6.1 Terra', 'gpt-terra', '2026-10-26'), model('gpt-6-luna', 'GPT-6 Luna', 'gpt-luna', '2026-09-22'),
  ] },
  { id: 'google', name: 'Google', models: [
    model('gemini-helium', 'Gemini Helium', 'gemini', '2026-12-18'), model('gemini-3.8-flash', 'Gemini 3.8 Flash', 'gemini-flash', '2026-09-02'),
  ] },
  { id: 'xai', name: 'xAI', models: [model('grok-4.7', 'Grok 4.7', 'grok', '2026-09-21')] },
  { id: 'deepseek', name: 'DeepSeek', models: [model('deepseek-v4-pro', 'DeepSeek V4 Pro', 'deepseek-pro', '2026-08-13')] },
  { id: 'moonshotai', name: 'Moonshot AI', models: [model('kimi-k3.1-pro', 'Kimi K3.1 Pro', 'kimi-pro', '2026-10-23')] },
  { id: 'zai', name: 'Z.ai', models: [model('glm-5.4', 'GLM-5.4', 'glm', '2026-11-23')] },
  { id: 'alibaba', name: 'Alibaba', models: [model('qwen4-max', 'Qwen4 Max', 'qwen-max', '2026-11-16')] },
  { id: 'mistral', name: 'Mistral', models: [model('mistral-large-4', 'Mistral Large 4', 'mistral-large', '2026-10-05')] },
]
