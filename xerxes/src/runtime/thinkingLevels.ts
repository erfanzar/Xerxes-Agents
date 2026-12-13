// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { maskPromptLiterals } from './promptLiterals.js'

export type ThinkingLevel = 'think' | 'think_hard' | 'think_harder' | 'ultrathink'
export type GradedEffort = 'minimal' | 'low' | 'medium' | 'high' | 'xhigh' | 'max' | 'on'
export interface ThinkingDirective { readonly budgetTokens?: number; readonly effort: GradedEffort; readonly level: ThinkingLevel; readonly matchedKeyword: string }
export interface SessionThinkingDefaults { readonly budgetTokens?: number; readonly effort?: string; readonly enabled?: boolean }

const GRADED_EFFORTS: ReadonlySet<string> = new Set<GradedEffort>(['minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'on'])
const EFFORT_RANK: Readonly<Record<string, number>> = { minimal: 0, low: 1, on: 2, medium: 2, high: 3, xhigh: 4, max: 5 }
const effortRank = (effort: string | undefined): number => EFFORT_RANK[effort ?? ''] ?? -1

const PATTERNS: readonly { readonly directive: ThinkingDirective; readonly pattern: RegExp }[] = ([
  { budgetTokens: 32_000, effort: 'high', keywords: ['ultrathink'], level: 'ultrathink' },
  { budgetTokens: 20_000, effort: 'high', keywords: ['think harder'], level: 'think_harder' },
  { budgetTokens: 10_000, effort: 'medium', keywords: ['think hard', 'megathink'], level: 'think_hard' },
] as const).flatMap(({ keywords, ...d }) =>
  keywords.map(k => ({
    directive: { ...d, matchedKeyword: k },
    pattern: new RegExp(`\\b${k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/\s+/g, '\\s+')}\\b`, 'i'),
  })),
)

export const ULTRA_THINKING_DIRECTIVE: ThinkingDirective = Object.freeze({
  budgetTokens: 32_000, effort: 'high', level: 'ultrathink', matchedKeyword: 'ultra mode',
})

export function detectThinkingDirective(prompt: string): ThinkingDirective | undefined {
  const speaking = maskPromptLiterals(prompt)
  for (const { directive, pattern } of PATTERNS) if (pattern.test(speaking)) return { ...directive }
  return undefined
}

export function resolveTurnThinking(options: { readonly defaults?: SessionThinkingDefaults; readonly prompt: string; readonly ultraMode: boolean }): ThinkingDirective | undefined {
  const configured = sessionThinking(options.defaults)
  if (options.ultraMode) {
    const effort = configured && effortRank(configured.effort) > effortRank(ULTRA_THINKING_DIRECTIVE.effort) ? configured.effort : ULTRA_THINKING_DIRECTIVE.effort
    return { ...ULTRA_THINKING_DIRECTIVE, effort }
  }
  const keyword = detectThinkingDirective(options.prompt)
  if (keyword && (!configured || effortRank(keyword.effort) > effortRank(configured.effort))) return keyword
  return configured
}

function sessionThinking(defaults: SessionThinkingDefaults | undefined): ThinkingDirective | undefined {
  if ((defaults?.enabled !== true && defaults?.budgetTokens === undefined && !defaults?.effort) || defaults?.enabled === false) return undefined
  const eff = defaults.effort?.trim().toLowerCase()
  if (eff === 'off' || eff === 'none' || eff === 'disabled') return undefined
  const budgetTokens = defaults.budgetTokens ?? (eff ? undefined : 10_000)
  return {
    ...(budgetTokens === undefined ? {} : { budgetTokens }),
    effort: eff && GRADED_EFFORTS.has(eff) ? (eff as GradedEffort) : 'medium',
    level: 'think_hard', matchedKeyword: 'session default',
  }
}
