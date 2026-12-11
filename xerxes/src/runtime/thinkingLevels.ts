// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Claude-Code-style thinking escalation ladder.
 *
 * WHY this exists: users need a lightweight, inline way to ask for deeper
 * reasoning on one hard prompt without touching session configuration. A
 * keyword embedded anywhere in the user prompt escalates the thinking budget
 * for that turn only: `think` < `think hard` (alias `megathink`) <
 * `think harder` < `ultrathink`.
 *
 * WHY whole-word, longest-phrase-first detection: a bare substring match
 * would fire on ordinary words like "rethinking" or "something", and testing
 * `think` before `ultrathink` would shadow the strongest level. Anchoring
 * each keyword with `\b` word boundaries keeps prose inert, and scanning the
 * ladder strongest-first guarantees the highest escalation wins when several
 * keywords appear in one prompt. Matching is case-insensitive because these
 * keywords are conversational triggers, not syntax.
 */
import { maskPromptLiterals } from './promptLiterals.js'

export type ThinkingLevel = 'think' | 'think_hard' | 'think_harder' | 'ultrathink'

/** Effort words providers publish; the session keeps whichever one was picked. */
export type GradedEffort = 'minimal' | 'low' | 'medium' | 'high' | 'xhigh' | 'max' | 'on'
const GRADED_EFFORTS: ReadonlySet<string> = new Set<GradedEffort>(['minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'on'])

export interface ThinkingDirective {
  /** Token budget requested from providers that accept one; omitted when only an effort level was chosen. */
  readonly budgetTokens?: number
  /** Provider-neutral effort hint for effort-based reasoning APIs. */
  readonly effort: GradedEffort
  readonly level: ThinkingLevel
  /** The exact keyword that matched, for status surfaces. */
  readonly matchedKeyword: string
}

/**
 * The ladder, ordered strongest-first so a linear scan resolves precedence.
 * Budgets roughly double per rung: the bottom rung is a cheap nudge while the
 * top approaches common provider thinking caps. Each rung also carries an
 * effort hint so effort-based reasoning APIs (which accept no token budget)
 * follow the same escalation shape.
 */
const LEVELS: readonly (ThinkingDirective & { readonly keywords: readonly string[] })[] = [
  { budgetTokens: 32_000, effort: 'high', keywords: ['ultrathink'], level: 'ultrathink', matchedKeyword: 'ultrathink' },
  { budgetTokens: 20_000, effort: 'high', keywords: ['think harder'], level: 'think_harder', matchedKeyword: 'think harder' },
  { budgetTokens: 10_000, effort: 'medium', keywords: ['think hard', 'megathink'], level: 'think_hard', matchedKeyword: 'think hard' },
  // No bare "think": "I think…" and "what do you think?" are ordinary speech,
  // and flipping thinking on for one turn and off for the next changed the
  // request (and, on Anthropic, the replayed thinking blocks) every time.
]

/**
 * Build the whole-word matcher for one keyword. Regex metacharacters are
 * escaped so keywords stay literal text, and whitespace runs collapse to
 * `\s+` so "think   hard" still matches the "think hard" rung.
 */
function keywordPattern(keyword: string): RegExp {
  const escaped = keyword.replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/\s+/g, '\\s+')
  return new RegExp(`\\b${escaped}\\b`, 'i')
}

/**
 * Pre-compiled matchers flattened from LEVELS. flatMap preserves LEVELS
 * order, so the first pattern that matches is always the strongest level
 * present in the prompt. Each entry pins `matchedKeyword` to the specific
 * alias being scanned (e.g. `megathink` rather than `think hard`).
 */
const PATTERNS: readonly { readonly directive: ThinkingDirective; readonly pattern: RegExp }[] = LEVELS.flatMap(
  ({ keywords, ...directive }) =>
    keywords.map(keyword => ({
      directive: { ...directive, matchedKeyword: keyword },
      pattern: keywordPattern(keyword),
    })),
)

/**
 * Detect the strongest thinking escalation keyword in a prompt, if any. The
 * early return is safe because PATTERNS is pre-sorted strongest-first: the
 * first hit is already the winning rung, so weaker keywords never shadow a
 * stronger one. A fresh directive copy is returned so callers cannot mutate
 * the shared ladder entries.
 */
export function detectThinkingDirective(prompt: string): ThinkingDirective | undefined {
  // Matched against a masked copy so a keyword the user is quoting rather than
  // issuing cannot escalate the turn: "fix the parser in `ultrathink.ts`" and a
  // pasted log line containing "think harder" both used to buy a 32k thinking
  // budget, silently, on every turn that mentioned them.
  const speaking = maskPromptLiterals(prompt)
  for (const { directive, pattern } of PATTERNS) {
    if (pattern.test(speaking)) return { ...directive }
  }
  return undefined
}

/**
 * Ultra mode pins every turn to the top of the ladder, regardless of prompt
 * content. Frozen because it is a shared singleton: a caller mutating the
 * returned directive must never corrupt the canonical ultra preset.
 */
export const ULTRA_THINKING_DIRECTIVE: ThinkingDirective = Object.freeze({
  budgetTokens: 32_000,
  effort: 'high',
  level: 'ultrathink',
  matchedKeyword: 'ultra mode',
})

export interface SessionThinkingDefaults {
  readonly budgetTokens?: number
  readonly effort?: string
  /**
   * Explicit session toggle. A bare budget or effort implies enabled on its
   * own, so a profile can switch thinking on with a single field; only
   * `enabled: false` force-disables thinking even when the others are set.
   */
  readonly enabled?: boolean
}

/**
 * Resolve one turn's effective thinking directive.
 *
 * Precedence: ultra mode > keyword in this turn's prompt > session defaults
 * (runtime settings over profile sampling). WHY this order: an explicit,
 * deliberate per-turn signal must outrank ambient session configuration, and
 * between the two per-turn signals the session-wide ultra toggle outranks an
 * inline keyword because the user opted every turn into maximum reasoning.
 * Keywords are re-detected per prompt, so an escalation in one turn never
 * leaks into later turns. No enabled flag, budget, or effort means thinking
 * stays off for the turn.
 */
export function resolveTurnThinking(options: {
  readonly defaults?: SessionThinkingDefaults
  readonly prompt: string
  readonly ultraMode: boolean
}): ThinkingDirective | undefined {
  const configured = sessionThinking(options.defaults)
  if (options.ultraMode) {
    // Ultra mode raises reasoning to at least high/32k, never downgrading an
    // explicit xhigh or max effort the user already selected.
    const effort = configured && effortRank(configured.effort) > effortRank(ULTRA_THINKING_DIRECTIVE.effort)
      ? configured.effort
      : ULTRA_THINKING_DIRECTIVE.effort
    return { ...ULTRA_THINKING_DIRECTIVE, effort }
  }
  const keyword = detectThinkingDirective(options.prompt)
  // A keyword may only raise the level: "think hard" on a session already at
  // xhigh used to drop that turn to medium.
  if (keyword && (!configured || effortRank(keyword.effort) > effortRank(configured.effort))) return keyword
  return configured
}

const EFFORT_RANK: Readonly<Record<string, number>> = { minimal: 0, low: 1, on: 2, medium: 2, high: 3, xhigh: 4, max: 5 }
const effortRank = (effort: string | undefined) => EFFORT_RANK[effort ?? ''] ?? -1

function sessionThinking(defaults: SessionThinkingDefaults | undefined): ThinkingDirective | undefined {
  if (defaults?.enabled !== true && defaults?.budgetTokens === undefined && !defaults?.effort) return undefined
  if (defaults?.enabled === false) return undefined
  // An explicit off-value effort disables even when a budget is configured;
  // a configured 'low' effort is preserved instead of silently upgraded.
  const configuredEffort = defaults?.effort?.trim().toLowerCase()
  if (configuredEffort === 'off' || configuredEffort === 'none' || configuredEffort === 'disabled') return undefined
  // Only synthesize the 10k default budget for a bare `enabled: true` toggle
  // (no explicit effort or budget). When the user selected a graded effort
  // (low/medium/high/xhigh/max), leave budgetTokens unset so budget-based
  // providers scale from the effort level and strict OpenAI-compat APIs do not
  // receive a fabricated top-level `thinking_budget`.
  const budgetTokens = defaults.budgetTokens ?? (configuredEffort ? undefined : 10_000)
  return {
    ...(budgetTokens === undefined ? {} : { budgetTokens }),
    // The effort picked from the provider's own list travels as picked:
    // clamping to low/medium/high silently ran `xhigh`/`max` at medium.
    effort: configuredEffort && GRADED_EFFORTS.has(configuredEffort) ? configuredEffort as GradedEffort : 'medium',
    level: 'think_hard',
    matchedKeyword: 'session default',
  }
}
