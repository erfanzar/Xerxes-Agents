// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { FactoryBrief, FactoryRun } from '../client/factory.js'
import { FACTORY_SPECIALISTS, type FactorySpecialist, type FactoryVerdict, type FactoryWorkflow } from '../client/factoryEvidence.js'
import { isRecord } from '../core/parse.js'
import { redactString } from '../security/redact.js'
import type { FactoryPreferences } from './factoryInsights.js'
import { factoryJson } from './factoryJson.js'

export const factoryDigest = (s: string): string => new Bun.CryptoHasher('sha256').update(s).digest('hex')

/** Only raise risk. A repository can supply evidence but cannot choose a recipe,
 * remove a gate, provide prompts, or select a model. Quoted Git paths are ambiguous. */
export function factoryReviews(source: string, minimum: readonly FactorySpecialist[] = ['code']): FactorySpecialist[] {
  if (/^diff --git "/m.test(source)) return [...FACTORY_SPECIALISTS]
  const sensitive = /auth|log[ -]?in|sign[ -]?in|session|crypto|password|secret|token|permission|oauth|\bkey\b|cookie|security|privacy|payment|credential|sandbox|shell|exec\b|command|\bipc\b|\bssh\b|\bsql\b|network|fetch\(|child_process|innerHTML|eval\(/i.test(source)
  const visual = /\b(ui|ux|controls?|screens?|forms?|menus?|buttons?|panels?|dialog|layout|style|frontend|renderer|accessibility|keyboard|focus|visual|navbar|sidebar|toolbar|modal|interface design)\b|\.(?:html?|tsx|jsx|[s]?css|vue|svelte)\b|<(?:div|button|input|form)\b/i.test(source)
  return FACTORY_SPECIALISTS.filter(role => role === 'code' || minimum.includes(role) || (role === 'security' ? sensitive : visual))
}

export const factoryHasScreen = (run: Pick<FactoryRun, 'workflow'>): boolean => run.workflow?.required.includes('ui') === true

export function factoryRecipe(run: FactoryRun, brief: FactoryBrief, route: string, preferences: Pick<FactoryPreferences, 'earlyPreflight' | 'fullReview'>, full: boolean, render: boolean, localAccess = false): FactoryWorkflow {
  const fullReview = full || preferences.fullReview, earlyPreflight = preferences.earlyPreflight
  const required = fullReview ? FACTORY_SPECIALISTS : factoryReviews([run.request, brief.scope, brief.outcome, brief.constraints, ...brief.checks.map(c => c.description)].join('\n'))
  return { version: `darius.2.${Number(earlyPreflight)}${Number(fullReview)}${Number(render)}${localAccess ? '.local' : ''}`, model: run.model, window: run.window ?? 'standard', binding: factoryDigest(route), earlyPreflight, fullReview, render, required, ...(localAccess ? { localAccess } : {}) }
}

export function factoryScenarios(source: string): NonNullable<FactoryRun['cases']> {
  const pair = factoryJson(source)
  if (!isRecord(pair) || typeof pair.success !== 'string' || typeof pair.negative !== 'string') return []
  const positive = pair.success.trim(), negative = pair.negative.trim()
  if (positive === negative || [positive, negative].some(s => !s || s.length > 4000 || s.includes('\0'))) return []
  return [{ kind: 'success', description: positive }, { kind: 'negative', description: negative }]
}

export function factoryDecision(text: string): Pick<FactoryVerdict, 'decision' | 'summary'> {
  const v = factoryJson(text)
  if (!isRecord(v) || !Object.keys(v).every(k => ['approved', 'summary', 'escalate'].includes(k)) || typeof v.approved !== 'boolean'
    || (v.escalate !== undefined && typeof v.escalate !== 'boolean') || (v.escalate && v.approved)
    || typeof v.summary !== 'string' || !v.summary.trim() || v.summary.includes('\0') || v.summary.length > 8000) {
    throw new Error('A reviewer did not return a clear decision. Request another review.')
  }
  return { decision: v.approved ? 'pass' : v.escalate ? 'escalate' : 'changes', summary: redactString(v.summary.trim()).slice(0, 8000) }
}

export const reviewFocus = {
  code: 'Check correctness, edge cases, regressions and tests. Verify both acceptance cases against the implementation.',
  security: 'Check trust boundaries, permissions, data exposure and failure behavior. Identify the specific file and remediation.',
  ui: 'Check rendering, hierarchy, contrast, clipping and responsiveness. Work out from the layout code what each screen shows at its normal and smallest size when it is empty, loading, working and failed. Reject a screen that looks unfinished: every control and value at the same weight, the same placeholder repeated across it, large empty areas, misaligned columns, clipped text, or no clear main action. Name the screen, the state and the change that fixes it. Personal taste is not a reason to reject. Do not claim to have seen layout without rendered evidence.',
  ux: 'Walk through the main and failure journeys, keyboard access, recovery and feedback. Distinguish inference from tested interaction.',
  final: 'Make a separate final decision. Compare the original request and approved scope with the patch, scenarios, host receipts and all specialist decisions. Escalate unresolved owner choices or missing essential evidence, even after unanimous passes. Escalate only what the owner alone can decide; ask for changes when the builder can fix it.',
} as const

export function combineFindings(findings: readonly Pick<FactoryVerdict, 'summary'>[], limit = 8000): string {
  const distinct = [...new Set(findings.map(v => v.summary))]
  // A short finding leaves its unused share to the longer ones, so as little as possible is cut.
  let left = limit + 1, cap = 0
  for (const [i, length] of distinct.map(text => text.length).sort((a, b) => a - b).entries()) {
    cap = Math.floor(left / (distinct.length - i)) - 1
    if (length > cap) break
    left -= length + 1
  }
  return distinct.map(text => text.length > cap ? text.slice(0, cap - 1) + '…' : text).join('\n')
}
