// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { DenialRecord } from './denialBudget.js'

export type StopGuardVariant = 'context-overflow' | 'objective-guard-exhausted' | 'output-limit-escalated' | 'unconfigured-tools-loop'
export type InterventionKind = 'denial-budget' | 'objective-reminder' | 'resume-directive' | 'steer-note' | 'stop-guard'

export type Intervention =
  | { readonly kind: 'denial-budget'; readonly lastDenial?: DenialRecord; readonly used: number }
  | { readonly kind: 'objective-reminder'; readonly reason: string }
  | { readonly directive: 'output-limit'; readonly kind: 'resume-directive' }
  | { readonly content: string; readonly kind: 'steer-note' }
  | { readonly kind: 'stop-guard'; readonly attempts?: number; readonly reason?: string; readonly compaction?: string; readonly variant: StopGuardVariant }

const DENIAL_LABELS: Record<DenialRecord['kind'], string> = {
  cancelled: 'a cancellation', permission_rejected: 'a rejected permission prompt', policy_denied: 'a policy denial',
}

export const renderOutputLimitResumeDirective = (): string =>
  '[Output limit]\nOutput token limit hit. Resume directly — no apology, no recap.'

export function renderContextOverflowStopGuard(compaction?: string): string {
  const tried = compaction?.trim()
  return "[Stopped: the conversation no longer fits in this model's context window. "
    + (tried ? `Automatic compaction could not make room: ${tried.replace(/[\s.]+$/, '')}. ` : '')
    + 'Run /compact to summarize it, /clear to start over, or /branch to keep this history and continue in a fresh session.]'
}

export function renderIntervention(intervention: Intervention): string {
  switch (intervention.kind) {
    case 'resume-directive': return renderOutputLimitResumeDirective()
    case 'objective-reminder':
      return `[Objective gate]\nThe previous assistant response tried to stop, but objective mode is still active: ${intervention.reason}.\nContinue the hard-goal loop. Do not final-answer with a narrative status. Update the ledger, choose the next concrete hypothesis, use tools to edit or verify, and only end after all acceptance criteria pass or after you report BLOCKED: with exact evidence.`
    case 'steer-note': return `\n[Steer saved for next turn: ${intervention.content}]`
    case 'denial-budget': {
      const detail = intervention.lastDenial ? ` The last refusal was ${DENIAL_LABELS[intervention.lastDenial.kind]} on ${intervention.lastDenial.toolName}.` : ''
      return `\n[Stopped: ${intervention.used} consecutive tool calls were refused with no successful tool execution in between; ending the turn instead of retrying a refusal loop.${detail}]`
    }
    case 'stop-guard':
      switch (intervention.variant) {
        case 'context-overflow': return renderContextOverflowStopGuard(intervention.compaction)
        case 'output-limit-escalated': return `\n[Stopped: the model hit the output token limit in ${intervention.attempts ?? 0} consecutive rounds; ending the turn instead of resuming again.]`
        case 'unconfigured-tools-loop': return `\n[Stopped: the model requested only unconfigured tools in ${intervention.attempts ?? 0} consecutive rounds; ending the turn instead of looping on provider calls.]`
        case 'objective-guard-exhausted': return `\n[Stopped: objective guard could not get a verified completion or concrete blocker after ${intervention.attempts ?? 0} retries. The last issue was: ${intervention.reason ?? ''}.]`
      }
  }
}
