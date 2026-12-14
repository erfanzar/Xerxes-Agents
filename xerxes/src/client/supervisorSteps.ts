// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { SupervisorMessage, SupervisorStep } from './hubParsers.js'

/** Live steps of a XERXES turn, shared by Desktop and Mobile. Browser-safe. */

export const endsTurn = (m: Pick<SupervisorMessage, 'role' | 'text'>): boolean =>
  m.role === 'xerxes' || (m.role === 'system' && m.text.startsWith('XERXES stopped'))

/** Older hosts lack working_since. Follow the first unanswered request, not queued follow-ups or notices. */
export function estimatedTurnStart(messages: readonly SupervisorMessage[], steps: readonly SupervisorStep[]): number | null {
  let start: number | null = null
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i]!
    if (endsTurn(m)) break
    if (m.role === 'user' && Date.parse(m.at) > 0) start = Date.parse(m.at)
  }
  const firstStep = steps[0] && Date.parse(steps[0].at)
  return firstStep && firstStep > 0 ? Math.min(firstStep, start ?? firstStep) : start
}

export function stepsFinished(steps: readonly SupervisorStep[], messages: readonly SupervisorMessage[]): boolean {
  const last = steps.at(-1)
  if (!last) return true
  const at = Date.parse(last.at)
  return messages.some(m => endsTurn(m) && Date.parse(m.at) >= at)
}

export const liveSteps = (steps: readonly SupervisorStep[] | undefined, messages: readonly SupervisorMessage[]): readonly SupervisorStep[] =>
  steps && steps.length > 0 && !stepsFinished(steps, messages) ? steps : []

export function stepPhrase(steps: readonly SupervisorStep[]): string | undefined {
  for (let i = steps.length - 1; i >= 0; i -= 1) {
    const s = steps[i]!
    if (s.kind === 'tool' && s.state === 'running') return `${s.text}…`
  }
  const last = steps.at(-1)
  return !last ? undefined : last.kind === 'say' ? last.text : 'Working…'
}
