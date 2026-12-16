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

/** Merge before grouping so neither a live run nor a finished one can cross a follow-up.
 * The stream is ordered. On equal timestamps put steps after the prompt and before its answer. */
export function threadTimeline(messages: readonly SupervisorMessage[], steps: readonly SupervisorStep[]): readonly (SupervisorMessage | SupervisorStep)[] {
  if (!steps.length) return messages
  const rows: (SupervisorMessage | SupervisorStep)[] = []
  let next = 0
  for (const m of messages) {
    const at = Date.parse(m.at)
    while (next < steps.length) {
      const s = steps[next]!, started = Date.parse(s.at)
      if (started > at || (started === at && !endsTurn(m))) break
      rows.push(s)
      next++
    }
    rows.push(m)
  }
  return rows.concat(steps.slice(next))
}

export function stepPhrase(steps: readonly SupervisorStep[], after?: string): string | undefined {
  for (let i = steps.length - 1; i >= 0; i -= 1) {
    const s = steps[i]!
    if (after && Date.parse(s.at) < Date.parse(after)) return 'Working…'
    if (s.tool === 'workspace_run' && s.state === 'running' && /^Running (?:echo\b|\w+=)/.test(s.text)) return 'Running a workspace script…'
    if (s.kind === 'tool' && s.state === 'running') return `${s.text}…`
    if (s.kind === 'say') break
  }
  const last = steps.at(-1)
  return !last ? undefined : last.kind === 'say' ? last.text : 'Working…'
}
