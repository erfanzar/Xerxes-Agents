// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import {
  DEFAULT_MAX_GOAL_ROUNDS, admitGoalRound, blockGoal, getGoal, goalTimeRemainingMs,
  type GoalMessageSource, type GoalView,
} from './goalDomain.js'

export interface AdmittedGoalRound { readonly prompt: string; readonly displayText: string; readonly source: GoalMessageSource }
export type GoalRoundRefusal = 'no-goal' | 'not-active' | 'disarmed' | 'rounds-exhausted' | 'time-exhausted' | 'human-work-pending'
export type GoalRoundOutcome = { readonly admitted: AdmittedGoalRound } | { readonly refused: GoalRoundRefusal; readonly goal?: GoalView }
export interface GoalRoundOptions { readonly humanWorkPending?: boolean; readonly now?: number }

export function nextGoalRound(metadata: Record<string, unknown>, sessionId: string, options: GoalRoundOptions = {}): GoalRoundOutcome {
  const goal = getGoal(metadata, sessionId)
  if (!goal) return { refused: 'no-goal' }
  if (goal.phase !== 'active') return { refused: 'not-active', goal }
  if (goal.activation !== 'armed') return { refused: 'disarmed', goal }
  if (options.humanWorkPending) return { refused: 'human-work-pending', goal }
  const now = options.now ?? Date.now()
  if (goalTimeRemainingMs(goal, now) === 0) {
    return { refused: 'time-exhausted', goal: blockGoal(metadata, sessionId, goal, { code: 'time-limit', message: 'Goal reached its configured wall-clock duration.' }, now) }
  }
  if (goal.roundsStarted >= goal.maxGoalRounds) {
    return { refused: 'rounds-exhausted', goal: blockGoal(metadata, sessionId, goal, { code: 'round-limit', message: `Goal reached its configured limit of ${goal.maxGoalRounds} rounds.` }, now) }
  }
  const source = admitGoalRound(metadata, sessionId, now)
  if (!source) return { refused: 'not-active', goal }
  return { admitted: { prompt: goalRoundPrompt(goal, source.round), displayText: goalRoundLabel(goal, source.round), source } }
}

export const goalRoundLabel = (goal: GoalView, round: number): string =>
  `Goal round ${round}/${goal.maxGoalRounds === DEFAULT_MAX_GOAL_ROUNDS ? 'unlimited' : goal.maxGoalRounds} — ${goal.objective}`

export function goalRoundPrompt(goal: GoalView, round: number): string {
  const milestone = goal.currentMilestone === undefined ? '' : `\nCurrent milestone (progress context, not proof): ${JSON.stringify(goal.currentMilestone)}`
  const cap = goal.maxGoalRounds === DEFAULT_MAX_GOAL_ROUNDS ? `Round ${round}. No round limit.` : `Round ${round} of ${goal.maxGoalRounds}.`
  return `<goal_round>\nObjective: ${JSON.stringify(goal.objective)}${milestone}\n${cap}\n\n`
    + 'The current workspace, this session\'s tool results, and the durable goal state are authoritative —\n'
    + 'not your recollection of them. Continue the objective.\n\n'
    + 'When the objective is met, run the check that proves it and then call update_goal with action\n'
    + 'complete. If work remains, keep going and leave the goal active; do not summarise and stop. Call\n'
    + 'update_goal with action blocked only once the same concrete condition has genuinely persisted across\n'
    + 'rounds, and name that condition.\n</goal_round>'
}
