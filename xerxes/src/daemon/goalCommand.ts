// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import {
  DEFAULT_MAX_GOAL_ROUNDS, clearGoal, createGoal, editGoal, getGoal, GoalError,
  pauseGoal, resumeGoal, setGoalMilestone, type GoalPhase, type GoalRef, type GoalView,
} from '../runtime/goalDomain.js'

export const GOAL_USAGE =
  'Usage: /goal [<objective>|clear|edit <objective>|pause|resume|unlimited|milestone [<text>|clear]|--duration <Ns|Nm|Nh>|--tokens <count>]'

export type GoalCommand =
  | { readonly kind: 'show' | 'invalid-edit' | 'unlimited' | 'pause' | 'resume' | 'milestone-show' | 'clear' }
  | { readonly kind: 'create' | 'edit'; readonly objective: string }
  | { readonly kind: 'duration' | 'tokens'; readonly value: string }
  | { readonly kind: 'milestone'; readonly value: string | null }

export interface GoalCommandResult { readonly ok: boolean; readonly text: string }

const EXACT_COMMANDS: Readonly<Record<string, GoalCommand>> = {
  clear: { kind: 'clear' }, pause: { kind: 'pause' }, unlimited: { kind: 'unlimited' },
  resume: { kind: 'resume' }, milestone: { kind: 'milestone-show' }, edit: { kind: 'invalid-edit' },
}
const DURATION_UNITS: Readonly<Record<string, number>> = { s: 1000, m: 60_000, h: 3_600_000 }
const refOf = (g: GoalView): GoalRef => ({ id: g.id, revision: g.revision })
const missingGoal = (action: string): GoalCommandResult => ({ ok: false, text: `No goal is currently set; /goal ${action} requires one. ${GOAL_USAGE}` })

export function parseGoalCommand(rawInput: string): GoalCommand {
  const input = rawInput.trim()
  if (!input) return { kind: 'show' }
  const exact = EXACT_COMMANDS[input.toLowerCase()]
  if (exact) return exact
  if (/^milestone\s+clear$/iu.test(input)) return { kind: 'milestone', value: null }
  if (/^milestone\s/iu.test(input)) return { kind: 'milestone', value: input.slice(9).trim() }
  if (/^--duration(?:\s|$)/u.test(input)) return { kind: 'duration', value: input.slice(10).trim() }
  if (/^--tokens(?:\s|$)/u.test(input)) return { kind: 'tokens', value: input.slice(8).trim() }
  if (/^edit\s/iu.test(input)) return { kind: 'edit', objective: input.slice(4).trim() }
  return { kind: 'create', objective: input }
}

const commandHint = (goal: GoalView): string =>
  goal.phase === 'active' && goal.activation === 'armed'
    ? '/goal edit <objective>, /goal milestone, /goal pause, /goal clear'
    : goal.phase === 'complete'
      ? '/goal <objective>, /goal milestone, /goal clear'
      : '/goal edit <objective>, /goal milestone, /goal resume, /goal clear'

function renderGoal(title: string, goal: GoalView): GoalCommandResult {
  return {
    ok: true,
    text: [
      title,
      `Status: ${goal.phase satisfies GoalPhase}`,
      ...(goal.blockedReason ? [`Blocker: ${goal.blockedReason.code}: ${goal.blockedReason.message}`] : []),
      `Objective: ${goal.objective}`,
      ...(goal.currentMilestone === undefined ? [] : [`Milestone: ${goal.currentMilestone}`]),
      `Rounds: ${goal.roundsStarted}/${goal.maxGoalRounds === DEFAULT_MAX_GOAL_ROUNDS ? 'unlimited' : goal.maxGoalRounds}`,
      `Total token admission cap: ${goal.maxTotalTokens ?? 'unlimited'}`,
      ...(goal.maxDurationMs === undefined ? [] : [`Wall-time limit: ${goal.maxDurationMs}ms from creation (includes pauses)`]),
      `Activation: ${goal.activation}`, '', `Commands: ${commandHint(goal)}`,
    ].join('\n'),
  }
}

export function runGoalCommand(metadata: Record<string, unknown>, sessionId: string, rawInput: string, now: number = Date.now()): GoalCommandResult {
  const cmd = parseGoalCommand(rawInput)
  try {
    const cur = getGoal(metadata, sessionId)
    switch (cmd.kind) {
      case 'show': return cur ? renderGoal('Goal', cur) : { ok: true, text: `No goal is currently set.\n${GOAL_USAGE}` }
      case 'invalid-edit': return { ok: false, text: `Goal editing requires a replacement objective.\n${GOAL_USAGE}` }
      case 'create':
        return cur && cur.phase !== 'complete'
          ? { ok: false, text: `A goal is already ${cur.phase}. Use /goal edit <objective> to change it, or /goal clear before replacing it.` }
          : renderGoal('Goal created', createGoal(metadata, sessionId, { objective: cmd.objective }, now))
      case 'edit':
        if (!cur) return missingGoal('edit')
        return cur.phase === 'complete'
          ? renderGoal('Goal created', createGoal(metadata, sessionId, { objective: cmd.objective }, now))
          : renderGoal('Goal updated', editGoal(metadata, sessionId, refOf(cur), { objective: cmd.objective }, now))
      case 'duration': {
        if (!cur) return missingGoal('--duration')
        const m = /^(\d+)(s|m|h)$/u.exec(cmd.value)
        const duration = m ? Number(m[1]) * (DURATION_UNITS[m[2]!] ?? 0) : 0
        if (!Number.isSafeInteger(duration) || duration < 1) return { ok: false, text: 'Use /goal --duration 30m (positive whole seconds, minutes or hours).' }
        return renderGoal('Goal time limit updated', editGoal(metadata, sessionId, refOf(cur), { maxDurationMs: duration }, now))
      }
      case 'tokens': {
        if (!cur) return missingGoal('--tokens')
        const count = /^\d+$/u.test(cmd.value) ? Number(cmd.value) : 0
        if (!Number.isSafeInteger(count) || count < 1) return { ok: false, text: 'Use /goal --tokens 100000 (a positive whole token count).' }
        return renderGoal('Goal token cap updated', editGoal(metadata, sessionId, refOf(cur), { maxTotalTokens: count }, now))
      }
      case 'unlimited':
        return cur ? renderGoal('Goal limits removed. Use /goal resume if blocked or paused.', editGoal(metadata, sessionId, refOf(cur), { maxGoalRounds: DEFAULT_MAX_GOAL_ROUNDS, maxDurationMs: null, maxTotalTokens: null }, now)) : missingGoal('unlimited')
      case 'pause': return cur ? renderGoal('Goal paused', pauseGoal(metadata, sessionId, refOf(cur), now)) : missingGoal('pause')
      case 'resume': return cur ? renderGoal('Goal resumed', resumeGoal(metadata, sessionId, refOf(cur), now)) : missingGoal('resume')
      case 'milestone-show': return cur ? renderGoal('Goal', cur) : missingGoal('milestone')
      case 'milestone': return cur ? renderGoal(cmd.value === null ? 'Goal milestone cleared' : 'Goal milestone updated', setGoalMilestone(metadata, sessionId, refOf(cur), cmd.value, now)) : missingGoal('milestone')
      case 'clear':
        if (!cur) return { ok: true, text: 'No goal to clear.' }
        clearGoal(metadata, sessionId, refOf(cur), now)
        return { ok: true, text: 'Goal cleared.' }
    }
  } catch (error) {
    if (error instanceof GoalError) return { ok: false, text: `${error.message}\nRun /goal to see the available commands.` }
    throw error
  }
}
