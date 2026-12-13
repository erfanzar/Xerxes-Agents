// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const INTERACTION_MODES = Object.freeze(['code', 'researcher', 'plan', 'objective'] as const)
export type InteractionMode = (typeof INTERACTION_MODES)[number]
export type InteractionModeAgentName = 'coder' | 'objective' | 'planner' | 'researcher'

export const MODE_ALIASES: Readonly<Record<string, InteractionMode>> = Object.freeze({
  '': 'code', coding: 'code', coder: 'code', code: 'code',
  research: 'researcher', researcher: 'researcher', plan: 'plan', planner: 'plan',
  goal: 'objective', goals: 'objective', 'goal-runner': 'objective', goal_runner: 'objective',
  objective: 'objective', objectives: 'objective', iterate: 'objective', autonomous: 'objective',
})

const AGENT_FOR_MODE: Record<InteractionMode, InteractionModeAgentName> = {
  plan: 'planner', researcher: 'researcher', objective: 'objective', code: 'coder',
}

export const resolveInteractionMode = (mode: unknown): InteractionMode | undefined =>
  MODE_ALIASES[String(mode || 'code').trim().toLowerCase()]
export const normalizeInteractionMode = (mode: unknown, planMode = false): InteractionMode =>
  planMode ? 'plan' : (resolveInteractionMode(mode) ?? 'code')
export const agentNameForMode = (mode: unknown): InteractionModeAgentName => AGENT_FOR_MODE[normalizeInteractionMode(mode)]

export function modeSwitchHint(mode: unknown, canSwitch = true): string {
  const hint = canSwitch
    ? ' As the main agent, you may use SetInteractionModeTool to schedule code, researcher, plan, or objective mode for the next user turn. Finish this turn under the current mode and its current tool policy.'
    : ''
  switch (normalizeInteractionMode(mode)) {
    case 'plan': return `[Mode control]\nYou are in plan mode. Produce a plan only.${hint}`
    case 'researcher': return `[Mode control]\nYou are in researcher mode. Gather evidence and answer with citations.${hint}`
    case 'objective':
      return "[Mode control]\nYou are in objective mode. Treat the user's requested outcome as a hard objective with acceptance criteria. Maintain a compact task ledger, choose one hypothesis at a time, edit/build/test/benchmark, compare results to the acceptance criteria, keep or revert based on evidence, and continue. Do not final-answer with a narrative status while the acceptance criteria are unmet. Leave objective mode only after verification proves the objective is met, the user changes modes, or you are concretely blocked and can name the blocker plus the exact evidence."
        + (canSwitch ? ' When a leave condition is met, use SetInteractionModeTool to schedule code mode or another appropriate mode for the next user turn. The user or session host may also change modes.' : '')
    case 'code': return canSwitch ? `[Mode control]\nUse code mode for normal implementation.${hint}` : ''
  }
}
