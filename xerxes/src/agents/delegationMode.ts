// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const DELEGATION_MODES = ['off', 'auto', 'eager'] as const
export type DelegationMode = typeof DELEGATION_MODES[number]
export const DELEGATION_MODE_METADATA_KEY = 'delegation_mode'

export const isDelegationMode = (value: unknown): value is DelegationMode =>
  typeof value === 'string' && (DELEGATION_MODES as readonly string[]).includes(value)

export const delegationModeOf = (metadata: Readonly<Record<string, unknown>>): DelegationMode => {
  const value = metadata[DELEGATION_MODE_METADATA_KEY]
  return isDelegationMode(value) ? value : 'auto'
}

const MODE_PROMPTS: Readonly<Record<DelegationMode, string>> = {
  off: '# Delegation: off\nThe user turned agents off for this conversation. Do the work yourself: do not start subagents or workflows unless the user explicitly asks for them in a message.',
  eager: '# Delegation: eager\nThe user asked for maximum delegation. Whenever work can split at all — reading several files, checking more than one hypothesis, reviewing, testing, verifying your own conclusions — hand the parts to agents, preferably in one Workflow with a find stage and an independent verify stage. Do not ask about budget first; the user already chose thoroughness. Keep only genuinely sequential, tightly coupled steps for yourself.',
  auto: '# Delegation: auto\nDelegate when the work splits (see the Workflow guidance); work alone when it does not. Before a workflow that would start more than about 10 agents — or one you cannot bound — ask the user once with AskUserQuestionTool, unless they already said: "Budget" (fast, cheap models, fewer agents, no verify stage, a token_budget) or "Thorough" (strong models, a verify stage). Follow their answer for the rest of the task.',
}

export const delegationModePrompt = (mode: DelegationMode): string => MODE_PROMPTS[mode]
