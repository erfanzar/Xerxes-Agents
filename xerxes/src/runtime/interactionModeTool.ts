// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import { optionalString } from '../core/parse.js'
import type { ToolExecutionContext, ToolRegistry } from '../executors/toolRegistry.js'
import type { ToolDefinition } from '../types/toolCalls.js'
import { appendContextDelta, contextDeltaFor } from './contextDeltas.js'
import { resolveInteractionMode, type InteractionMode } from './interactionModes.js'

export interface InteractionModeChange { readonly mode: InteractionMode; readonly planMode: boolean; readonly contextDeltaRecorded?: boolean }
export interface InteractionModeToolHost {
  setMode(request: { readonly context: ToolExecutionContext; readonly mode: InteractionMode; readonly reason: string }): InteractionModeChange | Promise<InteractionModeChange>
}

export const INTERACTION_MODE_TOOL_DEFINITION: ToolDefinition = Object.freeze({
  type: 'function',
  function: {
    name: 'SetInteractionModeTool',
    description: 'Schedule code, researcher, plan, or objective mode for the next user turn.',
    parameters: {
      type: 'object', additionalProperties: false, required: ['mode'],
      properties: {
        mode: { type: 'string', enum: ['code', 'researcher', 'plan', 'objective'], description: 'New interaction mode for the active session.' },
        reason: { type: 'string', description: 'Optional concise reason for the transition.' },
      },
    },
  },
})

const PLAN_MODE_TOOLS: readonly { readonly definition: ToolDefinition; readonly mode: InteractionMode }[] = [
  {
    mode: 'plan',
    definition: Object.freeze({
      type: 'function',
      function: {
        name: 'EnterPlanModeTool',
        description: 'Enter plan mode for the active session: research and planning only, mutations are refused. Enter it on your own, without being asked, before new features, multi-file or architectural changes, or when requirements are unclear or several approaches are valid; skip it for small, clear fixes and in objective mode. Write the plan as an artifact, then call ExitPlanModeTool: the user gets a card to continue with the plan or refine it.',
        parameters: { type: 'object', additionalProperties: false, properties: {} },
      },
    }),
  },
  {
    mode: 'code',
    definition: Object.freeze({
      type: 'function',
      function: {
        name: 'ExitPlanModeTool',
        description: 'Ask to leave plan mode once the plan is written (as an artifact). The user sees a "Plan ready" card and either continues with the plan (the session returns to code mode) or refuses with feedback (stay in plan mode and revise the plan). Do not ask for approval in prose.',
        parameters: { type: 'object', additionalProperties: false, properties: {} },
      },
    }),
  },
]

const MODE_TOOL_CAPABILITIES = Object.freeze({ concurrencySafe: false, defer: false, destructive: false, openWorld: false, readOnly: false })

const modeToolNote = (mode: InteractionMode): string =>
  mode === 'plan' || mode === 'researcher'
    ? 'Only the tools for reading, research and planning are listed. The others come back when you leave this mode; searching for them does not bring them back.'
    : 'The tools for editing files, running commands and delegating are listed. Call them directly; they need no search.'

async function applyMode(host: InteractionModeToolHost, context: ToolExecutionContext, mode: InteractionMode, reason: string): Promise<Record<string, unknown>> {
  const sessionKind = (optionalString(context.metadata.session_kind) ?? '').toLowerCase()
  const subagentId = optionalString(context.metadata.subagent_id) ?? ''
  if (sessionKind === 'subagent' || subagentId) {
    throw new ValidationError('context', 'only the main agent may schedule interaction-mode transitions', sessionKind || subagentId)
  }
  const previousMode = resolveInteractionMode(context.metadata.interaction_mode)
  const changed = await host.setMode({ context, mode, reason })
  if (!changed.contextDeltaRecorded) {
    const delta = contextDeltaFor(previousMode, changed.mode, Date.now(), 'interaction-mode')
    if (delta) appendContextDelta(context.metadata, delta)
  }
  context.metadata.pending_interaction_mode = changed.mode
  return {
    mode: changed.mode, plan_mode: changed.planMode, ...(reason ? { reason } : {}),
    message: `Interaction mode is now ${changed.mode}.${reason ? ` Reason: ${reason}` : ''}`,
    guidance: `The session is in ${changed.mode} mode from now on. Your tool list follows it from your next step, in this same turn. ${modeToolNote(changed.mode)}`,
  }
}

export function registerInteractionModeTool(registry: ToolRegistry, host: InteractionModeToolHost, agentId = 'default'): void {
  registry.replace(INTERACTION_MODE_TOOL_DEFINITION, async (inputs, context) => {
    const raw = optionalString(inputs.mode)
    const mode = resolveInteractionMode(raw)
    if (!raw || mode === undefined) throw new ValidationError('mode', 'must be code, researcher, plan, or objective', inputs.mode)
    return applyMode(host, context, mode, optionalString(inputs.reason) ?? '')
  }, agentId, MODE_TOOL_CAPABILITIES)
  for (const { definition, mode } of PLAN_MODE_TOOLS) {
    registry.replace(definition, async (_inputs, context) => applyMode(host, context, mode, ''), agentId, MODE_TOOL_CAPABILITIES)
  }
}
