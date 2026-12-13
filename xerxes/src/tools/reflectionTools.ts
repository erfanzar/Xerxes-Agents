// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ToolRegistry } from '../executors/toolRegistry.js'
import { ReflectionError, type ReflectionApplier, type ReflectionProposalStore } from '../runtime/reflection.js'
import type { ToolDefinition } from '../types/toolCalls.js'
import { sEnum, sStr, toolDef } from './schemaKit.js'

export interface ReflectionToolsOptions { readonly store: ReflectionProposalStore; readonly activeWorkspace: () => string; readonly applier: ReflectionApplier }

export const REFLECTION_TOOL_DEFINITIONS: readonly ToolDefinition[] = [
  toolDef('reflection_list', 'List reviewable post-goal improvement proposals in this workspace, with full evidence and concrete proposed content. Read-only: nothing is applied. Inspect the exact id, rationale, evidence and content before asking the human to approve.', {}),
  toolDef('reflection_review', 'Review one exact proposal from reflection_list with a reason. Approval requires explicit human authority and the normal permission gate; automatic goal rounds cannot approve. Skill/agent edits go through host validation; plugin ideas are only acknowledged with a /plugin-creator hint, never written. Non-pending proposals cannot be applied again.', {
    id: sStr('Exact proposal id copied from reflection_list.', { minLength: 1 }), action: sEnum(['approve', 'reject']),
    reason: sStr('Human review decision or concrete rejection reason, retained in the audit log.', { minLength: 1 }),
  }, ['id', 'action', 'reason']),
]

export function registerReflectionTools(registry: ToolRegistry, options: ReflectionToolsOptions): void {
  for (const def of REFLECTION_TOOL_DEFINITIONS) {
    const readOnly = def.function.name === 'reflection_list'
    registry.register(def, async (inputs, context) => {
      try {
        const workspace = options.activeWorkspace()
        if (readOnly) return { ok: true, proposals: await options.store.list(workspace) }
        const id = text(inputs.id, 'id'), reason = text(inputs.reason, 'reason'), action = text(inputs.action, 'action')
        if (action !== 'approve' && action !== 'reject') throw new ReflectionError('Reflection action must be approve or reject.', 'REFLECTION_INVALID_INPUT')
        if (action === 'approve' && context.metadata.goal_turn_human === false) {
          throw new ReflectionError('Approving a reflection requires a direct human turn and explicit human approval; an automatic goal round cannot approve its own improvement.', 'REFLECTION_HUMAN_APPROVAL_REQUIRED')
        }
        const proposal = action === 'approve' ? await options.store.approve(id, options.applier, { workspace, reason }) : await options.store.reject(id, reason, workspace)
        return { ok: proposal.status !== 'failed', proposal }
      } catch (error) {
        if (!(error instanceof ReflectionError)) throw error
        return { ok: false, code: error.code, error: error.message }
      }
    }, 'default', { readOnly, destructive: !readOnly, concurrencySafe: readOnly, defer: true, openWorld: false, interruptBehavior: readOnly ? 'cancel' : 'block' })
  }
}

function text(value: unknown, field: string): string {
  if (typeof value !== 'string' || !value.trim()) throw new ReflectionError(`Reflection ${field} must be nonempty text.`, 'REFLECTION_INVALID_INPUT')
  return value.trim()
}
