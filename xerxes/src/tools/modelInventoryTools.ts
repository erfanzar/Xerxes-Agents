// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { AgentDefinition } from '../agents/definitions.js'
import type { ToolRegistry } from '../executors/toolRegistry.js'
import type { JsonObject } from '../types/toolCalls.js'
import { sBool, sInt, sStr, toolDef } from './schemaKit.js'

export type ModelInventoryHost = (sessionId: string, params: JsonObject, signal?: AbortSignal) => Promise<unknown>

const DEF = toolDef('list_available_models', 'Discover configured providers and actual model choices before delegating to an agent. Without provider_profile, lists configured profiles. With it, discovers models and runtime-supported reasoning levels, context and output capacities. Set include_usage with provider_profile to request profile-bound subscription usage; unavailable quota stays unknown. Use returned revision with subsequent page offsets; discovery does not change the conversation model. Skip it when the configured intelligence tiers fit the task. Use profile, model and reasoning names exactly as returned, never from memory.', {
  include_usage: sBool(),
  provider_profile: sStr(undefined, { maxLength: 512 }),
  query: sStr('Case-insensitive substring filter: on model ids with provider_profile, otherwise on profile name, provider, and model.', { maxLength: 512 }),
  offset: sInt('Omit or use 0 for a fresh inventory. For another page, use next_offset from the previous response.', { minimum: 0 }),
  limit: sInt('Page size.', { minimum: 1, maximum: 50 }),
  revision: sStr('Only needed when offset is greater than 0. Copy the previous response revision for the same provider_profile and query. Offset 0 always refreshes, ignoring this token.', { maxLength: 512 }),
})

export function registerModelInventoryTool(registry: ToolRegistry, host: ModelInventoryHost): void {
  registry.register(DEF, async (args, context, signal) => {
    if (!context.sessionId?.trim()) throw new Error('Model inventory requires a session')
    signal?.throwIfAborted()
    return JSON.stringify(await host(context.sessionId, args, signal))
  }, 'default', { concurrencySafe: true, destructive: false, openWorld: false, readOnly: true, maxResultBytes: 64000 })
}

export function addModelInventoryToBuiltinAgents(definitions: Map<string, AgentDefinition>): void {
  for (const [name, def] of definitions) {
    if (def.source !== 'built-in' || def.excludeTools.includes('list_available_models')) continue
    definitions.set(name, {
      ...def, tools: [...new Set([...def.tools, 'list_available_models'])],
      allowedTools: def.allowedTools === null ? null : [...new Set([...def.allowedTools, 'list_available_models'])],
    })
  }
}
