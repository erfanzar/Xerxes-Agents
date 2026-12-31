// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ChatMessage } from '../types/messages.js'
import type { ToolDefinition } from '../types/toolCalls.js'
import { wireCapability } from './modelsDev.js'

export interface DeferredToolSplit { readonly deferred: ReadonlyMap<string, ToolDefinition>; readonly immediate: readonly ToolDefinition[] }
export type DeferredToolsMode = 'additional-tools' | 'kimi' | 'tool-reference'

export function splitDeferredTools(tools: readonly ToolDefinition[] | undefined, messages: readonly ChatMessage[], enabled: boolean): DeferredToolSplit {
  const unique = new Map<string, ToolDefinition>()
  for (const tool of tools ?? []) unique.set(tool.function.name, tool)
  if (!enabled) return { deferred: new Map(), immediate: [...unique.values()] }
  const deferredNames = new Set<string>(), usedNames = new Set<string>()
  for (const m of messages) {
    if (m.role === 'assistant') for (const c of m.tool_calls ?? []) usedNames.add(c.function.name)
    else if (m.role === 'tool') for (const n of m.added_tool_names ?? []) if (!usedNames.has(n)) deferredNames.add(n)
  }
  const immediate: ToolDefinition[] = [], deferred = new Map<string, ToolDefinition>()
  for (const [name, tool] of unique) if (deferredNames.has(name)) deferred.set(name, tool); else immediate.push(tool)
  return { deferred, immediate }
}

export const anthropicSupportsToolReferences = (model: string, provider: string): boolean => wireCapability({ provider, model }).toolReferences === true
/**
 * `toolSearch` support alone is not enough to move loaded tools out of `tools`.
 * That API needs a declared `tool_search` tool and the model's own search call;
 * ToolSearchTool is neither, and tools placed only in a made-up search result were
 * never called again. Keep them in `tools`, where every model can call them.
 */
export const responsesDeferredToolsMode = (provider: string, model: string): Extract<DeferredToolsMode, 'additional-tools'> | undefined =>
  wireCapability({ provider, model }).additionalTools === true ? 'additional-tools' : undefined
/** `baseUrl` matters: any OpenAI-compatible server may advertise this in its model list, and only that server then gets it. */
export const completionsDeferredToolsMode = (provider: string, model: string, baseUrl?: string): Extract<DeferredToolsMode, 'kimi'> | undefined =>
  wireCapability({ provider, model, ...(baseUrl ? { baseUrl } : {}) }).dynamicTools === true ? 'kimi' : undefined
