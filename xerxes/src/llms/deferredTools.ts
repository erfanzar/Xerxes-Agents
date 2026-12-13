// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ChatMessage } from '../types/messages.js'
import type { ToolDefinition } from '../types/toolCalls.js'
import { wireCapability } from './modelsDev.js'

export interface DeferredToolSplit { readonly deferred: ReadonlyMap<string, ToolDefinition>; readonly immediate: readonly ToolDefinition[] }
export type DeferredToolsMode = 'additional-tools' | 'kimi' | 'tool-reference' | 'tool-search'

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
export function responsesDeferredToolsMode(provider: string, model: string): Extract<DeferredToolsMode, 'additional-tools' | 'tool-search'> | undefined {
  const cap = wireCapability({ provider, model })
  return cap.toolSearch === true ? 'tool-search' : cap.additionalTools === true ? 'additional-tools' : undefined
}
export const completionsDeferredToolsMode = (provider: string, model: string): Extract<DeferredToolsMode, 'kimi'> | undefined =>
  wireCapability({ provider, model }).dynamicTools === true ? 'kimi' : undefined
