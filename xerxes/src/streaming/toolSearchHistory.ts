// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'
import { TOOL_SEARCH_LOADED_KEY } from '../executors/toolRegistry.js'
import type { ChatMessage, ToolMessage } from '../types/messages.js'
import type { ToolDefinition } from '../types/toolCalls.js'

interface SearchEntry {
  readonly raw: string
  readonly loaded?: { name: string; description: string; parameters: string; receipt: string }
}

// Parse a retained result once across estimates, retries and later rounds. Only
// the input string determines these fragments, never the active tool surface.
const parsed = new WeakMap<ToolMessage, { content: string; entries: SearchEntry[] }>()

function searchEntries(message: ToolMessage): SearchEntry[] {
  const { content } = message
  const cached = parsed.get(message)
  if (cached?.content === content) return cached.entries
  const result: unknown = JSON.parse(content)
  const entries = Array.isArray(result) ? result.map((entry: unknown): SearchEntry => {
    const raw = JSON.stringify(entry)
    if (!isRecord(entry) || entry.loaded !== true || typeof entry.name !== 'string'
      || entry[TOOL_SEARCH_LOADED_KEY] !== entry.name || typeof entry.description !== 'string'
      || !isRecord(entry.parameters) || 'error' in entry) return { raw }
    const { description, parameters, ...receipt } = entry
    return { raw, loaded: { name: entry.name, description, parameters: JSON.stringify(parameters), receipt: JSON.stringify(receipt) } }
  }) : []
  parsed.set(message, { content, entries })
  return entries
}

type ScaffoldRecord = Readonly<Record<string, unknown>>

function callableTools(tools: readonly unknown[]) {
  const definitions = new Map<string, { description: string; parameters: ScaffoldRecord }>()
  for (const tool of tools) {
    if (!isRecord(tool) || tool.type !== 'function' || !isRecord(tool.function)) continue
    const { name, description, parameters } = tool.function
    if (typeof name === 'string' && typeof description === 'string' && isRecord(parameters)) {
      definitions.set(name, { description, parameters })
    }
  }
  return definitions
}

function isSearchResult(message: unknown): message is ToolMessage {
  return isRecord(message) && message.role === 'tool' && message.name === 'ToolSearchTool'
    && typeof message.tool_call_id === 'string' && typeof message.content === 'string'
    && (message.is_error === undefined || message.is_error === false)
    && (message.added_tool_names === undefined || (Array.isArray(message.added_tool_names) && message.added_tool_names.every(n => typeof n === 'string')))
}

// The request already supplies callable definitions (including native deferred
// tools). Leave the load event at its original position, even on repeat hits.
export function projectToolSearchHistory(messages: readonly ChatMessage[], tools: readonly ToolDefinition[] | undefined): readonly ChatMessage[]
export function projectToolSearchHistory(messages: readonly ScaffoldRecord[], tools: readonly ScaffoldRecord[] | undefined): readonly ScaffoldRecord[]
export function projectToolSearchHistory(messages: readonly (ChatMessage | ScaffoldRecord)[], tools: readonly unknown[] | undefined): readonly (ChatMessage | ScaffoldRecord)[] {
  if (!tools?.length) return messages
  let projected: (ChatMessage | ScaffoldRecord)[] | undefined
  let available: ReturnType<typeof callableTools> | undefined
  let schemas: Map<string, string> | undefined
  for (let i = 0; i < messages.length; i++) {
    const message = messages[i]
    if (message?.role !== 'tool' || !isSearchResult(message)) continue
    try {
      let changed = false
      const fragments = searchEntries(message).map(({ raw, loaded }) => {
        if (!loaded) return raw
        available ??= callableTools(tools)
        const definition = available.get(loaded.name)
        if (!definition || definition.description !== loaded.description) return raw
        // Recheck live schemas each request; names and identities can survive edits.
        schemas ??= new Map()
        let schema = schemas.get(loaded.name)
        if (schema === undefined) {
          schema = JSON.stringify(definition.parameters)
          schemas.set(loaded.name, schema)
        }
        if (schema !== loaded.parameters) return raw
        changed = true
        return loaded.receipt
      })
      if (changed) {
        projected ??= messages.slice()
        projected[i] = { ...message, content: `[${fragments.join(',')}]` }
      }
    } catch { /* Truncated or non-JSON output is evidence, not a discovery receipt. */ }
  }
  return projected ?? messages
}
