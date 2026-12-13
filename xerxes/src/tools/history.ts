// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ToolRegistry } from '../executors/toolRegistry.js'
import type { SearchHit, SearchOptions, SessionStore } from '../session/index.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { optionalInteger, optionalString, requiredString } from './inputs.js'
import { sInt, sStr, toolDef } from './schemaKit.js'

export interface HistorySearcher { search(query: string, options?: SearchOptions): readonly SearchHit[] }
export interface SearchHistoryToolOptions { readonly defaultLimit?: number; readonly index?: HistorySearcher; readonly store?: SessionStore }

export class SearchHistoryTool {
  readonly defaultLimit: number
  private readonly searcher: HistorySearcher
  constructor(options: SearchHistoryToolOptions) {
    if (!options.index && !options.store) throw new Error('SearchHistoryTool requires a store or an index')
    this.searcher = options.index ?? (options.store as SessionStore)
    this.defaultLimit = positiveLimit(options.defaultLimit ?? 5)
  }
  search(query: string, options: { readonly agentId?: string; readonly limit?: number; readonly sessionId?: string } = {}): JsonObject {
    const cleaned = query.trim()
    if (!cleaned) return { query, count: 0, hits: [] }
    const hits = this.searcher.search(cleaned, { k: positiveLimit(options.limit ?? this.defaultLimit), ...(options.agentId === undefined ? {} : { agentId: options.agentId }), ...(options.sessionId === undefined ? {} : { sessionId: options.sessionId }) })
    return { query, count: hits.length, hits: hits.map(h => ({ session_id: h.sessionId, turn_id: h.turnId, agent_id: h.agentId, prompt: h.prompt, response: h.response, score: Math.round(h.score * 10_000) / 10_000, timestamp: h.timestamp })) }
  }
}

export const SEARCH_HISTORY_DEFINITION: ToolDefinition = toolDef('search_history', 'Search indexed historical agent prompts and responses through a configured session store.', {
  query: sStr(), limit: sInt(undefined, { minimum: 1, default: 5 }), agent_id: sStr(), session_id: sStr(),
}, ['query'])

export function registerSearchHistoryTool(registry: ToolRegistry, tool: SearchHistoryTool): void {
  registry.register(SEARCH_HISTORY_DEFINITION, inputs => {
    const agentId = optionalString(inputs, 'agent_id'), sessionId = optionalString(inputs, 'session_id')
    return tool.search(requiredString(inputs, 'query'), { limit: optionalInteger(inputs, 'limit', tool.defaultLimit), ...(agentId === undefined ? {} : { agentId }), ...(sessionId === undefined ? {} : { sessionId }) })
  })
}

function positiveLimit(value: number): number {
  if (!Number.isInteger(value) || value < 1) throw new Error('limit must be a positive integer')
  return value
}
