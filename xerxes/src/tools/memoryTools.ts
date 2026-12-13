// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import { errorMessage, isRecord, stringArray } from '../core/parse.js'
import { ToolRegistry, type ToolExecutionContext } from '../executors/toolRegistry.js'
import type { Memory, MemoryFilters, MemoryItem, MemoryMetadata } from '../memory/base.js'
import { ContextualMemory } from '../memory/contextualMemory.js'
import type { JsonObject, JsonValue, ToolDefinition } from '../types/toolCalls.js'
import { optionalInteger, optionalString, optionalStringArray } from './inputs.js'
import { sArr, sEnum, sInt, sObj, sRec, sStr, toolDef } from './schemaKit.js'

const MEMORY_TYPES = ['short_term', 'long_term', 'working', 'episodic', 'semantic', 'procedural'] as const
const DURABLE_MEMORY_TYPES = new Set<ManagedMemoryType>(['long_term', 'semantic', 'procedural'])
const DEFAULT_AGENT_ID = 'default', DEFAULT_SEARCH_LIMIT = 10, DEFAULT_CONSOLIDATION_LIMIT = 20, MAX_TOOL_LIMIT = 10_000, TAG_SCAN_LIMIT = 1_000

export type ManagedMemoryType = (typeof MEMORY_TYPES)[number]
export enum MemoryOperation { SAVE = 'save', SEARCH = 'search', RETRIEVE = 'retrieve', DELETE = 'delete', SUMMARIZE = 'summarize', CONSOLIDATE = 'consolidate' }
export interface MemoryToolContext { readonly agentId?: string; readonly memory: Memory; readonly now?: () => Date }
export interface CrossAgentMemoryRequest { readonly callingAgentId: string | undefined; readonly requestedAgentId: string; readonly operation: MemoryOperation }
export type CrossAgentMemoryAccess = (request: CrossAgentMemoryRequest) => boolean
export interface MemoryToolsOptions { readonly context?: MemoryToolContext; readonly resolveContext?: (context: ToolExecutionContext) => MemoryToolContext | undefined | Promise<MemoryToolContext | undefined>; readonly allowCrossAgent?: CrossAgentMemoryAccess }
export interface SaveMemoryInput { readonly agentId?: string; readonly content: string; readonly memoryType?: string; readonly metadata?: Readonly<Record<string, unknown>>; readonly tags?: readonly string[] }
export interface SearchMemoryInput { readonly agentId?: string; readonly limit?: number; readonly memoryTypes?: readonly string[]; readonly query: string; readonly tags?: readonly string[]; readonly timeRange?: MemoryTimeRange }
export interface MemoryTimeRange { readonly end?: string; readonly start?: string }
export interface ConsolidateAgentMemoriesInput { readonly agentId: string; readonly maxItems?: number }
export interface DeleteMemoryInput { readonly agentId?: string; readonly memoryId?: string; readonly olderThan?: string; readonly tags?: readonly string[] }
export interface MemoryStatisticsInput { readonly agentId?: string }

const agentIdProp = () => sStr('Memory owner. Defaults to the calling agent; other agents require host-granted cross-agent access.')

export const SAVE_MEMORY_DEFINITION = toolDef(
  'save_memory',
  "Append one entry to the agent's searchable recall store — the queryable tier reached through search_memory, not the file-backed memory that agent_memory_write manages and that is re-injected into every prompt. memory_type is recorded verbatim and also picks the tier: long_term, semantic, and procedural go to durable storage, while short_term, working, and episodic land in a bounded working tier that evicts oldest-first, so anything you must not lose has to be saved as long_term. Nothing is deduplicated — saving the same sentence twice stores it twice. Give tags now; search_memory matches them, and an untagged entry is only findable by the words it happens to contain. agent_id defaults to the calling agent and any other value is rejected unless the host granted cross-agent access. Failures do not throw: the result is {status:\"error\", message}, so check status before believing the entry landed.",
  { content: sStr(), memory_type: sEnum(MEMORY_TYPES, undefined, { default: 'short_term' }), tags: sArr(sStr()), metadata: sRec(undefined, { additionalProperties: true }), agent_id: agentIdProp() },
  ['content'],
)

export const SEARCH_MEMORY_DEFINITION = toolDef(
  'search_memory',
  'Literal search over the recall store, not semantic search: the query is lower-cased, split on whitespace, and an entry matches when ANY single term appears as a substring of its content or of one of its tags. Embeddings, stemming, and synonyms play no part, so widen a fruitless search by using fewer and shorter terms, not by rephrasing it. An empty query matches everything and degenerates into "the most recent `limit` entries". The other filters intersect with that: memory_types, tags (any-of within the list), and time_range must all pass. Results are cut to `limit` after filtering, and their order interleaves store-ranked hits with plain retrieval, so treat it as neither a relevance nor a recency ranking. count:0 is a normal answer meaning nothing matched — it does not mean the store is empty, which get_memory_statistics answers, nor that the tags you guessed exist, which get_memory_tags_and_terms answers. Scoped to the calling agent unless the host granted cross-agent access; failures arrive as {status:"error"} rather than throwing.',
  { query: sStr(), memory_types: sArr(sEnum(MEMORY_TYPES)), tags: sArr(sStr()), limit: sInt(undefined, { minimum: 1, maximum: MAX_TOOL_LIMIT, default: DEFAULT_SEARCH_LIMIT }), agent_id: agentIdProp(), time_range: sObj({ start: sStr(undefined, { format: 'date-time' }), end: sStr(undefined, { format: 'date-time' }) }) },
  ['query'],
)

export const CONSOLIDATE_AGENT_MEMORIES_DEFINITION = toolDef(
  'consolidate_agent_memories',
  'Group one agent\'s most recent recall entries by tag and render them. This is not an LLM summary and not a compaction: it retrieves up to max_items entries newest-first, buckets them by tag, and prints at most three contents verbatim per tag followed by an "... and N more" tail, with untagged entries under "untagged". Nothing is written back, rewritten, merged, or deleted, so it is idempotent and calling it never reclaims space. Use it for a quick shape-of-what-I-know overview; use search_memory when you want specific entries. agent_id is required and must be the calling agent unless the host granted cross-agent access. An agent with no memories yields the plain sentence "No memories found for this agent."',
  { agent_id: sStr(), max_items: sInt(undefined, { minimum: 1, maximum: MAX_TOOL_LIMIT, default: DEFAULT_CONSOLIDATION_LIMIT }) },
  ['agent_id'],
)

export const DELETE_MEMORY_DEFINITION = toolDef(
  'delete_memory',
  'Irreversibly delete recall entries, and dangerously easy to over-match. Without memory_id this removes EVERY entry the remaining criteria select for the target agent, and criteria are any-of, not all-of: supplying only agent_id (including the calling agent\'s own id) matches the agent\'s entire store and wipes it. Prefer memory_id; when deleting in bulk, run the same tags and older_than through search_memory first and read the count as the blast radius. At least one of memory_id, tags, agent_id, or older_than is required. older_than is an ISO timestamp and deletes strictly older entries. Deleting an entry owned by another agent needs host-granted cross-agent access. status:"success" with deleted_count:0 means nothing matched and nothing was removed; there is no undo and no confirmation step.',
  { memory_id: sStr(), tags: sArr(sStr()), agent_id: agentIdProp(), older_than: sStr(undefined, { format: 'date-time' }) },
)

export const GET_MEMORY_STATISTICS_DEFINITION = toolDef(
  'get_memory_statistics',
  "Counts only, no content: total entries, the per-type breakdown, the capacity ceiling, and how many distinct agents, users, and conversations appear across the whole store. The optional agent_id adds that agent's entry count and is deliberately not privilege-checked, because no memory text is returned. cache_hit_rate is always 0 — a compatibility field, not a measurement. Its real use is disambiguating a search_memory count:0: total_items 0 means there is nothing to find, anything else means the query was wrong.",
  { agent_id: sStr() },
)

export const GET_MEMORY_TAGS_AND_TERMS_DEFINITION = toolDef(
  'get_memory_tags_and_terms',
  `Despite the name this returns tags only — there is no term extraction. Lists the calling agent's distinct tags grouped by memory type, the flat sorted list, and a per-tag frequency count. It scans at most ${TAG_SCAN_LIMIT} retrievable entries, so on a larger store the frequencies are a sample rather than a census, and entries whose memory type cannot be resolved contribute nothing at all. Call it before search_memory to learn which tags actually exist instead of guessing their spelling; total_unique_tags:0 means entries were saved without tags, not that the store is empty.`,
  { agent_id: sStr() },
)

export const MEMORY_TOOL_DEFINITIONS: readonly ToolDefinition[] = [
  SAVE_MEMORY_DEFINITION, SEARCH_MEMORY_DEFINITION, CONSOLIDATE_AGENT_MEMORIES_DEFINITION,
  DELETE_MEMORY_DEFINITION, GET_MEMORY_STATISTICS_DEFINITION, GET_MEMORY_TAGS_AND_TERMS_DEFINITION,
]

export function registerMemoryTools(registry: ToolRegistry, options: MemoryToolsOptions = {}): void {
  const bind = (def: ToolDefinition, fn: (inputs: JsonObject, memory: MemoryToolContext | undefined) => JsonObject): void => {
    registry.register(def, async (inputs, execution) => {
      try {
        const resolved = options.context ?? (options.resolveContext ? await options.resolveContext(execution) : undefined)
        return fn(inputs, resolved && !resolved.agentId && execution.agentId ? { ...resolved, agentId: execution.agentId } : resolved)
      } catch (error) { return failure(error) }
    })
  }
  const optTags = (i: JsonObject, key = 'tags') => (i[key] === undefined ? undefined : optionalStringArray(i, key))
  const statsInput = (i: JsonObject): MemoryStatisticsInput => { const a = optionalString(i, 'agent_id'); return a === undefined ? {} : { agentId: a } }
  bind(SAVE_MEMORY_DEFINITION, (i, m) => {
    const metadata = optionalObject(i, 'metadata'), memoryType = optionalString(i, 'memory_type'), tags = optTags(i), agentId = optionalString(i, 'agent_id')
    return saveMemory({ content: stringInput(i.content, 'content'), ...(memoryType !== undefined ? { memoryType } : {}), ...(tags !== undefined ? { tags } : {}), ...(metadata !== undefined ? { metadata } : {}), ...(agentId !== undefined ? { agentId } : {}) }, m, options.allowCrossAgent)
  })
  bind(SEARCH_MEMORY_DEFINITION, (i, m) => {
    const tr = optionalObject(i, 'time_range'), memoryTypes = optTags(i, 'memory_types'), tags = optTags(i), agentId = optionalString(i, 'agent_id')
    const limit = i.limit === undefined ? undefined : optionalInteger(i, 'limit', DEFAULT_SEARCH_LIMIT)
    const start = tr ? optionalString(tr, 'start') : undefined, end = tr ? optionalString(tr, 'end') : undefined
    return searchMemory({ query: textInput(i.query, 'query'), ...(memoryTypes !== undefined ? { memoryTypes } : {}), ...(tags !== undefined ? { tags } : {}), ...(limit !== undefined ? { limit } : {}), ...(agentId !== undefined ? { agentId } : {}), ...(tr !== undefined ? { timeRange: { ...(start !== undefined ? { start } : {}), ...(end !== undefined ? { end } : {}) } } : {}) }, m, options.allowCrossAgent)
  })
  bind(CONSOLIDATE_AGENT_MEMORIES_DEFINITION, (i, m) => consolidateAgentMemories({ agentId: stringInput(i.agent_id, 'agent_id'), ...(i.max_items !== undefined ? { maxItems: optionalInteger(i, 'max_items', DEFAULT_CONSOLIDATION_LIMIT) } : {}) }, m, options.allowCrossAgent))
  bind(DELETE_MEMORY_DEFINITION, (i, m) => {
    const memoryId = optionalString(i, 'memory_id'), tags = optTags(i), agentId = optionalString(i, 'agent_id'), olderThan = optionalString(i, 'older_than')
    return deleteMemory({ ...(memoryId !== undefined ? { memoryId } : {}), ...(tags !== undefined ? { tags } : {}), ...(agentId !== undefined ? { agentId } : {}), ...(olderThan !== undefined ? { olderThan } : {}) }, m, options.allowCrossAgent)
  })
  bind(GET_MEMORY_STATISTICS_DEFINITION, (i, m) => getMemoryStatistics(statsInput(i), m))
  bind(GET_MEMORY_TAGS_AND_TERMS_DEFINITION, (i, m) => getMemoryTagsAndTerms(statsInput(i), m, options.allowCrossAgent))
}

function runOp(context: MemoryToolContext | undefined, op: (ctx: MemoryToolContext) => JsonObject): JsonObject {
  if (!context) return { status: 'error', message: 'Memory store not available' }
  try { return op(context) } catch (error) { return failure(error) }
}

export const saveMemory = (input: SaveMemoryInput, context: MemoryToolContext | undefined, allowCrossAgent?: CrossAgentMemoryAccess): JsonObject =>
  runOp(context, ctx => {
    const content = stringInput(input.content, 'content'), memoryType = normalizeMemoryType(input.memoryType ?? 'short_term')
    const agentId = agentIdFor(input.agentId, ctx, MemoryOperation.SAVE, allowCrossAgent), now = ctx.now ? ctx.now() : new Date()
    if (Number.isNaN(now.valueOf())) throw new ValidationError('now', 'must return a valid date')
    if (input.metadata !== undefined && !isRecord(input.metadata)) throw new ValidationError('metadata', 'must be an object', input.metadata)
    const metadata: MemoryMetadata = { ...(input.metadata ?? {}), tags: normalizeTags(input.tags), timestamp: now.toISOString(), created_by: agentId, requested_memory_type: memoryType }
    const opts = { agentId, memoryType, importance: 0.5 }
    const item = ctx.memory instanceof ContextualMemory ? ctx.memory.save(content, metadata, { ...opts, toLongTerm: DURABLE_MEMORY_TYPES.has(memoryType) }) : ctx.memory.save(content, metadata, opts)
    return { status: 'success', memory_id: item.memoryId, message: 'Memory saved successfully' }
  })

export const searchMemory = (input: SearchMemoryInput, context: MemoryToolContext | undefined, allowCrossAgent?: CrossAgentMemoryAccess): JsonObject =>
  runOp(context, ctx => {
    const query = textInput(input.query, 'query'), limit = positiveLimit(input.limit ?? DEFAULT_SEARCH_LIMIT, 'limit')
    const agentId = agentIdFor(input.agentId, ctx, MemoryOperation.SEARCH, allowCrossAgent), tags = normalizeTags(input.tags)
    const typeSet = new Set((input.memoryTypes ?? []).map(normalizeMemoryType)), tagSet = new Set(tags)
    const range = parseTimeRange(input.timeRange), startMs = range?.start?.valueOf(), endMs = range?.end?.valueOf()
    const queryTerms = query.toLowerCase().split(/\s+/).filter(Boolean)
    const filters: MemoryFilters = tagSet.size > 0 ? { agent_id: agentId, tags: (v: unknown) => stringArray(v).some(t => tagSet.has(t)) } : { agent_id: agentId }
    const candidateLimit = query || tags.length ? Math.min(MAX_TOOL_LIMIT, limit * 5) : limit
    const candidates = uniqueItems([...ctx.memory.search(query, candidateLimit, filters), ...retrieveItems(ctx.memory, filters, candidateLimit)])
    const memories: JsonObject[] = []
    for (const item of candidates) {
      if (typeSet.size > 0) { const itemType = requestedMemoryType(item); if (!itemType || !typeSet.has(itemType)) continue }
      const itemTags = stringArray(item.metadata.tags)
      if (tagSet.size > 0 && !itemTags.some(t => tagSet.has(t))) continue
      if (queryTerms.length > 0) {
        const lower = item.content.toLowerCase(), lowerTags = itemTags.map(t => t.toLowerCase())
        if (!queryTerms.some(term => lower.includes(term) || lowerTags.some(t => t.includes(term)))) continue
      }
      if (startMs !== undefined || endMs !== undefined) {
        const ms = timestampFor(item).valueOf()
        if ((startMs !== undefined && ms < startMs) || (endMs !== undefined && ms > endMs)) continue
      }
      memories.push({ memory_id: item.memoryId, memory_type: requestedMemoryType(item) ?? item.memoryType, content: item.content, tags: itemTags, timestamp: typeof item.metadata.timestamp === 'string' ? item.metadata.timestamp : item.timestamp.toISOString(), metadata: jsonObject(item.metadata) })
      if (memories.length >= limit) break
    }
    return { status: 'success', count: memories.length, memories, query }
  })

export const consolidateAgentMemories = (input: ConsolidateAgentMemoriesInput, context: MemoryToolContext | undefined, allowCrossAgent?: CrossAgentMemoryAccess): JsonObject =>
  runOp(context, ctx => {
    const agentId = agentIdFor(stringInput(input.agentId, 'agent_id'), ctx, MemoryOperation.CONSOLIDATE, allowCrossAgent)
    const maxItems = positiveLimit(input.maxItems ?? DEFAULT_CONSOLIDATION_LIMIT, 'max_items')
    const memories = retrieveItems(ctx.memory, { agent_id: agentId }, maxItems).sort((a, b) => timestampFor(b).valueOf() - timestampFor(a).valueOf()).slice(0, maxItems)
    return { status: 'success', summary: consolidationSummary(memories), statistics: statisticsFor(ctx.memory) }
  })

export const deleteMemory = (input: DeleteMemoryInput, context: MemoryToolContext | undefined, allowCrossAgent?: CrossAgentMemoryAccess): JsonObject =>
  runOp(context, ctx => {
    const memoryId = optionalText(input.memoryId, 'memory_id'), tags = normalizeTags(input.tags), requestedAgentId = optionalText(input.agentId, 'agent_id'), olderThan = parseTimestamp(input.olderThan, 'older_than')
    if (!memoryId && tags.length === 0 && !requestedAgentId && !olderThan) throw new ValidationError('delete_memory', 'requires memory_id, tags, agent_id, or older_than')
    const agentId = agentIdFor(requestedAgentId, ctx, MemoryOperation.DELETE, allowCrossAgent)
    let deletedCount = 0
    if (memoryId) {
      const owned = allItems(ctx.memory).find(i => i.memoryId === memoryId)
      if (owned !== undefined && owned.agentId !== agentId && !allowCrossAgent?.({ callingAgentId: ctx.agentId, operation: MemoryOperation.DELETE, requestedAgentId: owned.agentId ?? DEFAULT_AGENT_ID })) {
        throw new ValidationError('memory_id', 'belongs to another agent; cross-agent memory deletion requires an explicit privileged host port', memoryId)
      }
      deletedCount = ctx.memory.delete(memoryId)
    } else {
      const tagSet = new Set(tags), olderMs = olderThan?.valueOf()
      for (const item of allItems(ctx.memory)) {
        if (item.agentId !== agentId) continue
        if (tagSet.size > 0 && !stringArray(item.metadata.tags).some(t => tagSet.has(t))) continue
        if (olderMs !== undefined && timestampFor(item).valueOf() >= olderMs) continue
        deletedCount += ctx.memory.delete(item.memoryId)
      }
    }
    return { status: 'success', message: `Successfully deleted ${deletedCount} memories`, deleted_count: deletedCount }
  })

export const getMemoryTagsAndTerms = (input: MemoryStatisticsInput, context: MemoryToolContext | undefined, allowCrossAgent?: CrossAgentMemoryAccess): JsonObject =>
  runOp(context, ctx => {
    const agentId = agentIdFor(input.agentId, ctx, MemoryOperation.RETRIEVE, allowCrossAgent)
    const tagsByType = Object.fromEntries(MEMORY_TYPES.map(t => [t, new Set<string>()])) as Record<ManagedMemoryType, Set<string>>
    const frequency = new Map<string, number>()
    for (const item of retrieveItems(ctx.memory, { agent_id: agentId }, TAG_SCAN_LIMIT)) {
      const type = requestedMemoryType(item)
      if (!type) continue
      for (const tag of stringArray(item.metadata.tags)) { tagsByType[type].add(tag); frequency.set(tag, (frequency.get(tag) ?? 0) + 1) }
    }
    const grouped: Record<string, JsonValue> = {}, tagFrequency: Record<string, number> = {}
    for (const type of MEMORY_TYPES) { const sorted = [...tagsByType[type]].sort(); if (sorted.length) grouped[type] = sorted }
    for (const [tag, count] of [...frequency.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))) tagFrequency[tag] = count
    const allTags = [...frequency.keys()].sort()
    return { status: 'success', tags_by_type: grouped, all_tags: allTags, tag_frequency: tagFrequency, total_unique_tags: allTags.length, agent_id: agentId }
  })

export const getMemoryStatistics = (input: MemoryStatisticsInput, context: MemoryToolContext | undefined): JsonObject =>
  runOp(context, ctx => {
    const agentId = optionalText(input.agentId, 'agent_id'), items = allItems(ctx.memory), statistics = statisticsFor(ctx.memory, items)
    if (!agentId) return { status: 'success', statistics }
    let agentMemoryCount = 0
    for (const item of items) if (item.agentId === agentId) agentMemoryCount++
    return { status: 'success', statistics: { ...statistics, agent_memory_count: agentMemoryCount, agent_id: agentId } }
  })

export const getMemoryToolDescriptions = (): ReadonlyArray<{ readonly category: 'Memory Management'; readonly description: string; readonly name: string }> =>
  MEMORY_TOOL_DEFINITIONS.map(d => ({ name: d.function.name, description: d.function.description, category: 'Memory Management' }))

const asItems = (v: MemoryItem | MemoryItem[] | undefined): MemoryItem[] => (!v ? [] : Array.isArray(v) ? v : [v])
function uniqueItems(items: readonly MemoryItem[]): MemoryItem[] {
  const seen = new Set<string>()
  return items.filter(i => !seen.has(i.memoryId) && (seen.add(i.memoryId), true))
}
const retrieveItems = (m: Memory, f: MemoryFilters | undefined, limit: number): MemoryItem[] =>
  m instanceof ContextualMemory ? uniqueItems([...asItems(m.shortTerm.retrieve(undefined, f, limit)), ...asItems(m.longTerm.retrieve(undefined, f, limit))]).slice(0, limit) : asItems(m.retrieve(undefined, f, limit))
const allItems = (m: Memory): MemoryItem[] =>
  m instanceof ContextualMemory ? uniqueItems([...asItems(m.shortTerm.retrieve(undefined, undefined, m.shortTerm.size)), ...asItems(m.longTerm.retrieve(undefined, undefined, m.longTerm.size))]) : asItems(m.retrieve(undefined, undefined, m.size))

function timestampFor(item: MemoryItem): Date {
  if (typeof item.metadata.timestamp === 'string') { const parsed = new Date(item.metadata.timestamp); if (!Number.isNaN(parsed.valueOf())) return parsed }
  return item.timestamp
}

function requestedMemoryType(item: MemoryItem): ManagedMemoryType | undefined {
  const candidate = typeof item.metadata.requested_memory_type === 'string' ? item.metadata.requested_memory_type : item.memoryType
  const normalized = candidate ? candidate.toLowerCase() : ''
  return (MEMORY_TYPES as readonly string[]).includes(normalized) ? (normalized as ManagedMemoryType) : undefined
}

function consolidationSummary(memories: readonly MemoryItem[]): string {
  if (memories.length === 0) return 'No memories found for this agent.'
  const tagged = new Map<string, MemoryItem[]>()
  for (const m of memories) {
    for (const tag of m.metadata.tags === undefined ? ['untagged'] : stringArray(m.metadata.tags)) {
      const list = tagged.get(tag) ?? []; list.push(m); tagged.set(tag, list)
    }
  }
  const lines = [`Total memories: ${memories.length}`, '\nMemories by category:']
  for (const tag of [...tagged.keys()].sort()) {
    const entries = tagged.get(tag) ?? []
    lines.push(`\n${tag.toUpperCase()}:`)
    for (const m of entries.slice(0, 3)) lines.push(`  - ${m.content}`)
    if (entries.length > 3) lines.push(`  ... and ${entries.length - 3} more`)
  }
  return lines.join('\n')
}

function statisticsFor(memory: Memory, items = allItems(memory)): JsonObject {
  const memoryTypes: Record<string, number> = {}, agents = new Set<string>(), users = new Set<string>(), conversations = new Set<string>()
  for (const item of items) {
    const type = requestedMemoryType(item) ?? item.memoryType
    memoryTypes[type] = (memoryTypes[type] ?? 0) + 1
    if (item.agentId) agents.add(item.agentId)
    if (item.userId) users.add(item.userId)
    if (item.conversationId) conversations.add(item.conversationId)
  }
  const maxItems = !(memory instanceof ContextualMemory) ? (memory.maxItems ?? null)
    : memory.shortTerm.maxItems === undefined || memory.longTerm.maxItems === undefined ? null : memory.shortTerm.maxItems + memory.longTerm.maxItems
  return { total_items: items.length, total_memories: items.length, max_items: maxItems, memory_types: memoryTypes, unique_agents: agents.size, unique_users: users.size, unique_conversations: conversations.size, cache_hit_rate: 0 }
}

function normalizeMemoryType(value: string): ManagedMemoryType {
  const normalized = stringInput(value, 'memory_type').toLowerCase()
  if ((MEMORY_TYPES as readonly string[]).includes(normalized)) return normalized as ManagedMemoryType
  throw new ValidationError('memory_type', `must be one of ${MEMORY_TYPES.join(', ')}`, value)
}
function normalizeTags(value: readonly string[] | undefined): string[] {
  if (value === undefined) return []
  if (!Array.isArray(value) || value.some(t => typeof t !== 'string')) throw new ValidationError('tags', 'must be an array of strings', value)
  return [...value]
}
function parseTimeRange(value: MemoryTimeRange | undefined): { readonly start?: Date; readonly end?: Date } | undefined {
  if (value === undefined) return undefined
  if (!isRecord(value)) throw new ValidationError('time_range', 'must be an object', value)
  const start = parseTimestamp(value.start, 'time_range.start'), end = parseTimestamp(value.end, 'time_range.end')
  if (start && end && start.valueOf() > end.valueOf()) throw new ValidationError('time_range', 'start must not be after end', value)
  return { ...(start ? { start } : {}), ...(end ? { end } : {}) }
}
function parseTimestamp(value: unknown, field: string): Date | undefined {
  if (value === undefined) return undefined
  const parsed = new Date(stringInput(value, field))
  if (Number.isNaN(parsed.valueOf())) throw new ValidationError(field, 'must be a valid ISO timestamp', value)
  return parsed
}
function agentIdFor(value: unknown, context: MemoryToolContext, operation: MemoryOperation, allowCrossAgent: CrossAgentMemoryAccess | undefined): string {
  const callingAgentId = context.agentId ?? DEFAULT_AGENT_ID, requested = optionalText(value, 'agent_id')
  if (requested === undefined || requested === callingAgentId) return callingAgentId
  if (allowCrossAgent?.({ callingAgentId: context.agentId, operation, requestedAgentId: requested })) return requested
  throw new ValidationError('agent_id', 'targets memories owned by another agent; cross-agent memory access requires an explicit privileged host port', requested)
}

const optionalText = (v: unknown, f: string): string | undefined => (v === undefined ? undefined : stringInput(v, f))
function stringInput(v: unknown, f: string): string { if (typeof v !== 'string' || !v) throw new ValidationError(f, 'must be a non-empty string', v); return v }
function textInput(v: unknown, f: string): string { if (typeof v !== 'string') throw new ValidationError(f, 'must be a string', v); return v }
function optionalObject(inputs: JsonObject, f: string): JsonObject | undefined {
  const v = inputs[f]
  if (v === undefined) return undefined
  if (!isRecord(v)) throw new ValidationError(f, 'must be an object', v)
  return v as JsonObject
}
function positiveLimit(v: number, f: string): number {
  if (!Number.isInteger(v) || v < 1 || v > MAX_TOOL_LIMIT) throw new ValidationError(f, `must be an integer between 1 and ${MAX_TOOL_LIMIT}`, v)
  return v
}
const failure = (error: unknown): JsonObject => ({ status: 'error', message: errorMessage(error) })
function jsonObject(value: Readonly<Record<string, unknown>>): JsonObject {
  const out: JsonObject = {}
  for (const [k, v] of Object.entries(value)) out[k] = jsonValue(v)
  return out
}
function jsonValue(value: unknown): JsonValue {
  if (value === null || typeof value === 'boolean' || typeof value === 'string') return value
  if (typeof value === 'number') return Number.isFinite(value) ? value : String(value)
  if (value instanceof Date) return value.toISOString()
  if (Array.isArray(value)) return value.map(jsonValue)
  if (isRecord(value)) return jsonObject(value)
  return String(value)
}
