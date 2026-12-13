// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from './shared.js'
import type { MemoryStorage } from './storage.js'

export type MemoryMetadata = Record<string, unknown>
export type MemoryFilter = unknown | ((value: unknown) => boolean)
export type MemoryFilters = Readonly<Record<string, MemoryFilter>>
export interface MemorySearchOptions { readonly minRelevance?: number; readonly useSemantic?: boolean }
export interface MemorySaveOptions { readonly agentId?: string; readonly conversationId?: string; readonly importance?: number; readonly memoryType?: string; readonly taskId?: string; readonly userId?: string }
export interface MemoryStatistics {
  readonly maxItems: number | undefined
  readonly memoryTypes: Readonly<Record<string, number>>
  readonly totalItems: number
  readonly uniqueAgents: number
  readonly uniqueConversations: number
  readonly uniqueUsers: number
}
export interface MemoryItemOptions {
  readonly accessCount?: number; readonly agentId?: string; readonly content: string; readonly conversationId?: string
  readonly embedding?: readonly number[]; readonly lastAccessed?: Date; readonly memoryId?: string; readonly memoryType?: string
  readonly metadata?: MemoryMetadata; readonly relevanceScore?: number; readonly taskId?: string; readonly timestamp?: Date; readonly userId?: string
}
export interface MemoryItemRecord extends Record<string, unknown> {
  readonly access_count: number; readonly agent_id: string | null; readonly content: string; readonly conversation_id: string | null
  readonly last_accessed: string | null; readonly memory_id: string; readonly memory_type: string; readonly metadata: MemoryMetadata
  readonly relevance_score: number; readonly task_id: string | null; readonly timestamp: string; readonly user_id: string | null
}
export interface MemoryUpdate {
  readonly accessCount?: number; readonly agentId?: string; readonly content?: string; readonly conversationId?: string
  readonly embedding?: readonly number[]; readonly lastAccessed?: Date; readonly memoryType?: string; readonly metadata?: MemoryMetadata
  readonly relevanceScore?: number; readonly taskId?: string; readonly timestamp?: Date; readonly userId?: string
}

/** A recallable value plus ownership, access, and retrieval metadata. */
export class MemoryItem {
  accessCount: number; agentId: string | undefined; content: string; conversationId: string | undefined
  embedding: number[] | undefined; lastAccessed: Date | undefined; readonly memoryId: string; memoryType: string
  metadata: MemoryMetadata; relevanceScore: number; taskId: string | undefined; timestamp: Date; userId: string | undefined

  constructor(o: MemoryItemOptions) {
    this.content = o.content; this.memoryType = o.memoryType ?? 'general'; this.timestamp = o.timestamp ?? new Date()
    this.metadata = { ...(o.metadata ?? {}) }; this.agentId = o.agentId; this.taskId = o.taskId
    this.conversationId = o.conversationId; this.userId = o.userId; this.relevanceScore = o.relevanceScore ?? 1
    this.accessCount = o.accessCount ?? 0; this.lastAccessed = o.lastAccessed
    this.embedding = o.embedding ? [...o.embedding] : undefined; this.memoryId = o.memoryId ?? crypto.randomUUID()
  }

  touch(now = new Date()): void { this.accessCount += 1; this.lastAccessed = now }

  toRecord(): MemoryItemRecord {
    return {
      memory_id: this.memoryId, content: this.content, memory_type: this.memoryType, timestamp: this.timestamp.toISOString(),
      metadata: { ...this.metadata }, agent_id: this.agentId ?? null, task_id: this.taskId ?? null,
      conversation_id: this.conversationId ?? null, user_id: this.userId ?? null,
      relevance_score: this.relevanceScore, access_count: this.accessCount, last_accessed: this.lastAccessed?.toISOString() ?? null,
    }
  }

  static fromRecord(v: Record<string, unknown>): MemoryItem {
    const emb = Array.isArray(v.embedding) && v.embedding.every(x => typeof x === 'number') ? v.embedding : undefined
    const agentId = optStr(v.agent_id), taskId = optStr(v.task_id), conversationId = optStr(v.conversation_id), userId = optStr(v.user_id), lastAccessed = optDate(v.last_accessed)
    return new MemoryItem({
      content: typeof v.content === 'string' ? v.content : '',
      memoryType: (typeof v.memory_type === 'string' && v.memory_type) || 'general',
      timestamp: optDate(v.timestamp) ?? new Date(), metadata: isRecord(v.metadata) ? v.metadata : {},
      relevanceScore: typeof v.relevance_score === 'number' && Number.isFinite(v.relevance_score) ? v.relevance_score : 1,
      accessCount: typeof v.access_count === 'number' && Number.isFinite(v.access_count) ? Math.trunc(v.access_count) : 0,
      ...(agentId ? { agentId } : {}), ...(taskId ? { taskId } : {}), ...(conversationId ? { conversationId } : {}),
      ...(userId ? { userId } : {}), ...(lastAccessed ? { lastAccessed } : {}), ...(emb ? { embedding: emb } : {}),
      memoryId: (typeof v.memory_id === 'string' && v.memory_id) || crypto.randomUUID(),
    })
  }
}

export abstract class Memory {
  protected readonly index = new Map<string, MemoryItem>()
  protected items: MemoryItem[] = []
  protected constructor(protected readonly storage: MemoryStorage | undefined = undefined, readonly maxItems: number | undefined = undefined, readonly enableEmbeddings = false) {}

  abstract clear(): void
  abstract delete(memoryId?: string, filters?: MemoryFilters): number
  abstract retrieve(memoryId?: string, filters?: MemoryFilters, limit?: number): MemoryItem | MemoryItem[] | undefined
  abstract save(content: string, metadata?: MemoryMetadata, options?: MemorySaveOptions): MemoryItem
  abstract search(query: string, limit?: number, filters?: MemoryFilters, options?: MemorySearchOptions): MemoryItem[]
  abstract update(memoryId: string, updates: MemoryUpdate): boolean

  get size(): number { return this.items.length }
  snapshot(): readonly MemoryItem[] { return [...this.items] }

  getContext(limit = 10, format: 'json' | 'markdown' | 'text' = 'text'): string {
    const slice = this.items.slice(-limit)
    if (format === 'json') return JSON.stringify(slice.map(i => i.toRecord()), null, 2)
    if (format === 'markdown') return slice.map(i => `- [${i.timestamp.toISOString().replace('T', ' ').slice(0, 19)}] **${i.agentId ?? 'System'}**: ${i.content}`).join('\n')
    return slice.map(i => i.agentId ? `[${i.agentId}]: ${i.content}` : i.content).join('\n')
  }

  getStatistics(): MemoryStatistics {
    const memoryTypes: Record<string, number> = {}, agents = new Set<string>(), users = new Set<string>(), conversations = new Set<string>()
    for (const i of this.items) {
      memoryTypes[i.memoryType] = (memoryTypes[i.memoryType] ?? 0) + 1
      if (i.agentId) agents.add(i.agentId); if (i.userId) users.add(i.userId); if (i.conversationId) conversations.add(i.conversationId)
    }
    return { totalItems: this.items.length, maxItems: this.maxItems, memoryTypes, uniqueAgents: agents.size, uniqueUsers: users.size, uniqueConversations: conversations.size }
  }

  protected append(item: MemoryItem): void { this.items.push(item); this.index.set(item.memoryId, item) }
  protected remove(item: MemoryItem): void { const p = this.items.indexOf(item); if (p >= 0) this.items.splice(p, 1); this.index.delete(item.memoryId) }

  protected matchesFilters(item: MemoryItem, filters: MemoryFilters | undefined): boolean {
    if (!filters) return true
    for (const [k, expected] of Object.entries(filters)) {
      const actual = itemField(item, k)
      if (actual === MISSING || (typeof expected === 'function' ? !expected(actual) : actual !== expected)) return false
    }
    return true
  }

  protected updateItem(item: MemoryItem, u: MemoryUpdate): void {
    if (u.content !== undefined) item.content = u.content
    if (u.memoryType !== undefined) item.memoryType = u.memoryType
    if (u.timestamp !== undefined) item.timestamp = u.timestamp
    if (u.metadata !== undefined) item.metadata = { ...u.metadata }
    if (u.agentId !== undefined) item.agentId = u.agentId
    if (u.taskId !== undefined) item.taskId = u.taskId
    if (u.conversationId !== undefined) item.conversationId = u.conversationId
    if (u.userId !== undefined) item.userId = u.userId
    if (u.relevanceScore !== undefined) item.relevanceScore = u.relevanceScore
    if (u.accessCount !== undefined) item.accessCount = u.accessCount
    if (u.lastAccessed !== undefined) item.lastAccessed = u.lastAccessed
    if (u.embedding !== undefined) item.embedding = [...u.embedding]
  }

  protected buildItem(content: string, memoryType: string, metadata: MemoryMetadata, o: MemorySaveOptions): MemoryItem {
    return new MemoryItem({
      content, memoryType, metadata,
      ...(o.agentId ? { agentId: o.agentId } : {}), ...(o.taskId ? { taskId: o.taskId } : {}),
      ...(o.userId ? { userId: o.userId } : {}), ...(o.conversationId ? { conversationId: o.conversationId } : {}),
    })
  }

  protected selectTargets(memoryId?: string, filters?: MemoryFilters): MemoryItem[] {
    if (memoryId) { const i = this.index.get(memoryId); return i ? [i] : [] }
    return filters ? this.items.filter(i => this.matchesFilters(i, filters)) : []
  }

  protected deletePersistedItems(targets: readonly MemoryItem[], prefix: string, op: string): void {
    if (!this.storage) return
    const deleted: MemoryItem[] = []
    for (const item of targets) {
      if (!this.storage.delete(prefix + item.memoryId)) {
        for (const r of deleted) this.storage.save(prefix + r.memoryId, r.toRecord())
        throw new Error(`Failed to ${op} ${item.memoryId}`)
      }
      deleted.push(item)
    }
  }

  protected loadHydratedItems(prefix: string, label: string, accept?: (item: MemoryItem) => boolean): MemoryItem[] {
    if (!this.storage) return []
    const records: MemoryItem[] = []
    for (const key of this.storage.listKeys(prefix)) {
      if (!key.startsWith(prefix)) continue
      try {
        const raw = this.storage.load(key)
        if (!isRecord(raw)) continue
        const item = MemoryItem.fromRecord(raw)
        if (!accept || accept(item)) records.push(item)
      } catch (e) { console.warn(`Skipping corrupt ${label} record ${key}:`, e) }
    }
    return records.sort((a, b) => a.timestamp.valueOf() - b.timestamp.valueOf())
  }
}

const MISSING = Symbol('missing')
function itemField(i: MemoryItem, k: string): unknown | typeof MISSING {
  switch (k) {
    case 'memory_id': case 'memoryId': return i.memoryId
    case 'content': return i.content
    case 'memory_type': case 'memoryType': return i.memoryType
    case 'timestamp': return i.timestamp
    case 'metadata': return i.metadata
    case 'agent_id': case 'agentId': return i.agentId
    case 'task_id': case 'taskId': return i.taskId
    case 'conversation_id': case 'conversationId': return i.conversationId
    case 'user_id': case 'userId': return i.userId
    case 'relevance_score': case 'relevanceScore': return i.relevanceScore
    case 'access_count': case 'accessCount': return i.accessCount
    case 'last_accessed': case 'lastAccessed': return i.lastAccessed
    default: return k in i.metadata ? i.metadata[k] : MISSING
  }
}
function optDate(v: unknown): Date | undefined {
  if (v instanceof Date) return v
  if (typeof v !== 'string' || !v) return undefined
  const d = new Date(v)
  return Number.isNaN(d.valueOf()) ? undefined : d
}
function optStr(v: unknown): string | undefined { return typeof v === 'string' && v ? v : undefined }
