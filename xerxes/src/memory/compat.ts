// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { resolve } from 'node:path'
import { MemoryItem, type MemoryItemOptions, type MemoryItemRecord, type MemoryMetadata, type MemoryStatistics } from './base.js'
import { ContextualMemory } from './contextualMemory.js'
import { HashEmbedder } from './embedders.js'
import { LongTermMemory } from './longTermMemory.js'
import { isRecord } from './shared.js'
import { ShortTermMemory } from './shortTermMemory.js'
import { RAGStorage, SQLiteStorage, SimpleStorage, type MemoryStorage } from './storage.js'

export const MemoryType = Object.freeze({ SHORT_TERM: 'short_term', LONG_TERM: 'long_term', EPISODIC: 'episodic', SEMANTIC: 'semantic', WORKING: 'working', PROCEDURAL: 'procedural' } as const)
export type MemoryType = (typeof MemoryType)[keyof typeof MemoryType]
export const LEGACY_MEMORY_TYPES = Object.freeze([MemoryType.SHORT_TERM, MemoryType.LONG_TERM, MemoryType.EPISODIC, MemoryType.SEMANTIC, MemoryType.WORKING, MemoryType.PROCEDURAL] as const)

const STORE_MARKER = 'xerxes.memory.compat', STORE_TYPE = 'xerxes.memory.compat_type', UNBOUNDED = Number.MAX_SAFE_INTEGER

export interface MemoryEntryOptions extends Omit<MemoryItemOptions, 'memoryType' | 'metadata'> {
  readonly context?: Readonly<Record<string, unknown>>; readonly importanceScore?: number; readonly memoryType?: MemoryType; readonly metadata?: MemoryMetadata; readonly tags?: readonly string[]
}
export interface MemoryEntryRecord extends MemoryItemRecord { readonly context: MemoryMetadata; readonly importance_score: number; readonly memory_type: MemoryType; readonly tags: readonly string[] }
export interface MemoryStorePersistenceOptions { readonly path: string; readonly writeEnabled?: boolean }
export interface MemoryStoreOptions {
  readonly cacheSize?: number; readonly defaultMemoryType?: MemoryType; readonly embeddingDimension?: number; readonly enableVectorSearch?: boolean
  readonly maxLongTerm?: number; readonly maxShortTerm?: number; readonly maxWorking?: number; readonly persistence?: MemoryStorePersistenceOptions; readonly storage?: MemoryStorage
}
export type MemoryStoreAddOptions = Omit<MemoryEntryOptions, 'memoryId'> & { readonly agentId: string }
export interface MemoryStoreRetrieveOptions {
  readonly agentId?: string; readonly limit?: number; readonly memoryType?: MemoryType; readonly memoryTypes?: readonly MemoryType[]; readonly minImportance?: number; readonly tags?: readonly string[]
}
export interface MemoryStoreRecentOptions { readonly minutesAgo?: number; readonly now?: Date }
export interface MemoryStoreClearOptions { readonly agentId?: string; readonly memoryType?: MemoryType }
export interface MemoryStoreConsolidateOptions { readonly agentId?: string; readonly threshold?: number }
export interface MemoryStoreStatistics extends MemoryStatistics { readonly cacheHitRate: number; readonly totalMemories: number }

export class MemoryCompatibilityError extends Error { constructor(message: string) { super(message); this.name = 'MemoryCompatibilityError' } }
export class MemoryStoreConfigurationError extends MemoryCompatibilityError { constructor(message: string) { super(message); this.name = 'MemoryStoreConfigurationError' } }

/** Typed facade over one core MemoryItem backed by the short- or long-term tier. */
export class MemoryEntry {
  private item: MemoryItem

  constructor(options: MemoryEntryOptions) {
    const memoryType = requireType(options.memoryType ?? MemoryType.SHORT_TERM)
    const timestamp = options.timestamp === undefined ? undefined : requireDate(options.timestamp, 'timestamp')
    const lastAccessed = options.lastAccessed === undefined ? undefined : requireDate(options.lastAccessed, 'lastAccessed')
    const metadata = normalizeMeta(options.metadata ?? {})
    metadata.context = copyContext(options.context); metadata.tags = copyTags(options.tags); metadata.importance = requireImportance(options.importanceScore ?? 0.5)
    const { context: _c, importanceScore: _i, lastAccessed: _l, memoryType: _m, metadata: _md, tags: _t, timestamp: _ts, ...rest } = options
    this.item = new MemoryItem({ ...rest, memoryType, metadata, ...(timestamp ? { timestamp } : {}), ...(lastAccessed ? { lastAccessed } : {}) })
  }

  static fromMemoryItem(item: MemoryItem): MemoryEntry {
    const entry = new MemoryEntry({ content: item.content, memoryType: requireType(item.memoryType) })
    entry.item = item; entry.item.metadata = normalizeMeta(item.metadata)
    return entry
  }

  get accessCount(): number { return this.item.accessCount }
  set accessCount(v: number) { this.item.accessCount = requireNonNegInt(v, 'accessCount') }
  get agentId(): string | undefined { return this.item.agentId }
  set agentId(v: string | undefined) { this.item.agentId = v }
  get content(): string { return this.item.content }
  set content(v: string) { if (typeof v !== 'string') throw new MemoryCompatibilityError('content must be a string'); this.item.content = v }
  get context(): MemoryMetadata { return isRecord(this.item.metadata.context) ? this.item.metadata.context : (this.item.metadata.context = {}) }
  set context(v: Readonly<Record<string, unknown>>) { this.item.metadata.context = copyContext(v) }
  get conversationId(): string | undefined { return this.item.conversationId }
  set conversationId(v: string | undefined) { this.item.conversationId = v }
  get embedding(): number[] | undefined { return this.item.embedding }
  set embedding(v: readonly number[] | undefined) { this.item.embedding = v === undefined ? undefined : [...v] }
  get lastAccessed(): Date | undefined { return this.item.lastAccessed }
  set lastAccessed(v: Date | undefined) { this.item.lastAccessed = v === undefined ? undefined : requireDate(v, 'lastAccessed') }
  get memoryId(): string { return this.item.memoryId }
  get memoryType(): MemoryType { return requireType(this.item.memoryType) }
  set memoryType(v: MemoryType) { this.item.memoryType = requireType(v) }
  get metadata(): MemoryMetadata { return this.item.metadata }
  set metadata(v: MemoryMetadata) { this.item.metadata = normalizeMeta(v) }
  get importanceScore(): number { const v = this.item.metadata.importance; return typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 1 ? v : 0.5 }
  set importanceScore(v: number) { this.item.metadata.importance = requireImportance(v) }
  get relevanceScore(): number { return this.item.relevanceScore }
  set relevanceScore(v: number) { if (typeof v !== 'number' || !Number.isFinite(v)) throw new MemoryCompatibilityError('relevanceScore must be a finite number'); this.item.relevanceScore = v }
  get tags(): string[] { const t = this.item.metadata.tags; return Array.isArray(t) && t.every(x => typeof x === 'string') ? t : (this.item.metadata.tags = []) }
  set tags(v: readonly string[]) { this.item.metadata.tags = copyTags(v) }
  get taskId(): string | undefined { return this.item.taskId }
  set taskId(v: string | undefined) { this.item.taskId = v }
  get timestamp(): Date { return this.item.timestamp }
  set timestamp(v: Date) { this.item.timestamp = requireDate(v, 'timestamp') }
  get userId(): string | undefined { return this.item.userId }
  set userId(v: string | undefined) { this.item.userId = v }
  toMemoryItem(): MemoryItem { return this.item }
  touch(now = new Date()): void { this.item.touch(requireDate(now, 'now')) }
  toRecord(): MemoryEntryRecord { return { ...this.item.toRecord(), memory_type: this.memoryType, context: { ...this.context }, importance_score: this.importanceScore, tags: [...this.tags] } }
}

/** Facade for Xerxes' typed legacy memory buckets backed by ShortTermMemory and LongTermMemory. */
export class MemoryStore {
  readonly cacheSize: number; readonly contextualMemory: ContextualMemory; readonly defaultMemoryType: MemoryType
  readonly embeddingDimension: number; readonly enableVectorSearch: boolean; readonly maxLongTerm: number
  readonly maxShortTerm: number; readonly maxWorking: number; readonly memories: Record<MemoryType, MemoryEntry[]>
  readonly persistenceEnabled: boolean; private readonly sqliteStorage: SQLiteStorage | undefined

  constructor(options: MemoryStoreOptions = {}) {
    this.maxShortTerm = requirePosInt(options.maxShortTerm ?? 100, 'maxShortTerm')
    this.maxWorking = requirePosInt(options.maxWorking ?? 10, 'maxWorking')
    this.maxLongTerm = requirePosInt(options.maxLongTerm ?? 10_000, 'maxLongTerm')
    this.cacheSize = requirePosInt(options.cacheSize ?? 100, 'cacheSize')
    this.embeddingDimension = requirePosInt(options.embeddingDimension ?? 768, 'embeddingDimension')
    this.enableVectorSearch = options.enableVectorSearch ?? false
    this.defaultMemoryType = requireType(options.defaultMemoryType ?? MemoryType.SHORT_TERM)
    if (options.storage && options.persistence) throw new MemoryStoreConfigurationError('storage and persistence cannot be configured together')
    let storage: MemoryStorage = options.storage ?? new SimpleStorage()
    if (options.persistence?.writeEnabled === true) {
      const p = options.persistence.path
      if (typeof p !== 'string' || !p.trim() || p.includes('\0')) throw new MemoryStoreConfigurationError('persistence.path must be a non-empty filesystem path')
      this.sqliteStorage = new SQLiteStorage({ dbPath: resolve(p), writeEnabled: true }); storage = this.sqliteStorage
    }
    this.persistenceEnabled = this.sqliteStorage !== undefined
    if (this.enableVectorSearch && !storage.supportsSemanticSearch()) storage = new RAGStorage(storage, new HashEmbedder(this.embeddingDimension))
    this.contextualMemory = new ContextualMemory({
      importanceThreshold: 0.7, promotionThreshold: 3, shortTermCapacity: UNBOUNDED, shortTermStorage: storage,
      longTerm: new LongTermMemory({ enableEmbeddings: this.enableVectorSearch, maxItems: UNBOUNDED, storage }),
    })
    this.memories = Object.fromEntries(LEGACY_MEMORY_TYPES.map(t => [t, [] as MemoryEntry[]])) as Record<MemoryType, MemoryEntry[]>
    this.hydratePersistedEntries()
  }

  get longTerm(): LongTermMemory { return this.contextualMemory.longTerm }
  get shortTerm(): ShortTermMemory { return this.contextualMemory.shortTerm }
  get size(): number { return this.entries().length }
  close(): void { this.sqliteStorage?.close() }
  clear(): void { this.clearMemories() }

  addMemory(options: MemoryStoreAddOptions): MemoryEntry {
    if (typeof options.agentId !== 'string' || !options.agentId.trim()) throw new MemoryCompatibilityError('agentId must be a non-empty string')
    const type = requireType(options.memoryType ?? this.defaultMemoryType)
    const entry = this.persistEntry(new MemoryEntry({ ...options, memoryType: type }), type)
    this.memories[type].push(entry); this.enforceLimit(type)
    return entry
  }

  clearMemories(options: MemoryStoreClearOptions = {}): void {
    for (const type of options.memoryType === undefined ? LEGACY_MEMORY_TYPES : [requireType(options.memoryType)]) {
      const bucket = this.memories[type], retained: MemoryEntry[] = []
      for (const e of bucket) { if (options.agentId === undefined || e.agentId === options.agentId) this.tierFor(type).delete(e.memoryId); else retained.push(e) }
      bucket.splice(0, bucket.length, ...retained)
    }
  }

  consolidateMemories(options: MemoryStoreConsolidateOptions = {}): string {
    const threshold = requireImportance(options.threshold ?? 0.7), promoted = this.memories[MemoryType.LONG_TERM]
    for (const srcType of [MemoryType.SHORT_TERM, MemoryType.WORKING, MemoryType.EPISODIC] as const) {
      const src = this.memories[srcType], retained: MemoryEntry[] = []
      for (const e of src) {
        if (e.importanceScore >= threshold && (options.agentId === undefined || e.agentId === options.agentId)) {
          this.tierFor(srcType).delete(e.memoryId); promoted.push(this.persistEntry(e, MemoryType.LONG_TERM))
        } else retained.push(e)
      }
      src.splice(0, src.length, ...retained)
    }
    this.enforceLimit(MemoryType.LONG_TERM)
    const relevant = this.retrieveMemories({ ...(options.agentId ? { agentId: options.agentId } : {}), limit: 20 })
    if (!relevant.length) return ''
    const important = relevant.filter(e => e.importanceScore >= threshold).slice(0, 5), recent = relevant.filter(e => !important.includes(e)).slice(0, 5)
    const lines: string[] = []
    if (important.length) lines.push('Important facts:', ...important.map(e => `- [${e.importanceScore.toFixed(1)}] ${e.content}`))
    if (recent.length) { if (lines.length) lines.push(''); lines.push('Recent context:', ...recent.map(e => `- ${e.content}`)) }
    return lines.join('\n')
  }

  getStatistics(): MemoryStoreStatistics {
    const entries = this.entries(), memoryTypes: Record<string, number> = {}
    const agents = new Set<string>(), users = new Set<string>(), conversations = new Set<string>()
    for (const e of entries) {
      memoryTypes[e.memoryType] = (memoryTypes[e.memoryType] ?? 0) + 1
      if (e.agentId) agents.add(e.agentId); if (e.userId) users.add(e.userId); if (e.conversationId) conversations.add(e.conversationId)
    }
    return { cacheHitRate: 0, maxItems: undefined, memoryTypes, totalItems: entries.length, totalMemories: entries.length, uniqueAgents: agents.size, uniqueConversations: conversations.size, uniqueUsers: users.size }
  }

  retrieveMemories(options: MemoryStoreRetrieveOptions = {}): MemoryEntry[] {
    const limit = requireNonNegInt(options.limit ?? 10, 'limit'), minImp = requireImportance(options.minImportance ?? 0)
    const types = [...new Set((options.memoryTypes ?? (options.memoryType === undefined ? LEGACY_MEMORY_TYPES : [options.memoryType])).map(requireType))]
    const tags = options.tags === undefined ? undefined : copyTags(options.tags)
    return types.flatMap(t => this.memories[t]).filter(e =>
      (options.agentId === undefined || e.agentId === options.agentId) && e.importanceScore >= minImp && (tags === undefined || tags.some(tag => e.tags.includes(tag))),
    ).sort(byRecency).slice(0, limit)
  }

  retrieveRecent(options: MemoryStoreRecentOptions = {}): MemoryEntry[] {
    const mins = options.minutesAgo ?? 60
    if (typeof mins !== 'number' || !Number.isFinite(mins) || mins < 0) throw new MemoryCompatibilityError('minutesAgo must be a non-negative finite number')
    const cutoff = (options.now === undefined ? new Date() : requireDate(options.now, 'now')).valueOf() - mins * 60_000
    return this.entries().filter(e => e.timestamp.valueOf() >= cutoff).sort(byRecency)
  }

  private capFor(t: MemoryType): number | undefined { return t === MemoryType.SHORT_TERM ? this.maxShortTerm : t === MemoryType.WORKING ? this.maxWorking : t === MemoryType.LONG_TERM ? this.maxLongTerm : undefined }
  private entries(): MemoryEntry[] { return LEGACY_MEMORY_TYPES.flatMap(t => this.memories[t]) }
  private tierFor(t: MemoryType): LongTermMemory | ShortTermMemory { return t === MemoryType.LONG_TERM || t === MemoryType.SEMANTIC || t === MemoryType.PROCEDURAL ? this.longTerm : this.shortTerm }

  private enforceLimit(type: MemoryType): void {
    const cap = this.capFor(type), bucket = this.memories[type]
    if (cap === undefined) return
    while (bucket.length > cap) { const r = bucket.shift(); if (r) this.tierFor(type).delete(r.memoryId) }
  }

  private hydratePersistedEntries(): void {
    const restored = new Map<MemoryType, MemoryItem[]>()
    for (const item of [...this.longTerm.mostImportant(UNBOUNDED), ...this.shortTerm.snapshot()]) {
      if (item.metadata[STORE_MARKER] !== true || !isMemoryType(item.metadata[STORE_TYPE])) continue
      const type = item.metadata[STORE_TYPE]
      ;(restored.get(type) ?? (restored.set(type, []), restored.get(type)!)).push(item)
    }
    for (const [type, items] of restored) {
      items.sort((a, b) => a.timestamp.valueOf() - b.timestamp.valueOf() || a.memoryId.localeCompare(b.memoryId))
      const cap = this.capFor(type)
      for (const item of cap !== undefined && items.length > cap ? items.slice(-cap) : items) this.memories[type].push(MemoryEntry.fromMemoryItem(item))
    }
  }

  private persistEntry(entry: MemoryEntry, type: MemoryType): MemoryEntry {
    const metadata: MemoryMetadata = { ...entry.metadata, context: { ...entry.context }, tags: [...entry.tags], importance: entry.importanceScore, [STORE_MARKER]: true, [STORE_TYPE]: type }
    const tier = this.tierFor(type)
    const item = tier.save(entry.content, metadata, {
      importance: entry.importanceScore, ...(entry.agentId ? { agentId: entry.agentId } : {}),
      ...(entry.conversationId ? { conversationId: entry.conversationId } : {}), ...(entry.taskId ? { taskId: entry.taskId } : {}), ...(entry.userId ? { userId: entry.userId } : {}),
    })
    tier.update(item.memoryId, {
      accessCount: entry.accessCount, memoryType: type, metadata, relevanceScore: entry.relevanceScore, timestamp: entry.timestamp,
      ...(entry.embedding ? { embedding: entry.embedding } : {}), ...(entry.lastAccessed ? { lastAccessed: entry.lastAccessed } : {}),
    })
    return MemoryEntry.fromMemoryItem(item)
  }
}

function byRecency(a: MemoryEntry, b: MemoryEntry): number { return b.timestamp.valueOf() - a.timestamp.valueOf() || a.memoryId.localeCompare(b.memoryId) }
function isMemoryType(v: unknown): v is MemoryType { return typeof v === 'string' && (LEGACY_MEMORY_TYPES as readonly string[]).includes(v) }
function copyContext(v: Readonly<Record<string, unknown>> | undefined): MemoryMetadata { if (v === undefined) return {}; if (!isRecord(v)) throw new MemoryCompatibilityError('context must be an object'); return { ...v } }
function copyTags(v: readonly string[] | undefined): string[] { if (v === undefined) return []; if (!Array.isArray(v) || !v.every(t => typeof t === 'string')) throw new MemoryCompatibilityError('tags must be an array of strings'); return [...v] }
function normalizeMeta(m: MemoryMetadata): MemoryMetadata {
  if (!isRecord(m)) throw new MemoryCompatibilityError('metadata must be an object')
  return { ...m, context: isRecord(m.context) ? { ...m.context } : {}, tags: Array.isArray(m.tags) && m.tags.every(t => typeof t === 'string') ? [...m.tags] : [], importance: typeof m.importance === 'number' && Number.isFinite(m.importance) && m.importance >= 0 && m.importance <= 1 ? m.importance : 0.5 }
}
function requireDate(v: Date, name: string): Date { if (!(v instanceof Date) || Number.isNaN(v.valueOf())) throw new MemoryCompatibilityError(`${name} must be a valid Date`); return v }
function requireImportance(v: number): number { if (typeof v !== 'number' || !Number.isFinite(v) || v < 0 || v > 1) throw new MemoryCompatibilityError('importanceScore must be a finite number from zero through one'); return v }
function requireType(v: unknown): MemoryType { if (!isMemoryType(v)) throw new MemoryCompatibilityError(`unknown memory type: ${String(v)}`); return v }
function requireNonNegInt(v: number, name: string): number { if (!Number.isInteger(v) || v < 0) throw new MemoryCompatibilityError(`${name} must be a non-negative integer`); return v }
function requirePosInt(v: number, name: string): number { if (!Number.isInteger(v) || v < 1) throw new MemoryStoreConfigurationError(`${name} must be a positive integer`); return v }
