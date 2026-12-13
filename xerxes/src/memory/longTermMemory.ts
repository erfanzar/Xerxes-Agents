// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Memory, MemoryItem, type MemoryFilters, type MemoryMetadata, type MemorySaveOptions, type MemorySearchOptions, type MemoryUpdate } from './base.js'
import { isRecord } from './shared.js'
import { RAGStorage, SQLiteStorage, type MemoryStorage } from './storage.js'

export interface LongTermMemoryOptions {
  readonly accessFlushThreshold?: number; readonly dbPath?: string; readonly enableEmbeddings?: boolean
  readonly maxItems?: number; readonly ownerId?: string; readonly retentionDays?: number; readonly storage?: MemoryStorage
}

const PREFIX = 'ltm_'

/** Durable memory tier scored by lexical relevance, recency, and importance. */
export class LongTermMemory extends Memory {
  readonly ownerId: string | undefined
  readonly retentionDays: number
  private readonly accessDirty = new Map<MemoryItem, number>()
  private readonly accessFlushThreshold: number
  private pendingAccessWrites = 0

  constructor(options: LongTermMemoryOptions = {}) {
    const enableEmbeddings = options.enableEmbeddings ?? true, dbOpts = options.dbPath ? { dbPath: options.dbPath } : {}
    const storage = options.storage ?? (enableEmbeddings ? new RAGStorage(new SQLiteStorage(dbOpts)) : new SQLiteStorage(dbOpts))
    super(storage, options.maxItems ?? 10_000, enableEmbeddings)
    this.retentionDays = options.retentionDays ?? 365
    this.ownerId = options.ownerId?.trim() || undefined
    const t = options.accessFlushThreshold ?? 25
    this.accessFlushThreshold = Number.isInteger(t) && t >= 1 ? t : 25
    const records = this.loadHydratedItems(PREFIX, 'long-term memory', item => this.owns(item))
    for (const item of this.maxItems === undefined ? records : records.slice(-this.maxItems)) this.append(item)
  }

  clear(): void {
    this.deletePersistedItems(this.items, PREFIX, 'clear long-term memory')
    this.items.length = 0; this.index.clear(); this.accessDirty.clear(); this.pendingAccessWrites = 0
  }

  consolidate(mergeSimilar = true, similarityThreshold = 0.8): string {
    if (!this.items.length) return 'No long-term memories available.'
    if (mergeSimilar) this.mergeSimilar(similarityThreshold)
    const groups = new Map<string, MemoryItem[]>()
    for (const i of this.items) { const k = i.conversationId ?? i.agentId ?? 'general'; (groups.get(k) ?? (groups.set(k, []), groups.get(k)!)).push(i) }
    const lines = ['Long-term memory summary:']
    for (const [k, items] of groups) {
      lines.push(`\n${k.slice(0, 1).toUpperCase() + k.slice(1)}:`)
      for (const i of items.slice().sort((a, b) => importance(b) - importance(a) || b.timestamp.valueOf() - a.timestamp.valueOf()).slice(0, 5)) {
        lines.push(`  - ${i.content.slice(0, 150)} (importance: ${importance(i).toFixed(1)}, accessed: ${i.accessCount}x)`)
      }
    }
    return lines.join('\n')
  }

  delete(memoryId?: string, filters?: MemoryFilters): number {
    const targets = this.selectTargets(memoryId, filters)
    this.deletePersistedItems(targets, PREFIX, 'delete long-term memory')
    for (const item of targets) { this.remove(item); this.accessDirty.delete(item) }
    return targets.length
  }

  flushAccessState(): void {
    if (!this.accessDirty.size) { this.pendingAccessWrites = 0; return }
    for (const [item, inc] of this.accessDirty) {
      const last = item.lastAccessed?.toISOString()
      if (!last) continue
      const res = this.storage?.updateAccessState?.(PREFIX + item.memoryId, inc, last)
      if (res === 'updated' || res === 'missing') continue
      const key = PREFIX + item.memoryId, cur = this.storage?.load(key)
      if (cur === undefined) continue
      if (!isRecord(cur)) throw new Error(`Failed to persist long-term memory ${item.memoryId}`)
      const count = typeof cur.access_count === 'number' && Number.isInteger(cur.access_count) ? cur.access_count : 0
      if (!this.storage?.save(key, { ...cur, access_count: count + inc, last_accessed: last })) throw new Error(`Failed to persist long-term memory ${item.memoryId}`)
    }
    this.accessDirty.clear(); this.pendingAccessWrites = 0
  }

  mostImportant(limit = 10): MemoryItem[] {
    return this.items.slice().sort((a, b) => importance(b) - importance(a) || b.timestamp.valueOf() - a.timestamp.valueOf()).slice(0, Math.max(0, limit))
  }

  retrieve(memoryId?: string, filters?: MemoryFilters, limit = 10): MemoryItem | MemoryItem[] | undefined {
    if (memoryId) { const i = this.index.get(memoryId); if (i) this.touchAndTrack(i); return i }
    const matches = this.items.filter(i => this.matchesFilters(i, filters)).slice(0, limit)
    for (const i of matches) this.touchAndTrack(i)
    return matches
  }

  save(content: string, metadata: MemoryMetadata = {}, options: MemorySaveOptions = {}): MemoryItem {
    const item = this.buildItem(content, 'long_term', { ...metadata, importance: options.importance ?? 0.5, ...(this.ownerId ? { owner_id: this.ownerId } : {}) }, options)
    this.persist(item)
    try { if (this.maxItems !== undefined && this.items.length >= this.maxItems) this.cleanupOldMemories() }
    catch (error) { this.storage?.delete(PREFIX + item.memoryId); throw error }
    this.append(item); return item
  }

  search(query: string, limit = 10, filters?: MemoryFilters, options: MemorySearchOptions = {}): MemoryItem[] {
    if (options.useSemantic !== false && this.storage?.supportsSemanticSearch()) {
      const matches: MemoryItem[] = []
      for (const r of this.storage.semanticSearch(query, limit * 2)) {
        if (!r.key.startsWith(PREFIX) || !isRecord(r.data)) continue
        const item = this.index.get(MemoryItem.fromRecord(r.data).memoryId)
        if (!item || !this.matchesFilters(item, filters)) continue
        item.relevanceScore = r.similarity; this.touchAndTrack(item); matches.push(item)
        if (matches.length >= limit) break
      }
      return matches
    }
    const q = query.toLowerCase(), qTerms = terms(q), now = Date.now(), matches: MemoryItem[] = []
    for (const item of this.items) {
      if (!this.matchesFilters(item, filters)) continue
      const norm = item.content.toLowerCase()
      const rel = norm.includes(q) ? 1 : qTerms.length === 0 ? 0 : qTerms.filter(t => norm.includes(t)).length / qTerms.length
      item.relevanceScore = rel * 0.5 + Math.max(0, 1 - Math.max(0, (now - item.timestamp.valueOf()) / 86_400_000) / this.retentionDays) * 0.3 + importance(item) * 0.2
      if (item.relevanceScore <= 0) continue
      this.touchAndTrack(item); matches.push(item)
    }
    return matches.sort((a, b) => b.relevanceScore - a.relevanceScore).slice(0, limit)
  }

  update(memoryId: string, updates: MemoryUpdate): boolean {
    const item = this.index.get(memoryId)
    if (!item) return false
    const updated = MemoryItem.fromRecord(item.toRecord())
    this.updateItem(updated, updates)
    if (this.ownerId) updated.metadata = { ...updated.metadata, owner_id: this.ownerId }
    this.persist(updated); this.updateItem(item, updates)
    if (this.ownerId) item.metadata = { ...item.metadata, owner_id: this.ownerId }
    this.accessDirty.delete(item); return true
  }

  private cleanupOldMemories(): void {
    const cutoff = Date.now() - this.retentionDays * 86_400_000, min = Math.max(1, Math.floor(this.items.length * 0.2))
    let targets = this.items.filter(i => i.timestamp.valueOf() < cutoff || (importance(i) < 0.3 && i.accessCount < 2))
    if (targets.length < min) targets = this.items.slice().sort((a, b) => valueScore(a, this.retentionDays) - valueScore(b, this.retentionDays)).slice(0, min)
    const unique = [...new Set(targets)]
    this.deletePersistedItems(unique, PREFIX, 'evict long-term memory')
    for (const item of unique) { this.remove(item); this.accessDirty.delete(item) }
  }

  private mergeSimilar(threshold: number): void {
    const candidates = this.items.slice(), merged = new Map<MemoryItem, MemoryItem>(), removed = new Set<MemoryItem>()
    for (let i = 0; i < candidates.length; i++) {
      const cur = candidates[i]
      if (!cur || removed.has(cur)) continue
      const updated = MemoryItem.fromRecord(cur.toRecord()), src = terms(cur.content)
      for (const other of candidates.slice(i + 1)) {
        if (removed.has(other)) continue
        const ot = terms(other.content), rSet = new Set(ot)
        if ((src.length && ot.length ? src.filter(t => rSet.has(t)).length / Math.max(src.length, ot.length) : 0) < threshold) continue
        updated.content = `${updated.content}\n${other.content}`; updated.metadata = { ...updated.metadata, merged: true }; removed.add(other)
      }
      merged.set(cur, updated)
    }
    if (this.storage) {
      const originals = candidates.map(i => [PREFIX + i.memoryId, i.toRecord()] as const)
      try {
        for (const u of merged.values()) this.persist(u)
        for (const r of removed) if (!this.storage.delete(PREFIX + r.memoryId)) throw new Error(`Failed to merge long-term memory ${r.memoryId}`)
      } catch (error) {
        if (originals.some(([k, rec]) => !this.storage?.save(k, rec))) throw new Error('Failed to roll back long-term memory consolidation', { cause: error })
        throw error
      }
    }
    for (const [cur, u] of merged) { cur.content = u.content; cur.metadata = { ...u.metadata }; this.accessDirty.delete(cur) }
    for (const r of removed) { this.remove(r); this.accessDirty.delete(r) }
  }

  private owns(i: MemoryItem): boolean { return !this.ownerId || i.agentId === this.ownerId || i.userId === this.ownerId || i.metadata.owner_id === this.ownerId }
  private persist(i: MemoryItem): void { if (this.storage && !this.storage.save(PREFIX + i.memoryId, i.toRecord())) throw new Error(`Failed to persist long-term memory ${i.memoryId}`) }
  private touchAndTrack(i: MemoryItem): void {
    i.touch()
    if (!this.storage) return
    this.accessDirty.set(i, (this.accessDirty.get(i) ?? 0) + 1)
    if (++this.pendingAccessWrites >= this.accessFlushThreshold) this.flushAccessState()
  }
}

function importance(i: MemoryItem): number { return typeof i.metadata.importance === 'number' && Number.isFinite(i.metadata.importance) ? i.metadata.importance : 0.5 }
function terms(v: string): string[] { return v.toLowerCase().split(/\s+/).filter(Boolean) }
function valueScore(i: MemoryItem, days: number): number { return importance(i) * 0.3 + i.accessCount / 100 * 0.3 + (1 - Math.max(0, (Date.now() - i.timestamp.valueOf()) / 86_400_000) / days) * 0.4 }
