// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import {
  Memory,
  MemoryItem,
  type MemoryFilters,
  type MemoryMetadata,
  type MemorySaveOptions,
  type MemorySearchOptions,
  type MemoryUpdate,
} from './base.js'
import type { MemoryStorage } from './storage.js'

export interface ShortTermMemoryOptions {
  readonly capacity?: number
  readonly enableEmbeddings?: boolean
  readonly storage?: MemoryStorage
}

const PREFIX = 'stm_'

/** Bounded, recency-ordered working memory tier. */
export class ShortTermMemory extends Memory {
  constructor(options: ShortTermMemoryOptions = {}) {
    const capacity = options.capacity ?? 20
    if (!Number.isInteger(capacity) || capacity < 1) throw new Error('ShortTermMemory capacity must be at least one')
    super(options.storage, capacity, options.enableEmbeddings ?? false)
    const records = this.loadHydratedItems(PREFIX, 'short-term memory')
    for (const item of records.slice(-(this.maxItems ?? records.length))) this.append(item)
  }

  clear(): void {
    this.deletePersistedItems(this.items, PREFIX, 'clear short-term memory')
    this.items.length = 0
    this.index.clear()
  }

  delete(memoryId?: string, filters?: MemoryFilters): number {
    const targets = this.selectTargets(memoryId, filters)
    this.deletePersistedItems(targets, PREFIX, 'delete short-term memory')
    for (const item of targets) this.remove(item)
    return targets.length
  }

  getRecent(count = 5): MemoryItem[] { return this.items.slice(-Math.max(0, count)) }

  retrieve(memoryId?: string, filters?: MemoryFilters, limit = 10): MemoryItem | MemoryItem[] | undefined {
    if (memoryId) { const item = this.index.get(memoryId); item?.touch(); return item }
    const matches = this.items.slice().reverse().filter(i => this.matchesFilters(i, filters)).slice(0, limit)
    for (const item of matches) item.touch()
    return matches
  }

  save(content: string, metadata: MemoryMetadata = {}, options: MemorySaveOptions = {}): MemoryItem {
    const item = this.buildItem(content, 'short_term', { ...metadata }, options)
    const evicted = this.items.length >= (this.maxItems ?? Infinity) ? this.items[0] : undefined
    if (evicted && this.storage && !this.storage.delete(PREFIX + evicted.memoryId)) {
      throw new Error(`Failed to evict short-term memory ${evicted.memoryId}`)
    }
    if (this.storage && !this.storage.save(PREFIX + item.memoryId, item.toRecord())) {
      if (evicted) this.storage.save(PREFIX + evicted.memoryId, evicted.toRecord())
      throw new Error(`Failed to persist short-term memory ${item.memoryId}`)
    }
    if (evicted) this.remove(evicted)
    this.append(item)
    return item
  }

  search(query: string, limit = 10, filters?: MemoryFilters, options: MemorySearchOptions = {}): MemoryItem[] {
    const q = query.toLowerCase()
    const words = q.split(/\s+/).filter(Boolean)
    const min = options.minRelevance ?? 0
    const matches: MemoryItem[] = []
    for (const item of this.items.slice().reverse()) {
      if (!this.matchesFilters(item, filters)) continue
      const text = item.content.toLowerCase()
      const rel = q && text.includes(q) ? 1 : words.length === 0 ? 1 : words.filter(w => text.includes(w)).length / words.length
      if (rel < min) continue
      item.relevanceScore = rel
      item.touch()
      matches.push(item)
      if (matches.length >= limit) break
    }
    return matches.sort((a, b) => b.relevanceScore - a.relevanceScore || b.timestamp.valueOf() - a.timestamp.valueOf())
  }

  summarize(): string {
    if (this.items.length === 0) return 'No recent memories.'
    const groups = new Map<string, MemoryItem[]>()
    for (const item of this.items) {
      const k = item.conversationId ?? 'default'
      const list = groups.get(k) ?? []
      list.push(item); groups.set(k, list)
    }
    const lines = ['Recent activity:']
    for (const [id, items] of groups) {
      if (id !== 'default') lines.push(`\nConversation ${id}:`)
      for (const item of items.slice(-3)) lines.push(`  [${item.agentId ?? 'System'}]: ${item.content.slice(0, 100)}`)
    }
    return lines.join('\n')
  }

  update(memoryId: string, updates: MemoryUpdate): boolean {
    const item = this.index.get(memoryId)
    if (!item) return false
    const updated = MemoryItem.fromRecord(item.toRecord())
    this.updateItem(updated, updates)
    if (this.storage && !this.storage.save(PREFIX + memoryId, updated.toRecord())) {
      throw new Error(`Failed to persist short-term memory ${memoryId}`)
    }
    this.updateItem(item, updates)
    return true
  }
}
