// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { scanContextContent } from '../security/promptScanner.js'
import {
  Memory,
  type MemoryFilters,
  type MemoryItem,
  type MemoryMetadata,
  type MemorySaveOptions,
  type MemorySearchOptions,
  type MemoryUpdate,
} from './base.js'
import { buildMemoryContextBlock } from './contextFencing.js'
import { LongTermMemory, type LongTermMemoryOptions } from './longTermMemory.js'
import { isRecord } from './shared.js'
import { ShortTermMemory } from './shortTermMemory.js'
import type { MemoryStorage } from './storage.js'

export interface ContextFrame { readonly data: Readonly<Record<string, unknown>>; readonly timestamp: Date; readonly type: string }
export interface ContextualSaveOptions extends MemorySaveOptions { readonly toLongTerm?: boolean }
export interface ContextualMemoryOptions {
  readonly contextCapacity?: number
  readonly importanceThreshold?: number
  readonly longTerm?: LongTermMemory
  readonly longTermOptions?: LongTermMemoryOptions
  readonly longTermStorage?: MemoryStorage
  readonly promotionThreshold?: number
  readonly shortTermCapacity?: number
  readonly shortTermStorage?: MemoryStorage
}

/** Composite short/long-term store with context-aware reranking and promotion. */
export class ContextualMemory extends Memory {
  readonly contextStack: ContextFrame[] = []
  readonly contextCapacity: number
  readonly importanceThreshold: number
  readonly longTerm: LongTermMemory
  readonly promotionThreshold: number
  readonly shortTerm: ShortTermMemory

  constructor(options: ContextualMemoryOptions = {}) {
    super()
    this.shortTerm = new ShortTermMemory({
      capacity: options.shortTermCapacity ?? 20,
      ...(options.shortTermStorage ? { storage: options.shortTermStorage } : {}),
    })
    this.longTerm = options.longTerm ?? new LongTermMemory({
      ...(options.longTermOptions ?? {}),
      ...(options.longTermStorage ? { storage: options.longTermStorage } : {}),
    })
    this.promotionThreshold = options.promotionThreshold ?? 3
    this.importanceThreshold = options.importanceThreshold ?? 0.7
    this.contextCapacity = typeof options.contextCapacity === 'number' && Number.isInteger(options.contextCapacity) && options.contextCapacity >= 1
      ? options.contextCapacity : 100
  }

  clear(): void { this.shortTerm.clear(); this.longTerm.clear(); this.contextStack.length = 0 }
  delete(memoryId?: string, filters?: MemoryFilters): number { return this.shortTerm.delete(memoryId, filters) + this.longTerm.delete(memoryId, filters) }
  getCurrentContext(): ContextFrame | undefined { return this.contextStack.at(-1) }
  popContext(): ContextFrame | undefined { return this.contextStack.pop() }
  update(memoryId: string, updates: MemoryUpdate): boolean { return this.shortTerm.update(memoryId, updates) || this.longTerm.update(memoryId, updates) }

  pushContext(type: string, data: Readonly<Record<string, unknown>>): void {
    this.contextStack.push({ type, data: { ...data }, timestamp: new Date() })
    if (this.contextStack.length > this.contextCapacity) this.contextStack.splice(0, this.contextStack.length - this.contextCapacity)
  }

  getContextSummary(): string {
    const lines: string[] = []
    if (this.contextStack.length > 0) {
      lines.push('Current context:', ...this.contextStack.slice(-3).map(c => `  - ${c.type}: ${JSON.stringify(c.data).slice(0, 100)}`))
    }
    const recent = this.shortTerm.getRecent(5)
    if (recent.length > 0) lines.push('\nRecent activity:', ...recent.map(i => `  - ${i.content.slice(0, 100)}`))
    const important = this.longTerm.mostImportant(20).filter(i => importance(i) >= 0.8).slice(0, 3)
    if (important.length > 0) lines.push('\nImportant memories:', ...important.map(i => `  - ${i.content.slice(0, 100)}`))
    return lines.length === 0 ? 'No context available.' : buildMemoryContextBlock(scanContextContent(lines.join('\n'), 'contextual memory summary'))
  }

  retrieve(memoryId?: string, filters?: MemoryFilters, limit = 10): MemoryItem | MemoryItem[] | undefined {
    if (memoryId) {
      const hit = this.shortTerm.retrieve(memoryId)
      if (hit && !Array.isArray(hit)) { this.checkPromotion(hit); return hit }
      return this.longTerm.retrieve(memoryId)
    }
    const st = this.shortTerm.retrieve(undefined, filters, limit)
    const results = Array.isArray(st) ? [...st] : st ? [st] : []
    const lt = this.longTerm.retrieve(undefined, filters, Math.max(0, limit - results.length))
    if (Array.isArray(lt)) results.push(...lt)
    else if (lt) results.push(lt)
    return results.slice(0, limit)
  }

  save(content: string, metadata: MemoryMetadata = {}, options: ContextualSaveOptions = {}): MemoryItem {
    const cur = this.getCurrentContext()
    const meta = cur ? { ...metadata, context: { type: cur.type, data: cur.data, timestamp: cur.timestamp.toISOString() } } : { ...metadata }
    const imp = options.importance ?? 0.5
    if (options.toLongTerm || imp >= this.importanceThreshold) return this.longTerm.save(content, meta, options)
    const item = this.shortTerm.save(content, meta, options)
    item.metadata.importance = imp
    this.checkPromotion(item)
    return item
  }

  search(query: string, limit = 10, filters?: MemoryFilters, options: MemorySearchOptions = {}): MemoryItem[] {
    const st = this.shortTerm.search(query, limit, filters, options)
    for (const i of st) i.metadata.source = 'short_term'
    const lt = this.longTerm.search(query, limit, filters, options)
    for (const i of lt) i.metadata.source = 'long_term'
    const merged = [...st, ...lt]
    const cur = this.getCurrentContext()
    if (cur) {
      const curText = JSON.stringify(cur.data)
      for (const item of merged) {
        const ctx = item.metadata.context
        if (!isRecord(ctx) || typeof ctx.type !== 'string') continue
        let match = ctx.type === cur.type ? 0.5 : 0
        const shared = sharedWords(JSON.stringify(ctx.data), curText)
        if (shared > 0) match += 0.5 * shared
        item.relevanceScore = item.relevanceScore * 0.7 + match * 0.3
      }
    }
    return merged.sort((a, b) => b.relevanceScore - a.relevanceScore).slice(0, limit)
  }

  private checkPromotion(item: MemoryItem): void {
    if (item.accessCount < this.promotionThreshold || item.metadata.promoted === true) return
    this.longTerm.save(item.content, item.metadata, {
      ...(item.agentId ? { agentId: item.agentId } : {}), ...(item.taskId ? { taskId: item.taskId } : {}),
      ...(item.userId ? { userId: item.userId } : {}), ...(item.conversationId ? { conversationId: item.conversationId } : {}),
      importance: importance(item) || 0.6,
    })
    item.metadata.promoted = true
  }
}

function importance(item: MemoryItem): number { return typeof item.metadata.importance === 'number' ? item.metadata.importance : 0.5 }
function sharedWords(left: string, right: string): number {
  const l = new Set(left.toLowerCase().split(/\s+/).filter(Boolean)), r = new Set(right.toLowerCase().split(/\s+/).filter(Boolean))
  let overlap = 0
  for (const w of l) if (r.has(w)) overlap++
  return overlap / Math.max(l.size, r.size, 1)
}
