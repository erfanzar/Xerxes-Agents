// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Memory, MemoryItem, type MemoryFilters, type MemoryMetadata, type MemorySaveOptions, type MemorySearchOptions, type MemoryUpdate } from './base.js'
import type { MemoryStorage } from './storage.js'

const COMMON_WORDS = new Set(['The', 'This', 'That', 'These', 'Those'])
const ENTITY_PHRASE = /\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b/g
const QUOTED_ENTITY = /"([^"]*)"/g
const PREFIX = 'entity_'
const REL_PATTERNS: ReadonlyArray<readonly [RegExp, string]> = [
  [/(\w+)\s+is\s+(?:a|an|the)?\s*(\w+)\s+of\s+(\w+)/gi, 'relation_of'],
  [/(\w+)\s+works\s+(?:at|for|with)\s+(\w+)/gi, 'works_with'],
  [/(\w+)\s+knows\s+(\w+)/gi, 'knows'],
  [/(\w+)\s+created\s+(\w+)/gi, 'created'],
]

export interface EntityMemoryOptions { readonly enableEmbeddings?: boolean; readonly maxItems?: number; readonly storage?: MemoryStorage }
export interface EntitySaveOptions extends MemorySaveOptions { readonly entities?: readonly string[] }
export interface EntitySearchOptions extends MemorySearchOptions { readonly entityFilter?: readonly string[] }
export interface EntityRecord { readonly contexts: string[]; readonly firstSeen: Date; frequency: number; lastSeen: Date }
export interface EntityRelationship { readonly relation: string; readonly target: string }
export interface EntityInfo { readonly contexts?: readonly string[]; readonly firstSeen?: Date; readonly frequency?: number; readonly lastSeen?: Date; readonly mentions: readonly string[]; readonly relationships: readonly EntityRelationship[] }

/** Memory tier indexed by lightweight named-entity and relationship heuristics. */
export class EntityMemory extends Memory {
  readonly entities: Record<string, EntityRecord> = {}
  readonly entityMentions: Record<string, string[]> = {}
  readonly relationships: Record<string, Array<readonly [string, string]>> = {}

  constructor(options: EntityMemoryOptions = {}) {
    super(options.storage, options.maxItems ?? 5_000, options.enableEmbeddings ?? false)
    const records = this.loadHydratedItems(PREFIX, 'entity memory')
    const overflow = this.maxItems === undefined ? 0 : Math.max(0, records.length - this.maxItems)
    for (const item of records.slice(overflow)) this.append(item)
    for (const item of records.slice(0, overflow)) {
      try { if (!this.storage?.delete(PREFIX + item.memoryId)) console.warn(`Could not prune evicted entity memory ${item.memoryId}`) }
      catch (e) { console.warn(`Could not prune evicted entity memory ${item.memoryId}:`, e) }
    }
    this.rebuildGraph()
  }

  clear(): void {
    const retained = this.items.slice()
    this.items.length = 0; this.index.clear(); this.rebuildGraph()
    try { this.persistSnapshots(); this.deletePersistedItems(retained, PREFIX, 'clear entity memory') } catch (error) {
      for (const item of retained) this.append(item)
      this.rebuildGraph(); try { this.persistSnapshots() } catch { /* ignore */ }
      throw error
    }
  }

  delete(memoryId?: string, _filters?: MemoryFilters): number {
    const item = memoryId ? this.index.get(memoryId) : undefined
    if (!item) return 0
    const pos = this.items.indexOf(item)
    this.remove(item); this.rebuildGraph()
    try { this.persistSnapshots(); this.deletePersistedItems([item], PREFIX, 'delete entity memory') } catch (error) {
      this.items.splice(pos, 0, item); this.index.set(item.memoryId, item); this.rebuildGraph()
      try { this.persistSnapshots() } catch { /* ignore */ }
      throw error
    }
    return 1
  }

  extractEntities(text: string): string[] {
    const found = new Set<string>()
    for (const m of text.matchAll(ENTITY_PHRASE)) if (m[0] && !COMMON_WORDS.has(m[0])) found.add(m[0])
    for (const m of text.matchAll(QUOTED_ENTITY)) if (m[1] && !COMMON_WORDS.has(m[1])) found.add(m[1])
    return [...found]
  }

  extractRelationships(text: string, entities: readonly string[]): Array<readonly [string, string, string]> {
    const known = new Set(entities), out: Array<readonly [string, string, string]> = []
    for (const [pat, rel] of REL_PATTERNS) {
      pat.lastIndex = 0
      for (const m of text.matchAll(pat)) if (m[1] && m.at(-1) && known.has(m[1]) && known.has(m.at(-1)!)) out.push([m[1], rel, m.at(-1)!])
    }
    return out
  }

  getEntityInfo(entity: string): EntityInfo {
    const rec = this.entities[entity], relationships: EntityRelationship[] = []
    for (const [rel, pairs] of Object.entries(this.relationships)) {
      for (const [s, t] of pairs) {
        if (s === entity) relationships.push({ relation: rel, target: t })
        else if (t === entity) relationships.push({ relation: `inverse_${rel}`, target: s })
      }
    }
    return {
      ...(rec ? { contexts: [...rec.contexts], firstSeen: rec.firstSeen, frequency: rec.frequency, lastSeen: rec.lastSeen } : {}),
      mentions: [...(this.entityMentions[entity] ?? [])], relationships,
    }
  }

  getRelatedEntities(entity: string, maxDepth = 2): Set<string> {
    const related = new Set<string>(), explored = new Set<string>(), queue: Array<readonly [string, number]> = [[entity, 0]]
    while (queue.length > 0) {
      const [cur, depth] = queue.shift()!
      if (explored.has(cur) || depth > maxDepth) continue
      explored.add(cur)
      for (const pairs of Object.values(this.relationships)) {
        for (const [s, t] of pairs) {
          const next = s === cur ? t : t === cur ? s : undefined
          if (next) { related.add(next); if (depth < maxDepth) queue.push([next, depth + 1]) }
        }
      }
    }
    related.delete(entity); return related
  }

  retrieve(memoryId?: string, filters?: MemoryFilters, limit = 10): MemoryItem | MemoryItem[] | undefined {
    return memoryId ? this.index.get(memoryId) : this.items.filter(i => this.matchesFilters(i, filters)).slice(0, limit)
  }

  save(content: string, metadata: MemoryMetadata = {}, options: EntitySaveOptions = {}): MemoryItem {
    const entities = options.entities?.length ? [...options.entities] : this.extractEntities(content)
    const item = this.buildItem(content, 'entity', { ...metadata, entities }, options), evicted: MemoryItem[] = []
    while (this.maxItems !== undefined && this.items.length >= this.maxItems) { const o = this.items[0]; if (!o) break; evicted.push(o); this.remove(o) }
    this.append(item); this.rebuildGraph()
    try { this.persist(item); for (const r of evicted) this.storage?.delete(PREFIX + r.memoryId); return item } catch (error) {
      this.remove(item); for (const r of evicted.reverse()) { this.items.unshift(r); this.index.set(r.memoryId, r) }
      this.rebuildGraph(); this.storage?.delete(PREFIX + item.memoryId); throw error
    }
  }

  search(query: string, limit = 10, filters?: MemoryFilters, options: EntitySearchOptions = {}): MemoryItem[] {
    const target = new Set(options.entityFilter?.length ? options.entityFilter : this.extractEntities(query)), qLower = query.toLowerCase(), matches: MemoryItem[] = []
    for (const item of this.items) {
      if (!this.matchesFilters(item, filters)) continue
      const overlap = entityNames(item).filter(e => target.has(e)).length
      if (target.size > 0 && overlap === 0) continue
      item.relevanceScore = target.size > 0 ? overlap / target.size : item.content.toLowerCase().includes(qLower) ? 1 : 0.5
      matches.push(item)
    }
    return matches.sort((a, b) => b.relevanceScore - a.relevanceScore).slice(0, limit)
  }

  update(memoryId: string, updates: MemoryUpdate): boolean {
    const item = this.index.get(memoryId)
    if (!item) return false
    const orig = MemoryItem.fromRecord(item.toRecord())
    const applied = updates.content === undefined ? updates : { ...updates, metadata: { ...item.metadata, ...(updates.metadata ?? {}), entities: this.extractEntities(updates.content) } }
    this.updateItem(item, applied); this.rebuildGraph()
    try { this.persist(item); return true } catch (error) {
      Object.assign(item, orig, { metadata: { ...orig.metadata }, embedding: orig.embedding ? [...orig.embedding] : undefined })
      this.rebuildGraph(); this.storage?.save(PREFIX + memoryId, orig.toRecord()); throw error
    }
  }

  private rebuildGraph(): void {
    for (const map of [this.entities, this.relationships, this.entityMentions]) for (const k of Object.keys(map)) delete map[k]
    for (const item of this.items) {
      const names = entityNames(item)
      for (const e of names) {
        const cur = this.entities[e]
        if (cur) { cur.frequency++; cur.lastSeen = item.timestamp; cur.contexts.push(item.content.slice(0, 100)); if (cur.contexts.length > 20) cur.contexts.splice(0, cur.contexts.length - 20) }
        else this.entities[e] = { firstSeen: item.timestamp, frequency: 1, lastSeen: item.timestamp, contexts: [item.content.slice(0, 100)] }
        ;(this.entityMentions[e] ??= []).push(item.memoryId)
      }
      for (const [s, rel, t] of this.extractRelationships(item.content, names)) (this.relationships[rel] ??= []).push([s, t])
    }
  }

  private persist(item: MemoryItem): void {
    if (!this.storage) return
    if (!this.storage.save(PREFIX + item.memoryId, item.toRecord())) throw new Error(`Failed to persist entity memory ${item.memoryId}`)
    this.persistSnapshots()
  }

  private persistSnapshots(): void {
    if (!this.storage) return
    if (!this.storage.save('_entity_entities', this.entities) || !this.storage.save('_entity_relationships', this.relationships) || !this.storage.save('_entity_mentions', this.entityMentions)) {
      throw new Error('Failed to persist entity memory snapshots')
    }
  }
}

function entityNames(i: MemoryItem): string[] { return Array.isArray(i.metadata.entities) ? i.metadata.entities.filter((e): e is string => typeof e === 'string') : [] }
