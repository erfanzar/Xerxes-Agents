// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'

import { scanContextContent } from '../security/promptScanner.js'
import type { MemoryItem, MemoryMetadata, MemorySearchOptions } from './base.js'
import { ContextualMemory, type ContextualSaveOptions } from './contextualMemory.js'
import { EntityMemory, type EntitySaveOptions } from './entityMemory.js'
import { isRecord } from './shared.js'
import { NamespacedStorage, type MemoryStorage } from './storage.js'

const LEGACY_PREFS_KEY = '_user_preferences'
const PREFS_SUFFIX = 'user_preferences'

export type UserPreferences = Record<string, unknown>
export interface UserMemorySaveOptions extends ContextualSaveOptions, EntitySaveOptions {}
export interface UserMemoryStatistics {
  readonly entitiesKnown: number
  readonly longTermMemories?: number
  readonly preferences: UserPreferences
  readonly relationships?: number
  readonly shortTermMemories?: number
  readonly totalMemories: number
  readonly userId: string
}

/** User-scoped facade joining contextual recall, entity recall, and persisted preferences. */
export class UserMemory {
  readonly userEntities = new Map<string, EntityMemory>()
  readonly userMemories = new Map<string, ContextualMemory>()
  readonly userPreferences = new Map<string, UserPreferences>()

  constructor(readonly storage?: MemoryStorage) { this.loadUsers() }

  clearUserMemory(userId: string): void {
    this.userMemories.get(userId)?.clear(); this.userMemories.delete(userId)
    this.userEntities.get(userId)?.clear(); this.userEntities.delete(userId)
    if (!this.userPreferences.delete(userId)) return
    this.storage?.delete(prefKey(userId))
    if (this.storage?.exists(LEGACY_PREFS_KEY)) {
      const stored = this.storage.load(LEGACY_PREFS_KEY)
      if (isRecord(stored) && userId in stored) {
        const remaining = { ...stored }; delete remaining[userId]
        this.storage.save(LEGACY_PREFS_KEY, remaining)
      }
    }
  }

  getOrCreateUserMemory(userId: string): ContextualMemory {
    const existing = this.userMemories.get(userId)
    if (existing) return existing
    const storage = this.storage ? new NamespacedStorage(this.storage, userNamespace(userId)) : undefined
    const memory = new ContextualMemory({ ...(storage ? { longTermStorage: storage, shortTermStorage: storage } : {}) })
    const entity = new EntityMemory({ ...(storage ? { storage } : {}) })
    this.userMemories.set(userId, memory)
    this.userEntities.set(userId, entity)
    if (!this.userPreferences.has(userId)) this.userPreferences.set(userId, defaultPreferences())
    this.saveUserPreferences(userId)
    return memory
  }

  getUserContext(userId: string): string {
    const memory = this.getOrCreateUserMemory(userId)
    const entity = this.userEntities.get(userId)
    const parts: string[] = []
    const prefs = this.getUserPreferences(userId)
    if (Object.keys(prefs).length > 0) parts.push(`User preferences: ${scanContextContent(JSON.stringify(prefs), `user preferences for ${userId}`)}`)
    parts.push(memory.getContextSummary())
    if (entity && Object.keys(entity.entities).length > 0) {
      parts.push(`Known entities: ${scanContextContent(Object.keys(entity.entities).slice(0, 10).join(', '), `known entities for ${userId}`)}`)
    }
    return parts.join('\n\n')
  }

  getUserPreferences(userId: string): UserPreferences { return { ...(this.userPreferences.get(userId) ?? defaultPreferences()) } }

  getUserStatistics(userId: string): UserMemoryStatistics {
    const memory = this.userMemories.get(userId), entity = this.userEntities.get(userId)
    const entityStats = entity
      ? { entitiesKnown: Object.keys(entity.entities).length, relationships: Object.values(entity.relationships).reduce((n, p) => n + p.length, 0) }
      : {}
    return {
      userId, totalMemories: memory ? memory.shortTerm.size + memory.longTerm.size : 0, entitiesKnown: 0,
      preferences: this.getUserPreferences(userId),
      ...(memory ? { shortTermMemories: memory.shortTerm.size, longTermMemories: memory.longTerm.size } : {}),
      ...entityStats,
    }
  }

  saveMemory(userId: string, content: string, metadata: MemoryMetadata = {}, options: UserMemorySaveOptions = {}): MemoryItem {
    const memory = this.getOrCreateUserMemory(userId)
    const scopedMeta = { ...metadata, user_id: userId }, scopedOpts: UserMemorySaveOptions = { ...options, userId }
    const item = memory.save(content, scopedMeta, scopedOpts)
    this.userEntities.get(userId)?.save(content, scopedMeta, scopedOpts)
    return item
  }

  searchUserMemory(userId: string, query: string, limit = 10, options: MemorySearchOptions = {}): MemoryItem[] {
    return this.getOrCreateUserMemory(userId).search(query, limit, undefined, options)
  }

  updateUserPreferences(userId: string, preferences: Readonly<UserPreferences>): void {
    this.userPreferences.set(userId, { ...(this.userPreferences.get(userId) ?? defaultPreferences()), ...preferences })
    this.saveUserPreferences(userId)
  }

  private loadUsers(): void {
    if (!this.storage) return
    for (const key of this.storage.listKeys(PREFS_SUFFIX)) {
      if (!key.endsWith(`_${PREFS_SUFFIX}`)) continue
      const stored = this.storage.load(key)
      if (isPrefRecord(stored)) this.userPreferences.set(stored.user_id, { ...stored.preferences })
    }
    if (!this.storage.exists(LEGACY_PREFS_KEY)) return
    const legacy = this.storage.load(LEGACY_PREFS_KEY)
    if (!isRecord(legacy)) return
    let migrated = false
    const remaining: Record<string, unknown> = {}
    for (const [userId, prefs] of Object.entries(legacy)) {
      const key = prefKey(userId)
      if (isRecord(prefs) && !this.storage.exists(key)) {
        this.userPreferences.set(userId, { ...prefs })
        this.storage.save(key, { user_id: userId, preferences: { ...prefs } })
        migrated = true
      } else if (isRecord(prefs)) migrated = true
      else remaining[userId] = prefs
    }
    if (migrated) this.storage.save(LEGACY_PREFS_KEY, remaining)
  }

  private saveUserPreferences(userId: string): void {
    if (!this.storage) return
    const stored = this.storage.load(prefKey(userId))
    const merged: UserPreferences = { ...(isPrefRecord(stored) ? stored.preferences : {}), ...(this.userPreferences.get(userId) ?? {}) }
    this.storage.save(prefKey(userId), { user_id: userId, preferences: merged })
  }
}

function defaultPreferences(): UserPreferences {
  return { response_style: 'balanced', verbosity: 'normal', technical_level: 'intermediate', language: 'en', timezone: 'UTC', memory_enabled: true, max_context_items: 10 }
}
function userNamespace(userId: string): string { return `user_${createHash('sha256').update(userId, 'utf8').digest('hex').slice(0, 16)}_` }
function prefKey(userId: string): string { return `${userNamespace(userId)}${PREFS_SUFFIX}` }
function isPrefRecord(v: unknown): v is { readonly preferences: UserPreferences; readonly user_id: string } {
  return isRecord(v) && typeof v.user_id === 'string' && v.user_id.length > 0 && isRecord(v.preferences)
}
