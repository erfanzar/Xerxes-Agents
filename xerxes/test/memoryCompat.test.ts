// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { existsSync } from 'node:fs'
import { join } from 'node:path'

import { MemoryCompatibilityError, MemoryEntry, MemoryStore, MemoryStoreConfigurationError, MemoryType, SimpleStorage } from '../src/memory/index.js'
import { withTempDir } from './support/tempWorkspace.js'

const persist = (path: string, opts: Record<string, unknown> = {}) =>
  new MemoryStore({ persistence: { path, writeEnabled: true }, ...opts })

test('MemoryEntry mirrors typed context, tags, and importance into its core item metadata', () => {
  const timestamp = new Date('2026-07-13T10:00:00.000Z')
  const entry = new MemoryEntry({
    agentId: 'planner', content: 'Preserve JSON-RPC protocol compatibility.', context: { subsystem: 'daemon' },
    importanceScore: 0.8, memoryType: MemoryType.SEMANTIC, metadata: { confidence: 0.95 }, tags: ['protocol', 'durable'], timestamp,
  })
  entry.context.phase = 'rewrite'
  entry.tags.push('bun')
  entry.touch(timestamp)
  expect(entry.toMemoryItem().metadata).toEqual({ confidence: 0.95, context: { subsystem: 'daemon', phase: 'rewrite' }, importance: 0.8, tags: ['protocol', 'durable', 'bun'] })
  expect(entry.toRecord()).toMatchObject({
    agent_id: 'planner', content: 'Preserve JSON-RPC protocol compatibility.', context: { subsystem: 'daemon', phase: 'rewrite' },
    importance_score: 0.8, memory_type: MemoryType.SEMANTIC, tags: ['protocol', 'durable', 'bun'], timestamp: timestamp.toISOString(),
  })
  expect(entry.accessCount).toBe(1)
  expect(() => { entry.importanceScore = 2 }).toThrow(MemoryCompatibilityError)
})

test('MemoryStore indexes buckets while retaining the current tier as the storage authority', () => {
  const store = new MemoryStore({ maxLongTerm: 4, maxShortTerm: 2, maxWorking: 1 })
  const first = store.addMemory({ agentId: 'agent-a', content: 'First scratch entry', importanceScore: 0.2, memoryType: MemoryType.SHORT_TERM, timestamp: new Date('2026-07-13T08:00:00.000Z') })
  store.addMemory({ agentId: 'agent-a', content: 'Second scratch entry', importanceScore: 0.4, memoryType: MemoryType.SHORT_TERM, timestamp: new Date('2026-07-13T09:00:00.000Z') })
  const promoted = store.addMemory({ agentId: 'agent-a', content: 'High-priority protocol invariant', importanceScore: 0.9, memoryType: MemoryType.SHORT_TERM, tags: ['protocol', 'urgent'], timestamp: new Date('2026-07-13T10:00:00.000Z') })
  const semantic = store.addMemory({ agentId: 'agent-b', content: 'Semantic API fact', importanceScore: 0.7, memoryType: MemoryType.SEMANTIC, tags: ['protocol'], timestamp: new Date('2026-07-13T11:00:00.000Z') })
  store.addMemory({ agentId: 'agent-a', content: 'old working state', memoryType: MemoryType.WORKING })
  const working = store.addMemory({ agentId: 'agent-a', content: 'current working state', memoryType: MemoryType.WORKING })

  expect(store.memories[MemoryType.SHORT_TERM].map(e => e.content)).toEqual(['Second scratch entry', 'High-priority protocol invariant'])
  expect(store.shortTerm.retrieve(first.memoryId)).toBeUndefined()
  expect(store.shortTerm.retrieve(promoted.memoryId)).toBe(promoted.toMemoryItem())
  expect(store.longTerm.retrieve(semantic.memoryId)).toBe(semantic.toMemoryItem())
  expect(store.memories[MemoryType.WORKING]).toEqual([working])
  expect(store.retrieveMemories({ agentId: 'agent-a', tags: ['urgent'] })).toEqual([promoted])

  const summary = store.consolidateMemories({ agentId: 'agent-a', threshold: 0.8 })
  expect(store.memories[MemoryType.SHORT_TERM]).not.toContain(promoted)
  expect(store.memories[MemoryType.LONG_TERM].some(e => e.content === promoted.content)).toBe(true)
  expect(store.longTerm.search('protocol invariant').some(i => i.content === promoted.content)).toBe(true)
  expect(summary).toContain('Important facts:')
  expect(store.retrieveRecent({ minutesAgo: 90, now: new Date('2026-07-13T11:20:00.000Z') })).toContain(semantic)

  store.clearMemories({ agentId: 'agent-b' })
  expect(store.retrieveMemories({ memoryType: MemoryType.SEMANTIC })).toEqual([])
  expect(store.getStatistics()).toMatchObject({ cacheHitRate: 0, totalMemories: 3 })
})

test('MemoryStore writes SQLite only after explicit persistence opt-in and restores durable categories', () => withTempDir(dir => {
  const path = join(dir, 'compat-memory.db')
  const disabled = new MemoryStore({ persistence: { path, writeEnabled: false } })
  disabled.addMemory({ agentId: 'agent', content: 'must remain in memory', memoryType: MemoryType.LONG_TERM })
  disabled.close()
  expect(existsSync(path)).toBe(false)

  const enabled = persist(path)
  const durable = enabled.addMemory({ agentId: 'agent', content: 'Persist the semantic compatibility contract.', context: { release: 'typescript' }, importanceScore: 0.9, memoryType: MemoryType.SEMANTIC, tags: ['durable'] })
  enabled.close()
  expect(existsSync(path)).toBe(true)

  const restored = persist(path)
  try {
    expect(restored.persistenceEnabled).toBe(true)
    const rows = restored.retrieveMemories({ memoryType: MemoryType.SEMANTIC })
    expect(rows).toHaveLength(1)
    expect(rows.at(0)?.memoryId).toBe(durable.memoryId)
    expect(rows.at(0)?.context).toEqual({ release: 'typescript' })
  } finally { restored.close() }
}, 'xerxes-memory-compat-'))

test('MemoryStore rejects ambiguous storage and persistence configuration', () => {
  expect(() => new MemoryStore({ persistence: { path: '/tmp/xerxes-memory.db', writeEnabled: true }, storage: new SimpleStorage() }))
    .toThrow(MemoryStoreConfigurationError)
})

test('MemoryStore hydration restores entries without re-persisting them', () => {
  class CountingStorage extends SimpleStorage {
    saves = 0
    override save(key: string, data: unknown): boolean { this.saves += 1; return super.save(key, data) }
  }
  const storage = new CountingStorage()
  new MemoryStore({ storage }).addMemory({ agentId: 'agent', content: 'Durable boot entry', importanceScore: 0.9, memoryType: MemoryType.LONG_TERM })
  expect(storage.saves).toBeGreaterThan(0)
  storage.saves = 0
  expect(new MemoryStore({ storage }).retrieveMemories({ memoryType: MemoryType.LONG_TERM })).toHaveLength(1)
  expect(storage.saves).toBe(0)
})

test('MemoryStore sqlite persistence restores short-term-tier entries into a fresh instance', () => withTempDir(dir => {
  const path = join(dir, 'memory.db')
  const first = persist(path)
  for (let i = 0; i < 5; i++) first.addMemory({ agentId: 'runner', content: `Scratch observation ${i}`, importanceScore: 0.3, memoryType: MemoryType.SHORT_TERM, timestamp: new Date(Date.UTC(2026, 6, 13, 8, i)) })
  first.addMemory({ agentId: 'runner', content: 'Semantic API invariant', importanceScore: 0.9, memoryType: MemoryType.SEMANTIC, timestamp: new Date(Date.UTC(2026, 6, 13, 9, 0)) })
  expect(first.size).toBe(6)
  first.close()

  const second = persist(path)
  try {
    expect(second.size).toBe(6)
    expect(second.memories[MemoryType.SHORT_TERM].map(e => e.content)).toEqual(Array.from({ length: 5 }, (_, i) => `Scratch observation ${i}`))
    expect(second.memories[MemoryType.SEMANTIC].map(e => e.content)).toEqual(['Semantic API invariant'])
    expect(second.retrieveMemories({ agentId: 'runner', limit: 10 }).map(e => e.content)).toContain('Semantic API invariant')
  } finally { second.close() }
}, 'xerxes-memory-compat-durable-'))

test('boot hydration bounds memory without destroying durable rows', () => withTempDir(dir => {
  const path = join(dir, 'memory.db')
  const seeder = persist(path, { maxShortTerm: 6 })
  for (let i = 0; i < 6; i++) seeder.addMemory({ agentId: 'runner', content: `Durable scratch ${i}`, importanceScore: 0.4, memoryType: MemoryType.SHORT_TERM, timestamp: new Date(Date.UTC(2026, 7, 24, 10, i)) })
  seeder.close()

  const bounded = persist(path, { maxShortTerm: 3 })
  expect(bounded.memories[MemoryType.SHORT_TERM].map(e => e.content)).toEqual(['Durable scratch 3', 'Durable scratch 4', 'Durable scratch 5'])
  bounded.close()

  const verifier = persist(path)
  expect(verifier.size).toBe(6)
  verifier.close()
}, 'xerxes-memory-compat-bootbound-'))

test('boot hydration restore order is deterministic for identical timestamps', () => withTempDir(dir => {
  const path = join(dir, 'memory.db')
  const sameTs = new Date(Date.UTC(2026, 7, 24, 11, 0))
  const seeder = persist(path)
  for (const content of ['alpha', 'beta', 'gamma', 'delta']) seeder.addMemory({ agentId: 'runner', content, importanceScore: 0.5, memoryType: MemoryType.SHORT_TERM, timestamp: sameTs })
  seeder.close()

  const boots = [0, 1].map(() => {
    const s = persist(path)
    try { return s.memories[MemoryType.SHORT_TERM].map(e => ({ content: e.content, id: e.memoryId })) } finally { s.close() }
  })
  expect(boots[1]).toEqual(boots[0])
  const firstBoot = boots[0]!
  const ids = firstBoot.map(e => e.id)
  expect([...ids].sort((l, r) => l.localeCompare(r))).toEqual(ids)
  expect(firstBoot.map(e => e.content).sort()).toEqual(['alpha', 'beta', 'delta', 'gamma'])
}, 'xerxes-memory-compat-order-'))

test('explicit runtime eviction still trims durable rows after a non-destructive boot', () => {
  const storage = new SimpleStorage(), store = new MemoryStore({ maxShortTerm: 2, storage })
  for (let i = 0; i < 4; i++) store.addMemory({ agentId: 'runner', content: `Runtime eviction ${i}`, importanceScore: 0.3, memoryType: MemoryType.SHORT_TERM, timestamp: new Date(Date.UTC(2026, 7, 24, 12, i)) })
  expect(store.memories[MemoryType.SHORT_TERM]).toHaveLength(2)
  expect(storage.listKeys().filter(k => k.startsWith('stm_'))).toHaveLength(2)
})
