// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { LEGACY_MEMORY_TYPES, MemoryEntry, MemoryStore, MemoryType } from '../src/memory/index.js'

test('memory-entry parity preserves typed fields, serialization, and mutable embeddings', () => {
  const timestamp = new Date('2026-07-13T10:00:00.000Z')
  const entry = new MemoryEntry({ agentId: 'test-agent', content: 'Test memory', context: { key: 'value' }, importanceScore: 0.8, memoryType: MemoryType.SHORT_TERM, tags: ['test', 'memory'], timestamp })
  expect(entry).toMatchObject({ content: 'Test memory', memoryType: MemoryType.SHORT_TERM, agentId: 'test-agent', context: { key: 'value' }, importanceScore: 0.8, tags: ['test', 'memory'], accessCount: 0 })
  expect(entry.lastAccessed).toBeUndefined()
  expect(entry.toRecord()).toMatchObject({ agent_id: 'test-agent', content: 'Test memory', context: { key: 'value' }, importance_score: 0.8, memory_type: MemoryType.SHORT_TERM, tags: ['test', 'memory'], timestamp: timestamp.toISOString() })
  entry.embedding = Array.from({ length: 768 }, (_, i) => i / 768)
  expect(entry.embedding).toHaveLength(768)
})

test('memory-store parity initializes every bucket, enforces bounded categories, and retains typed records', () => {
  const store = new MemoryStore({ maxShortTerm: 2, maxWorking: 1 })
  expect(store.maxShortTerm).toBe(2)
  expect(store.maxWorking).toBe(1)
  expect(Object.keys(store.memories).sort()).toEqual([...LEGACY_MEMORY_TYPES].sort())
  expect(LEGACY_MEMORY_TYPES.every(t => store.memories[t].length === 0)).toBeTrue()
  for (const n of [1, 2, 3]) store.addMemory({ agentId: 'agent', content: `Memory ${n}`, importanceScore: 0.5, memoryType: MemoryType.SHORT_TERM })
  for (const n of [1, 2]) store.addMemory({ agentId: 'agent', content: `Working ${n}`, memoryType: MemoryType.WORKING })
  expect(store.memories[MemoryType.SHORT_TERM].map(e => e.content)).toEqual(['Memory 2', 'Memory 3'])
  expect(store.memories[MemoryType.WORKING].map(e => e.content)).toEqual(['Working 2'])
})

test('memory-store parity retrieves by category, owner, tags, importance, and recent window before clearing selected buckets', () => {
  const store = new MemoryStore(), now = new Date('2026-07-13T12:00:00.000Z')
  const old = store.addMemory({ agentId: 'agent-1', content: 'Old memory', memoryType: MemoryType.SHORT_TERM, timestamp: new Date('2026-07-13T09:00:00.000Z') })
  const short = store.addMemory({ agentId: 'agent-1', content: 'Short term', importanceScore: 0.6, memoryType: MemoryType.SHORT_TERM, tags: ['important', 'urgent'], timestamp: new Date('2026-07-13T11:30:00.000Z') })
  const long = store.addMemory({ agentId: 'agent-2', content: 'Long term', importanceScore: 0.9, memoryType: MemoryType.LONG_TERM, tags: ['important'], timestamp: new Date('2026-07-13T11:45:00.000Z') })
  const episodic = store.addMemory({ agentId: 'agent-1', content: 'Episodic', importanceScore: 0.2, memoryType: MemoryType.EPISODIC, tags: ['trivial'], timestamp: new Date('2026-07-13T11:50:00.000Z') })

  expect(store.retrieveMemories({ memoryType: MemoryType.SHORT_TERM }).map(e => e.memoryId)).toEqual([short.memoryId, old.memoryId])
  expect(store.retrieveMemories({ agentId: 'agent-1' }).map(e => e.memoryId)).toEqual([episodic.memoryId, short.memoryId, old.memoryId])
  expect(store.retrieveMemories({ tags: ['urgent'] })).toEqual([short])
  expect(store.retrieveMemories({ minImportance: 0.8 })).toEqual([long])
  expect(store.retrieveMemories({ memoryTypes: [MemoryType.LONG_TERM, MemoryType.EPISODIC] }).map(e => e.memoryId)).toEqual([episodic.memoryId, long.memoryId])
  expect(store.retrieveRecent({ minutesAgo: 60, now }).map(e => e.memoryId)).toEqual([episodic.memoryId, long.memoryId, short.memoryId])

  store.clearMemories({ memoryType: MemoryType.SHORT_TERM })
  expect(store.memories[MemoryType.SHORT_TERM]).toEqual([])
  expect(store.memories[MemoryType.LONG_TERM]).toEqual([long])
  store.clearMemories()
  expect(LEGACY_MEMORY_TYPES.every(t => store.memories[t].length === 0)).toBeTrue()
})

test('memory-store parity consolidates important records and accepts large, duplicate-tagged Unicode content', () => {
  const store = new MemoryStore({ maxShortTerm: 5 }), contents = ['Important memory 0', 'Important memory 1', 'Important memory 2']
  for (const content of contents) store.addMemory({ agentId: 'agent-1', content, importanceScore: 0.9, memoryType: MemoryType.SHORT_TERM, tags: ['tag', 'tag', 'durable'] })
  const longContent = `Test with special chars: 你好 🚀 \n\t\r${'x'.repeat(10_000)}`
  const edge = store.addMemory({ agentId: 'agent-1', content: longContent, memoryType: MemoryType.SHORT_TERM, tags: ['tag', 'tag'] })
  expect(store.consolidateMemories({ agentId: 'agent-1', threshold: 0.8 })).toContain('Important facts:')
  expect(store.retrieveMemories({ memoryType: MemoryType.LONG_TERM }).map(e => e.content)).toEqual(expect.arrayContaining(contents))
  expect(edge.content).toBe(longContent)
  expect(edge.tags).toEqual(['tag', 'tag'])
  expect(store.getStatistics()).toMatchObject({ cacheHitRate: 0 })
})
