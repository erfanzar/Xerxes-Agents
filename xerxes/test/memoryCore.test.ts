// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

import {
  ContextualMemory, HashEmbedder, HybridRetriever, LongTermMemory, MemoryItem, RAGStorage,
  SQLiteStorage, ShortTermMemory, SimpleStorage, coerceText, makeMemoryProvider, makeTurnIndexerHook,
} from '../src/memory/index.js'
import { withTempDir } from './support/tempWorkspace.js'

test('short-term memory bounds its working set, searches metadata, and serializes items', () => {
  const m = new ShortTermMemory({ capacity: 2 })
  m.save('first alpha', {}, { agentId: 'one' })
  const retained = m.save('second beta', { topic: 'build' }, { userId: 'user' })
  m.save('third beta', {}, { agentId: 'two' })
  expect(m.size).toBe(2)
  expect(m.retrieve(undefined, { topic: 'build' })).toEqual([retained])
  expect(m.search('beta').map(i => i.content)).toEqual(['third beta', 'second beta'])
  expect(MemoryItem.fromRecord(retained.toRecord()).toRecord()).toEqual(retained.toRecord())
})

test('long-term memory uses semantic storage and hydrates records from a supplied backend', () => {
  const storage = new RAGStorage(new SimpleStorage(), new HashEmbedder(64)), m = new LongTermMemory({ storage, maxItems: 5 })
  const relevant = m.save('Bun offers a fast TypeScript runtime', {}, { importance: 0.9 })
  m.save('A garden has tomatoes', {}, { importance: 0.1 })
  expect(m.search('TypeScript runtime', 1).at(0)?.memoryId).toBe(relevant.memoryId)
  const recalled = new LongTermMemory({ storage, maxItems: 5 }).retrieve(relevant.memoryId)
  expect(Array.isArray(recalled) ? undefined : recalled?.content).toBe('Bun offers a fast TypeScript runtime')
})

test('contextual memory routes important records and promotes frequently accessed working memory', () => {
  const ctx = new ContextualMemory({ longTerm: new LongTermMemory({ storage: new SimpleStorage() }), promotionThreshold: 2 })
  ctx.pushContext('project', { repository: 'xerxes' })
  const shortTerm = ctx.save('Track the daemon protocol carefully')
  const important = ctx.save('Never lose persisted user data', {}, { importance: 0.9 })
  ctx.retrieve(shortTerm.memoryId); ctx.retrieve(shortTerm.memoryId)
  const recalled = ctx.longTerm.retrieve(important.memoryId)
  expect(Array.isArray(recalled) ? undefined : recalled?.content).toBe('Never lose persisted user data')
  expect(ctx.longTerm.search('daemon', 5).some(i => i.content.includes('daemon'))).toBe(true)
  expect(ctx.getContextSummary()).toContain('Current context:')
})

test('context summaries never touch or re-persist long-term items', () => {
  class CountingStorage extends SimpleStorage { saves = 0; override save(k: string, d: unknown) { this.saves++; return super.save(k, d) } }
  const storage = new CountingStorage(), ctx = new ContextualMemory({ longTerm: new LongTermMemory({ storage }) })
  const item = ctx.save('critical production fact', {}, { importance: 0.95, toLongTerm: true })
  storage.saves = 0
  expect(ctx.getContextSummary()).toContain('critical production fact')
  expect(item.accessCount).toBe(0)
  expect(storage.saves).toBe(0)
})

test('short-term memory rehydrates persisted records bounded by capacity', () => {
  const storage = new SimpleStorage(), first = new ShortTermMemory({ capacity: 2, storage })
  first.save('one'); first.save('two'); first.save('three')
  const restored = new ShortTermMemory({ capacity: 2, storage })
  expect(restored.size).toBe(2)
  expect(restored.getRecent(2).map(i => i.content)).toEqual(['two', 'three'])
  storage.save('stm_broken', 'not a record')
  expect(new ShortTermMemory({ capacity: 5, storage }).size).toBeGreaterThanOrEqual(2)
})

test('Bun SQLite storage persists when explicitly enabled', () => withTempDir(dir => {
  const dbPath = join(dir, 'memory.db')
  const storage = new SQLiteStorage({ dbPath, writeEnabled: true })
  expect(storage.save('key', { value: 1 })).toBe(true)
  storage.close()
  const restored = new SQLiteStorage({ dbPath, writeEnabled: true })
  try {
    expect(restored.load('key')).toEqual({ value: 1 })
    expect(restored.listKeys()).toEqual(['key'])
  } finally { restored.close() }
}, 'xerxes-memory-'))

test('hybrid retrieval blends semantic, lexical, and recency scores', () => {
  const recent = new MemoryItem({ content: 'The daemon speaks JSON RPC over a Unix socket' })
  const unrelated = new MemoryItem({ content: 'Coconut trees grow in warm climates' })
  const res = new HybridRetriever(new HashEmbedder(64)).rank('JSON RPC daemon socket', [unrelated, recent])
  expect(res.at(0)?.item.memoryId).toBe(recent.memoryId)
  expect(res.at(0)?.score).toBeGreaterThan(0)
})

test('turn indexer normalizes assistant content and exposes a recall provider', () => {
  const m = new LongTermMemory({ storage: new SimpleStorage() })
  makeTurnIndexerHook(m, { minChars: 5 })({ agentId: 'coder', response: { content: [{ text: 'A useful response from the agent.' }] } })
  expect(m.size).toBe(1)
  expect(makeMemoryProvider(m)('useful', 3)).toEqual(['A useful response from the agent.'])
  expect(coerceText({ content: [{ text: 'one' }, 'two'] })).toBe('one\ntwo')
})
