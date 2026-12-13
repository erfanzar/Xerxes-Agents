// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { expect, test } from 'bun:test'
import { createHash } from 'node:crypto'
import { readdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

import { FileStorage, HashEmbedder, RAGStorage, SQLiteStorage, SimpleStorage, type Embedder, type MemoryStorage } from '../src/memory/index.js'
import { withTempDir } from './support/tempWorkspace.js'

test('storage parity keeps CRUD and non-semantic contracts consistent across memory, file, and SQLite fallback stores', () => withTempDir(dir => {
  const stores: MemoryStorage[] = [new SimpleStorage(), new FileStorage(join(dir, 'files')), new SQLiteStorage({ dbPath: join(dir, 'fallback.db'), writeEnabled: false })]
  try {
    for (const s of stores) {
      expect(s.load('missing')).toBeUndefined()
      expect(s.delete('missing')).toBeFalse()
      expect(s.save('agent_1', { value: 1 })).toBeTrue()
      expect(s.save('agent_2', 'two')).toBeTrue()
      expect(s.save('task_1', 'three')).toBeTrue()
      expect(s.load('agent_1')).toEqual({ value: 1 })
      expect(s.exists('agent_2')).toBeTrue()
      expect(s.exists('missing')).toBeFalse()
      expect(s.listKeys('agent')).toEqual(expect.arrayContaining(['agent_1', 'agent_2']))
      expect(s.semanticSearch('anything')).toEqual([])
      expect(s.supportsSemanticSearch()).toBeFalse()
      expect(s.delete('task_1')).toBeTrue()
      expect(s.clear()).toBe(2)
      expect(s.listKeys()).toEqual([])
    }
  } finally { for (const s of stores) if (s instanceof SQLiteStorage) s.close() }
}, 'xerxes-storage-parity-'))

test('RAG storage parity persists embeddings separately, restores them, and keeps embedding records out of ordinary key listings', () => withTempDir(dir => {
  const root = join(dir, 'store'), backend = new FileStorage(root), delegate = new HashEmbedder(32)
  let calls = 0
  const embedder: Embedder = { dimension: 32, name: 'counting-hash', embed: t => { calls++; return delegate.embed(t) }, embedBatch: ts => ts.map(t => embedder.embed(t)) }
  const first = new RAGStorage(backend, embedder)
  expect(first.save('doc1', 'the quick brown fox')).toBeTrue()
  expect(first.save('doc2', 'lazy dog jumps over moon')).toBeTrue()
  expect(calls).toBe(2)
  expect(backend.load(`${RAGStorage.embeddingKeyPrefix}doc1`)).toHaveLength(32)
  expect(first.listKeys().sort()).toEqual(['doc1', 'doc2'])
  expect(first.supportsSemanticSearch()).toBeTrue()

  const restored = new RAGStorage(new FileStorage(root), new HashEmbedder(32))
  expect(restored.semanticSearch('the quick', 2).map(r => r.key)).toContain('doc1')
  expect(restored.semanticSearch('unrelated terms', 10, 0.99).every(r => r.similarity >= 0.99)).toBeTrue()
  expect(restored.delete('doc1')).toBeTrue()
  expect(restored.load('doc1')).toBeUndefined()
  expect(restored.listKeys()).toEqual(['doc2'])
  expect(restored.save(`${RAGStorage.embeddingKeyPrefix}raw`, [0.1, 0.2])).toBeTrue()
  expect(restored.backend.load(`${RAGStorage.embeddingKeyPrefix}raw`)).toEqual([0.1, 0.2])
  expect(restored.clear()).toBeGreaterThan(0)
  expect(restored.backend.listKeys()).toEqual([])
}, 'xerxes-rag-parity-'))

test('RAG save computes embeddings before committing primary data', () => {
  const throwing: Embedder = { dimension: 1, name: 'throwing', embed: () => { throw new Error('embedding failed') }, embedBatch: ts => ts.map(() => throwing.embed('')) }
  const backend = new SimpleStorage()
  expect(backend.save('document', 'old value')).toBeTrue()
  expect(backend.save(`${RAGStorage.embeddingKeyPrefix}document`, [1])).toBeTrue()
  expect(new RAGStorage(backend, throwing).save('document', 'new value')).toBeFalse()
  expect(backend.load('document')).toBe('old value')
  expect(backend.load(`${RAGStorage.embeddingKeyPrefix}document`)).toEqual([1])
})

test('RAG save requires sidecar persistence and leaves primary and in-memory state unchanged on failure', () => {
  class SidecarRejectingStorage extends SimpleStorage {
    rejectSidecars = false
    override save(k: string, d: unknown) { return this.rejectSidecars && k.startsWith(RAGStorage.embeddingKeyPrefix) ? false : super.save(k, d) }
  }
  const backend = new SidecarRejectingStorage(), rag = new RAGStorage(backend, new HashEmbedder(64))
  expect(rag.save('existing', 'old searchable value')).toBeTrue()
  const initialSidecar = backend.load(`${RAGStorage.embeddingKeyPrefix}existing`)
  backend.rejectSidecars = true
  expect(rag.save('existing', 'replacement that must not commit')).toBeFalse()
  expect(backend.load('existing')).toBe('old searchable value')
  expect(backend.load(`${RAGStorage.embeddingKeyPrefix}existing`)).toEqual(initialSidecar)
  expect(rag.semanticSearch('old searchable value', 1).map(r => r.key)).toEqual(['existing'])
  expect(rag.save('new', 'must not persist')).toBeFalse()
  expect(backend.load('new')).toBeUndefined()
})

test('RAG storage parity semantically ranks text and structured content through the native storage protocol', () => {
  const rag = new RAGStorage(new SimpleStorage(), new HashEmbedder(64))
  expect(rag.save('fruit', 'apple banana cherry')).toBeTrue()
  expect(rag.save('vehicle', { content: 'car bus train' })).toBeTrue()
  const fruit = rag.semanticSearch('apple banana', 1), vehicle = rag.semanticSearch('car bus', 1)
  expect(fruit).toHaveLength(1)
  expect(fruit[0]?.key).toBe('fruit')
  expect(vehicle[0]?.key).toBe('vehicle')
})

test('file storage writes atomically and treats corrupt records as missing', () => withTempDir(dir => {
  const root = join(dir, 'store'), storage = new FileStorage(root)
  expect(storage.save('good', { value: 1 })).toBeTrue()
  expect(readdirSync(root).filter(e => e.includes('.tmp'))).toEqual([])
  const hash = createHash('md5').update('good').digest('hex')
  writeFileSync(join(root, `${hash}.json`), 'not json', 'utf8')
  expect(storage.exists('good')).toBeTrue()
  expect(storage.load('good')).toBeUndefined()
  writeFileSync(join(root, '_index.json'), 'not json', 'utf8')
  expect(new FileStorage(root).listKeys()).toEqual([hash])
  expect(readdirSync(root).some(e => e.startsWith('_index.json.corrupt-'))).toBeTrue()
}, 'xerxes-file-storage-'))

test('RAG storage skips a corrupt embedding entry during restore', () => withTempDir(dir => {
  const path = join(dir, 'memory.db'), db = new Database(path)
  db.run('CREATE TABLE IF NOT EXISTS memory (key TEXT PRIMARY KEY, data TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)')
  db.query('INSERT INTO memory (key, data, created_at, updated_at) VALUES (?, ?, ?, ?)').run(`${RAGStorage.embeddingKeyPrefix}broken`, 'not json', 'now', 'now')
  db.close()
  const rag = new RAGStorage(new SQLiteStorage({ dbPath: path, writeEnabled: true }), new HashEmbedder(16))
  try {
    expect(rag.semanticSearch('anything')).toEqual([])
    expect(rag.save('healthy', 'a clean record')).toBeTrue()
    expect(rag.semanticSearch('clean', 1).map(r => r.key)).toEqual(['healthy'])
  } finally { (rag.backend as SQLiteStorage).close() }
}, 'xerxes-rag-corrupt-'))
