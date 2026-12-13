// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { homedir } from 'node:os'
import { join } from 'node:path'

import { cosineSimilarity, getDefaultEmbedder, type Embedder } from './embedders.js'
import { clipUtf8Bytes, compareStrings, isPlainRecord, isRecord, openPreparedSqlite, type PreparedSqlite } from './shared.js'
import type { MemoryStorage, SemanticSearchResult } from './storage.js'

const BYTE_MARKER = 'bytes'
const MAX_VEC_CACHE = 2_048
type JsonValue = boolean | JsonObject | JsonValue[] | null | number | string
type JsonObject = { readonly [key: string]: JsonValue }
interface VectorRow { readonly data: unknown; readonly embedding: unknown; readonly key: unknown }

export interface SQLiteVectorStorageOptions {
  readonly dbPath?: string
  readonly embedder?: Embedder
  readonly maxPayloadBytes?: number
  readonly maxScanRows?: number
}

const SQL = {
  count: 'SELECT COUNT(*) AS count FROM vectors',
  clear: 'DELETE FROM vectors',
  del: 'DELETE FROM vectors WHERE key = ?',
  exists: 'SELECT 1 FROM vectors WHERE key = ? LIMIT 1',
  listAll: 'SELECT key FROM vectors ORDER BY created_at DESC, key ASC',
  listLike: "SELECT key FROM vectors WHERE key LIKE ? ESCAPE '\\' ORDER BY created_at DESC, key ASC",
  load: 'SELECT data FROM vectors WHERE key = ?',
  save: 'INSERT INTO vectors (key, data, embedding, created_at) VALUES (?, ?, ?, ?) ON CONFLICT(key) DO UPDATE SET data = excluded.data, embedding = excluded.embedding, created_at = excluded.created_at',
  scan: 'SELECT key, data, embedding FROM vectors ORDER BY key ASC LIMIT ?',
} as const

/** Bun-native SQLite key/value store with durable dense embeddings. */
export class SQLiteVectorStorage implements MemoryStorage {
  readonly dbPath: string
  readonly embedder: Embedder
  readonly maxPayloadBytes: number
  readonly maxScanRows: number
  private readonly sqlite: PreparedSqlite
  private readonly vecCache = new Map<string, { raw: string; vec: number[] }>()

  constructor(options?: SQLiteVectorStorageOptions)
  constructor(dbPath?: string, embedder?: Embedder)
  constructor(optionsOrPath: SQLiteVectorStorageOptions | string | undefined = {}, positionalEmbedder?: Embedder) {
    const opts = typeof optionsOrPath === 'string'
      ? { dbPath: optionsOrPath, ...(positionalEmbedder === undefined ? {} : { embedder: positionalEmbedder }) }
      : { ...(optionsOrPath ?? {}), ...(positionalEmbedder === undefined ? {} : { embedder: positionalEmbedder }) }
    this.dbPath = expandHome(opts.dbPath ?? '.xerxes_memory/vectors.db')
    this.embedder = opts.embedder ?? getDefaultEmbedder()
    this.maxPayloadBytes = posInt(opts.maxPayloadBytes, 65_536)
    this.maxScanRows = posInt(opts.maxScanRows, 10_000)
    this.sqlite = openPreparedSqlite(this.dbPath, 5_000)
    try {
      this.sqlite.db.run('CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, data BLOB NOT NULL, embedding TEXT NOT NULL, created_at TEXT NOT NULL)')
      this.sqlite.db.run('CREATE INDEX IF NOT EXISTS idx_vectors_created ON vectors(created_at)')
    } catch (error) { this.close(); throw error }
  }

  clear(): number {
    this.assertOpen()
    const count = this.sqlite.prepare<{ count?: unknown }>(SQL.count).get()?.count
    this.sqlite.prepare(SQL.clear).run()
    this.vecCache.clear()
    return typeof count === 'number' && Number.isFinite(count) ? count : 0
  }

  close(): void {
    if (this.sqlite.isClosed) return
    this.vecCache.clear()
    this.sqlite.close()
  }

  delete(key: string): boolean { this.assertOpen(); this.vecCache.delete(key); return this.sqlite.prepare(SQL.del).run(key).changes > 0 }
  exists(key: string): boolean { this.assertOpen(); return this.sqlite.prepare(SQL.exists).get(key) !== null }
  supportsSemanticSearch(): boolean { return true }

  listKeys(pattern?: string): string[] {
    this.assertOpen()
    const rows = !pattern
      ? this.sqlite.prepare<{ key?: unknown }>(SQL.listAll).all()
      : this.sqlite.prepare<{ key?: unknown }>(SQL.listLike).all(`%${pattern.replaceAll('\\', '\\\\').replaceAll('%', '\\%').replaceAll('_', '\\_')}%`)
    return rows.flatMap(r => typeof r.key === 'string' ? [r.key] : [])
  }

  load(key: string): unknown | undefined {
    this.assertOpen()
    const row = this.sqlite.prepare<{ data?: unknown }>(SQL.load).get(key)
    return row ? deserialize(row.data) : undefined
  }

  save(key: string, data: unknown): boolean {
    this.assertOpen()
    let payload: string
    try { payload = JSON.stringify(encodeValue(data)) } catch { return false }
    if (Buffer.byteLength(payload, 'utf8') > this.maxPayloadBytes) return false
    const embedding = this.embeddingFor(data)
    const embJson = JSON.stringify(embedding)
    try {
      this.sqlite.prepare(SQL.save).run(key, Buffer.from(payload, 'utf8'), embJson, new Date().toISOString())
      this.cacheVec(key, embJson, embedding)
      return true
    } catch { return false }
  }

  semanticSearch(query: string, limit = 10, threshold = 0): SemanticSearchResult[] {
    this.assertOpen()
    if (!query || limit <= 0) return []
    let qVec: number[]
    try { qVec = validVec(this.embedder.embed(query)) ?? [] } catch { return [] }
    if (qVec.length === 0) return []
    const results: SemanticSearchResult[] = []
    for (const row of this.sqlite.prepare<VectorRow>(SQL.scan).all(this.maxScanRows)) {
      if (typeof row.key !== 'string' || typeof row.embedding !== 'string') continue
      const cached = this.vecCache.get(row.key)
      let embedding = cached && cached.raw === row.embedding ? cached.vec : undefined
      if (!embedding) {
        try { const p = JSON.parse(row.embedding) as unknown; embedding = Array.isArray(p) ? validVec(p) : undefined } catch { embedding = undefined }
        if (!embedding) continue
        this.cacheVec(row.key, row.embedding, embedding)
      }
      const similarity = cosineSimilarity(qVec, embedding)
      if (similarity < threshold) continue
      const data = deserialize(row.data)
      if (data !== undefined) results.push({ key: row.key, similarity, data })
    }
    return results.sort((a, b) => (a.similarity !== b.similarity ? b.similarity - a.similarity : compareStrings(a.key, b.key))).slice(0, limit)
  }

  private cacheVec(key: string, raw: string, vec: number[]): void {
    this.vecCache.delete(key); this.vecCache.set(key, { raw, vec })
    if (this.vecCache.size > MAX_VEC_CACHE) { const oldest = this.vecCache.keys().next(); if (!oldest.done) this.vecCache.delete(oldest.value) }
  }

  private embeddingFor(data: unknown): number[] {
    let text = typeof data === 'string' ? data : ''
    if (!text && isPlainRecord(data)) { try { text = JSON.stringify(encodeValue(data)) } catch { text = '' } }
    if (!text) return zeroVec(this.embedder)
    try { return validVec(this.embedder.embed(clipUtf8Bytes(text, this.maxPayloadBytes))) ?? zeroVec(this.embedder) } catch { return zeroVec(this.embedder) }
  }

  private assertOpen(): void { if (this.sqlite.isClosed) throw new Error('SQLiteVectorStorage is closed') }
}

function deserialize(raw: unknown): unknown | undefined {
  const text = typeof raw === 'string' ? raw : raw instanceof Uint8Array ? Buffer.from(raw).toString('utf8') : undefined
  if (text === undefined) return undefined
  try { return decodeValue(JSON.parse(text) as JsonValue) } catch { return undefined }
}

function decodeValue(value: JsonValue): unknown {
  if (isRecord(value) && value.__type__ === BYTE_MARKER && typeof value.data === 'string' && Object.keys(value).length === 2) {
    return new Uint8Array(Buffer.from(value.data, 'base64'))
  }
  if (Array.isArray(value)) return value.map(decodeValue)
  return isRecord(value) ? Object.fromEntries(Object.entries(value).map(([k, v]) => [k, decodeValue(v as JsonValue)])) : value
}

function encodeValue(value: unknown, seen = new WeakSet<object>()): JsonValue {
  if (value === null || typeof value === 'boolean' || typeof value === 'string') return value
  if (typeof value === 'number') { if (!Number.isFinite(value)) throw new TypeError('Only finite numbers can be stored as JSON'); return value }
  if (value instanceof Uint8Array || value instanceof ArrayBuffer) {
    return { __type__: BYTE_MARKER, data: Buffer.from(value instanceof ArrayBuffer ? new Uint8Array(value) : value).toString('base64') }
  }
  if (Array.isArray(value)) {
    if (seen.has(value)) throw new TypeError('Circular values cannot be stored')
    seen.add(value); const out = value.map(v => encodeValue(v, seen)); seen.delete(value); return out
  }
  if (!isPlainRecord(value)) throw new TypeError(`Unsupported storage value: ${typeof value}`)
  if (seen.has(value)) throw new TypeError('Circular values cannot be stored')
  seen.add(value)
  const out: Record<string, JsonValue> = {}
  for (const key of Object.keys(value).sort(compareStrings)) out[key] = encodeValue(value[key], seen)
  seen.delete(value)
  return out
}

function validVec(v: readonly unknown[]): number[] | undefined {
  return v.length > 0 && v.every((x): x is number => typeof x === 'number' && Number.isFinite(x)) ? [...v] : undefined
}
function zeroVec(e: Embedder): number[] { return Array<number>(Number.isInteger(e.dimension) && e.dimension > 0 ? e.dimension : 1).fill(0) }
function expandHome(p: string): string { return p === '~' ? homedir() : p.startsWith('~/') || p.startsWith('~\\') ? join(homedir(), p.slice(2)) : p }
function posInt(v: number | undefined, fallback: number): number { return typeof v === 'number' && Number.isInteger(v) && v >= 1 ? v : fallback }
