// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database } from 'bun:sqlite'
import { randomUUID } from 'node:crypto'
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, statSync, utimesSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { cosineSimilarity, getDefaultEmbedder, type Embedder } from './embedders.js'
import { isAlreadyExists, isMissing, isRecord, openPreparedSqlite, statSig, statSigMatches, type FileStatSig, type PreparedSqlite } from './shared.js'

export type AccessStateUpdateResult = 'updated' | 'missing' | 'failed'
export interface SemanticSearchResult { readonly data: unknown; readonly key: string; readonly similarity: number }
export interface FileStorageOptions { readonly lockTimeoutMs?: number; readonly staleLockMs?: number }
export interface SQLiteStorageOptions { readonly busyTimeoutMs?: number; readonly dbPath?: string; readonly writeEnabled?: boolean }
export interface MemoryStorage {
  clear(): number
  delete(key: string): boolean
  exists(key: string): boolean
  listKeys(pattern?: string): string[]
  load(key: string): unknown | undefined
  save(key: string, data: unknown): boolean
  semanticSearch(query: string, limit?: number, threshold?: number): SemanticSearchResult[]
  supportsSemanticSearch(): boolean
  updateAccessState?(key: string, increment: number, lastAccessed: string): AccessStateUpdateResult
}

/** Ephemeral in-process storage appropriate for tests and read-only sessions. */
export class SimpleStorage implements MemoryStorage {
  private readonly data = new Map<string, unknown>()
  clear(): number { const n = this.data.size; this.data.clear(); return n }
  delete(key: string): boolean { return this.data.delete(key) }
  exists(key: string): boolean { return this.data.has(key) }
  load(key: string): unknown | undefined { return this.data.get(key) }
  save(key: string, data: unknown): boolean { this.data.set(key, data); return true }
  semanticSearch(_q: string, _limit = 10, _threshold = 0): SemanticSearchResult[] { return [] }
  supportsSemanticSearch(): boolean { return false }
  listKeys(pattern?: string): string[] { const keys = [...this.data.keys()]; return pattern ? keys.filter(k => k.includes(pattern)) : keys }
  updateAccessState(key: string, increment: number, lastAccessed: string): AccessStateUpdateResult {
    const cur = this.data.get(key)
    if (!isRecord(cur)) return cur === undefined ? 'missing' : 'failed'
    const count = typeof cur.access_count === 'number' && Number.isInteger(cur.access_count) ? cur.access_count : 0
    this.data.set(key, { ...cur, access_count: count + increment, last_accessed: lastAccessed })
    return 'updated'
  }
}

/** Tenant-scoped view over a shared backend with transparent key prefixing. */
export class NamespacedStorage implements MemoryStorage {
  constructor(readonly backend: MemoryStorage, readonly prefix: string) {}
  clear(): number { let n = 0; for (const k of this.backend.listKeys(this.prefix)) if (k.startsWith(this.prefix) && this.backend.delete(k)) n++; return n }
  delete(key: string): boolean { return this.backend.delete(this.prefix + key) }
  exists(key: string): boolean { return this.backend.exists(this.prefix + key) }
  load(key: string): unknown | undefined { return this.backend.load(this.prefix + key) }
  save(key: string, data: unknown): boolean { return this.backend.save(this.prefix + key, data) }
  supportsSemanticSearch(): boolean { return this.backend.supportsSemanticSearch() }
  listKeys(pattern?: string): string[] {
    return this.backend.listKeys(pattern === undefined ? this.prefix : this.prefix + pattern)
      .flatMap(k => k.startsWith(this.prefix) ? [k.slice(this.prefix.length)] : [])
  }
  semanticSearch(query: string, limit = 10, threshold = 0): SemanticSearchResult[] {
    return this.backend.semanticSearch(query, this.backend.listKeys().length, threshold)
      .flatMap(r => r.key.startsWith(this.prefix) ? [{ ...r, key: r.key.slice(this.prefix.length) }] : []).slice(0, limit)
  }
  updateAccessState(key: string, inc: number, last: string): AccessStateUpdateResult {
    return this.backend.updateAccessState?.(this.prefix + key, inc, last) ?? 'failed'
  }
}

interface CachedFileItem { readonly gen: number; readonly isPrimitive: boolean; readonly primitive?: unknown; readonly raw: string; readonly sig: FileStatSig }
const SLEEP_BUF = new Int32Array(new SharedArrayBuffer(4))
const dirGenerations = new Map<string, number>(), fileGenerations = new Map<string, number>()

function bumpGen(map: Map<string, number>, key: string): number {
  const next = (map.get(key) ?? 0) + 1
  map.delete(key); map.set(key, next)
  if (map.size > 2048) { const oldest = map.keys().next(); if (!oldest.done) map.delete(oldest.value) }
  return next
}
function tryStat(path: string): FileStatSig | undefined { try { return statSig(statSync(path)) } catch { return undefined } }

/** JSON-file key/value backend with stat-gated index/item caching and cross-process locking. */
export class FileStorage implements MemoryStorage {
  readonly directory: string
  private readonly indexFile: string
  private readonly lockTimeoutMs: number
  private readonly staleLockMs: number
  private index: Record<string, string>
  private indexStat: FileStatSig | undefined
  private indexGen = -1
  private indexKeys: string[] | undefined
  private readonly itemCache = new Map<string, CachedFileItem>()

  constructor(directory = '.xerxes_memory', options: FileStorageOptions = {}) {
    this.directory = resolve(directory)
    this.lockTimeoutMs = checkInt(options.lockTimeoutMs ?? 5_000, 0, 'lockTimeoutMs')
    this.staleLockMs = checkInt(options.staleLockMs ?? 30_000, 1, 'staleLockMs')
    mkdirSync(this.directory, { recursive: true })
    this.indexFile = join(this.directory, '_index.json')
    this.index = this.readInitialIndex()
  }

  clear(): number {
    return this.withIndexLock(touchLock => {
      const current = this.syncIndex(true), moved: Array<{ backup: string; file: string }> = []
      const touchEvery = Math.max(10, Math.floor(this.staleLockMs / 4))
      let lastTouch = Date.now()
      try {
        for (const fn of Object.values(current)) {
          const file = join(this.directory, fn)
          if (!existsSync(file)) continue
          const backup = `${file}.${process.pid}.${randomUUID()}.deleted`
          renameSync(file, backup); moved.push({ backup, file })
          if (Date.now() - lastTouch >= touchEvery) { touchLock(); lastTouch = Date.now() }
        }
        this.persistIndex({}, touchLock); this.commitIndexCache({}); this.itemCache.clear()
        for (const { file } of moved) bumpGen(fileGenerations, file)
        return Object.keys(current).length
      } catch (error) {
        for (const { backup, file } of moved.reverse()) if (existsSync(backup)) renameSync(backup, file)
        throw error
      } finally {
        for (const { backup } of moved) { try { rmSync(backup, { force: true }) } catch (e) { console.warn(`Could not remove cleared memory backup ${backup}:`, e) } }
      }
    })
  }

  delete(key: string): boolean {
    return this.withIndexLock(touchLock => {
      const current = this.syncIndex(true), fn = current[key]
      if (!fn) { this.index = current; this.indexKeys = undefined; return false }
      const file = join(this.directory, fn), backup = `${file}.${process.pid}.${randomUUID()}.deleted`, moved = existsSync(file)
      try {
        if (moved) renameSync(file, backup)
        delete current[key]
        this.persistIndex(current, touchLock); this.commitIndexCache(current); this.itemCache.delete(key); bumpGen(fileGenerations, file)
        return true
      } catch (error) { if (moved && existsSync(backup)) renameSync(backup, file); throw error } finally {
        if (moved) { try { rmSync(backup, { force: true }) } catch (e) { console.warn(`Could not remove deleted memory backup ${backup}:`, e) } }
      }
    })
  }

  exists(key: string): boolean { this.syncIndex(false); return Object.hasOwn(this.index, key) }
  listKeys(pattern?: string): string[] {
    this.syncIndex(false)
    const keys = (this.indexKeys ??= Object.keys(this.index))
    return pattern ? keys.filter(k => k.includes(pattern)) : [...keys]
  }
  semanticSearch(_q: string, _limit = 10, _threshold = 0): SemanticSearchResult[] { return [] }
  supportsSemanticSearch(): boolean { return false }

  load(key: string): unknown | undefined {
    this.syncIndex(false)
    const fn = this.index[key]
    if (!fn) return undefined
    const path = join(this.directory, fn), sig = tryStat(path)
    if (!sig) { this.itemCache.delete(key); return undefined }
    const gen = fileGenerations.get(path) ?? 0, cached = this.itemCache.get(key)
    if (cached && cached.gen === gen && statSigMatches(cached.sig, sig)) return cached.isPrimitive ? cached.primitive : JSON.parse(cached.raw) as unknown
    try {
      const raw = readFileSync(path, 'utf8'), parsed = JSON.parse(raw) as unknown
      this.cacheItem(key, sig, gen, raw, parsed)
      return parsed
    } catch (error) { this.itemCache.delete(key); console.warn(`Skipping corrupt memory record ${key}:`, error); return undefined }
  }

  save(key: string, data: unknown): boolean {
    const fn = `${new Bun.CryptoHasher('md5').update(key).digest('hex')}.json`, path = join(this.directory, fn)
    const temporary = `${path}.${process.pid}.${randomUUID()}.tmp`, backup = `${path}.${process.pid}.${randomUUID()}.replaced`
    try {
      const raw = JSON.stringify(data)
      return this.withIndexLock(touchLock => {
        const current = this.syncIndex(true), replaced = existsSync(path)
        try {
          writeFileSync(temporary, raw, 'utf8')
          if (replaced) renameSync(path, backup)
          renameSync(temporary, path)
          current[key] = fn
          this.persistIndex(current, touchLock); this.commitIndexCache(current)
          const gen = bumpGen(fileGenerations, path), sig = tryStat(path)
          if (sig) this.cacheItem(key, sig, gen, raw, data); else this.itemCache.delete(key)
          return true
        } catch (error) {
          rmSync(temporary, { force: true }); rmSync(path, { force: true })
          if (replaced && existsSync(backup)) renameSync(backup, path)
          throw error
        }
      })
    } catch { return false } finally {
      try { rmSync(temporary, { force: true }) } catch { /* ignore */ }
      try { rmSync(backup, { force: true }) } catch { /* ignore */ }
    }
  }

  private cacheItem(key: string, sig: FileStatSig, gen: number, raw: string, parsed: unknown): void {
    const isPrimitive = parsed === null || (typeof parsed !== 'object' && typeof parsed !== 'function')
    this.itemCache.delete(key); this.itemCache.set(key, { sig, gen, raw, isPrimitive, ...(isPrimitive ? { primitive: parsed } : {}) })
    if (this.itemCache.size > 512) { const oldest = this.itemCache.keys().next(); if (!oldest.done) this.itemCache.delete(oldest.value) }
  }

  private commitIndexCache(index: Record<string, string>): void {
    this.index = index; this.indexKeys = undefined; this.indexGen = bumpGen(dirGenerations, this.directory); this.indexStat = tryStat(this.indexFile)
  }

  private readInitialIndex(): Record<string, string> {
    const sig = tryStat(this.indexFile)
    if (!sig) return {}
    const parsed = this.readIndexFile()
    if (parsed) { this.indexStat = sig; this.indexGen = dirGenerations.get(this.directory) ?? 0; return parsed }
    const backup = `${this.indexFile}.corrupt-${Date.now()}`
    try { renameSync(this.indexFile, backup); console.warn(`Backed up corrupt memory index to ${backup}; rebuilding from data files.`) }
    catch (error) { console.warn('Could not back up corrupt memory index:', error) }
    const rebuilt: Record<string, string> = {}
    for (const e of readdirSync(this.directory)) if (/^[0-9a-f]{32}\.json$/.test(e)) rebuilt[e.slice(0, -5)] = e
    return rebuilt
  }

  private syncIndex(strict: boolean): Record<string, string> {
    const sig = tryStat(this.indexFile)
    if (!sig) return strict ? { ...this.index } : this.index
    const gen = dirGenerations.get(this.directory) ?? 0
    if (this.indexGen === gen && statSigMatches(this.indexStat, sig)) return strict ? { ...this.index } : this.index
    const current = this.readIndexFile()
    if (!current) { if (strict) throw new Error(`Memory index became corrupt: ${this.indexFile}`); return this.index }
    this.index = current; this.indexKeys = undefined; this.indexStat = sig; this.indexGen = gen
    return strict ? { ...current } : current
  }

  private readIndexFile(): Record<string, string> | undefined {
    try {
      const p = JSON.parse(readFileSync(this.indexFile, 'utf8')) as unknown
      return isRecord(p) && Object.values(p).every(v => typeof v === 'string') ? p as Record<string, string> : undefined
    } catch { return undefined }
  }

  private persistIndex(index: Record<string, string>, touchLock?: () => void): void {
    const tmp = `${this.indexFile}.${process.pid}.${randomUUID()}.tmp`
    try { writeFileSync(tmp, JSON.stringify(index), 'utf8'); renameSync(tmp, this.indexFile) }
    catch (error) { rmSync(tmp, { force: true }); touchLock?.(); throw error }
  }

  private withIndexLock<T>(transaction: (touchLock: () => void) => T): T {
    const lock = `${this.indexFile}.lock`, deadline = Date.now() + this.lockTimeoutMs
    while (true) {
      try { mkdirSync(lock); break } catch (error) {
        if (!isAlreadyExists(error)) throw error
        if (this.isStaleAndUnchanged(lock)) {
          try { rmSync(lock, { force: true, recursive: true }) } catch (e) { if (!isMissing(e)) throw e }
          continue
        }
        if (Date.now() >= deadline) throw error
        Atomics.wait(SLEEP_BUF, 0, 0, 5)
      }
    }
    const touchLock = () => { const now = new Date(); try { utimesSync(lock, now, now) } catch (e) { if (!isMissing(e)) throw e } }
    try { return transaction(touchLock) } finally { try { rmSync(lock, { force: true, recursive: true }) } catch { /* ignore */ } }
  }

  private isStaleAndUnchanged(lock: string): boolean {
    let firstMtime: number, firstSeen: number
    try { firstMtime = statSync(lock).mtimeMs; firstSeen = Date.now() } catch (e) { if (isMissing(e)) return false; throw e }
    if (firstSeen - firstMtime < this.staleLockMs) return false
    while (true) {
      let curMtime: number
      try { curMtime = statSync(lock).mtimeMs } catch (e) { return isMissing(e) }
      if (curMtime !== firstMtime || Date.now() - curMtime < this.staleLockMs) return false
      if (Date.now() - firstSeen >= this.staleLockMs) return true
      Atomics.wait(SLEEP_BUF, 0, 0, 5)
    }
  }
}

const SQL = {
  count: 'SELECT COUNT(*) AS count FROM memory', clear: 'DELETE FROM memory', del: 'DELETE FROM memory WHERE key = ?',
  exists: 'SELECT 1 FROM memory WHERE key = ? LIMIT 1', listAll: 'SELECT key FROM memory ORDER BY created_at DESC',
  listMatch: 'SELECT key FROM memory WHERE instr(key, ?) > 0 ORDER BY created_at DESC', load: 'SELECT data FROM memory WHERE key = ?',
  save: 'INSERT INTO memory (key, data, created_at, updated_at) VALUES (?, ?, ?, ?) ON CONFLICT(key) DO UPDATE SET data = excluded.data, updated_at = excluded.updated_at',
  update: 'UPDATE memory SET data = ?, updated_at = ? WHERE key = ?',
} as const

/** Bun SQLite backend retaining Xerxes' optional WRITE_MEMORY persistence switch. */
export class SQLiteStorage implements MemoryStorage {
  readonly dbPath: string
  readonly writeEnabled: boolean
  private readonly fallback = new SimpleStorage()
  private readonly sqlite: PreparedSqlite | undefined

  constructor(options: SQLiteStorageOptions = {}) {
    this.dbPath = options.dbPath ?? '.xerxes_memory/memory.db'
    this.writeEnabled = options.writeEnabled ?? process.env.WRITE_MEMORY === '1'
    if (!this.writeEnabled) return
    const sqlite = openPreparedSqlite(this.dbPath, options.busyTimeoutMs ?? 5_000)
    try { migrateSQLiteSchema(sqlite.db); this.sqlite = sqlite } catch (error) { sqlite.close(); throw error }
  }

  clear(): number {
    if (!this.sqlite) return this.fallback.clear()
    const count = this.sqlite.prepare<{ count?: number }>(SQL.count).get()?.count ?? 0
    this.sqlite.prepare(SQL.clear).run(); return count
  }
  close(): void { this.sqlite?.close() }
  delete(key: string): boolean { return this.sqlite ? this.sqlite.prepare(SQL.del).run(key).changes > 0 : this.fallback.delete(key) }
  exists(key: string): boolean { return this.sqlite ? this.sqlite.prepare(SQL.exists).get(key) !== null : this.fallback.exists(key) }
  semanticSearch(_q: string, _limit = 10, _threshold = 0): SemanticSearchResult[] { return [] }
  supportsSemanticSearch(): boolean { return false }
  listKeys(pattern?: string): string[] {
    if (!this.sqlite) return this.fallback.listKeys(pattern)
    const rows = pattern ? this.sqlite.prepare<{ key: unknown }>(SQL.listMatch).all(pattern) : this.sqlite.prepare<{ key: unknown }>(SQL.listAll).all()
    return rows.flatMap(r => typeof r.key === 'string' ? [r.key] : [])
  }
  load(key: string): unknown | undefined {
    if (!this.sqlite) return this.fallback.load(key)
    const row = this.sqlite.prepare<{ data?: unknown }>(SQL.load).get(key)
    if (!row || typeof row.data !== 'string') return undefined
    try { return JSON.parse(row.data) as unknown } catch (error) { console.warn(`Skipping corrupt memory record ${key}:`, error); return undefined }
  }
  save(key: string, data: unknown): boolean {
    if (!this.sqlite) return this.fallback.save(key, data)
    try { const now = new Date().toISOString(); this.sqlite.prepare(SQL.save).run(key, JSON.stringify(data), now, now); return true } catch { return false }
  }
  updateAccessState(key: string, increment: number, lastAccessed: string): AccessStateUpdateResult {
    if (!this.sqlite) return this.fallback.updateAccessState(key, increment, lastAccessed)
    const db = this.sqlite.db
    try {
      db.run('BEGIN IMMEDIATE')
      const row = this.sqlite.prepare<{ data?: unknown }>(SQL.load).get(key)
      if (!row || typeof row.data !== 'string') { db.run('ROLLBACK'); return 'missing' }
      const cur = JSON.parse(row.data) as unknown
      if (!isRecord(cur)) { db.run('ROLLBACK'); return 'failed' }
      const count = typeof cur.access_count === 'number' && Number.isInteger(cur.access_count) ? cur.access_count : 0
      this.sqlite.prepare(SQL.update).run(JSON.stringify({ ...cur, access_count: count + increment, last_accessed: lastAccessed }), new Date().toISOString(), key)
      db.run('COMMIT'); return 'updated'
    } catch { try { db.run('ROLLBACK') } catch { /* ignore */ }; return 'failed' }
  }
}

/** Adds locally-computed embeddings and semantic scan to any storage backend. */
export class RAGStorage implements MemoryStorage {
  static readonly embeddingKeyPrefix = '_emb_'
  private readonly embeddings = new Map<string, number[]>()

  constructor(readonly backend: MemoryStorage = new SimpleStorage(), readonly embedder: Embedder = getDefaultEmbedder()) {
    for (const key of this.backend.listKeys(RAGStorage.embeddingKeyPrefix)) {
      if (!key.startsWith(RAGStorage.embeddingKeyPrefix)) continue
      try {
        const v = this.backend.load(key)
        if (Array.isArray(v) && v.every(x => typeof x === 'number')) this.embeddings.set(key.slice(RAGStorage.embeddingKeyPrefix.length), [...v])
      } catch (error) { console.warn(`Skipping corrupt memory embedding ${key}:`, error) }
    }
  }

  clear(): number {
    this.embeddings.clear()
    for (const k of this.backend.listKeys(RAGStorage.embeddingKeyPrefix)) this.backend.delete(k)
    return this.backend.clear()
  }
  delete(key: string): boolean { this.embeddings.delete(key); this.backend.delete(RAGStorage.embeddingKeyPrefix + key); return this.backend.delete(key) }
  exists(key: string): boolean { return this.backend.exists(key) }
  load(key: string): unknown | undefined { return this.backend.load(key) }
  listKeys(pattern?: string): string[] { return this.backend.listKeys(pattern).filter(k => !k.startsWith(RAGStorage.embeddingKeyPrefix)) }
  supportsSemanticSearch(): boolean { return true }

  save(key: string, data: unknown): boolean {
    if (key.startsWith(RAGStorage.embeddingKeyPrefix)) return this.backend.save(key, data)
    let emb: number[]
    try { emb = this.embedder.embed(dataToText(data)) } catch { return false }
    const embKey = RAGStorage.embeddingKeyPrefix + key
    let had = false, prev: unknown, wrote = false
    try {
      had = this.backend.exists(embKey); prev = had ? this.backend.load(embKey) : undefined; wrote = true
      if (!this.backend.save(embKey, emb)) return false
      if (!this.backend.save(key, data)) { this.restoreSidecar(embKey, had, prev); return false }
    } catch { if (wrote) this.restoreSidecar(embKey, had, prev); return false }
    this.embeddings.set(key, emb)
    return true
  }

  semanticSearch(query: string, limit = 10, threshold = 0): SemanticSearchResult[] {
    const qVec = this.embedder.embed(query), matches: SemanticSearchResult[] = []
    for (const [key, emb] of this.embeddings) {
      const similarity = cosineSimilarity(qVec, emb)
      if (similarity < threshold) continue
      const data = this.backend.load(key)
      if (data !== undefined) matches.push({ key, similarity, data })
    }
    return matches.sort((a, b) => b.similarity - a.similarity).slice(0, limit)
  }

  updateAccessState(key: string, inc: number, last: string): AccessStateUpdateResult {
    if (key.startsWith(RAGStorage.embeddingKeyPrefix)) return 'failed'
    const res = this.backend.updateAccessState?.(key, inc, last) ?? 'failed'
    if (res !== 'updated') return res
    const data = this.backend.load(key)
    if (data !== undefined) {
      const emb = this.embedder.embed(dataToText(data))
      this.embeddings.set(key, emb); this.backend.save(RAGStorage.embeddingKeyPrefix + key, emb)
    }
    return res
  }

  private restoreSidecar(key: string, existed: boolean, prev: unknown): void {
    try { if (existed) this.backend.save(key, prev); else this.backend.delete(key) } catch { /* best-effort */ }
  }
}

function migrateSQLiteSchema(db: Database): void {
  const row = db.query('PRAGMA user_version').get() as { user_version?: unknown } | null
  if (typeof row?.user_version === 'number' && row.user_version >= 1) return
  db.run('CREATE TABLE IF NOT EXISTS memory (key TEXT PRIMARY KEY, data TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)')
  db.run('CREATE INDEX IF NOT EXISTS idx_memory_created_at ON memory(created_at)')
  db.run('PRAGMA user_version = 1')
}
function dataToText(v: unknown): string { return typeof v === 'string' ? v : isRecord(v) && typeof v.content === 'string' ? v.content : JSON.stringify(v) }
function checkInt(v: number, min: number, f: string): number {
  if (!Number.isInteger(v) || v < min) throw new RangeError(`${f} must be a ${min === 0 ? 'non-negative' : 'positive'} integer`)
  return v
}
