// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database, type SQLQueryBindings, type Statement } from 'bun:sqlite'
import { mkdirSync } from 'node:fs'
import { mkdir, open, readFile, rename, rm } from 'node:fs/promises'
import { basename, dirname, join } from 'node:path'

export interface FileStatSig { readonly ctimeMs: number; readonly ino: number; readonly mtimeMs: number; readonly size: number }
export interface AtomicWriteOptions { readonly ensureDir?: boolean; readonly mkdirMode?: number; readonly mode?: number; readonly prefix?: string; readonly sync?: boolean }

export function statSig(s: { ino: number; size: number; mtimeMs: number; ctimeMs: number }): FileStatSig {
  return { ino: s.ino, size: s.size, mtimeMs: s.mtimeMs, ctimeMs: s.ctimeMs }
}
export function isRecord(v: unknown): v is Record<string, unknown> { return typeof v === 'object' && v !== null && !Array.isArray(v) }
export function isPlainRecord(v: unknown): v is Record<string, unknown> {
  if (!isRecord(v)) return false
  const p = Object.getPrototypeOf(v)
  return p === Object.prototype || p === null
}
export function errnoCode(e: unknown): string | undefined { return typeof e === 'object' && e !== null && 'code' in e && typeof e.code === 'string' ? e.code : undefined }
export function isMissing(e: unknown): boolean { return errnoCode(e) === 'ENOENT' }
export function isAlreadyExists(e: unknown): boolean { return errnoCode(e) === 'EEXIST' }
export function errorMessage(e: unknown): string { return e instanceof Error ? e.message : String(e) }
export function compareStrings(a: string, b: string): number { return a < b ? -1 : a > b ? 1 : 0 }

export function clipUtf8Bytes(text: string, maxBytes: number): string {
  if (Buffer.byteLength(text, 'utf8') <= maxBytes) return text
  let bytes = 0, end = 0
  for (const ch of text) {
    const w = Buffer.byteLength(ch, 'utf8')
    if (bytes + w > maxBytes) break
    bytes += w; end += ch.length
  }
  return text.slice(0, end)
}

export function statSigMatches(a: FileStatSig | undefined, b: FileStatSig): boolean {
  return a !== undefined && a.ino === b.ino && a.size === b.size && a.mtimeMs === b.mtimeMs && a.ctimeMs === b.ctimeMs
}

/** Bounded LRU cache keyed by file path and gated on `(ino, size, mtimeMs, ctimeMs)`. */
export class StatCache<T> {
  private readonly map = new Map<string, { sig: FileStatSig; value: T }>()
  constructor(private readonly maxEntries = 512) {}
  get(path: string, sig: FileStatSig): T | undefined {
    const entry = this.map.get(path)
    if (!entry || !statSigMatches(entry.sig, sig)) return undefined
    this.map.delete(path); this.map.set(path, entry)
    return entry.value
  }
  set(path: string, sig: FileStatSig, value: T): void {
    this.map.delete(path); this.map.set(path, { sig, value })
    if (this.map.size > this.maxEntries) { const oldest = this.map.keys().next(); if (!oldest.done) this.map.delete(oldest.value) }
  }
  delete(path: string): void { this.map.delete(path) }
  clear(): void { this.map.clear() }
}

export async function readCachedUtf8(cache: StatCache<string>, path: string, sig: FileStatSig): Promise<string> {
  const cached = cache.get(path, sig)
  if (cached !== undefined) return cached
  const text = await readFile(path, 'utf8')
  cache.set(path, sig, text)
  return text
}

export async function readFileSlice(path: string, maxBytes: number, fromEnd = false): Promise<string | undefined> {
  let handle: Awaited<ReturnType<typeof open>> | undefined
  try {
    handle = await open(path, 'r')
    const info = await handle.stat()
    if (!info.isFile() || info.size === 0) return ''
    const len = Math.min(maxBytes, info.size), buf = Buffer.alloc(len)
    await handle.read(buf, 0, len, fromEnd ? info.size - len : 0)
    return buf.toString('utf8')
  } catch (error) { if (isMissing(error)) return undefined; throw error } finally { await handle?.close() }
}

export async function withKeyLock<K, T>(locks: Map<K, Promise<void>>, key: K, op: () => Promise<T>): Promise<T> {
  const prev = locks.get(key) ?? Promise.resolve()
  let release!: () => void
  const curr = new Promise<void>(done => { release = done })
  locks.set(key, curr)
  await prev.catch(() => undefined)
  try { return await op() } finally { release(); if (locks.get(key) === curr) locks.delete(key) }
}

export async function atomicWriteFile(path: string, data: string | Uint8Array, options: AtomicWriteOptions = {}): Promise<void> {
  const dir = dirname(path)
  if (options.ensureDir !== false) await mkdir(dir, options.mkdirMode === undefined ? { recursive: true } : { recursive: true, mode: options.mkdirMode })
  const tmp = join(dir, `${options.prefix ?? `.${basename(path)}.`}${crypto.randomUUID()}.tmp`)
  if (options.sync || options.mode !== undefined) {
    const handle = await open(tmp, 'wx', options.mode ?? 0o600)
    try {
      try {
        if (typeof data === 'string') await handle.writeFile(data, 'utf8')
        else await handle.writeFile(data)
        if (options.sync) await handle.sync()
      } finally { await handle.close() }
      await rename(tmp, path)
    } catch (error) { await rm(tmp, { force: true }); throw error }
    return
  }
  try { await Bun.write(tmp, data); await rename(tmp, path) } finally { await rm(tmp, { force: true }) }
}

export function parseFrontmatter(content: string): { readonly description: string; readonly name: string; readonly type: string } {
  const match = content.match(/^---\s*\r?\n([\s\S]*?)(?:\r?\n---\s*(?:\r?\n|$)|$)/)
  if (!match) return { description: '', name: '', type: '' }
  const fields: Record<string, string> = Object.create(null)
  for (const rawLine of (match[1] ?? '').split(/\r?\n/)) {
    const line = rawLine.trim(), sep = line.indexOf(':')
    if (!line || line.startsWith('#') || sep < 0) continue
    const key = line.slice(0, sep).trim().toLowerCase()
    if (key === '__proto__' || key === 'constructor' || key === 'prototype') continue
    fields[key] = line.slice(sep + 1).trim().replace(/^(?:"([\s\S]*)"|'([\s\S]*)')$/, '$1$2').trim()
  }
  return { name: fields.name ?? '', description: fields.description ?? '', type: fields.type ?? '' }
}

/** SQLite handle with WAL/cache PRAGMAs and per-instance prepared statement caching. */
export class PreparedSqlite {
  private readonly stmts = new Map<string, Statement<unknown, SQLQueryBindings[]>>()
  private closed = false
  constructor(readonly db: Database) {}
  get isClosed(): boolean { return this.closed }
  prepare<R = unknown>(sql: string): Statement<R, SQLQueryBindings[]> {
    let stmt = this.stmts.get(sql)
    if (!stmt) { stmt = this.db.prepare(sql) as Statement<unknown, SQLQueryBindings[]>; this.stmts.set(sql, stmt) }
    return stmt as unknown as Statement<R, SQLQueryBindings[]>
  }
  close(): void {
    if (this.closed) return
    for (const stmt of this.stmts.values()) { try { stmt.finalize() } catch { /* ignore */ } }
    this.stmts.clear(); this.db.close(); this.closed = true
  }
}

export function openPreparedSqlite(dbPath: string, busyTimeoutMs = 5_000): PreparedSqlite {
  if (!Number.isSafeInteger(busyTimeoutMs) || busyTimeoutMs < 0) throw new RangeError('busyTimeoutMs must be a non-negative safe integer')
  if (dbPath !== ':memory:') mkdirSync(dirname(dbPath), { recursive: true })
  const db = new Database(dbPath)
  try {
    db.run(`PRAGMA busy_timeout = ${busyTimeoutMs}`)
    db.run('PRAGMA journal_mode = WAL')
    db.run('PRAGMA synchronous = NORMAL')
    db.run('PRAGMA temp_store = MEMORY')
    db.run('PRAGMA cache_size = -16000')
    return new PreparedSqlite(db)
  } catch (error) { db.close(); throw error }
}
