// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomUUID } from 'node:crypto'
import { chmodSync, mkdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync, type Stats } from 'node:fs'
import { chmod, mkdir, readFile, rename, rm, stat, writeFile } from 'node:fs/promises'
import { dirname } from 'node:path'

const MAX_CACHE_ENTRIES = 128
interface CacheEntry { readonly ino: number; readonly size: number; readonly mtimeMs: number; readonly ctimeMs: number; readonly value: unknown }
export type CachedReadResult<T> = { readonly ok: true; readonly value: T } | { readonly ok: false; readonly missing: boolean; readonly error?: unknown }
export interface AtomicWriteOpts { readonly dirMode?: number; readonly fileMode?: number; readonly tag?: string; readonly cacheValue?: unknown }

const cache = new Map<string, CacheEntry>()
const cacheId = (file: string, tag: string): string => `${tag}\0${file}`
const sameStat = (e: CacheEntry, info: Stats): boolean => e.ino === info.ino && e.size === info.size && e.mtimeMs === info.mtimeMs && e.ctimeMs === info.ctimeMs

function setEntry(key: string, info: Stats, value: unknown): void {
  if (cache.has(key)) cache.delete(key)
  else if (cache.size >= MAX_CACHE_ENTRIES) { const oldest = cache.keys().next().value; if (oldest !== undefined) cache.delete(oldest) }
  cache.set(key, { ino: info.ino, size: info.size, mtimeMs: info.mtimeMs, ctimeMs: info.ctimeMs, value })
}

export function invalidateCachedPath(file: string): void {
  const suffix = `\0${file}`
  for (const key of cache.keys()) if (key.endsWith(suffix)) cache.delete(key)
}

/** Stat-gated `(ino, size, mtimeMs, ctimeMs)` cached sync reader with cross-process invalidation. */
export function readCachedSync<T>(file: string, parse: (raw: string) => T, tag = 'json'): CachedReadResult<T> {
  const key = cacheId(file, tag)
  let info: Stats | undefined
  try { info = statSync(file, { throwIfNoEntry: false }) } catch (error) { cache.delete(key); return { ok: false, missing: false, error } }
  if (!info || !info.isFile()) { cache.delete(key); return { ok: false, missing: !info } }
  const hit = cache.get(key)
  if (hit && sameStat(hit, info)) return { ok: true, value: hit.value as T }
  try {
    const value = parse(readFileSync(file, 'utf8'))
    setEntry(key, info, value)
    return { ok: true, value }
  } catch (error) { cache.delete(key); return { ok: false, missing: false, error } }
}

/** Stat-gated `(ino, size, mtimeMs, ctimeMs)` cached async reader. */
export async function readCached<T>(file: string, parse: (raw: string) => T = JSON.parse, tag = 'json'): Promise<CachedReadResult<T>> {
  const key = cacheId(file, tag)
  let info: Stats
  try { info = await stat(file) } catch (error) {
    cache.delete(key)
    const code = (error as NodeJS.ErrnoException | undefined)?.code
    return { ok: false, missing: code === 'ENOENT' || code === 'ENOTDIR', error }
  }
  if (!info.isFile()) { cache.delete(key); return { ok: false, missing: false } }
  const hit = cache.get(key)
  if (hit && sameStat(hit, info)) return { ok: true, value: hit.value as T }
  try {
    const value = parse(await readFile(file, 'utf8'))
    setEntry(key, info, value)
    return { ok: true, value }
  } catch (error) { cache.delete(key); return { ok: false, missing: false, error } }
}

/** Atomic private write (temp + 0600 + rename) updating/invalidating the stat-gated cache. */
export function writeAtomicSync(file: string, data: string | Uint8Array, opts: AtomicWriteOpts = {}): void {
  const fileMode = opts.fileMode ?? 0o600
  mkdirSync(dirname(file), { recursive: true, ...(opts.dirMode === undefined ? {} : { mode: opts.dirMode }) })
  const temp = `${file}.${process.pid}.${randomUUID()}.tmp`
  try {
    writeFileSync(temp, data, { mode: fileMode })
    try { chmodSync(temp, fileMode) } catch {}
    renameSync(temp, file)
  } catch (error) { try { rmSync(temp, { force: true }) } catch {}; throw error }
  invalidateCachedPath(file)
  if (opts.tag !== undefined && opts.cacheValue !== undefined) {
    try { const info = statSync(file, { throwIfNoEntry: false }); if (info?.isFile()) setEntry(cacheId(file, opts.tag), info, opts.cacheValue) } catch {}
  }
}

/** Async atomic private write (temp + 0600 + rename). */
export async function writeAtomic(file: string, data: string | Uint8Array, opts: AtomicWriteOpts = {}): Promise<void> {
  const fileMode = opts.fileMode ?? 0o600
  await mkdir(dirname(file), { recursive: true, ...(opts.dirMode === undefined ? {} : { mode: opts.dirMode }) })
  const temp = `${file}.${process.pid}.${randomUUID()}.tmp`
  try {
    await writeFile(temp, data, { mode: fileMode })
    await chmod(temp, fileMode).catch(() => undefined)
    await rename(temp, file)
  } catch (error) { await rm(temp, { force: true }).catch(() => undefined); throw error }
  invalidateCachedPath(file)
  if (opts.tag !== undefined && opts.cacheValue !== undefined) {
    try { const info = await stat(file); if (info.isFile()) setEntry(cacheId(file, opts.tag), info, opts.cacheValue) } catch {}
  }
}

export function removeCachedSync(file: string): void { invalidateCachedPath(file); rmSync(file, { force: true }) }
export async function removeCached(file: string): Promise<void> { invalidateCachedPath(file); await rm(file, { force: true }) }

/** Typed stat-gated JSON store wrapper for repeated reads and atomic writes. */
export class AtomicJsonStore<T> {
  constructor(private readonly file: string, private readonly parse: (raw: string) => T, private readonly tag = 'json', private readonly dirMode?: number) {}
  readSync(): CachedReadResult<T> { return readCachedSync(this.file, this.parse, this.tag) }
  read(): Promise<CachedReadResult<T>> { return readCached(this.file, this.parse, this.tag) }
  writeSync(value: T, serialized = `${JSON.stringify(value, null, 2)}\n`): void {
    writeAtomicSync(this.file, serialized, { ...(this.dirMode === undefined ? {} : { dirMode: this.dirMode }), tag: this.tag, cacheValue: value })
  }
  write(value: T, serialized = `${JSON.stringify(value, null, 2)}\n`): Promise<void> {
    return writeAtomic(this.file, serialized, { ...(this.dirMode === undefined ? {} : { dirMode: this.dirMode }), tag: this.tag, cacheValue: value })
  }
  removeSync(): void { removeCachedSync(this.file) }
  remove(): Promise<void> { return removeCached(this.file) }
}
