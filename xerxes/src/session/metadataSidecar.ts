// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { mkdir, open, readFile, rename, rm, stat } from 'node:fs/promises'
import { basename, dirname, resolve } from 'node:path'

export const SIDECAR_METADATA_KEYS: readonly string[] = Object.freeze([
  'xerxes_subagent_snapshots_v1',
  'xerxes_subagent_deliveries_v1',
  'xerxes_workflow_runs_v1',
  'goal_changes',
])

export const METADATA_SIDECAR_FIELD = 'metadata_sidecar'

const COMPACT_MIN_BYTES = 128 * 1024
const MAX_SIDECAR_INDEX_CACHE = 64
const HASH = /^[0-9a-f]{32}$/
const LINE_PREFIX = /^\{"h":"([0-9a-f]{32})","v":/

export type MetadataSidecarRef =
  | { readonly array: readonly string[] }
  | { readonly object: readonly (readonly [string, string])[] }

export interface SplitMetadata {
  readonly metadata: Record<string, unknown>
  readonly refs: Readonly<Record<string, MetadataSidecarRef>>
  readonly entries: ReadonlyMap<string, string>
}

export const sidecarPathFor = (transcriptPath: string): string =>
  `${transcriptPath.replace(/\.json(?:\.zst)?$/u, '')}.metadata.jsonl`

const encoded = new WeakMap<object, { readonly hash: string; readonly json: string }>()

function deepFreeze(value: object): void {
  if (Object.isFrozen(value)) return
  Object.freeze(value)
  for (const child of Object.values(value)) if (typeof child === 'object' && child !== null) deepFreeze(child)
}

function encode(value: unknown): { readonly hash: string; readonly json: string } {
  const cacheable = typeof value === 'object' && value !== null
  if (cacheable) {
    const known = encoded.get(value)
    if (known) return known
  }
  const json = JSON.stringify(value) ?? 'null'
  const result = { hash: createHash('sha256').update(json).digest('hex').slice(0, 32), json }
  if (cacheable) { encoded.set(value, result); deepFreeze(value) }
  return result
}

export function splitMetadata(metadata: Readonly<Record<string, unknown>>): SplitMetadata {
  const kept: Record<string, unknown> = { ...metadata }
  const refs: Record<string, MetadataSidecarRef> = {}
  const entries = new Map<string, string>()
  const add = (value: unknown): string => { const e = encode(value); entries.set(e.hash, e.json); return e.hash }
  for (const key of SIDECAR_METADATA_KEYS) {
    const value = metadata[key]
    if (Array.isArray(value)) refs[key] = { array: value.map(add) }
    else if (isRecord(value)) refs[key] = { object: Object.entries(value).filter(([, item]) => item !== undefined).map(([k, item]) => [k, add(item)] as const) }
    else continue
    delete kept[key]
  }
  return { metadata: kept, refs, entries }
}

export function recordWithSidecar(record: Readonly<Record<string, unknown>>, split: SplitMetadata): Record<string, unknown> {
  const written: Record<string, unknown> = { ...record, metadata: split.metadata }
  delete written[METADATA_SIDECAR_FIELD]
  return Object.keys(split.refs).length ? { ...written, [METADATA_SIDECAR_FIELD]: split.refs } : written
}

export function joinMetadata(metadata: Record<string, unknown>, refs: unknown, values: ReadonlyMap<string, unknown>): number {
  if (!isRecord(refs)) return 0
  let missing = 0
  const found = (hash: string): boolean => values.has(hash) ? true : (missing += 1, false)
  for (const [key, raw] of Object.entries(refs)) {
    if (Object.hasOwn(metadata, key)) continue
    const ref = decodeRef(raw)
    if (!ref) { missing += 1; continue }
    metadata[key] = 'array' in ref
      ? ref.array.filter(found).map(h => values.get(h))
      : Object.fromEntries(ref.object.filter(([, h]) => found(h)).map(([n, h]) => [n, values.get(h)]))
  }
  return missing
}

export const unresolvedSidecarKeys = (metadata: Readonly<Record<string, unknown>>, refs: unknown): string[] =>
  isRecord(refs) ? Object.keys(refs).filter(key => !Object.hasOwn(metadata, key)) : []

function decodeRef(v: unknown): MetadataSidecarRef | undefined {
  if (!isRecord(v)) return undefined
  if (Array.isArray(v.array) && v.array.every(isHash)) return { array: v.array as string[] }
  if (Array.isArray(v.object) && v.object.every(p => Array.isArray(p) && p.length === 2 && typeof p[0] === 'string' && isHash(p[1]))) {
    return { object: v.object as [string, string][] }
  }
  return undefined
}

interface SidecarIndex {
  readonly sizes: ReadonlyMap<string, number>
  readonly size: number
  readonly mtimeMs: number
  readonly ino: number
  readonly endsWithNewline: boolean
}

const EMPTY_INDEX: SidecarIndex = { sizes: new Map(), size: 0, mtimeMs: 0, ino: 0, endsWithNewline: true }

export class MetadataSidecarStore {
  private readonly indexes = new Map<string, SidecarIndex>()

  async read(path: string): Promise<ReadonlyMap<string, unknown>> {
    return (await this.scan(path, true)).values
  }

  async append(path: string, entries: ReadonlyMap<string, string>): Promise<number> {
    if (entries.size === 0) return 0
    const index = await this.index(path)
    const sizes = new Map(index.sizes)
    const fresh: string[] = []
    for (const [hash, json] of entries) {
      if (sizes.has(hash)) continue
      const line = `{"h":"${hash}","v":${json}}\n`
      fresh.push(line)
      sizes.set(hash, Buffer.byteLength(line))
    }
    if (fresh.length === 0) return 0
    const text = (index.size > 0 && !index.endsWithNewline ? '\n' : '') + fresh.join('')
    await mkdir(dirname(path), { recursive: true })
    const handle = await open(path, 'a', 0o600)
    try { await handle.writeFile(text, 'utf8'); await handle.sync() } finally { await handle.close() }
    const info = await stat(path)
    this.rememberIndex(path, { sizes, size: info.size, mtimeMs: info.mtimeMs, ino: info.ino, endsWithNewline: true })
    return fresh.length
  }

  async compact(path: string, live: ReadonlySet<string>): Promise<boolean> {
    const index = await this.index(path)
    let liveBytes = 0
    for (const h of live) liveBytes += index.sizes.get(h) ?? 0
    if (index.size < COMPACT_MIN_BYTES || index.size <= liveBytes * 2) return false
    const scan = await this.scan(path, false)
    const kept: string[] = []
    let expected = 0
    for (const h of live) {
      if (scan.index.sizes.has(h)) expected += 1
      const line = scan.lines.get(h)
      if (line !== undefined) kept.push(line)
    }
    if (kept.length < expected) return false
    const temp = resolve(dirname(path), `.${basename(path)}.${crypto.randomUUID()}.tmp`)
    try {
      const handle = await open(temp, 'w', 0o600)
      try { await handle.writeFile(kept.map(l => `${l}\n`).join(''), 'utf8'); await handle.sync() } finally { await handle.close() }
      await rename(temp, path)
      if (process.platform !== 'win32') {
        const dir = await open(dirname(path), 'r')
        try { await dir.sync() } finally { await dir.close() }
      }
    } catch (error) { await rm(temp, { force: true }); throw error }
    this.indexes.delete(path)
    return true
  }

  async remove(path: string): Promise<void> {
    this.indexes.delete(path)
    await rm(path, { force: true })
  }

  private async index(path: string): Promise<SidecarIndex> {
    let info: Awaited<ReturnType<typeof stat>>
    try { info = await stat(path) } catch (e) { if (isMissing(e)) { this.indexes.delete(path); return EMPTY_INDEX } throw e }
    const cached = this.indexes.get(path)
    if (cached && cached.size === info.size && cached.mtimeMs === info.mtimeMs && cached.ino === info.ino) {
      this.rememberIndex(path, cached)
      return cached
    }
    return (await this.scan(path, false)).index
  }

  private rememberIndex(path: string, index: SidecarIndex): void {
    this.indexes.delete(path)
    this.indexes.set(path, index)
    if (this.indexes.size > MAX_SIDECAR_INDEX_CACHE) {
      const oldest = this.indexes.keys().next().value
      if (oldest !== undefined) this.indexes.delete(oldest)
    }
  }

  private async scan(path: string, keepValues: boolean) {
    let bytes: Buffer
    try { bytes = await readFile(path) } catch (e) {
      if (isMissing(e)) { this.indexes.delete(path); return { index: EMPTY_INDEX, values: new Map<string, unknown>(), lines: new Map<string, string>() } }
      throw e
    }
    const info = await stat(path)
    const sizes = new Map<string, number>(), values = new Map<string, unknown>(), lines = new Map<string, string>()
    const text = bytes.toString('utf8')
    for (let start = 0; start < text.length;) {
      const end = text.indexOf('\n', start)
      if (end < 0) break
      const line = text.slice(start, end)
      start = end + 1
      if (!LINE_PREFIX.test(line)) continue
      let parsed: unknown
      try { parsed = JSON.parse(line) } catch { continue }
      if (!isRecord(parsed) || !isHash(parsed.h) || !Object.hasOwn(parsed, 'v') || sizes.has(parsed.h)) continue
      sizes.set(parsed.h, Buffer.byteLength(line) + 1)
      lines.set(parsed.h, line)
      if (keepValues) values.set(parsed.h, parsed.v)
    }
    const index: SidecarIndex = {
      sizes, size: info.size, mtimeMs: info.mtimeMs, ino: info.ino,
      endsWithNewline: bytes.length === 0 || bytes[bytes.length - 1] === 0x0a,
    }
    this.rememberIndex(path, index)
    return { index, values, lines }
  }
}

export async function joinMetadataSidecar(
  record: Record<string, unknown>, path: string, store: MetadataSidecarStore = new MetadataSidecarStore(),
): Promise<number> {
  if (!Object.hasOwn(record, METADATA_SIDECAR_FIELD)) return 0
  const refs = record[METADATA_SIDECAR_FIELD]
  delete record[METADATA_SIDECAR_FIELD]
  const metadata = isRecord(record.metadata) ? record.metadata : (record.metadata = {}) as Record<string, unknown>
  return unresolvedSidecarKeys(metadata, refs).length === 0 ? 0 : joinMetadata(metadata, refs, await store.read(path))
}

const isHash = (v: unknown): v is string => typeof v === 'string' && HASH.test(v)
const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const isMissing = (e: unknown): boolean => (e as NodeJS.ErrnoException | undefined)?.code === 'ENOENT'
