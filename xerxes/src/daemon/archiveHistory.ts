// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { createReadStream } from 'node:fs'
import { lstat, open } from 'node:fs/promises'
import { createZstdDecompress } from 'node:zlib'
import { isCompactionSummaryMessage } from '../context/compressor.js'
import { parseTranscriptJson } from '../session/zstdTranscriptCodec.js'
import type { DaemonSession } from './runtime.js'

type Message = DaemonSession['messages'][number]
interface Stitched { readonly messages: Message[]; readonly keys: string[] }
export interface ArchivedHistory { readonly messages: readonly Message[]; stitch(current: readonly Message[]): Message[] }

const MAX_ARCHIVE_BYTES = 256 * 1024 * 1024, MAX_CACHE_BYTES = 64 * 1024 * 1024, RECORD_START = '{"archived_at"'
/** Scrolling back asks for one page after another; once that stops, the history leaves memory. */
const KEEP_MS = 60_000, COLLECT_BYTES = 32 * 1024 * 1024
const identity = (m: Message): string =>
  m.role === 'tool' && m.tool_call_id
    ? `tool:${m.tool_call_id}`
    : createHash('sha256').update(JSON.stringify({ role: m.role, content: m.content, tool_calls: m.tool_calls })).digest('hex')

export function searchableHistory(archived: readonly Message[], live: readonly Message[]): { readonly messages: Message[]; readonly inContext: boolean[] } {
  const liveContent = new Map(live.map(m => [identity(m), JSON.stringify(m.content ?? null)]))
  const seen = new Set<string>(), messages: Message[] = [], inContext: boolean[] = []
  for (const m of [...archived, ...live]) {
    const key = identity(m)
    if (seen.has(key)) continue
    seen.add(key); messages.push(m); inContext.push(liveContent.get(key) === JSON.stringify(m.content ?? null))
  }
  return { messages, inContext }
}

export function appendHistoryWindow(history: readonly Message[], window: readonly Message[], current = false, retained?: number): Message[] {
  const stitched: Stitched = { messages: [...history], keys: history.map(identity) }
  stitchWindow(stitched, window, current, retained)
  return stitched.messages
}

function stitchWindow(history: Stitched, window: readonly Message[], current: boolean, retained: number | undefined): void {
  const { messages, keys } = history, h = keys.length
  const summary = window.findLastIndex(isCompactionSummaryMessage)
  const next = summary < 0 ? window : window.slice(summary + 1), newKeys = next.map(identity)
  const splice = (end: number, from: number, rows: readonly Message[] = next, rowKeys: readonly string[] = newKeys): void => {
    messages.length = end; keys.length = end
    for (let i = from; i < rows.length; i += 1) { messages.push(rows[i]!); keys.push(rowKeys[i]!) }
  }
  if (current && !window.length) return splice(0, 0)
  if (!h) return splice(0, 0, window, window.map(identity))
  if (summary < 0) {
    let prefix = 0
    while (prefix < Math.min(h, next.length) && keys[prefix] === newKeys[prefix]) prefix += 1
    if (prefix === h || prefix === next.length) return current && prefix === next.length ? splice(0, 0) : splice(h, prefix)
  }
  const start = retained === undefined ? -1 : Math.max(0, h - retained)
  if (summary >= 0 && start >= 0) {
    let kept = 0
    while (kept < next.length && start + kept < h && newKeys[kept] === keys[start + kept]) kept += 1
    if (kept) return splice(start + kept, kept)
  }
  if (!next.length && start < 0) return
  if (current && summary >= 0) {
    for (let end = h; end >= next.length && next.length; end -= 1) {
      if (newKeys.every((k, i) => k === keys[end - next.length + i])) return splice(end, next.length)
    }
  }
  for (let count = Math.min(h, next.length); count > 0; count -= 1) {
    if (newKeys.slice(0, count).every((k, i) => k === keys[h - count + i])) return splice(h, count)
  }
  if (summary >= 0) {
    if (start >= 0 && (!next.length || (next[0]?.role === 'user' && messages[start]?.role === 'user'))) return splice(start, 0)
    if (start < 0 && next.length) {
      for (let at = h - 1; at >= 0; at -= 1) {
        let run = 0
        while (run < next.length && at + run < h && newKeys[run] === keys[at + run]) run += 1
        if (run && run < next.length && at + run < h && next[run]?.role === 'user' && messages[at + run]?.role === 'user') return splice(at + run, run)
      }
    }
  }
  splice(h, 0)
}

const lstatOrMissing = (p: string) => lstat(p).catch(err => { if ((err as NodeJS.ErrnoException).code === 'ENOENT') return undefined; throw err })

function parseRecord(bytes: Buffer): Record<string, unknown> | undefined {
  try { const r = parseTranscriptJson(bytes); return r && typeof r === 'object' ? r as Record<string, unknown> : undefined } catch { /* a torn append; look for the record after it */ }
  const line = bytes.toString('utf8')
  for (let start = 0; start >= 0; start = line.indexOf(RECORD_START, start + 1)) {
    try { const r: unknown = JSON.parse(start ? line.slice(start) : line); return r && typeof r === 'object' ? r as Record<string, unknown> : undefined }
    catch { /* try next opener */ }
  }
  return undefined
}

/**
 * Byte offsets where the zstd frames of a file end. Every compression pass adds a frame, and the streaming decompressor of
 * the oldest supported Bun stops after the first one. Anything unreadable is left to the decompressor as one last piece.
 */
async function zstdFrameEnds(path: string): Promise<number[]> {
  const file = await open(path), ends: number[] = [], head = Buffer.alloc(8)
  try {
    const { size } = await file.stat(), read = async (at: number, n: number) => (await file.read(head, 0, n, at)).bytesRead === n
    for (let at = 0; at < size;) {
      if (!await read(at, 8)) return [...ends, size]
      const magic = head.readUInt32LE(0)
      let next = at + 8
      if ((magic & 0xfffffff0) >>> 0 === 0x184d2a50) next += head.readUInt32LE(4)
      else if (magic === 0xfd2fb528) {
        const flags = head[4]!, single = flags >> 5 & 1
        next = at + 5 + (single ? 0 : 1) + [0, 1, 2, 4][flags & 3]! + [single, 2, 4, 8][flags >> 6]!
        for (let last = false; !last;) {
          if (!await read(next, 3)) return [...ends, size]
          const block = head.readUIntLE(0, 3)
          last = (block & 1) === 1
          next += 3 + ((block >> 1 & 3) === 1 ? 1 : block >> 3) // a run-length block stores one byte
        }
        if (flags >> 2 & 1) next += 4 // checksum
      } else return [...ends, size]
      if (next > size) return [...ends, size]
      ends.push(at = next)
    }
    return ends
  } finally { await file.close() }
}

async function* archiveChunks(path: string): AsyncGenerator<Buffer> {
  if (!path.endsWith('.zst')) { yield* createReadStream(path) as AsyncIterable<Buffer>; return }
  let start = 0
  for (const end of await zstdFrameEnds(path)) {
    const file = createReadStream(path, { start, end: end - 1 }), source = file.pipe(createZstdDecompress())
    // pipe() leaves the reader waiting forever when the file itself fails.
    file.on('error', error => source.destroy(error))
    try { yield* source as AsyncIterable<Buffer> } finally { source.destroy(); file.destroy() }
    start = end
  }
}

/** One line at a time, so a long archive is never in memory as a whole. */
async function* archiveLines(path: string): AsyncGenerator<Buffer> {
  let pending: Buffer[] = [], empty = true
  for await (const chunk of archiveChunks(path)) {
    let from = 0
    empty = false
    for (let nl = chunk.indexOf(0x0a); nl >= 0; nl = chunk.indexOf(0x0a, from)) {
      const tail = chunk.subarray(from, nl)
      yield pending.length ? Buffer.concat([...pending, tail]) : tail
      pending = []; from = nl + 1
    }
    if (from < chunk.byteLength) pending.push(chunk.subarray(from))
  }
  // The decompressor ends quietly on a cut-off file. A cut inside a record is reported by the parser; this is the rest.
  if (empty && path.endsWith('.zst')) throw new Error('Conversation archive is damaged and could not be read; the file is preserved for recovery')
  if (pending.length) yield Buffer.concat(pending)
}

interface ArchivePart { readonly path: string; readonly size: number; readonly stamp: string }
interface CachedArchive { readonly stamp: string; readonly bytes: number; readonly history: Stitched; readonly retained: number | undefined }

export class ArchiveHistory {
  private readonly cache = new Map<string, CachedArchive>()
  private readonly loading = new Map<string, Promise<CachedArchive>>()
  private expiry: ReturnType<typeof setTimeout> | undefined
  constructor(
    private readonly report: (warning: string) => void = warning => console.error(warning),
    private readonly keepMs = KEEP_MS,
  ) {}

  async messages(path: string | undefined, current: readonly Message[]): Promise<Message[]> {
    const archived = await this.archived(path)
    return archived ? archived.stitch(current) : [...current]
  }

  async archived(path: string | undefined): Promise<ArchivedHistory | undefined> {
    if (!path) return undefined
    // Compaction after the archive was compressed starts a new plain file: the compressed one is the older half.
    const parts: ArchivePart[] = []
    for (const candidate of path.endsWith('.zst') ? [path] : [`${path}.zst`, path]) {
      const info = await lstatOrMissing(candidate)
      if (!info) continue
      if (!info.isFile()) throw new Error('Conversation archive must be a regular file')
      parts.push({ path: candidate, size: info.size, stamp: `${info.ino}:${info.size}:${info.mtimeMs}` })
    }
    if (!parts.length) return undefined
    const size = parts.reduce((sum, p) => sum + p.size, 0)
    if (size > MAX_ARCHIVE_BYTES) throw new Error('Conversation archive exceeds 256 MiB; export it before loading older history')
    const stamp = parts.map(p => p.stamp).join('|')
    let cached = this.cache.get(path)
    if (cached?.stamp !== stamp) {
      const key = `${path}|${stamp}`
      let load = this.loading.get(key)
      if (!load) { load = this.read(path, parts, stamp).finally(() => { this.loading.delete(key) }); this.loading.set(key, load) }
      cached = await load
    }
    this.keep(path, cached)
    const { history, retained } = cached
    return {
      messages: history.messages,
      stitch(current) { const view: Stitched = { messages: [...history.messages], keys: [...history.keys] }; stitchWindow(view, current, true, retained); return view.messages },
    }
  }

  private async read(path: string, parts: readonly ArchivePart[], stamp: string): Promise<CachedArchive> {
    const history: Stitched = { messages: [], keys: [] }
    // A record can sit in both files when a pass stopped between writing one and removing the other.
    const compressed = parts.some(p => p.path.endsWith('.zst')), seen = new Set<number | bigint>()
    let retained: number | undefined, skipped = 0, bytes = 0
    const ingest = (line: Buffer): void => {
      bytes += line.byteLength
      if (line.every(byte => byte <= 0x20)) return
      if (compressed) {
        const digest = Bun.hash(line)
        if (seen.has(digest)) return
        seen.add(digest)
      }
      const rec = parseRecord(line), rows = rec?.messages
      if (!rec || !Array.isArray(rows) || rows.some(r => !r || typeof r !== 'object' || typeof (r as { role?: unknown }).role !== 'string')) { skipped += 1; return }
      stitchWindow(history, rows as Message[], false, retained)
      const v = rec.retained_messages
      retained = typeof v === 'number' && Number.isSafeInteger(v) && v >= 0 ? v : undefined
    }
    for (const part of parts) for await (const line of archiveLines(part.path)) ingest(line)
    if (skipped) this.report(`Conversation archive ${path}: skipped ${skipped} unreadable record${skipped === 1 ? '' : 's'}; the file is preserved for recovery`)
    if (bytes >= COLLECT_BYTES) Bun.gc(true)
    return { stamp, bytes, history, retained }
  }

  /** Most recently used last. One archive over the budget may stay, alone, for as long as it is in use. */
  private keep(path: string, entry: CachedArchive): void {
    this.cache.delete(path)
    this.cache.set(path, entry)
    const total = (): number => [...this.cache.values()].reduce((sum, e) => sum + e.bytes, 0)
    while (this.cache.size > 2 || (this.cache.size > 1 && total() > MAX_CACHE_BYTES)) this.cache.delete(this.cache.keys().next().value!)
    clearTimeout(this.expiry)
    this.expiry = setTimeout(() => {
      const large = total() >= COLLECT_BYTES
      this.cache.clear()
      if (large) Bun.gc(true)
    }, this.keepMs)
    this.expiry.unref?.()
  }

  /** Archives currently held in memory. */
  get held(): number { return this.cache.size }
}
