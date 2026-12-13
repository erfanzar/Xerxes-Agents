// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { lstat, readFile } from 'node:fs/promises'
import { isCompactionSummaryMessage } from '../context/compressor.js'
import { decodeMaybeZstdUtf8 } from '../session/zstdTranscriptCodec.js'
import type { DaemonSession } from './runtime.js'

type Message = DaemonSession['messages'][number]
interface Stitched { readonly messages: Message[]; readonly keys: string[] }
export interface ArchivedHistory { readonly messages: readonly Message[]; stitch(current: readonly Message[]): Message[] }

const MAX_ARCHIVE_BYTES = 256 * 1024 * 1024, MAX_CACHE_BYTES = 64 * 1024 * 1024, RECORD_START = '{"archived_at"'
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

function parseRecord(line: string): Record<string, unknown> | undefined {
  for (let start = 0; start >= 0; start = line.indexOf(RECORD_START, start + 1)) {
    try { const r: unknown = JSON.parse(start ? line.slice(start) : line); return r && typeof r === 'object' ? r as Record<string, unknown> : undefined }
    catch { /* try next opener */ }
  }
  return undefined
}

export class ArchiveHistory {
  private cache = new Map<string, { stamp: string; bytes: number; history: Stitched; retained: number | undefined }>()
  constructor(private readonly report: (warning: string) => void = warning => console.error(warning)) {}

  async messages(path: string | undefined, current: readonly Message[]): Promise<Message[]> {
    const archived = await this.archived(path)
    return archived ? archived.stitch(current) : [...current]
  }

  async archived(path: string | undefined): Promise<ArchivedHistory | undefined> {
    if (!path) return undefined
    let resolvedPath = path, info = await lstatOrMissing(resolvedPath)
    if (!info && !resolvedPath.endsWith('.zst')) {
      const zstPath = `${resolvedPath}.zst`, zstInfo = await lstatOrMissing(zstPath)
      if (zstInfo) { resolvedPath = zstPath; info = zstInfo }
    }
    if (!info) return undefined
    if (!info.isFile()) throw new Error('Conversation archive must be a regular file')
    if (info.size > MAX_ARCHIVE_BYTES) throw new Error('Conversation archive exceeds 256 MiB; export it before loading older history')
    const stamp = `${info.ino}:${info.size}:${info.mtimeMs}`
    let cached = this.cache.get(resolvedPath)
    if (cached?.stamp !== stamp) {
      const history: Stitched = { messages: [], keys: [] }
      let retained: number | undefined, skipped = 0
      const ingest = (line: string): void => {
        if (!line.trim()) return
        const rec = parseRecord(line), rows = rec?.messages
        if (!rec || !Array.isArray(rows) || rows.some(r => !r || typeof r !== 'object' || typeof (r as { role?: unknown }).role !== 'string')) { skipped += 1; return }
        stitchWindow(history, rows as Message[], false, retained)
        const v = rec.retained_messages
        retained = typeof v === 'number' && Number.isSafeInteger(v) && v >= 0 ? v : undefined
      }
      if (resolvedPath.endsWith('.zst')) {
        for (const line of decodeMaybeZstdUtf8(await readFile(resolvedPath)).split('\n')) ingest(line)
      } else {
        let pending = ''
        const reader = Bun.file(resolvedPath).stream().pipeThrough(new TextDecoderStream()).getReader()
        try {
          for (let chunk = await reader.read(); !chunk.done; chunk = await reader.read()) {
            pending += chunk.value
            for (let nl = pending.indexOf('\n'); nl >= 0; nl = pending.indexOf('\n')) { ingest(pending.slice(0, nl)); pending = pending.slice(nl + 1) }
          }
        } finally { await reader.cancel(); reader.releaseLock() }
      }
      if (skipped) this.report(`Conversation archive ${resolvedPath}: skipped ${skipped} unreadable record${skipped === 1 ? '' : 's'}; the file is preserved for recovery`)
      cached = { stamp, bytes: info.size, history, retained }
      this.cache.delete(resolvedPath)
      if (info.size <= MAX_CACHE_BYTES) this.cache.set(resolvedPath, cached)
      while (this.cache.size > 2 || [...this.cache.values()].reduce((s, e) => s + e.bytes, 0) > MAX_CACHE_BYTES) this.cache.delete(this.cache.keys().next().value!)
    }
    const { history, retained } = cached
    return {
      messages: history.messages,
      stitch(current) { const view: Stitched = { messages: [...history.messages], keys: [...history.keys] }; stitchWindow(view, current, true, retained); return view.messages },
    }
  }
}
