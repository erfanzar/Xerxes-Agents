// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { asRecord, isRecord } from '../core/parse.js'

export interface ReadStreamLinesOptions {
  readonly maxLineBytes?: number
  readonly onAfterChunk?: () => boolean | Promise<boolean> | void
  readonly onChunk?: (chunk: Uint8Array) => void
  readonly onOversize?: (rawLine: string) => boolean | Promise<boolean | void> | void
  readonly onReader?: (reader: ReadableStreamDefaultReader<Uint8Array> | undefined) => void
  readonly shouldStop?: () => boolean
}

export const shortId = (): string => crypto.randomUUID().replaceAll('-', '')

export function safeJsonStringify(value: unknown, fallback = ''): string {
  try { return JSON.stringify(value) ?? fallback } catch { return String(value) }
}

export function readStr(rec: Readonly<Record<string, unknown>>, ...keys: readonly string[]): string {
  for (const k of keys) { const v = rec[k]; if (typeof v === 'string' && v.length > 0) return v }
  return ''
}

export const readOptStr = (rec: Readonly<Record<string, unknown>>, ...keys: readonly string[]): string | undefined =>
  readStr(rec, ...keys) || undefined

export function readNonNegNum(rec: Readonly<Record<string, unknown>>, ...keys: readonly string[]): number | undefined {
  for (const k of keys) { const v = rec[k]; if (typeof v === 'number' && Number.isFinite(v) && v >= 0) return v }
  return undefined
}

export const readMeta = (rec: Readonly<Record<string, unknown>>): Record<string, unknown> | undefined =>
  asRecord(rec._meta) ?? asRecord(rec.meta)

export function readArr(rec: Readonly<Record<string, unknown>>, ...keys: readonly string[]): readonly unknown[] | undefined {
  for (const k of keys) if (Array.isArray(rec[k])) return rec[k] as readonly unknown[]
  return undefined
}

export function readStringMap(raw: unknown): Record<string, string> | undefined {
  if (!isRecord(raw)) return undefined
  const out: Record<string, string> = {}
  let count = 0
  for (const [k, v] of Object.entries(raw)) if (typeof v === 'string') { out[k] = v; count += 1 }
  return count > 0 ? out : undefined
}

export function mergeEnv(extra?: Readonly<Record<string, string | undefined>>): Record<string, string> {
  const out: Record<string, string> = {}
  for (const [k, v] of Object.entries({ ...process.env, ...(extra ?? {}) })) if (typeof v === 'string') out[k] = v
  return out
}

export async function raceWithUnrefTimeout(work: Promise<unknown>, timeoutMs: number): Promise<void> {
  let timer: ReturnType<typeof setTimeout> | undefined
  try {
    await Promise.race([work, new Promise<void>(resolve => { timer = setTimeout(resolve, timeoutMs); timer.unref?.() })])
  } finally { if (timer !== undefined) clearTimeout(timer) }
}

/** Stream NDJSON/lines using an index cursor (O(1) tail slice per chunk). */
export async function readStreamLines(
  stream: ReadableStream<Uint8Array>,
  onLine: (line: string) => void | Promise<void>,
  options: ReadStreamLinesOptions = {},
): Promise<void> {
  const reader = stream.getReader()
  options.onReader?.(reader)
  const decoder = new TextDecoder()
  let buffer = ''
  try {
    while (!options.shouldStop?.()) {
      const { done, value } = await reader.read()
      if (done) break
      options.onChunk?.(value)
      buffer += decoder.decode(value, { stream: true })
      let start = 0, nl: number, stopped = false
      while ((nl = buffer.indexOf('\n', start)) >= 0) {
        const rawLine = buffer.slice(start, nl)
        start = nl + 1
        if (options.maxLineBytes !== undefined && Buffer.byteLength(rawLine, 'utf8') > options.maxLineBytes) {
          const stop = await options.onOversize?.(rawLine)
          if (stop || options.shouldStop?.()) { stopped = true; break }
          continue
        }
        const trimmed = rawLine.trim()
        if (trimmed) {
          const res = onLine(trimmed)
          if (res instanceof Promise) await res
        }
        if (options.shouldStop?.()) { stopped = true; break }
      }
      if (start > 0) buffer = buffer.slice(start)
      if (stopped || options.shouldStop?.()) { await reader.cancel().catch(() => undefined); break }
      if (options.onAfterChunk) {
        const stop = await options.onAfterChunk()
        if (stop || options.shouldStop?.()) { await reader.cancel().catch(() => undefined); break }
      }
    }
    buffer += decoder.decode()
    const tail = buffer.trim()
    if (tail && !options.shouldStop?.()) {
      const res = onLine(tail)
      if (res instanceof Promise) await res
    }
  } finally {
    options.onReader?.(undefined)
    try { reader.releaseLock() } catch { /* already closed */ }
  }
}

export async function drainStreamText(stream: ReadableStream<Uint8Array>, sink: string[]): Promise<void> {
  const reader = stream.getReader()
  const decoder = new TextDecoder()
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      sink.push(decoder.decode(value, { stream: true }))
    }
    const tail = decoder.decode()
    if (tail) sink.push(tail)
  } catch { /* ignore cancellation */ } finally {
    try { reader.releaseLock() } catch { /* already released */ }
  }
}
