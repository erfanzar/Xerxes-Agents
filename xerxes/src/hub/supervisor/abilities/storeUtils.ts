// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database, SQLQueryBindings, Statement } from 'bun:sqlite'
import { lstat, realpath } from 'node:fs/promises'
import { isAbsolute, relative, sep } from 'node:path'

import { redactString } from '../../../security/redact.js'

export const CONTROL_CHAR_RE = /[\u0000-\u001f\u007f]/
export const PROTECTED_PATH_SEGMENT_RE =
  /^(?:\.git|\.ssh|\.env(?:\..+)?|credentials(?:\..+)?|id_rsa(?:\..+)?|id_ed25519(?:\..+)?)$/i

/** Per-store prepared statement cache avoiding repeated db.query wrapper allocations. */
export class StmtCache {
  private readonly cache = new Map<string, Statement<unknown, SQLQueryBindings[]>>()
  constructor(readonly db: Database) {}
  q<R = unknown, P extends SQLQueryBindings[] = SQLQueryBindings[]>(sql: string): Statement<R, P> {
    let stmt = this.cache.get(sql)
    if (stmt === undefined) { stmt = this.db.query(sql) as Statement<unknown, SQLQueryBindings[]>; this.cache.set(sql, stmt) }
    return stmt as unknown as Statement<R, P>
  }
  tx<T>(fn: () => T): T { return this.db.transaction(fn).immediate() }
  clear(): void { this.cache.clear() }
}

/** Single unref'd wake timer helper shared by wakes, schedules, dots, and disk monitors. */
export class ScheduledTimer {
  private timer: ReturnType<typeof setTimeout> | undefined
  clear(): void { if (this.timer !== undefined) { clearTimeout(this.timer); this.timer = undefined } }
  arm(delayMs: number, fn: () => void): void {
    this.clear()
    this.timer = setTimeout(fn, Math.max(1, Math.min(2_147_483_647, delayMs)))
    this.timer.unref?.()
  }
}

export const sha256Hex = (value: string): string => new Bun.CryptoHasher('sha256').update(value).digest('hex')
export const escapeUntrustedJson = (value: unknown): string =>
  JSON.stringify(value).replaceAll('<', '\\u003c').replaceAll('>', '\\u003e').replaceAll('`', '\\u0060')

export function fencedJsonContext<T>(header: string, footer: string, items: readonly T[], maxBytes: number, format: (item: T) => unknown): string {
  const wrapper = Buffer.byteLength(header) + Buffer.byteLength(footer) + 2
  if (items.length === 0 || wrapper > maxBytes) return ''
  const out: string[] = []
  let used = wrapper
  for (const item of items) {
    const piece = escapeUntrustedJson(format(item)), extra = Buffer.byteLength(piece) + (out.length > 0 ? 1 : 0)
    if (used + extra > maxBytes) continue
    out.push(piece); used += extra
  }
  return out.length === 0 ? '' : `${header}[${out.join(',')}]${footer}`
}

export function clipText(value: string, maxChars: number, redact = false): string {
  const clean = (redact ? redactString(value) : value).replace(/[\0\r\n\t]+/g, ' ').replace(/\s+/g, ' ').trim()
  return clean.length <= maxChars ? clean : `${clean.slice(0, Math.max(0, maxChars - 1))}…`
}

export function clipUtf8Bytes(text: string, maxBytes: number): { readonly text: string; readonly truncated: boolean } {
  if (Buffer.byteLength(text, 'utf8') <= maxBytes) return { text, truncated: false }
  let lo = 0, hi = text.length
  while (lo < hi) { const mid = Math.ceil((lo + hi) / 2); if (Buffer.byteLength(text.slice(0, mid), 'utf8') <= maxBytes) lo = mid; else hi = mid - 1 }
  return { text: text.slice(0, lo), truncated: true }
}

export function parseJsonArray(raw: string | undefined): unknown[] {
  if (raw === undefined) return []
  try { const v: unknown = JSON.parse(raw); return Array.isArray(v) ? v : [] } catch { return [] }
}
export const parseStringArray = (raw: string | undefined): readonly string[] =>
  parseJsonArray(raw).filter((x): x is string => typeof x === 'string')

export function requireBoundedBytes(text: string, maxBytes: number, label: string): string {
  const t = text.trim()
  if (t === '' || Buffer.byteLength(t) > maxBytes) throw new Error(`${label} must contain 1..${maxBytes} bytes`)
  return t
}
export function requireBoundedChars(value: string, maxLen: number, message: string, forbidControl = true): string {
  const t = value.trim()
  if (t === '' || t.length > maxLen || (forbidControl && CONTROL_CHAR_RE.test(t))) throw new Error(message)
  return t
}
export function requireInt(value: number, min: number, max: number, label: string): void {
  if (!Number.isSafeInteger(value) || value < min || value > max) throw new Error(`${label} must be an integer from ${min} to ${max}`)
}
export function requireEnum<T extends string>(value: string, allowed: readonly T[], message: string): T {
  if (!(allowed as readonly string[]).includes(value)) throw new Error(message)
  return value as T
}
export function assertScopeFields(scope: { readonly owner: string; readonly thread: string; readonly workspace: string }, message: string, checkControl = true): void {
  if ([scope.owner, scope.thread, scope.workspace].some(v => v.trim() === '' || v.length > 200 || (checkControl && CONTROL_CHAR_RE.test(v)))) {
    throw new Error(message)
  }
}
export function boundedAbort(signal: AbortSignal | undefined, timeoutMs: number): AbortSignal {
  const deadline = AbortSignal.timeout(timeoutMs)
  return signal === undefined ? deadline : AbortSignal.any([signal, deadline])
}

export interface StreamBudget { remaining: number; truncated: boolean }
export async function readBoundedStream(
  stream: ReadableStream<Uint8Array>,
  maxBytesOrBudget: number | StreamBudget,
  opts: { readonly signal?: AbortSignal; readonly cancelOnTruncate?: boolean; readonly onTruncate?: () => void; readonly redact?: boolean; readonly trim?: boolean } = {},
): Promise<{ readonly text: string; readonly truncated: boolean }> {
  const budget: StreamBudget = typeof maxBytesOrBudget === 'number' ? { remaining: maxBytesOrBudget, truncated: false } : maxBytesOrBudget
  const chunks: Uint8Array[] = [], reader = stream.getReader()
  const onAbort = () => { void reader.cancel().catch(() => {}) }
  opts.signal?.addEventListener('abort', onAbort, { once: true })
  if (opts.signal?.aborted) onAbort()
  try {
    while (true) {
      opts.signal?.throwIfAborted()
      const { done, value } = await reader.read()
      if (done) break
      const take = Math.max(0, Math.min(budget.remaining, value.byteLength))
      if (take > 0) { chunks.push(value.subarray(0, take)); budget.remaining -= take }
      if (value.byteLength > take) {
        budget.truncated = true
        opts.onTruncate?.()
        if (opts.cancelOnTruncate || opts.onTruncate) { await reader.cancel().catch(() => {}); break }
      }
    }
    opts.signal?.throwIfAborted()
  } finally { opts.signal?.removeEventListener('abort', onAbort); reader.releaseLock() }
  let text = Buffer.concat(chunks).toString('utf8')
  if (opts.redact) text = redactString(text)
  if (opts.trim) text = text.trim()
  return { text, truncated: budget.truncated }
}

export const isErrno = (error: unknown, code: string): boolean =>
  typeof error === 'object' && error !== null && (error as NodeJS.ErrnoException).code === code
export function isWithinRoot(canonicalRoot: string, candidate: string): boolean {
  if (candidate === canonicalRoot) return true
  const rel = relative(canonicalRoot, candidate)
  return rel !== '' && rel !== '..' && !rel.startsWith(`..${sep}`) && !isAbsolute(rel)
}
export const isStrictlyInsideRoot = (canonicalRoot: string, candidate: string): boolean =>
  candidate !== canonicalRoot && isWithinRoot(canonicalRoot, candidate)
export const formatFileRevision = (stat: { readonly ino: number; readonly size: number; readonly mtimeMs: number }): string =>
  `fs:${stat.ino}:${stat.size}:${Math.trunc(stat.mtimeMs)}`
export async function resolveCanonicalDir(rawPath: string, invalidMsg: string, notDirMsg: string): Promise<string> {
  if (typeof rawPath !== 'string' || rawPath.trim() === '' || /[\0\r\n]/.test(rawPath) || !isAbsolute(rawPath)) throw new Error(invalidMsg)
  const canonical = await realpath(rawPath)
  if (!(await lstat(canonical)).isDirectory()) throw new Error(notDirMsg)
  return canonical
}
