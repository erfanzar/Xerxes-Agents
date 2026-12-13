// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { appendFileSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { appendFile, readFile, stat, writeFile } from 'node:fs/promises'

import { atomicWriteText, atomicWriteTextSync, isAlreadyExistsError } from '../core/atomicFs.js'
import { ValidationError } from '../core/errors.js'
import { isRecord } from '../core/parse.js'
import { isEnoent } from './pathSafety.js'

export interface FileToolContext { readonly sessionId?: string }
export interface FileReadRecord { readonly digest: string; readonly mtimeMs: number; readonly partialView: boolean; readonly size: number; readonly snapshot: string | undefined }
export interface PersistedFileRead { readonly digest: string; readonly mtime_ms: number; readonly partial: boolean; readonly path: string; readonly size: number }
export interface FileStateTrackerOptions { readonly maxEntries?: number; readonly maxSnapshotBytes?: number; readonly maxTotalEntries?: number }
export interface RecordFileReadOptions { readonly mtimeMs: number; readonly partialView: boolean; readonly size: number }
export type FileWriteMode = 'overwrite' | 'targeted'
export interface GuardedWriteRequest {
  readonly absolutePath: string; readonly beforeCommit?: (previous: string, next: string) => Promise<void> | void
  readonly displayPath: string; readonly mode: FileWriteMode; readonly sessionId: string | undefined
  readonly toolName: string; readonly transform: (current: string) => string
}
export interface GuardedWriteResult { readonly changed: boolean; readonly next: string; readonly previous: string; readonly staleNotice: string | undefined }
export interface GuardedCreateRequest { readonly absolutePath: string; readonly content: string; readonly displayPath: string; readonly sessionId: string | undefined }
export interface RecordedAppendRequest { readonly absolutePath: string; readonly sessionId: string | undefined; readonly text: string }
export interface TrackedFreshnessCheck {
  readonly absolutePath: string; readonly currentContent: string; readonly displayPath: string
  readonly mtimeMs: number; readonly sessionId: string | undefined; readonly size: number; readonly toolName: string
}

export const FILE_READS_METADATA_KEY = 'file_reads'
const DEFAULT_MAX_ENTRIES = 200
const DEFAULT_MAX_TOTAL_ENTRIES = DEFAULT_MAX_ENTRIES * 20
const DEFAULT_MAX_SNAPSHOT_BYTES = 64 * 1_024
const MAX_REPORTED_LINES = 12
const MAX_REPORTED_LINE_CHARS = 160
const KILL_SWITCH = ' (set XERXES_FILE_FRESHNESS=off to disable this check)'

export const fileReadsForMetadata = (sessionId: string | undefined, tracker: FileStateTracker = fileStateTracker): PersistedFileRead[] =>
  sessionId ? tracker.serializeSession(sessionId).map(e => ({ ...e })) : []

export const hydrateFileReadsFromMetadata = (
  sessionId: string,
  metadata: Record<string, unknown> | undefined,
  tracker: FileStateTracker = fileStateTracker,
): number => (metadata === undefined ? 0 : tracker.hydrateSession(sessionId, metadata[FILE_READS_METADATA_KEY]))

export class FileStateTracker {
  private readonly sessions = new Map<string, Map<string, FileReadRecord>>()
  private readonly maxEntries: number
  private readonly maxSnapshotBytes: number
  private readonly maxTotalEntries: number
  private total = 0

  constructor(options: FileStateTrackerOptions = {}) {
    this.maxEntries = posInt(options.maxEntries, DEFAULT_MAX_ENTRIES)
    this.maxSnapshotBytes = posInt(options.maxSnapshotBytes, DEFAULT_MAX_SNAPSHOT_BYTES)
    this.maxTotalEntries = Math.max(this.maxEntries, posInt(options.maxTotalEntries, DEFAULT_MAX_TOTAL_ENTRIES))
  }

  get size(): number { return this.total }

  peek(sessionId: string, absolutePath: string): FileReadRecord | undefined {
    const records = this.sessions.get(sessionId), record = records?.get(absolutePath)
    if (!records || !record) return undefined
    records.delete(absolutePath); records.set(absolutePath, record)
    this.touchSession(sessionId, records)
    return record
  }

  record(sessionId: string, absolutePath: string, content: string, options: RecordFileReadOptions): void {
    const snapshot = options.partialView || content.length > this.maxSnapshotBytes || content.includes('\0') ? undefined : content
    this.store(sessionId, absolutePath, { digest: digestOf(content), mtimeMs: options.mtimeMs, partialView: options.partialView, size: options.size, snapshot })
    this.enforceTotal(sessionId)
  }

  forget(sessionId: string, absolutePath: string): boolean {
    const records = this.sessions.get(sessionId)
    if (!records?.delete(absolutePath)) return false
    this.total -= 1
    if (records.size === 0) this.sessions.delete(sessionId)
    return true
  }

  clearSession(sessionId: string): number {
    const records = this.sessions.get(sessionId)
    if (!records) return 0
    this.sessions.delete(sessionId); this.total -= records.size
    return records.size
  }

  clear(): void { this.sessions.clear(); this.total = 0 }

  serializeSession(sessionId: string): readonly PersistedFileRead[] {
    return [...(this.sessions.get(sessionId) ?? [])].map(([path, r]) => ({ path, digest: r.digest, mtime_ms: r.mtimeMs, partial: r.partialView, size: r.size }))
  }

  hydrateSession(sessionId: string, raw: unknown): number {
    if (!Array.isArray(raw)) return 0
    let restored = 0
    for (const entry of raw) {
      if (!isRecord(entry)) continue
      const { path, digest, mtime_ms: mtimeMs, size, partial } = entry
      if (typeof path !== 'string' || !path || typeof digest !== 'string' || !digest
        || typeof mtimeMs !== 'number' || !Number.isFinite(mtimeMs)
        || typeof size !== 'number' || !Number.isFinite(size)) continue
      this.store(sessionId, path, { digest, mtimeMs, partialView: partial !== false, size, snapshot: undefined })
      restored += 1
    }
    this.enforceTotal(sessionId)
    return restored
  }

  pathsForSession(sessionId: string): string[] { return [...(this.sessions.get(sessionId)?.keys() ?? [])] }

  private store(sessionId: string, absolutePath: string, record: FileReadRecord): void {
    const records = this.sessions.get(sessionId) ?? new Map<string, FileReadRecord>()
    this.touchSession(sessionId, records)
    if (records.delete(absolutePath)) this.total -= 1
    records.set(absolutePath, record); this.total += 1
    while (records.size > this.maxEntries) {
      const oldest = records.keys().next().value
      if (oldest === undefined) break
      records.delete(oldest); this.total -= 1
    }
  }

  private touchSession(sessionId: string, records: Map<string, FileReadRecord>): void {
    this.sessions.delete(sessionId); this.sessions.set(sessionId, records)
  }

  private enforceTotal(activeSessionId: string): void {
    for (const sessionId of [...this.sessions.keys()]) {
      if (this.total <= this.maxTotalEntries) return
      if (sessionId !== activeSessionId) this.clearSession(sessionId)
    }
  }
}

export const fileStateTracker = new FileStateTracker()
let configuredFreshnessEnforcement: boolean | undefined

export function setFileFreshnessEnforcement(enabled: boolean | undefined): void { configuredFreshnessEnforcement = enabled }
export function isFileFreshnessEnforced(environment: Readonly<Record<string, string | undefined>> = process.env): boolean {
  return booleanFlag(environment.XERXES_FILE_FRESHNESS) ?? configuredFreshnessEnforcement ?? true
}

const pathLocks = new Map<string, Promise<void>>()
async function withPathLock<T>(path: string, fn: () => Promise<T>): Promise<T> {
  const prev = pathLocks.get(path)
  let release!: () => void
  const next = new Promise<void>(r => { release = r })
  pathLocks.set(path, next)
  if (prev) await prev
  try { return await fn() } finally { if (pathLocks.get(path) === next) pathLocks.delete(path); release() }
}

type StatBrief = { readonly mtimeMs: number; readonly size: number }

function recordPostWrite(tracker: FileStateTracker, sessionId: string | undefined, path: string, content: string, st: StatBrief): void {
  if (sessionId) tracker.record(sessionId, path, content, { mtimeMs: st.mtimeMs, partialView: false, size: st.size })
}

function checkWriteFreshness(request: GuardedWriteRequest, tracker: FileStateTracker, stats: StatBrief, previous: string): string | undefined {
  const session = request.sessionId
  if (!session || !isFileFreshnessEnforced()) return undefined
  const drift = assessDrift(tracker.peek(session, request.absolutePath), stats, previous)
  if (!drift) return undefined
  if (request.mode === 'overwrite' || drift.report === undefined) {
    throw new ValidationError('file_path', refusalMessage(drift, request), request.displayPath)
  }
  return `[stale-read] ${request.displayPath} changed on disk after you read it; the edit was applied to the current contents. What changed since your read:\n${drift.report}`
}

function rethrowCreateError(error: unknown, displayPath: string): never {
  if (isAlreadyExistsError(error)) throw new ValidationError('file_path', 'already exists; pass overwrite=true to replace it', displayPath)
  throw error
}

export function guardedWrite(request: GuardedWriteRequest, tracker: FileStateTracker = fileStateTracker): GuardedWriteResult {
  const stats = statSync(request.absolutePath), previous = readFileSync(request.absolutePath, 'utf8')
  const staleNotice = checkWriteFreshness(request, tracker, stats, previous)
  const next = request.transform(previous), changed = next !== previous
  if (changed) atomicWriteSync(request.absolutePath, next, stats.mode)
  if (request.sessionId) recordPostWrite(tracker, request.sessionId, request.absolutePath, next, changed ? statSync(request.absolutePath) : stats)
  return { changed, next, previous, staleNotice }
}

export function guardedWriteAsync(request: GuardedWriteRequest, tracker: FileStateTracker = fileStateTracker): Promise<GuardedWriteResult> {
  return withPathLock(request.absolutePath, async () => {
    const stats = await stat(request.absolutePath), previous = await readFile(request.absolutePath, 'utf8')
    const staleNotice = checkWriteFreshness(request, tracker, stats, previous)
    const next = request.transform(previous), changed = next !== previous
    if (changed) {
      if (request.beforeCommit) await request.beforeCommit(previous, next)
      await atomicWriteText(request.absolutePath, next, { mode: stats.mode })
    }
    if (request.sessionId) recordPostWrite(tracker, request.sessionId, request.absolutePath, next, changed ? await stat(request.absolutePath) : stats)
    return { changed, next, previous, staleNotice }
  })
}

export function guardedCreate(request: GuardedCreateRequest, tracker: FileStateTracker = fileStateTracker): void {
  try { writeFileSync(request.absolutePath, request.content, { flag: 'wx' }) } catch (error) { rethrowCreateError(error, request.displayPath) }
  if (request.sessionId) recordPostWrite(tracker, request.sessionId, request.absolutePath, request.content, statSync(request.absolutePath))
}

export function guardedCreateAsync(request: GuardedCreateRequest, tracker: FileStateTracker = fileStateTracker): Promise<void> {
  return withPathLock(request.absolutePath, async () => {
    try { await writeFile(request.absolutePath, request.content, { flag: 'wx' }) } catch (error) { rethrowCreateError(error, request.displayPath) }
    if (request.sessionId) recordPostWrite(tracker, request.sessionId, request.absolutePath, request.content, await stat(request.absolutePath))
  })
}

export function recordedAppend(request: RecordedAppendRequest, tracker: FileStateTracker = fileStateTracker): void {
  const session = request.sessionId
  let before: string | undefined
  if (session) {
    let stats: StatBrief | undefined
    try { stats = statSync(request.absolutePath) } catch (e) { if (!isEnoent(e)) throw e }
    if (!stats) before = ''
    else {
      const prior = tracker.peek(session, request.absolutePath)
      if (prior) { const cur = readFileSync(request.absolutePath, 'utf8'); if (!assessDrift(prior, stats, cur)) before = cur }
    }
  }
  appendFileSync(request.absolutePath, request.text, 'utf8')
  if (session && before !== undefined) recordPostWrite(tracker, session, request.absolutePath, before + request.text, statSync(request.absolutePath))
}

export function recordedAppendAsync(request: RecordedAppendRequest, tracker: FileStateTracker = fileStateTracker): Promise<void> {
  return withPathLock(request.absolutePath, async () => {
    const session = request.sessionId
    let before: string | undefined
    if (session) {
      let stats: StatBrief | undefined
      try { stats = await stat(request.absolutePath) } catch (e) { if (!isEnoent(e)) throw e }
      if (!stats) before = ''
      else {
        const prior = tracker.peek(session, request.absolutePath)
        if (prior) { const cur = await readFile(request.absolutePath, 'utf8'); if (!assessDrift(prior, stats, cur)) before = cur }
      }
    }
    await appendFile(request.absolutePath, request.text, 'utf8')
    if (session && before !== undefined) recordPostWrite(tracker, session, request.absolutePath, before + request.text, await stat(request.absolutePath))
  })
}

export const withStaleNotice = (notice: string | undefined, message: string): string => notice === undefined ? message : `${notice}\n\n${message}`
export function atomicWriteSync(targetPath: string, contents: string, mode: number): void { atomicWriteTextSync(targetPath, contents, { mode }) }

export function assertTrackedFileFresh(check: TrackedFreshnessCheck, tracker: FileStateTracker = fileStateTracker): void {
  if (!check.sessionId || !isFileFreshnessEnforced()) return
  const record = tracker.peek(check.sessionId, check.absolutePath)
  if (!record) return
  const drift = assessDrift(record, { mtimeMs: check.mtimeMs, size: check.size }, check.currentContent)
  if (!drift) return
  const tail = drift.report === undefined ? '' : `. What changed since your read:\n${drift.report}`
  throw new ValidationError('patch', `${check.toolName} refused "${check.displayPath}" because it changed on disk after you read it; read "${check.displayPath}" again before patching it${KILL_SWITCH}${tail}`, check.displayPath)
}

export function recordFileRead(
  context: FileToolContext | undefined, absolutePath: string, content: string, options: RecordFileReadOptions, tracker: FileStateTracker = fileStateTracker,
): void {
  if (context?.sessionId) tracker.record(context.sessionId, absolutePath, content, options)
}

interface FileDrift { readonly reason: 'modified' | 'never-read'; readonly report: string | undefined }

function assessDrift(record: FileReadRecord | undefined, stats: StatBrief, current: string): FileDrift | undefined {
  if (!record) return { reason: 'never-read', report: undefined }
  if ((record.mtimeMs >= stats.mtimeMs && record.size === stats.size) || digestOf(current) === record.digest) return undefined
  return { reason: 'modified', report: record.snapshot === undefined ? undefined : describeChange(record.snapshot, current) }
}

function refusalMessage(drift: FileDrift, request: GuardedWriteRequest): string {
  if (drift.reason === 'never-read') return `${request.toolName} requires reading "${request.displayPath}" first — read the file, then retry${KILL_SWITCH}`
  if (drift.report === undefined) return `changed on disk after you read it, and your read covered only part of the file so the changes cannot be summarised here; read it again before rewriting it${KILL_SWITCH}`
  return `changed on disk after you read it, and a whole-file write would discard those changes; read it again before rewriting it${KILL_SWITCH}. What changed since your read:\n${drift.report}`
}

export function describeChange(before: string, after: string): string {
  const a = before.split('\n'), b = after.split('\n')
  let head = 0, tail = 0
  while (head < a.length && head < b.length && a[head] === b[head]) head += 1
  while (tail < a.length - head && tail < b.length - head && a[a.length - 1 - tail] === b[b.length - 1 - tail]) tail += 1
  const removed = a.slice(head, a.length - tail), added = b.slice(head, b.length - tail)
  const render = (mark: string, lines: readonly string[]) => [
    ...lines.slice(0, MAX_REPORTED_LINES).map(l => mark + (l.length <= MAX_REPORTED_LINE_CHARS ? l : `${l.slice(0, MAX_REPORTED_LINE_CHARS)}…`)),
    ...(lines.length > MAX_REPORTED_LINES ? [`${mark}… (${lines.length - MAX_REPORTED_LINES} more lines)`] : []),
  ]
  return [`at line ${head + 1}: -${removed.length} +${added.length}`, ...render('-', removed), ...render('+', added)].join('\n')
}

function digestOf(content: string): string { return new Bun.CryptoHasher('sha256').update(content).digest('hex').slice(0, 32) }
function booleanFlag(raw: string | undefined): boolean | undefined {
  if (raw === undefined) return undefined
  const n = raw.trim().toLowerCase()
  return n === '0' || n === 'false' || n === 'off' || n === 'no' ? false : n === '1' || n === 'true' || n === 'on' || n === 'yes' ? true : undefined
}
function posInt(value: number | undefined, fallback: number): number { return value !== undefined && Number.isInteger(value) && value > 0 ? value : fallback }
