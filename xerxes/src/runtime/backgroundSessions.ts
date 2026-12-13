// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { nonNegativeInteger } from '../core/parse.js'

export const BackgroundStatus = Object.freeze({
  PENDING: 'pending', RUNNING: 'running', SUCCEEDED: 'succeeded', FAILED: 'failed', CANCELLED: 'cancelled',
} as const)
export type BackgroundStatus = (typeof BackgroundStatus)[keyof typeof BackgroundStatus]

export interface BackgroundSession {
  readonly error: string; readonly finishedAt: number; readonly id: string; readonly metadata: Readonly<Record<string, unknown>>
  readonly prompt: string; readonly result: string; readonly startedAt: number; readonly status: BackgroundStatus
}

export type BackgroundRunFn = (session: BackgroundSession, signal: AbortSignal) => string | Promise<string>
export type RunFn = BackgroundRunFn

export interface BackgroundSessionManagerOptions {
  readonly idFactory?: () => string; readonly maxCompleted?: number; readonly maxConcurrent?: number
  readonly now?: () => number; readonly runner: BackgroundRunFn
}

export interface SubmitBackgroundSessionOptions { readonly metadata?: Readonly<Record<string, unknown>>; readonly sessionId?: string }
export interface ShutdownBackgroundSessionsOptions { readonly cancelRunning?: boolean; readonly timeoutMs?: number }
export interface WaitForBackgroundSessionOptions { readonly settled?: boolean; readonly timeoutMs?: number }

interface ActiveSession { readonly controller: AbortController; readonly promise: Promise<void>; readonly token: number }

interface MutableBackgroundSession {
  readonly completion: PromiseWithResolvers<void>; error: string; finishedAt: number; readonly id: string
  readonly metadata: Readonly<Record<string, unknown>>; readonly prompt: string; result: string
  readonly sequence: number; readonly settled: PromiseWithResolvers<void>; startedAt: number; status: BackgroundStatus
}

const DEFAULT_MAX_COMPLETED = 100, DEFAULT_MAX_CONCURRENT = 4, DEFAULT_SHUTDOWN_TIMEOUT_MS = 5_000, MAX_ID_ATTEMPTS = 100

/** Detached background task queue with FIFO concurrency control and cooperative cancellation. */
export class BackgroundSessionManager {
  private readonly active = new Map<string, ActiveSession>()
  private readonly sessions = new Map<string, MutableBackgroundSession>()
  private readonly queue: string[] = []
  private readonly idFactory: () => string
  private readonly maxCompleted: number
  private readonly maxConcurrent: number
  private readonly now: () => number
  private readonly runner: BackgroundRunFn
  private sequence = 0
  private shuttingDown = false
  private shutdownCleanupPromise: Promise<void> | undefined
  private token = 0

  constructor(options: BackgroundSessionManagerOptions) {
    this.runner = options.runner
    this.maxConcurrent = clampInt(options.maxConcurrent ?? DEFAULT_MAX_CONCURRENT, 'maxConcurrent', 1)
    this.maxCompleted = clampInt(options.maxCompleted ?? DEFAULT_MAX_COMPLETED, 'maxCompleted', 0)
    this.idFactory = options.idFactory ?? defaultSessionId
    this.now = options.now ?? (() => Date.now() / 1_000)
  }

  get size(): number { return this.sessions.size }
  get runningCount(): number { return this.active.size }

  submit(prompt: string, options: SubmitBackgroundSessionOptions = {}): BackgroundSession {
    if (this.shuttingDown) throw new Error('manager is shutting down')
    if (typeof prompt !== 'string') throw new TypeError('prompt must be a string')
    const id = options.sessionId === undefined ? this.nextId() : reqText(options.sessionId, 'sessionId')
    if (this.sessions.has(id)) throw new Error('background session already exists: ' + id)
    const record: MutableBackgroundSession = {
      id, prompt, status: BackgroundStatus.PENDING, result: '', error: '', startedAt: 0, finishedAt: 0,
      metadata: freezeRecord(options.metadata ?? {}),
      completion: Promise.withResolvers<void>(), settled: Promise.withResolvers<void>(), sequence: this.sequence++,
    }
    this.sessions.set(id, record); this.queue.push(id); this.drain()
    return snapshot(record)
  }

  get(sessionId: string): BackgroundSession | undefined { const r = this.sessions.get(sessionId); return r === undefined ? undefined : snapshot(r) }
  listSessions(): BackgroundSession[] { return [...this.sessions.values()].map(snapshot) }
  list_sessions(): BackgroundSession[] { return this.listSessions() }

  cancel(sessionId: string): boolean {
    const record = this.sessions.get(sessionId)
    if (!record || (record.status !== BackgroundStatus.PENDING && record.status !== BackgroundStatus.RUNNING)) return false
    this.finish(record, BackgroundStatus.CANCELLED, '', '')
    const active = this.active.get(sessionId)
    if (active) active.controller.abort(new Error('Background session cancelled'))
    else { record.settled.resolve(); this.pruneCompleted(); this.drain() }
    return true
  }

  async wait(sessionId: string, options: WaitForBackgroundSessionOptions = {}): Promise<BackgroundSession | undefined> {
    const record = this.sessions.get(sessionId)
    if (!record) return undefined
    await waitWithTimeout(options.settled ? record.settled.promise : record.completion.promise, options.timeoutMs)
    return snapshot(record)
  }

  shutdown(options: ShutdownBackgroundSessionsOptions = {}): Promise<void> {
    const timeoutMs = nonNegativeInteger(options.timeoutMs ?? DEFAULT_SHUTDOWN_TIMEOUT_MS, 'timeoutMs')
    const cancelRunning = options.cancelRunning ?? false
    if (typeof cancelRunning !== 'boolean') throw new TypeError('cancelRunning must be a boolean')
    this.shuttingDown = true
    this.shutdownCleanupPromise ??= this.performShutdown()
    if (cancelRunning) for (const r of this.sessions.values()) if (r.status === BackgroundStatus.RUNNING) this.cancel(r.id)
    return waitWithTimeout(this.shutdownCleanupPromise, timeoutMs)
  }

  private async performShutdown(): Promise<void> {
    for (const r of [...this.sessions.values()]) if (r.status === BackgroundStatus.PENDING) this.cancel(r.id)
    await Promise.allSettled([...this.active.values()].map(e => e.promise))
    this.pruneCompleted()
  }

  private drain(): void {
    if (this.shuttingDown) return
    while (this.active.size < this.maxConcurrent) {
      let next: MutableBackgroundSession | undefined
      while (this.queue.length && !next) { const id = this.queue.shift(); const rec = id ? this.sessions.get(id) : undefined; if (rec?.status === BackgroundStatus.PENDING) next = rec }
      if (!next) return
      this.start(next)
    }
  }

  private start(record: MutableBackgroundSession): void {
    record.status = BackgroundStatus.RUNNING; record.startedAt = this.timestamp()
    const controller = new AbortController(), token = ++this.token, snap = snapshot(record)
    const promise = Promise.resolve()
      .then(() => this.runner(snap, controller.signal))
      .then(result => this.succeed(record.id, token, result), error => this.fail(record.id, token, error))
      .catch(error => this.fail(record.id, token, error))
      .finally(() => this.settle(record.id, token))
    this.active.set(record.id, { controller, promise, token })
  }

  private succeed(id: string, token: number, result: unknown): void {
    const r = this.currentRecord(id, token)
    if (!r || r.status === BackgroundStatus.CANCELLED) return
    if (typeof result !== 'string') { this.fail(id, token, new TypeError('background runner must return a string')); return }
    this.finish(r, BackgroundStatus.SUCCEEDED, result, '')
  }

  private fail(id: string, token: number, error: unknown): void {
    const r = this.currentRecord(id, token)
    if (r && r.status !== BackgroundStatus.CANCELLED) this.finish(r, BackgroundStatus.FAILED, '', error instanceof Error ? `${error.name}: ${error.message}` : `Error: ${String(error)}`)
  }

  private settle(id: string, token: number): void {
    const cur = this.active.get(id)
    if (!cur || cur.token !== token) return
    this.active.delete(id)
    const r = this.sessions.get(id)
    if (r) {
      if (r.status === BackgroundStatus.RUNNING) this.finish(r, BackgroundStatus.FAILED, '', 'Error: background runner settled without a result')
      if (r.finishedAt === 0 && isTerminal(r.status)) r.finishedAt = this.timestamp()
      r.settled.resolve()
    }
    this.pruneCompleted(); this.drain()
  }

  private currentRecord(id: string, token: number): MutableBackgroundSession | undefined {
    const a = this.active.get(id); return a && a.token === token ? this.sessions.get(id) : undefined
  }

  private finish(r: MutableBackgroundSession, status: BackgroundStatus, result: string, error: string): void {
    r.status = status; r.result = result; r.error = error; r.finishedAt = this.timestamp(); r.completion.resolve()
  }

  private pruneCompleted(): void {
    const completed = [...this.sessions.values()].filter(r => isTerminal(r.status) && !this.active.has(r.id))
      .sort((a, b) => a.finishedAt - b.finishedAt || a.sequence - b.sequence)
    for (const r of completed.slice(0, Math.max(0, completed.length - this.maxCompleted))) this.sessions.delete(r.id)
  }

  private nextId(): string {
    for (let i = 0; i < MAX_ID_ATTEMPTS; i += 1) { const id = reqText(this.idFactory(), 'background session id'); if (!this.sessions.has(id)) return id }
    throw new Error('background session id factory produced too many duplicate identifiers')
  }

  private timestamp(): number {
    const v = this.now()
    if (!Number.isFinite(v) || v < 0) throw new RangeError('background session clock must return a non-negative finite epoch timestamp')
    return v
  }
}

const snapshot = (r: MutableBackgroundSession): BackgroundSession => Object.freeze({
  id: r.id, prompt: r.prompt, status: r.status, result: r.result, error: r.error, startedAt: r.startedAt, finishedAt: r.finishedAt, metadata: freezeRecord(r.metadata),
})
const isTerminal = (s: BackgroundStatus): boolean => s === BackgroundStatus.SUCCEEDED || s === BackgroundStatus.FAILED || s === BackgroundStatus.CANCELLED
const defaultSessionId = (): string => crypto.randomUUID().replaceAll('-', '').slice(0, 12)
const clampInt = (v: number, name: string, min: number): number => { if (!Number.isFinite(v)) throw new RangeError(`${name} must be finite`); return Math.max(min, Math.trunc(v)) }
const reqText = (v: unknown, name: string): string => { if (typeof v !== 'string' || !v) throw new TypeError(`${name} must be a non-empty string`); return v }

async function waitWithTimeout(promise: Promise<void>, timeoutMs: number | undefined): Promise<void> {
  if (timeoutMs === undefined) { await promise; return }
  const timeout = nonNegativeInteger(timeoutMs, 'timeoutMs')
  if (timeout === 0) return
  let timer: ReturnType<typeof setTimeout> | undefined
  try { await Promise.race([promise, new Promise<void>(resolve => { timer = setTimeout(resolve, timeout); timer.unref?.() })]) }
  finally { if (timer !== undefined) clearTimeout(timer) }
}

const freezeValue = (v: unknown): unknown =>
  Array.isArray(v) ? Object.freeze(v.map(freezeValue)) : v instanceof Date ? v.toISOString() : v && typeof v === 'object' ? freezeRecord(v as Record<string, unknown>) : v

function freezeRecord(record: Readonly<Record<string, unknown>>): Readonly<Record<string, unknown>> {
  const copy: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(record)) copy[k] = freezeValue(v)
  return Object.freeze(copy)
}
