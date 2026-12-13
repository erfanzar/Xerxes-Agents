// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { appendFile, mkdir, rename, stat } from 'node:fs/promises'
import { dirname } from 'node:path'

import { errorMessage } from '../core/parse.js'
import type { AuditEvent } from './events.js'

const AUDIT_FILE_MODE = 0o600
const AUDIT_DIRECTORY_MODE = 0o700

export interface AuditCollector { emit(event: AuditEvent): void; flush(): void }
export interface DrainableAuditCollector { drain(): Promise<void> }
export interface ClosableAuditCollector { close(): Promise<void> }
export interface AuditTextSink { flush?(): void; write(value: string): void }
export interface InMemoryCollectorOptions { readonly maxEvents?: number }
export interface JSONLSinkOptions { readonly maxBytes?: number; readonly maxFiles?: number; readonly maxQueueSize?: number; readonly flushIntervalMs?: number }

export const isDrainableCollector = (c: AuditCollector): c is AuditCollector & DrainableAuditCollector => typeof (c as Partial<DrainableAuditCollector>).drain === 'function'
export const isClosableCollector = (c: AuditCollector): c is AuditCollector & ClosableAuditCollector => typeof (c as Partial<ClosableAuditCollector>).close === 'function'

export class InMemoryCollector implements AuditCollector {
  static readonly MAX_IN_MEMORY_EVENTS = 10_000
  private events: AuditEvent[] = []
  private head = 0
  readonly maxEvents: number

  constructor(options: InMemoryCollectorOptions = {}) {
    const max = options.maxEvents ?? InMemoryCollector.MAX_IN_MEMORY_EVENTS
    if (!Number.isInteger(max) || max <= 0) throw new Error('InMemoryCollector maxEvents must be a positive integer')
    this.maxEvents = max
  }

  emit(event: AuditEvent): void {
    this.events.push(event)
    const count = this.events.length - this.head
    if (count > this.maxEvents) {
      this.head += count - this.maxEvents
      if (this.head >= 64 && this.head * 2 >= this.events.length) { this.events = this.events.slice(this.head); this.head = 0 }
    }
  }

  flush(): void {}
  get size(): number { return this.events.length - this.head }
  getEvents(): AuditEvent[] { return this.events.slice(this.head) }
  getEventsByType(eventType: string): AuditEvent[] { return this.getEvents().filter(e => e.eventType === eventType) }
  clear(): void { this.events = []; this.head = 0 }
}

export class JSONLSinkCollector implements AuditCollector {
  static readonly DEFAULT_MAX_BYTES = 10 * 1024 * 1024
  static readonly DEFAULT_MAX_FILES = 5
  static readonly DEFAULT_MAX_QUEUE_SIZE = 10_000
  static readonly DEFAULT_FLUSH_INTERVAL_MS = 250

  private closed = false
  private readonly filePath: string | undefined
  private readonly stream: AuditTextSink | undefined
  private readonly maxBytes: number; private readonly maxFiles: number
  private readonly maxQueueSize: number; private readonly flushIntervalMs: number
  private queue: string[] = []
  private draining: Promise<void> | undefined
  private flushTimer: ReturnType<typeof setTimeout> | undefined
  private warnTimer: ReturnType<typeof setTimeout> | undefined
  private currentSize: number | undefined
  private dirEnsured = false
  private dropped = 0; private writeFailures = 0; private lastWriteError: unknown
  private warnedDropped = 0; private warnedFailedBatches = 0

  constructor(sink: string | AuditTextSink, options: JSONLSinkOptions = {}) {
    this.maxBytes = checkPosInt(options.maxBytes, JSONLSinkCollector.DEFAULT_MAX_BYTES, 'maxBytes')
    this.maxFiles = checkPosInt(options.maxFiles, JSONLSinkCollector.DEFAULT_MAX_FILES, 'maxFiles')
    this.maxQueueSize = checkPosInt(options.maxQueueSize, JSONLSinkCollector.DEFAULT_MAX_QUEUE_SIZE, 'maxQueueSize')
    this.flushIntervalMs = checkPosInt(options.flushIntervalMs, JSONLSinkCollector.DEFAULT_FLUSH_INTERVAL_MS, 'flushIntervalMs')
    if (typeof sink === 'string') { this.filePath = sink; this.stream = undefined }
    else { this.filePath = undefined; this.stream = sink }
  }

  get droppedEvents(): number { return this.dropped }
  get failedWriteBatches(): number { return this.writeFailures }
  get lastError(): unknown { return this.lastWriteError }
  get pendingCount(): number { return this.queue.length }

  emit(event: AuditEvent): void {
    if (this.closed) throw new Error('Cannot emit to a closed audit collector')
    const line = `${event.toJson()}\n`
    if (this.filePath === undefined) { this.stream?.write(line); return }
    if (this.queue.length >= this.maxQueueSize) { this.dropped += 1; this.queueDurabilityWarning(); return }
    this.queue.push(line)
    if (this.flushTimer === undefined) {
      this.flushTimer = setTimeout(() => { this.flushTimer = undefined; void this.drain() }, this.flushIntervalMs)
      this.flushTimer.unref?.()
    }
  }

  flush(): void {
    if (this.filePath !== undefined) { void this.drain(); return }
    if (!this.closed) this.stream?.flush?.()
  }

  drain(): Promise<void> {
    if (this.filePath === undefined) { if (!this.closed) this.stream?.flush?.(); return Promise.resolve() }
    if (this.draining !== undefined) return this.draining.then(() => this.drain())
    if (this.queue.length === 0) return Promise.resolve()
    const batch = this.queue; this.queue = []
    this.draining = this.writeBatch(batch.join(''))
      .catch((error: unknown) => { this.writeFailures += 1; this.lastWriteError = error; this.queueDurabilityWarning() })
      .finally(() => { this.draining = undefined })
    return this.draining.then(() => this.drain())
  }

  async close(): Promise<void> {
    if (this.closed) return
    this.closed = true
    if (this.flushTimer !== undefined) { clearTimeout(this.flushTimer); this.flushTimer = undefined }
    if (this.warnTimer !== undefined) { clearTimeout(this.warnTimer); this.warnTimer = undefined }
    try {
      if (this.filePath !== undefined) await this.drain()
      else this.stream?.flush?.()
    } finally { this.reportDurabilityLoss() }
  }

  private queueDurabilityWarning(): void {
    if (this.warnTimer !== undefined) return
    this.warnTimer = setTimeout(() => { this.warnTimer = undefined; this.reportDurabilityLoss() }, 0)
    this.warnTimer.unref?.()
  }

  private reportDurabilityLoss(): void {
    const droppedInc = this.dropped - this.warnedDropped
    const failInc = this.writeFailures - this.warnedFailedBatches
    if (droppedInc <= 0 && failInc <= 0) return
    this.warnedDropped = this.dropped; this.warnedFailedBatches = this.writeFailures
    const parts = [`audit durability loss on ${this.filePath ?? 'caller-owned sink'}:`]
    if (droppedInc > 0) parts.push(`dropped ${droppedInc} audit event(s) because the queue was full`)
    if (failInc > 0) {
      parts.push(`${failInc} audit write batch(es) failed`)
      if (this.lastWriteError !== undefined) parts.push(`last error: ${errorMessage(this.lastWriteError)}`)
    }
    console.warn(parts.join(' '))
  }

  private async writeBatch(data: string): Promise<void> {
    const path = this.filePath!
    if (!this.dirEnsured) { await mkdir(dirname(path), { recursive: true, mode: AUDIT_DIRECTORY_MODE }); this.dirEnsured = true }
    const bytes = Buffer.byteLength(data, 'utf8')
    this.currentSize ??= await stat(path).then(s => s.size, () => 0)
    if (this.currentSize > 0 && this.currentSize + bytes > this.maxBytes) {
      for (let i = this.maxFiles - 1; i >= 1; i -= 1) await rename(`${path}.${i}`, `${path}.${i + 1}`).catch(() => {})
      await rename(path, `${path}.1`).catch(() => {})
      this.currentSize = 0
    }
    await appendFile(path, data, { encoding: 'utf8', mode: AUDIT_FILE_MODE })
    this.currentSize += bytes
  }
}

function checkPosInt(value: number | undefined, fallback: number, name: string): number {
  if (value === undefined) return fallback
  if (!Number.isInteger(value) || value <= 0) throw new Error(`JSONLSinkCollector ${name} must be a positive integer`)
  return value
}

export class CompositeCollector implements AuditCollector {
  private readonly collectors: AuditCollector[]
  constructor(collectors: Iterable<AuditCollector> = []) { this.collectors = Array.from(collectors) }
  add(collector: AuditCollector): void { this.collectors.push(collector) }

  emit(event: AuditEvent): void { this.runSync(c => c.emit(event)) }
  flush(): void { this.runSync(c => c.flush()) }

  async drain(): Promise<void> {
    const errors: unknown[] = []
    for (const c of this.collectors) {
      try { if (isDrainableCollector(c)) await c.drain(); else c.flush() } catch (e) { errors.push(e) }
    }
    rethrowCollectorErrors(errors)
  }

  async close(): Promise<void> {
    const errors: unknown[] = []
    for (const c of this.collectors) {
      if (isClosableCollector(c)) try { await c.close() } catch (e) { errors.push(e) }
    }
    rethrowCollectorErrors(errors)
  }

  private runSync(fn: (c: AuditCollector) => void): void {
    const errors: unknown[] = []
    for (const c of this.collectors) try { fn(c) } catch (e) { errors.push(e) }
    rethrowCollectorErrors(errors)
  }
}

function rethrowCollectorErrors(errors: readonly unknown[]): void {
  if (errors.length === 1) throw errors[0]
  if (errors.length > 1) throw new AggregateError(errors, 'Multiple audit collectors failed')
}
