// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { appendFile, mkdir } from 'node:fs/promises'
import type { JsonValue } from '../types/toolCalls.js'

export interface DaemonLogOutput { write(chunk: string): void | Promise<void> }
export interface DaemonLogFiles { appendText(path: string, content: string): Promise<void>; ensureDirectory(directory: string): Promise<void> }
export type DaemonLogFields = Readonly<Record<string, JsonValue>>
export type DaemonLogRecord = Readonly<Record<string, JsonValue>>
export interface DaemonLoggerOptions {
  readonly clock: () => Date; readonly directory: string
  readonly files?: DaemonLogFiles; readonly output: DaemonLogOutput
}

export class BunDaemonLogFiles implements DaemonLogFiles {
  async appendText(path: string, content: string): Promise<void> { await appendFile(path, content, 'utf8') }
  async ensureDirectory(directory: string): Promise<void> { await mkdir(directory, { recursive: true }) }
}

interface PendingDaemonLog { readonly date: string; readonly event: string; readonly level: string; readonly record: DaemonLogRecord }

export class DaemonLogger {
  readonly #clock: () => Date
  readonly #directory: string
  readonly #files: DaemonLogFiles
  readonly #output: DaemonLogOutput
  #closed = false
  #currentPath: string | undefined
  #directoryReady = false
  #tail: Promise<void> = Promise.resolve()

  constructor(options: DaemonLoggerOptions) {
    this.#directory = requiredDirectory(options.directory)
    this.#clock = options.clock; this.#output = options.output; this.#files = options.files ?? new BunDaemonLogFiles()
  }

  get currentPath(): string | undefined { return this.#currentPath }

  async log(level: string, event: string, fields: DaemonLogFields = {}): Promise<DaemonLogRecord> {
    if (this.#closed) throw new Error('daemon logger is closed')
    const pending = pendingRecord(this.#clock, level, event, fields)
    const op = this.#tail.then(() => this.writePending(pending))
    this.#tail = op.catch(() => undefined)
    await op
    return pending.record
  }

  info(event: string, fields: DaemonLogFields = {}): Promise<DaemonLogRecord> { return this.log('info', event, fields) }
  error(event: string, fields: DaemonLogFields = {}): Promise<DaemonLogRecord> { return this.log('error', event, fields) }
  async close(): Promise<void> { this.#closed = true; await this.#tail }

  private async writePending(pending: PendingDaemonLog): Promise<void> {
    if (!this.#directoryReady) { await this.#files.ensureDirectory(this.#directory); this.#directoryReady = true }
    const target = daemonLogPath(this.#directory, pending.date)
    await this.#files.appendText(target, `${JSON.stringify(pending.record)}\n`)
    this.#currentPath = target
    await this.#output.write(`[${pending.level}] ${pending.event}\n`)
  }
}

export function daemonLogPath(directory: string, date: string): string {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) throw new TypeError('daemon log date must use YYYY-MM-DD format')
  const dir = requiredDirectory(directory)
  return dir === '/' ? `/daemon-${date}.jsonl` : `${dir}/daemon-${date}.jsonl`
}

function pendingRecord(clock: () => Date, level: string, event: string, fields: DaemonLogFields): PendingDaemonLog {
  const now = clock()
  if (!(now instanceof Date) || !Number.isFinite(now.getTime())) throw new TypeError('daemon logger clock must return a valid Date')
  const ts = now.toISOString(), normLevel = requiredLabel(level, 'daemon log level'), normEvent = requiredLabel(event, 'daemon log event')
  const copied: Record<string, JsonValue> = {}
  for (const [k, v] of Object.entries(fields)) copied[k] = copyJsonValue(v)
  return { date: ts.slice(0, 10), level: normLevel, event: normEvent, record: Object.freeze({ ts, level: normLevel, event: normEvent, ...copied }) }
}

function requiredDirectory(value: string): string {
  if (typeof value !== 'string' || !value.trim()) throw new TypeError('daemon log directory must be a non-empty string')
  return value.replace(/\/+$/, '') || '/'
}
function requiredLabel(value: string, name: string): string {
  if (typeof value !== 'string' || !value.trim() || /[\r\n]/.test(value)) throw new TypeError(`${name} must be a non-empty single-line string`)
  return value
}
function copyJsonValue(value: unknown): JsonValue {
  if (value === null || typeof value === 'boolean' || typeof value === 'string') return value
  if (typeof value === 'number') { if (Number.isFinite(value)) return value; throw new TypeError('daemon log fields must contain JSON-serializable values') }
  if (Array.isArray(value)) return Object.freeze(value.map(copyJsonValue)) as unknown as JsonValue
  if (typeof value === 'object') {
    const proto = Object.getPrototypeOf(value)
    if (proto === Object.prototype || proto === null) {
      const copied: Record<string, JsonValue> = {}
      for (const [k, v] of Object.entries(value as Record<string, unknown>)) copied[k] = copyJsonValue(v)
      return Object.freeze(copied) as JsonValue
    }
  }
  throw new TypeError('daemon log fields must contain JSON-serializable values')
}
