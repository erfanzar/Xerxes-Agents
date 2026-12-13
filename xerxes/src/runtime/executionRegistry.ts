// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { asRecord, errorMessage, nonNegativeInteger } from '../core/parse.js'
import { resolveToolCapabilities, type ToolCapabilities } from '../executors/toolRegistry.js'

export const EntryKind = Object.freeze({ COMMAND: 'command', TOOL: 'tool' } as const)
export type EntryKind = (typeof EntryKind)[keyof typeof EntryKind]

export const ExecutionStatus = Object.freeze({
  PENDING: 'pending', RUNNING: 'running', SUCCESS: 'success', FAILURE: 'failure', FAILED: 'failure', PARTIAL: 'partial', CANCELLED: 'cancelled',
} as const)
export type ExecutionStatus = (typeof ExecutionStatus)[keyof typeof ExecutionStatus]

export type EntryHandler = (inputs: Readonly<Record<string, unknown>>, signal?: AbortSignal) => unknown | Promise<unknown>
export type ExecutionRunner = (record: ExecutionRecord, signal: AbortSignal) => unknown | Promise<unknown>

export interface RegistryEntry {
  readonly capabilities?: ToolCapabilities; readonly category: string; readonly description: string
  readonly handler: EntryHandler | undefined; readonly kind: EntryKind; readonly name: string
  readonly safe: boolean; readonly schema: Readonly<Record<string, unknown>> | undefined; readonly sourceHint: string
}

export interface RegistryEntryOptions {
  readonly capabilities?: Partial<ToolCapabilities>; readonly category?: string; readonly description?: string
  readonly safe?: boolean; readonly schema?: Readonly<Record<string, unknown>>; readonly sourceHint?: string
}

export interface ExecutionResult {
  readonly durationMs: number; readonly error: string; readonly handled: boolean
  readonly kind: EntryKind; readonly name: string; readonly result: string
}

export interface RouteMatch { readonly description: string; readonly kind: EntryKind; readonly name: string; readonly score: number; readonly sourceHint: string }

export interface ExecutionRecord {
  readonly createdAt: number; readonly durationMs: number; readonly entryKind: EntryKind; readonly entryName: string
  readonly error: string; readonly finishedAt: number; readonly id: string; readonly inputs: Readonly<Record<string, unknown>>
  readonly metadata: Readonly<Record<string, unknown>>; readonly result: string; readonly startedAt: number; readonly status: ExecutionStatus
}

export interface ExecutionRegistryOptions {
  readonly idFactory?: () => string; readonly maxCompleted?: number; readonly maxConcurrent?: number
  readonly now?: () => number; readonly monotonicNow?: () => number; readonly runner?: ExecutionRunner
}

export interface SubmitExecutionOptions { readonly executionId?: string; readonly metadata?: Readonly<Record<string, unknown>> }
export interface WaitForExecutionOptions { readonly settled?: boolean; readonly timeoutMs?: number }
export interface ShutdownExecutionRegistryOptions { readonly cancelRunning?: boolean; readonly timeoutMs?: number }

interface ActiveExecution { readonly controller: AbortController; readonly promise: Promise<void>; readonly token: number }

interface MutableExecutionRecord {
  readonly completion: PromiseWithResolvers<void>; readonly createdAt: number; durationMs: number
  readonly entryKind: EntryKind; readonly entryName: string; error: string; finishedAt: number; readonly id: string
  readonly inputs: Readonly<Record<string, unknown>>; readonly metadata: Readonly<Record<string, unknown>>
  result: string; readonly sequence: number; readonly settled: PromiseWithResolvers<void>
  startedAt: number; startedMonotonic: number; status: ExecutionStatus
}

const DEFAULT_MAX_COMPLETED = 100, DEFAULT_MAX_CONCURRENT = 4, DEFAULT_SHUTDOWN_TIMEOUT_MS = 5_000, MAX_ID_ATTEMPTS = 100
const BOOL_CAP_KEYS = ['concurrencySafe', 'defer', 'destructive', 'openWorld', 'readOnly'] as const

/** Unified command/tool catalog and detached FIFO execution ledger. */
export class ExecutionRegistry {
  private readonly active = new Map<string, ActiveExecution>()
  private readonly commands = new Map<string, RegistryEntry>()
  private readonly tools = new Map<string, RegistryEntry>()
  private readonly records = new Map<string, MutableExecutionRecord>()
  private readonly queue: string[] = []
  private readonly idFactory: () => string
  private readonly maxCompleted: number
  private readonly maxConcurrent: number
  private readonly monotonicNow: () => number
  private readonly now: () => number
  private readonly runner: ExecutionRunner | undefined
  private sequence = 0
  private shuttingDown = false
  private shutdownCleanupPromise: Promise<void> | undefined
  private token = 0

  constructor(options: ExecutionRegistryOptions = {}) {
    this.idFactory = options.idFactory ?? defaultExecutionId
    this.maxConcurrent = clampInt(options.maxConcurrent ?? DEFAULT_MAX_CONCURRENT, 'maxConcurrent', 1)
    this.maxCompleted = clampInt(options.maxCompleted ?? DEFAULT_MAX_COMPLETED, 'maxCompleted', 0)
    this.now = options.now ?? (() => Date.now() / 1_000)
    this.monotonicNow = options.monotonicNow ?? (() => performance.now())
    this.runner = options.runner
  }

  get commandCount(): number { return this.commands.size }
  get toolCount(): number { return this.tools.size }
  get executionCount(): number { return this.records.size }
  get runningCount(): number { return this.active.size }

  registerCommand(name: string, handler: EntryHandler | undefined = undefined, options: RegistryEntryOptions = {}): void {
    const entry = makeEntry(name, EntryKind.COMMAND, handler, options)
    this.commands.set(entry.name.toLowerCase(), entry)
  }

  registerTool(name: string, handler: EntryHandler | undefined = undefined, options: RegistryEntryOptions = {}): void {
    const entry = makeEntry(name, EntryKind.TOOL, handler, options)
    this.tools.set(entry.name, entry)
  }

  registerFromAgentFunctions(functions: readonly unknown[]): void {
    for (const value of functions) {
      const record = asRecord(value), fn = asRecord(record?.function)
      const name = stringField(record?.name) ?? stringField(fn?.name)
      if (!name) continue
      const description = stringField(record?.description) ?? stringField(fn?.description) ?? ''
      const callable = typeof record?.callable_func === 'function' ? record.callable_func : typeof record?.handler === 'function' ? record.handler : undefined
      const capabilities = capabilityFields(asRecord(record?.capabilities))
      const category = stringField(record?.category), sourceHint = stringField(record?.sourceHint) ?? stringField(record?.source_hint)
      this.registerTool(name, callable ? inputs => callable(inputs) : undefined, {
        description,
        ...(capabilities === undefined ? {} : { capabilities }),
        ...(record?.safe === true ? { safe: true } : {}),
        ...(category === undefined ? {} : { category }),
        ...(sourceHint === undefined ? {} : { sourceHint }),
      })
    }
  }

  toolCapabilities(name: string): ToolCapabilities { return this.tools.get(name)?.capabilities ?? resolveToolCapabilities(name) }
  getCommand(name: string): RegistryEntry | undefined { const e = this.commands.get(name.toLowerCase()); return e === undefined ? undefined : copyEntry(e) }
  getTool(name: string): RegistryEntry | undefined { const e = this.tools.get(name); return e === undefined ? undefined : copyEntry(e) }

  listCommands(category?: string): RegistryEntry[] {
    return [...this.commands.values()].filter(e => category === undefined || e.category === category)
      .sort((a, b) => a.name.localeCompare(b.name)).map(copyEntry)
  }

  listTools(options: { readonly category?: string; readonly safeOnly?: boolean } = {}): RegistryEntry[] {
    return [...this.tools.values()]
      .filter(e => (options.category === undefined || e.category === options.category) && (!options.safeOnly || e.safe))
      .sort((a, b) => a.name.localeCompare(b.name)).map(copyEntry)
  }

  route(prompt: string, limit = 5): RouteMatch[] {
    const bounded = nonNegativeInteger(limit, 'limit')
    if (bounded === 0) return []
    const tokens = new Set(prompt.replace(/[/_-]/g, ' ').split(/\s+/).map(t => t.toLowerCase()).filter(t => t.length > 1))
    if (!tokens.size) return []
    return [...this.commands.values(), ...this.tools.values()]
      .map(e => ({ name: e.name, kind: e.kind, score: scoreEntry(e, tokens), sourceHint: e.sourceHint, description: e.description }))
      .filter(m => m.score > 0).sort((a, b) => b.score - a.score || a.name.localeCompare(b.name)).slice(0, bounded).map(m => Object.freeze(m))
  }

  executeCommand(name: string, inputs: Readonly<Record<string, unknown>> = {}): Promise<ExecutionResult> {
    return this.executeEntry(this.commands.get(name.toLowerCase()), name, EntryKind.COMMAND, inputs)
  }

  executeTool(name: string, inputs: Readonly<Record<string, unknown>> = {}): Promise<ExecutionResult> {
    return this.executeEntry(this.tools.get(name), name, EntryKind.TOOL, inputs)
  }

  submitCommand(name: string, inputs: Readonly<Record<string, unknown>> = {}, options: SubmitExecutionOptions = {}): ExecutionRecord {
    return this.submit(EntryKind.COMMAND, name, inputs, options)
  }

  submitTool(name: string, inputs: Readonly<Record<string, unknown>> = {}, options: SubmitExecutionOptions = {}): ExecutionRecord {
    return this.submit(EntryKind.TOOL, name, inputs, options)
  }

  submit(kind: EntryKind, name: string, inputs: Readonly<Record<string, unknown>> = {}, options: SubmitExecutionOptions = {}): ExecutionRecord {
    if (this.shuttingDown) throw new Error('execution registry is shutting down')
    const requestedName = reqText(name, 'name'), entry = this.lookup(kind, requestedName)
    const id = options.executionId === undefined ? this.nextId() : reqText(options.executionId, 'executionId')
    if (this.records.has(id)) throw new Error('execution record already exists: ' + id)
    const record: MutableExecutionRecord = {
      id, entryKind: kind, entryName: entry?.name ?? requestedName, inputs: freezeRecord(inputs), metadata: freezeRecord(options.metadata ?? {}),
      status: ExecutionStatus.PENDING, result: '', error: '', createdAt: this.timestamp(), startedAt: 0, finishedAt: 0, durationMs: 0, startedMonotonic: -1,
      completion: Promise.withResolvers<void>(), settled: Promise.withResolvers<void>(), sequence: this.sequence++,
    }
    this.records.set(id, record)
    this.queue.push(id)
    this.drain()
    return executionSnapshot(record)
  }

  getExecution(executionId: string): ExecutionRecord | undefined { const r = this.records.get(executionId); return r === undefined ? undefined : executionSnapshot(r) }
  listExecutions(): ExecutionRecord[] { return [...this.records.values()].map(executionSnapshot) }

  cancelExecution(executionId: string): boolean {
    const record = this.records.get(executionId)
    if (!record || (record.status !== ExecutionStatus.PENDING && record.status !== ExecutionStatus.RUNNING)) return false
    this.complete(record, ExecutionStatus.CANCELLED, '', '')
    const active = this.active.get(executionId)
    if (active) active.controller.abort(new Error('Execution cancelled'))
    else { record.settled.resolve(); this.pruneCompleted(); this.drain() }
    return true
  }

  async waitExecution(executionId: string, options: WaitForExecutionOptions = {}): Promise<ExecutionRecord | undefined> {
    const record = this.records.get(executionId)
    if (!record) return undefined
    await waitWithTimeout(options.settled ? record.settled.promise : record.completion.promise, options.timeoutMs)
    return executionSnapshot(record)
  }

  shutdown(options: ShutdownExecutionRegistryOptions = {}): Promise<void> {
    const timeoutMs = nonNegativeInteger(options.timeoutMs ?? DEFAULT_SHUTDOWN_TIMEOUT_MS, 'timeoutMs')
    const cancelRunning = options.cancelRunning ?? false
    if (typeof cancelRunning !== 'boolean') throw new TypeError('cancelRunning must be a boolean')
    this.shuttingDown = true
    this.shutdownCleanupPromise ??= this.performShutdown()
    if (cancelRunning) for (const r of this.records.values()) if (r.status === ExecutionStatus.RUNNING) this.cancelExecution(r.id)
    return waitWithTimeout(this.shutdownCleanupPromise, timeoutMs)
  }

  toolSchemas(): ReadonlyArray<Readonly<Record<string, unknown>>> {
    return [...this.tools.values()].map(e => e.schema !== undefined ? freezeRecord(e.schema) : Object.freeze({
      name: e.name, description: e.description || `Execute ${e.name}`, input_schema: Object.freeze({ type: 'object', properties: Object.freeze({}) }),
    }))
  }

  summary(): string {
    const lines = ['# Execution Registry', '', `Commands: ${this.commandCount}`, `Tools: ${this.toolCount}`, '']
    if (this.commands.size) { lines.push('## Commands', ...this.listCommands().map(e => `- \`/${e.name}\` — ${e.description}`), '') }
    if (this.tools.size) { lines.push('## Tools', ...this.listTools().map(e => `- \`${e.name}\`${e.safe ? ' [safe]' : ''} — ${e.description}`)) }
    return lines.join('\n')
  }

  private async performShutdown(): Promise<void> {
    for (const r of [...this.records.values()]) if (r.status === ExecutionStatus.PENDING) this.cancelExecution(r.id)
    await Promise.allSettled([...this.active.values()].map(v => v.promise))
    this.pruneCompleted()
  }

  private async executeEntry(entry: RegistryEntry | undefined, requestedName: string, kind: EntryKind, inputs: Readonly<Record<string, unknown>>, signal?: AbortSignal): Promise<ExecutionResult> {
    if (entry === undefined) return Object.freeze({ name: requestedName, kind, handled: false, result: `Unknown ${kind}: ${requestedName}`, durationMs: 0, error: '' })
    if (entry.handler === undefined) return Object.freeze({ name: entry.name, kind: entry.kind, handled: false, result: `No handler registered for ${entry.kind}: ${entry.name}`, durationMs: 0, error: '' })
    const start = this.monotonicTimestamp()
    try {
      if (signal?.aborted) throw signal.reason ?? new Error('Execution cancelled')
      const result = await entry.handler(freezeRecord(inputs), signal)
      return Object.freeze({ name: entry.name, kind: entry.kind, handled: true, result: stringifyResult(result), durationMs: Math.max(0, this.monotonicTimestamp() - start), error: '' })
    } catch (error) {
      return Object.freeze({ name: entry.name, kind: entry.kind, handled: false, result: '', durationMs: Math.max(0, this.monotonicTimestamp() - start), error: errorMessage(error) })
    }
  }

  private lookup(kind: EntryKind, name: string): RegistryEntry | undefined {
    return kind === EntryKind.COMMAND ? this.commands.get(name.toLowerCase()) : this.tools.get(name)
  }

  private drain(): void {
    if (this.shuttingDown) return
    while (this.active.size < this.maxConcurrent) {
      let next: MutableExecutionRecord | undefined
      while (this.queue.length && !next) { const id = this.queue.shift(); const rec = id ? this.records.get(id) : undefined; if (rec?.status === ExecutionStatus.PENDING) next = rec }
      if (!next) return
      this.start(next)
    }
  }

  private start(record: MutableExecutionRecord): void {
    record.status = ExecutionStatus.RUNNING; record.startedAt = this.timestamp(); record.startedMonotonic = this.monotonicTimestamp()
    const controller = new AbortController(), token = ++this.token, snap = executionSnapshot(record)
    const promise = Promise.resolve()
      .then(() => this.runner ? this.runner(snap, controller.signal) : this.runRegistered(snap, controller.signal))
      .then(result => this.succeed(record.id, token, result), error => this.fail(record.id, token, error))
      .catch(error => this.fail(record.id, token, error))
      .finally(() => this.settle(record.id, token))
    this.active.set(record.id, { controller, promise, token })
  }

  private async runRegistered(record: ExecutionRecord, signal: AbortSignal): Promise<string> {
    const result = await this.executeEntry(this.lookup(record.entryKind, record.entryName), record.entryName, record.entryKind, record.inputs, signal)
    if (!result.handled) throw new Error(result.error || result.result)
    return result.result
  }

  private succeed(id: string, token: number, value: unknown): void {
    const r = this.currentRecord(id, token)
    if (r && r.status !== ExecutionStatus.CANCELLED) this.complete(r, ExecutionStatus.SUCCESS, stringifyResult(value), '')
  }

  private fail(id: string, token: number, error: unknown): void {
    const r = this.currentRecord(id, token)
    if (r && r.status !== ExecutionStatus.CANCELLED) this.complete(r, ExecutionStatus.FAILURE, '', error instanceof Error ? `${error.name}: ${error.message}` : `Error: ${String(error)}`)
  }

  private settle(id: string, token: number): void {
    const active = this.active.get(id)
    if (!active || active.token !== token) return
    this.active.delete(id)
    const r = this.records.get(id)
    if (r) {
      if (r.status === ExecutionStatus.RUNNING) this.complete(r, ExecutionStatus.FAILURE, '', 'Error: execution runner settled without a result')
      if (isTerminal(r.status) && r.finishedAt === 0) this.stampFinish(r)
      r.settled.resolve()
    }
    this.pruneCompleted(); this.drain()
  }

  private currentRecord(id: string, token: number): MutableExecutionRecord | undefined {
    const a = this.active.get(id); return a && a.token === token ? this.records.get(id) : undefined
  }

  private complete(r: MutableExecutionRecord, status: ExecutionStatus, result: string, error: string): void {
    r.status = status; r.result = result; r.error = error; this.stampFinish(r); r.completion.resolve()
  }

  private stampFinish(r: MutableExecutionRecord): void {
    r.finishedAt = this.timestamp()
    r.durationMs = r.startedMonotonic < 0 ? 0 : Math.max(0, this.monotonicTimestamp() - r.startedMonotonic)
  }

  private pruneCompleted(): void {
    const completed = [...this.records.values()].filter(r => isTerminal(r.status) && !this.active.has(r.id))
      .sort((a, b) => a.finishedAt - b.finishedAt || a.sequence - b.sequence)
    for (const r of completed.slice(0, Math.max(0, completed.length - this.maxCompleted))) this.records.delete(r.id)
  }

  private nextId(): string {
    for (let i = 0; i < MAX_ID_ATTEMPTS; i += 1) { const id = reqText(this.idFactory(), 'execution id'); if (!this.records.has(id)) return id }
    throw new Error('execution id factory produced too many duplicate identifiers')
  }

  private timestamp(): number {
    const v = this.now()
    if (!Number.isFinite(v) || v < 0) throw new RangeError('execution registry clock must return a non-negative finite epoch timestamp')
    return v
  }

  private monotonicTimestamp(): number {
    const v = this.monotonicNow()
    if (!Number.isFinite(v) || v < 0) throw new RangeError('execution registry monotonic clock must return a non-negative finite value')
    return v
  }
}

function makeEntry(name: string, kind: EntryKind, handler: EntryHandler | undefined, options: RegistryEntryOptions): RegistryEntry {
  const entryName = reqText(name, 'name')
  const capabilities = options.capabilities !== undefined ? resolveToolCapabilities(entryName, options.capabilities)
    : options.safe === true ? resolveToolCapabilities(entryName, { concurrencySafe: true, destructive: false, readOnly: true })
    : resolveToolCapabilities(entryName)
  return Object.freeze({
    name: entryName, kind, description: options.description ?? '', handler, capabilities,
    category: options.category ?? '', safe: capabilities.readOnly && !capabilities.destructive,
    sourceHint: options.sourceHint ?? '', schema: options.schema === undefined ? undefined : freezeRecord(options.schema),
  })
}

const copyEntry = (e: RegistryEntry): RegistryEntry => Object.freeze({ ...e, schema: e.schema === undefined ? undefined : freezeRecord(e.schema) })
const executionSnapshot = (r: MutableExecutionRecord): ExecutionRecord => Object.freeze({
  id: r.id, entryName: r.entryName, entryKind: r.entryKind, inputs: freezeRecord(r.inputs), metadata: freezeRecord(r.metadata),
  status: r.status, result: r.result, error: r.error, createdAt: r.createdAt, startedAt: r.startedAt, finishedAt: r.finishedAt, durationMs: r.durationMs,
})

function scoreEntry(entry: RegistryEntry, tokens: ReadonlySet<string>): number {
  const name = entry.name.toLowerCase(), desc = entry.description.toLowerCase(), cat = entry.category.toLowerCase()
  let score = tokens.has(name) ? 5 : 0
  for (const t of tokens) { if (name.includes(t)) score += 3; if (desc.includes(t)) score += 1; if (cat.includes(t)) score += 2 }
  return score
}

const isTerminal = (s: ExecutionStatus): boolean => s === ExecutionStatus.SUCCESS || s === ExecutionStatus.FAILURE || s === ExecutionStatus.CANCELLED
const defaultExecutionId = (): string => crypto.randomUUID().replaceAll('-', '').slice(0, 12)
const stringifyResult = (v: unknown): string => (v === undefined || v === null ? '' : typeof v === 'string' ? v : String(v))
const stringField = (v: unknown): string | undefined => (typeof v === 'string' && v.trim() ? v : undefined)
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

function capabilityFields(record: Record<string, unknown> | undefined): Partial<ToolCapabilities> | undefined {
  if (record === undefined) return undefined
  const fields: Partial<Record<(typeof BOOL_CAP_KEYS)[number], boolean>> & { maxResultBytes?: number } = {}
  for (const key of BOOL_CAP_KEYS) if (typeof record[key] === 'boolean') fields[key] = record[key]
  if (typeof record.maxResultBytes === 'number' && Number.isFinite(record.maxResultBytes) && record.maxResultBytes > 0) fields.maxResultBytes = Math.trunc(record.maxResultBytes)
  return fields
}
