// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomUUID } from 'node:crypto'
import { mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

import { runGitSync } from '../core/git.js'
import { isRecord } from '../core/parse.js'
import { detectProvider } from '../llms/providerRegistry.js'
import { CostEvent, CostTracker, type CostEventRecord } from './costTracker.js'
import { HistoryLog } from './history.js'
import { TranscriptEntry, TranscriptStore } from './transcript.js'

export const DEFAULT_RUNTIME_SESSION_DIRECTORY = '.xerxes_sessions'
export const MAX_PERSISTED_STREAM_EVENTS = 100
export const MAX_TOOL_EXECUTION_RESULT_CHARS = 500
export const MAX_HISTORY_TOOL_RESULT_CHARS = 100

export interface RuntimeContextHost { cwd(): string; gitBranch(cwd: string): string; now(): Date; platform(): string; runtimeVersion(): string }
export interface RuntimeSessionFileSystem {
  makeDirectory(path: string): void; readFile(path: string): string; writeFile(path: string, contents: string): void
  replaceFile?(source: string, destination: string): void; removeFile?(path: string): void
}
export interface RuntimeContextOptions {
  readonly cwd?: string; readonly gitBranch?: string; readonly model?: string; readonly platformName?: string
  readonly provider?: string; readonly runtimeVersion?: string; readonly timestamp: string
}
export interface RuntimeContextCaptureOptions { readonly host: RuntimeContextHost; readonly model?: string; readonly provider?: string }
export interface RuntimeContextRecord {
  readonly cwd: string; readonly git_branch: string; readonly model: string; readonly platform_name: string
  readonly provider: string; readonly runtime_version: string; readonly timestamp: string
}
export interface RuntimeStreamEvent { readonly timestamp: string; readonly type: string; readonly [key: string]: unknown }
export interface RuntimeToolExecutionRecord {
  readonly duration_ms: number; readonly inputs: unknown; readonly permitted: boolean
  readonly result: string; readonly timestamp: string; readonly tool: string
}
export interface RuntimeSessionOptions {
  readonly context: RuntimeContext; readonly costTracker?: CostTracker; readonly history?: HistoryLog
  readonly metadata?: Readonly<Record<string, unknown>>; readonly now?: () => Date; readonly prompt?: string
  readonly sessionId: string; readonly streamEvents?: readonly RuntimeStreamEvent[]
  readonly toolExecutions?: readonly RuntimeToolExecutionRecord[]; readonly transcript?: TranscriptStore
}
export interface RuntimeSessionCreateOptions {
  readonly contextHost: RuntimeContextHost; readonly costTracker?: CostTracker; readonly history?: HistoryLog
  readonly idFactory?: () => string; readonly metadata?: Readonly<Record<string, unknown>>; readonly model?: string
  readonly prompt?: string; readonly provider?: string; readonly sessionId?: string; readonly transcript?: TranscriptStore
}
export interface RuntimeSessionSaveOptions { readonly directory?: string; readonly fileSystem: RuntimeSessionFileSystem }
export interface RuntimeSessionLoadOptions { readonly fileSystem: RuntimeSessionFileSystem; readonly now?: () => Date; readonly path: string }
export interface RuntimeSessionRecord {
  readonly context: RuntimeContextRecord; readonly costs: readonly CostEventRecord[]
  readonly history: readonly Record<string, unknown>[]; readonly messages: readonly Record<string, unknown>[]
  readonly metadata: Readonly<Record<string, unknown>>; readonly prompt: string; readonly session_id: string
  readonly stream_events: readonly RuntimeStreamEvent[]; readonly tool_executions: readonly RuntimeToolExecutionRecord[]
}

export class RuntimeContext {
  readonly cwd: string; readonly gitBranch: string; readonly model: string; readonly platformName: string
  readonly provider: string; readonly runtimeVersion: string; readonly timestamp: string

  constructor(options: RuntimeContextOptions) {
    this.cwd = textVal(options.cwd ?? '', 'cwd')
    this.runtimeVersion = textVal(options.runtimeVersion ?? '', 'runtimeVersion')
    this.platformName = textVal(options.platformName ?? '', 'platformName')
    this.gitBranch = textVal(options.gitBranch ?? '', 'gitBranch')
    this.model = textVal(options.model ?? '', 'model')
    this.provider = textVal(options.provider ?? '', 'provider')
    this.timestamp = timestampVal(options.timestamp)
    Object.freeze(this)
  }

  static capture(options: RuntimeContextCaptureOptions): RuntimeContext {
    const model = textVal(options.model ?? '', 'model')
    const cwd = textVal(options.host.cwd(), 'host.cwd()')
    const provider = options.provider === undefined ? (model ? detectProvider(model) : '') : textVal(options.provider, 'provider')
    let gitBranch = ''
    try { gitBranch = textVal(options.host.gitBranch(cwd), 'host.gitBranch()') } catch { /* ignore */ }
    return new RuntimeContext({
      cwd, gitBranch, model, provider,
      runtimeVersion: textVal(options.host.runtimeVersion(), 'host.runtimeVersion()'),
      platformName: textVal(options.host.platform(), 'host.platform()'),
      timestamp: isoTimestamp(options.host.now()),
    })
  }

  static fromRecord(value: unknown): RuntimeContext {
    const r = objVal(value, 'context')
    return new RuntimeContext({
      cwd: reqText(r, 'cwd'), runtimeVersion: reqText(r, 'runtime_version'), platformName: reqText(r, 'platform_name'),
      gitBranch: reqText(r, 'git_branch'), model: reqText(r, 'model'), provider: reqText(r, 'provider'), timestamp: reqText(r, 'timestamp'),
    })
  }

  toRecord(): RuntimeContextRecord {
    return Object.freeze({
      cwd: this.cwd, runtime_version: this.runtimeVersion, platform_name: this.platformName,
      git_branch: this.gitBranch, model: this.model, provider: this.provider, timestamp: this.timestamp,
    })
  }
}

export class RuntimeSession {
  readonly context: RuntimeContext; readonly costTracker: CostTracker; readonly history: HistoryLog
  readonly metadata: Readonly<Record<string, unknown>>; readonly prompt: string; readonly sessionId: string
  readonly transcript: TranscriptStore
  private readonly clock: () => Date
  private readonly streamEventLedger: RuntimeStreamEvent[]
  private readonly toolExecutionLedger: RuntimeToolExecutionRecord[]

  constructor(options: RuntimeSessionOptions) {
    if (!(options.context instanceof RuntimeContext)) throw new TypeError('context must be a RuntimeContext')
    this.sessionId = sessionIdVal(options.sessionId)
    this.prompt = textVal(options.prompt ?? '', 'prompt')
    this.context = options.context
    this.clock = options.now ?? (() => new Date())
    this.transcript = options.transcript ?? new TranscriptStore({ now: this.clock })
    this.history = options.history ?? new HistoryLog({ now: this.clock })
    this.costTracker = options.costTracker ?? new CostTracker({ now: this.clock, sessionId: this.sessionId })
    this.metadata = freezeRecord(options.metadata ?? {})
    this.streamEventLedger = (options.streamEvents ?? []).map(freezeStreamEvent)
    this.toolExecutionLedger = (options.toolExecutions ?? []).map(freezeToolExecution)
  }

  static create(options: RuntimeSessionCreateOptions): RuntimeSession {
    const model = textVal(options.model ?? '', 'model')
    const sessionId = options.sessionId ?? (options.idFactory ?? (() => randomUUID().replaceAll('-', '')))()
    const context = RuntimeContext.capture({ host: options.contextHost, model, ...(options.provider === undefined ? {} : { provider: options.provider }) })
    return new RuntimeSession({
      sessionId, context, now: options.contextHost.now,
      ...(options.prompt === undefined ? {} : { prompt: options.prompt }),
      ...(options.transcript === undefined ? {} : { transcript: options.transcript }),
      ...(options.history === undefined ? {} : { history: options.history }),
      ...(options.costTracker === undefined ? {} : { costTracker: options.costTracker }),
      ...(options.metadata === undefined ? {} : { metadata: options.metadata }),
    })
  }

  static load(options: RuntimeSessionLoadOptions): RuntimeSession {
    const parsed = objVal(JSON.parse(options.fileSystem.readFile(options.path)) as unknown, 'runtime session record')
    const context = RuntimeContext.fromRecord(parsed.context)
    const clock = options.now ?? (() => new Date())
    const sessionId = sessionIdVal(reqText(parsed, 'session_id'))
    return new RuntimeSession({
      sessionId, prompt: reqText(parsed, 'prompt'), context, now: clock,
      transcript: restoreTranscript(parsed.messages, clock),
      history: restoreHistory(parsed.history, context.timestamp),
      costTracker: restoreCostTracker(parsed.costs, clock, sessionId),
      metadata: objVal(parsed.metadata, 'metadata'),
      streamEvents: arrVal(parsed.stream_events, 'stream_events').map(i => freezeStreamEvent(objVal(i, 'stream event'))),
      toolExecutions: arrVal(parsed.tool_executions, 'tool_executions').map(i => {
        const r = objVal(i, 'tool execution')
        return freezeToolExecution({
          tool: reqText(r, 'tool'), inputs: r.inputs, result: reqText(r, 'result'),
          duration_ms: nonNegFinite(r.duration_ms, 'tool execution.duration_ms'),
          permitted: boolVal(r.permitted, 'tool execution.permitted'), timestamp: reqText(r, 'timestamp'),
        })
      }),
    })
  }

  get streamEvents(): readonly RuntimeStreamEvent[] { return this.streamEventLedger.map(freezeStreamEvent) }
  get toolExecutions(): readonly RuntimeToolExecutionRecord[] { return this.toolExecutionLedger.map(freezeToolExecution) }

  recordToolExecution(toolName: string, inputs: unknown = undefined, result: unknown = '', durationMs = 0, permitted = true): RuntimeToolExecutionRecord {
    const rec = freezeToolExecution({
      tool: textVal(toolName, 'toolName'), inputs, result: String(result).slice(0, MAX_TOOL_EXECUTION_RESULT_CHARS),
      duration_ms: nonNegFinite(durationMs, 'durationMs'), permitted: boolVal(permitted, 'permitted'), timestamp: isoTimestamp(this.clock()),
    })
    this.toolExecutionLedger.push(rec)
    this.history.addToolCall(rec.tool, rec.result.slice(0, MAX_HISTORY_TOOL_RESULT_CHARS), rec.duration_ms)
    return freezeToolExecution(rec)
  }

  recordStreamEvent(type: string, data: Readonly<Record<string, unknown>> = {}): RuntimeStreamEvent {
    const event = freezeStreamEvent({ ...data, type: textVal(type, 'type'), timestamp: isoTimestamp(this.clock()) })
    this.streamEventLedger.push(event)
    return freezeStreamEvent(event)
  }

  recordTurn(model: string, inputTokens: number, outputTokens: number): CostEvent {
    const event = this.costTracker.recordTurn(model, inputTokens, outputTokens)
    this.history.addTurn(model, inputTokens, outputTokens)
    return event
  }

  asMarkdown(): string {
    const toolLines = this.toolExecutionLedger.length
      ? this.toolExecutionLedger.map(e => `- \`${e.tool}\` [${e.permitted ? 'OK' : 'DENIED'}] (${e.duration_ms.toFixed(1)}ms)`)
      : ['- none']
    return [
      '# Runtime Session', '', `Session ID: \`${this.sessionId}\``, `Prompt: ${this.prompt}`, `Started: ${this.context.timestamp}`, '',
      '## Context', `- CWD: \`${this.context.cwd}\``, `- Runtime: ${this.context.runtimeVersion}`, `- Platform: ${this.context.platformName}`,
      `- Git branch: ${this.context.gitBranch || 'N/A'}`, `- Model: ${this.context.model}`, `- Provider: ${this.context.provider}`, '',
      '## Tool Executions', ...toolLines, '', '## Stream Events', `Total events: ${this.streamEventLedger.length}`, '',
      this.costTracker.summary(), '', this.history.asMarkdown(), '', this.transcript.asMarkdown(),
    ].join('\n')
  }

  save(options: RuntimeSessionSaveOptions): string {
    const dir = options.directory ?? DEFAULT_RUNTIME_SESSION_DIRECTORY
    if (!dir) throw new TypeError('directory must be non-empty')
    const path = runtimeSessionPath(dir, this.sessionId)
    const contents = JSON.stringify(this.toRecord(), null, 2)
    options.fileSystem.makeDirectory(dir)
    if (options.fileSystem.replaceFile === undefined) {
      options.fileSystem.writeFile(path, contents)
    } else {
      const tmp = `${path}.${randomUUID()}.tmp`
      try { options.fileSystem.writeFile(tmp, contents); options.fileSystem.replaceFile(tmp, path) } catch (err) {
        options.fileSystem.removeFile?.(tmp); throw err
      }
    }
    this.transcript.flush()
    return path
  }

  toRecord(): RuntimeSessionRecord {
    return Object.freeze({
      session_id: this.sessionId, prompt: this.prompt, context: this.context.toRecord(),
      messages: this.transcript.toRecords(), history: this.history.asDicts(), costs: this.costTracker.asRecords(),
      tool_executions: this.toolExecutionLedger.map(freezeToolExecution),
      stream_events: this.streamEventLedger.slice(0, MAX_PERSISTED_STREAM_EVENTS).map(freezeStreamEvent),
      metadata: this.metadata,
    })
  }
}

export function runtimeSessionPath(directory: string, sessionId: string): string {
  if (!directory) throw new TypeError('directory must be non-empty')
  return join(directory, `${sessionIdVal(sessionId)}.json`)
}

export function createSystemRuntimeContextHost(): RuntimeContextHost {
  return {
    cwd: () => process.cwd(),
    gitBranch: cwd => { try { const r = runGitSync(['rev-parse', '--abbrev-ref', 'HEAD'], { cwd, allowNonZero: true }); return r.exitCode === 0 ? r.stdout.trim() : '' } catch { return '' } },
    now: () => new Date(), platform: () => process.platform, runtimeVersion: () => `Bun ${Bun.version}`,
  }
}

export function createSystemRuntimeSessionFileSystem(): RuntimeSessionFileSystem {
  return {
    makeDirectory: p => mkdirSync(p, { recursive: true }), readFile: p => readFileSync(p, 'utf8'),
    writeFile: (p, c) => writeFileSync(p, c, 'utf8'), replaceFile: (s, d) => renameSync(s, d), removeFile: p => rmSync(p, { force: true }),
  }
}

function restoreTranscript(value: unknown, clock: () => Date): TranscriptStore {
  const store = new TranscriptStore({ now: clock })
  for (const m of arrVal(value, 'messages')) {
    const { role, content, timestamp, ...metadata } = objVal(m, 'message')
    if (timestamp === undefined) store.append(reqText({ role }, 'role'), reqText({ content }, 'content'), metadata)
    else store.appendEntry(new TranscriptEntry({ role: reqText({ role }, 'role'), content: reqText({ content }, 'content'), timestamp: timestampVal(timestamp), metadata }))
  }
  return store
}

function restoreHistory(value: unknown, fallbackTimestamp: string): HistoryLog {
  const recs = arrVal(value, 'history').map(i => objVal(i, 'history entry'))
  const ts = recs.map(r => timestampVal(reqText(r, 'timestamp')))
  let i = 0
  const history = new HistoryLog({ now: () => new Date(ts[i++] ?? fallbackTimestamp) })
  for (const { kind, title, detail, timestamp: _, ...metadata } of recs) {
    history.add(textVal(kind, 'history.kind'), textVal(title, 'history.title'), textVal(detail, 'history.detail'), metadata)
  }
  return history
}

function restoreCostTracker(value: unknown, clock: () => Date, sessionId: string): CostTracker {
  const tracker = new CostTracker({ now: clock, sessionId })
  for (const item of arrVal(value, 'costs')) {
    const r = objVal(item, 'cost entry')
    const cacheReadTokens = r.cache_read_tokens === undefined ? undefined : nonNegInt(r.cache_read_tokens, 'cost.cache_read_tokens')
    const cacheCreationTokens = r.cache_creation_tokens === undefined ? undefined : nonNegInt(r.cache_creation_tokens, 'cost.cache_creation_tokens')
    const storedSessionId = optionalScope(r.session_id, 'cost.session_id')
    const agentId = optionalScope(r.agent_id, 'cost.agent_id')
    tracker.record(new CostEvent({
      model: reqText(r, 'model'), inputTokens: nonNegInt(r.in_tokens, 'cost.in_tokens'), outputTokens: nonNegInt(r.out_tokens, 'cost.out_tokens'),
      costUsd: finiteNum(r.cost_usd, 'cost.cost_usd'), label: reqText(r, 'label'), timestamp: reqText(r, 'timestamp'),
      ...(cacheReadTokens === undefined ? {} : { cacheReadTokens }), ...(cacheCreationTokens === undefined ? {} : { cacheCreationTokens }),
      ...(storedSessionId === undefined ? {} : { sessionId: storedSessionId }), ...(agentId === undefined ? {} : { agentId }),
    }))
  }
  return tracker
}

const freezeStreamEvent = (e: Readonly<Record<string, unknown>>): RuntimeStreamEvent =>
  Object.freeze({ ...freezeRecord(e), type: reqText(e, 'type'), timestamp: timestampVal(reqText(e, 'timestamp')) })
const freezeToolExecution = (r: RuntimeToolExecutionRecord): RuntimeToolExecutionRecord => Object.freeze({
  tool: textVal(r.tool, 'tool'), inputs: freezeVal(r.inputs), result: textVal(r.result, 'result'),
  duration_ms: nonNegFinite(r.duration_ms, 'duration_ms'), permitted: boolVal(r.permitted, 'permitted'), timestamp: timestampVal(r.timestamp),
})
const objVal = (v: unknown, name: string): Record<string, unknown> => { if (!isRecord(v)) throw new TypeError(`${name} must be an object`); return v }
const arrVal = (v: unknown, name: string): unknown[] => { if (!Array.isArray(v)) throw new TypeError(`${name} must be an array`); return v }
const textVal = (v: unknown, name: string): string => { if (typeof v !== 'string') throw new TypeError(`${name} must be a string`); return v }
const reqText = (r: Readonly<Record<string, unknown>>, name: string): string => textVal(r[name], name)
const boolVal = (v: unknown, name: string): boolean => { if (typeof v !== 'boolean') throw new TypeError(`${name} must be a boolean`); return v }
const sessionIdVal = (v: unknown): string => {
  const id = textVal(v, 'sessionId')
  if (!id || id === '.' || id === '..' || /[\\/]/.test(id)) throw new TypeError('sessionId must be a single non-empty path segment')
  return id
}
const timestampVal = (v: unknown): string => {
  const ts = textVal(v, 'timestamp')
  if (Number.isNaN(new Date(ts).valueOf())) throw new RangeError('timestamp must be a valid ISO timestamp')
  return ts
}
const isoTimestamp = (d: Date): string => { if (!(d instanceof Date) || Number.isNaN(d.valueOf())) throw new RangeError('now must return a valid Date'); return d.toISOString() }
const nonNegFinite = (v: unknown, name: string): number => { if (typeof v !== 'number' || !Number.isFinite(v) || v < 0) throw new RangeError(`${name} must be a non-negative finite number`); return v }
const finiteNum = (v: unknown, name: string): number => { if (typeof v !== 'number' || !Number.isFinite(v)) throw new RangeError(`${name} must be a finite number`); return v }
const nonNegInt = (v: unknown, name: string): number => { if (typeof v !== 'number' || !Number.isSafeInteger(v) || v < 0) throw new RangeError(`${name} must be a non-negative safe integer`); return v }
const optionalScope = (v: unknown, name: string): string | undefined => {
  if (v === undefined || v === null) return undefined
  const scope = textVal(v, name)
  if (!scope.trim()) throw new TypeError(`${name} must be a non-empty string`)
  return scope
}
function freezeRecord(r: Readonly<Record<string, unknown>>): Readonly<Record<string, unknown>> {
  const copy: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(r)) copy[k] = freezeVal(v)
  return Object.freeze(copy)
}
const freezeVal = (v: unknown): unknown =>
  Array.isArray(v) ? Object.freeze(v.map(freezeVal)) : v instanceof Date ? v.toISOString() : v && typeof v === 'object' ? freezeRecord(v as Record<string, unknown>) : v
