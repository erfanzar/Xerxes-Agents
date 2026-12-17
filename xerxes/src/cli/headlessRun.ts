// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { statSync } from 'node:fs'
import { resolve } from 'node:path'

import type { StreamEvent } from '../streaming/events.js'
import type { PermissionMode } from '../streaming/permissions.js'

/** Finite round budget for unattended runs; interactive turns stay unlimited. */
export const DEFAULT_HEADLESS_MAX_ROUNDS = 150
export type HeadlessApprovals = 'deny' | 'accept-all'
export type HeadlessOutcome = 'completed' | 'partial' | 'error'

export interface HeadlessOptions {
  readonly help: boolean
  readonly prompt?: string
  readonly promptFile?: string
  readonly cwd?: string
  readonly maxRounds: number
  readonly approvals: HeadlessApprovals
  readonly noSave: boolean
}

export const HEADLESS_HELP = [
  'Usage: xerxes headless [--prompt-file <file> | --prompt <text> | -- <text>] [options]',
  '',
  'Run one non-interactive turn and write a JSONL event stream to stdout (logs go to stderr).',
  'With no prompt option the prompt is read from standard input.',
  '',
  'Options:',
  '  --prompt-file <file>        read the prompt from a file',
  '  --prompt <text>             prompt text',
  '  --cwd <dir>                 project directory to run in (default: current directory)',
  `  --max-rounds <n|unlimited>  model round budget (default: ${DEFAULT_HEADLESS_MAX_ROUNDS})`,
  '  --approvals deny|accept-all deny every call that needs approval (default) or run with accept-all',
  '  --no-save                   do not save the session transcript',
  '  --agent <name|path>         run as a named or file-defined agent',
  '',
  'Records: session_start, assistant_text, tool_end, usage, cascade, diagnostics, result.',
  'Exit codes: 0 completed, 2 partial (budget/guard stop), 1 error, 130 interrupted.',
].join('\n')

const VALUE_FLAGS = new Set(['--prompt-file', '--prompt', '--cwd', '--max-rounds', '--approvals'])

export function parseHeadlessArgs(argv: readonly string[], defaults: { readonly noSave?: boolean } = {}): HeadlessOptions {
  const values = new Map<string, string>()
  let help = false, noSave = defaults.noSave === true
  const words: string[] = []
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]
    if (arg === undefined) continue
    if (arg === '--') { words.push(...argv.slice(i + 1)); break }
    if (arg === '--help' || arg === '-h') { help = true; continue }
    if (arg === '--no-save') { noSave = true; continue }
    const eq = arg.indexOf('=')
    const flag = arg.startsWith('--') && eq > 0 ? arg.slice(0, eq) : arg
    if (VALUE_FLAGS.has(flag)) {
      const value = flag === arg ? argv[++i] : arg.slice(eq + 1)
      if (value === undefined || (flag === arg && value.startsWith('--'))) throw new Error(`The ${flag} option requires a value`)
      if (values.has(flag)) throw new Error(`The ${flag} option was given more than once`)
      values.set(flag, value); continue
    }
    if (/^-{1,2}[A-Za-z]/.test(arg)) throw new Error(`Unknown headless option '${arg}'. Put prompt text after '--' when it begins with a dash`)
    words.push(arg)
  }
  const inline = values.get('--prompt'), positional = words.join(' ').trim(), promptFile = values.get('--prompt-file')
  const sources = [inline !== undefined, positional !== '', promptFile !== undefined].filter(Boolean).length
  if (sources > 1) throw new Error('Give the prompt only one way: --prompt-file, --prompt, or text after --')
  const prompt = inline ?? (positional || undefined)
  const approvalsRaw = values.get('--approvals') ?? 'deny'
  if (approvalsRaw !== 'deny' && approvalsRaw !== 'accept-all') throw new Error(`Unknown --approvals '${approvalsRaw}' (expected deny or accept-all)`)
  const cwd = values.get('--cwd')
  return {
    help, approvals: approvalsRaw, noSave, maxRounds: parseMaxRounds(values.get('--max-rounds')),
    ...(prompt === undefined ? {} : { prompt }), ...(promptFile === undefined ? {} : { promptFile }), ...(cwd === undefined ? {} : { cwd }),
  }
}

function parseMaxRounds(raw: string | undefined): number {
  if (raw === undefined) return DEFAULT_HEADLESS_MAX_ROUNDS
  if (raw === 'unlimited') return Number.POSITIVE_INFINITY
  const n = Number(raw)
  if (!/^\d+$/.test(raw.trim()) || !Number.isSafeInteger(n) || n < 1) throw new Error(`--max-rounds must be a positive integer or 'unlimited', not '${raw}'`)
  return n
}

/** Hooks runOneShot uses to stay in-process while emitting the headless stream. */
export interface HeadlessRunHooks {
  readonly sink: HeadlessEventSink; readonly maxRounds: number; readonly approvals: HeadlessApprovals; readonly cwd?: string
}

export async function resolveHeadlessPrompt(
  options: Pick<HeadlessOptions, 'prompt' | 'promptFile'>,
  io: { readonly readFile: (path: string) => Promise<string>; readonly stdinIsTty: boolean; readonly readStdin: () => Promise<string> },
): Promise<string> {
  const text = options.promptFile !== undefined ? await io.readFile(resolve(options.promptFile))
    : options.prompt !== undefined ? options.prompt
      : io.stdinIsTty ? '' : await io.readStdin()
  if (!text.trim()) throw new Error('No prompt was provided: use --prompt-file <file>, --prompt <text>, text after --, or standard input')
  return text.trim()
}

export function resolveHeadlessCwd(cwd: string): string {
  const path = resolve(cwd)
  let isDirectory = false
  try { isDirectory = statSync(path).isDirectory() } catch { isDirectory = false }
  if (!isDirectory) throw new Error(`--cwd is not a directory: ${path}`)
  return path
}

/** Deny-by-default never runs with accept-all unless the caller explicitly asked for it. */
export function headlessPermissionMode(configured: PermissionMode, approvals: HeadlessApprovals): PermissionMode {
  if (approvals === 'accept-all') return 'accept-all'
  return configured === 'accept-all' ? 'auto' : configured
}

export function headlessOutcome(stopReason: string | undefined, error: string | undefined): HeadlessOutcome {
  if (error !== undefined || stopReason === undefined) return 'error'
  if (stopReason === 'provider_failed' || stopReason === 'turn_failed' || stopReason === 'context_overflow') return 'error'
  if (stopReason === 'completed' || stopReason === 'objective_verified') return 'completed'
  return 'partial'
}

export const headlessExitCode = (outcome: HeadlessOutcome): number => (outcome === 'completed' ? 0 : outcome === 'partial' ? 2 : 1)

const CANCELLED = 'Cancelled before execution.'
export const toolResultOk = (result: { readonly permitted: boolean; readonly result: string }): boolean =>
  result.permitted && !result.result.startsWith('Tool execution failed:') && result.result !== CANCELLED

const firstLine = (text: string, max = 240): string => {
  const line = text.split('\n').find(l => l.trim() !== '')?.trim() ?? ''
  return line.length > max ? `${line.slice(0, max - 1)}…` : line
}

export interface HeadlessSessionInfo {
  readonly sessionId: string; readonly model: string; readonly cwd: string
  readonly permissionMode: PermissionMode; readonly approvals: HeadlessApprovals; readonly maxRounds: number
}

export interface HeadlessFinish { readonly outcome: HeadlessOutcome; readonly exitCode: number; readonly record: Record<string, unknown> }

/** Turns runTurn StreamEvents into a stable JSONL record stream for benchmarks and CI. */
export class HeadlessEventSink {
  readonly #write: (line: string) => void
  readonly #now: () => number
  readonly #startedAt: number
  #sessionId: string | undefined
  #text = ''
  #rounds = 0
  #toolCalls = 0
  #toolErrors = 0
  #input = 0
  #output = 0
  #cacheRead = 0
  #cacheCreation = 0
  #usageRecords = 0
  #retries = 0
  #compactions = 0
  #stopReason: string | undefined
  #error: string | undefined
  #finished = false

  constructor(write: (line: string) => void, now: () => number = () => performance.now()) {
    this.#write = write; this.#now = now; this.#startedAt = now()
  }

  #emit(record: Record<string, unknown>): void { this.#write(`${JSON.stringify(record)}\n`) }

  #flushText(): void {
    if (!this.#text) return
    this.#emit({ type: 'assistant_text', text: this.#text })
    this.#text = ''
  }

  start(info: HeadlessSessionInfo): void {
    this.#sessionId = info.sessionId
    this.#emit({
      type: 'session_start', session_id: info.sessionId, model: info.model, cwd: info.cwd,
      permission_mode: info.permissionMode, approvals: info.approvals,
      max_rounds: Number.isFinite(info.maxRounds) ? info.maxRounds : null,
    })
  }

  event(event: StreamEvent): void {
    switch (event.type) {
      case 'text': this.#text += event.text; return
      case 'tool_start': this.#flushText(); return
      case 'tool_end': {
        this.#flushText()
        const ok = toolResultOk(event.result)
        this.#toolCalls += 1
        if (!ok) this.#toolErrors += 1
        this.#emit({
          type: 'tool_end', tool: event.result.name, call_id: event.result.toolCallId, ok,
          duration_ms: Math.round(event.result.durationMs), ...(ok ? {} : { error: firstLine(event.result.result) }),
        })
        return
      }
      case 'usage_update':
        this.#usageRecords += 1
        this.#emit({
          type: 'usage', model: event.model, input_tokens: event.usage.inputTokens, output_tokens: event.usage.outputTokens,
          cache_read_tokens: event.usage.cacheReadTokens ?? 0, cache_creation_tokens: event.usage.cacheCreationTokens ?? 0,
          ...(event.durationMs === undefined ? {} : { duration_ms: Math.round(event.durationMs) }),
        })
        return
      case 'provider_retry':
        // Every retried attempt was a model call the transcript does not keep; surface it so calls reconcile.
        this.#retries += 1
        this.#emit({
          type: 'retry', attempt: event.attempt, max_attempts: event.maxAttempts, final: event.final,
          delay_ms: Math.round(event.delay), error: firstLine(event.error), ...(event.cause === undefined ? {} : { cause: event.cause }),
        })
        if (event.final) this.#error = event.error
        return
      case 'compaction':
        if (event.active || event.compacted !== true) return
        this.#flushText()
        this.#compactions += 1
        this.#emit({
          type: 'compaction',
          ...(event.tokensBefore === undefined ? {} : { tokens_before: event.tokensBefore }),
          ...(event.tokensAfter === undefined ? {} : { tokens_after: event.tokensAfter }),
        })
        return
      case 'turn_done':
        this.#flushText()
        this.#rounds += event.apiCallsCount ?? 0
        this.#input += event.usage.inputTokens; this.#output += event.usage.outputTokens
        this.#cacheRead += event.usage.cacheReadTokens ?? 0; this.#cacheCreation += event.usage.cacheCreationTokens ?? 0
        if (event.reason !== undefined) this.#stopReason = event.reason
        return
      default: return
    }
  }

  /** Emit a side record (cascade findings, edit diagnostics) in stream order. */
  note(record: Record<string, unknown> & { readonly type: string }): void { this.#flushText(); this.#emit(record) }

  fail(message: string): void { this.#error ??= message }

  /** True once the final `result` record has been written. */
  get finished(): boolean { return this.#finished }

  finish(): HeadlessFinish {
    if (this.#finished) throw new Error('headless run already finished')
    this.#finished = true
    this.#flushText()
    const outcome = headlessOutcome(this.#stopReason, this.#error)
    const record: Record<string, unknown> = {
      type: 'result', outcome, stop_reason: this.#stopReason ?? null, rounds: this.#rounds,
      tool_calls: this.#toolCalls, tool_errors: this.#toolErrors,
      retries: this.#retries, compactions: this.#compactions,
      // Model calls that produced no `usage` record (retried attempts, or providers that sent no counts).
      calls_without_usage: Math.max(0, this.#rounds - this.#usageRecords),
      usage: {
        input_tokens: this.#input, output_tokens: this.#output, cache_read_tokens: this.#cacheRead, cache_creation_tokens: this.#cacheCreation,
        total_tokens: this.#input + this.#output + this.#cacheRead + this.#cacheCreation,
      },
      wall_ms: Math.round(this.#now() - this.#startedAt),
      ...(this.#sessionId === undefined ? {} : { session_id: this.#sessionId }),
      ...(this.#error === undefined ? {} : { error: this.#error }),
    }
    this.#emit(record)
    return { outcome, exitCode: headlessExitCode(outcome), record }
  }
}

/**
 * Settle an error thrown out of a headless run. Before the result record exists, emit an
 * error result and return exit code 1. After it was written (e.g. cleanup/dispose failed),
 * only log to stderr and return undefined so the exit code the result implies is kept.
 */
export function settleHeadlessError(
  sink: HeadlessEventSink | undefined, message: string,
  io: { readonly writeLine: (line: string) => void; readonly logError: (line: string) => void },
): number | undefined {
  if (sink?.finished) { io.logError(`Cleanup failed after the headless result was written: ${message}\n`); return undefined }
  const target = sink ?? new HeadlessEventSink(io.writeLine)
  target.fail(message)
  target.finish()
  return 1
}
