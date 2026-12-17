// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Shared types and injected ports for the xerxes-bench SWE scaffold. */

import { spawn } from 'node:child_process'

export interface TokenUsage {
  /** Uncached prompt tokens (OpenAI `prompt_tokens` minus cached; Anthropic `input_tokens`). */
  readonly inputTokens: number
  readonly outputTokens: number
  readonly cacheReadTokens: number
  readonly cacheWriteTokens: number
}

export const ZERO_USAGE: TokenUsage = Object.freeze({ inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, cacheWriteTokens: 0 })

export function addUsage(left: TokenUsage, right: TokenUsage): TokenUsage {
  return {
    inputTokens: left.inputTokens + right.inputTokens,
    outputTokens: left.outputTokens + right.outputTokens,
    cacheReadTokens: left.cacheReadTokens + right.cacheReadTokens,
    cacheWriteTokens: left.cacheWriteTokens + right.cacheWriteTokens,
  }
}

/** All prompt-side tokens, cached or not. */
export const promptTokens = (usage: TokenUsage): number => usage.inputTokens + usage.cacheReadTokens + usage.cacheWriteTokens
export const totalTokens = (usage: TokenUsage): number => promptTokens(usage) + usage.outputTokens

export interface ToolCallTrace {
  readonly name: string
  readonly ok: boolean
  readonly durationMs?: number
}

/** What a harness reports about itself. The metering proxy stays the source of truth for tokens and cost. */
export interface HarnessTrace {
  readonly toolCalls: readonly ToolCallTrace[]
  readonly modelCalls?: number
  readonly usage?: TokenUsage
  readonly costUsd?: number
  readonly outcome?: string
  readonly rounds?: number
  readonly finalText?: string
}

export interface TaskFile {
  /** Relative POSIX path inside the task repository. */
  readonly path: string
  readonly content: string
}

export interface CommandSpec {
  readonly argv: readonly string[]
  readonly cwd: string
  /** Complete child environment. Nothing from the parent leaks in unless the caller copies it. */
  readonly env?: Readonly<Record<string, string>>
  readonly stdin?: string
  readonly timeoutMs: number
}

export interface CommandResult {
  readonly exitCode: number
  readonly stdout: string
  readonly stderr: string
  readonly timedOut: boolean
  readonly wallMs: number
}

/** Injected process port so every test stays offline and deterministic. */
export type CommandRunner = (spec: CommandSpec) => Promise<CommandResult>

/** Upper bound for any single run artifact written to disk (harness output, one proxy call log). */
export const ARTIFACT_MAX_BYTES = 8 * 1024 * 1024

/** Cap UTF-8 text at `maxBytes`, appending an explicit truncation line when cut. */
export function capText(text: string, maxBytes = ARTIFACT_MAX_BYTES): string {
  const bytes = Buffer.byteLength(text, 'utf8')
  if (bytes <= maxBytes) return text
  const kept = Buffer.from(text, 'utf8').subarray(0, maxBytes).toString('utf8').replace(/\uFFFD$/, '')
  return `${kept}\n[bench: truncated ${bytes - Buffer.byteLength(kept, 'utf8')} of ${bytes} bytes]\n`
}

/** After the direct child exits (or is killed), wait at most this long for its pipes to close. */
export const PIPE_GRACE_MS = 2_000

/**
 * Default runner: argv only (no shell). The child leads its own process group, so a timeout
 * SIGKILLs the whole group (harness plus anything it spawned), and the group is also killed when
 * the run finishes. Pipe reads are bounded: if an orphan still holds stdout/stderr open
 * PIPE_GRACE_MS after the child exits, the output read so far is returned and the group is killed.
 */
export const bunCommandRunner: CommandRunner = spec => new Promise(resolveRun => {
  const started = performance.now()
  const out: Buffer[] = [], err: Buffer[] = []
  let timedOut = false, settled = false
  let exitCode: number | null = null
  let grace: ReturnType<typeof setTimeout> | undefined
  const child = spawn(spec.argv[0] ?? '', spec.argv.slice(1), {
    cwd: spec.cwd,
    env: spec.env === undefined ? { ...process.env } : { ...spec.env },
    detached: true,
    stdio: ['pipe', 'pipe', 'pipe'],
  })
  const killGroup = (): void => {
    if (child.pid === undefined) return
    try { process.kill(-child.pid, 'SIGKILL') }
    catch (error) { if (!(isRecord(error) && (error.code === 'ESRCH' || error.code === 'EPERM'))) throw error }
  }
  const finish = (): void => {
    if (settled) return
    settled = true
    clearTimeout(timer)
    if (grace !== undefined) clearTimeout(grace)
    killGroup()
    child.stdout.destroy(); child.stderr.destroy()
    resolveRun({
      exitCode: timedOut ? 124 : exitCode ?? 1,
      stdout: Buffer.concat(out).toString('utf8'),
      stderr: Buffer.concat(err).toString('utf8'),
      timedOut,
      wallMs: Math.round(performance.now() - started),
    })
  }
  const timer = setTimeout(() => { timedOut = true; killGroup() }, spec.timeoutMs)
  child.stdout.on('data', (chunk: Buffer) => out.push(chunk))
  child.stderr.on('data', (chunk: Buffer) => err.push(chunk))
  child.stdin.on('error', () => { /* child exited before reading stdin */ })
  child.on('error', error => { err.push(Buffer.from(`spawn failed: ${errorMessage(error)}\n`)); exitCode = 127; finish() })
  child.on('exit', (code, signal) => {
    exitCode = code ?? (signal === null ? 1 : 137)
    grace = setTimeout(finish, PIPE_GRACE_MS)
  })
  child.on('close', () => finish())
  if (spec.stdin !== undefined) child.stdin.write(spec.stdin)
  child.stdin.end()
})

/** Minimal fetch shape so tests can inject a fake upstream without Bun's `fetch` extras. */
export type FetchLike = (input: string, init: RequestInit) => Promise<Response>
export const defaultFetch: FetchLike = (input, init) => fetch(input, init)

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

export const errorMessage = (error: unknown): string => error instanceof Error ? error.message : String(error)

export const nonNegativeNumber = (value: unknown): number =>
  typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : 0

export const optionalString = (value: unknown): string | undefined =>
  typeof value === 'string' && value.length > 0 ? value : undefined

/** Identifier safe for directories, proxy routes and ledger keys. */
export const SAFE_ID = /^[A-Za-z0-9][A-Za-z0-9._-]*$/

/** Reject absolute paths and any `..` segment. Returns the POSIX-normalized relative path. */
export function safeRelativePath(value: string, label: string): string {
  const normalized = value.replaceAll('\\', '/').replace(/^\.\//, '')
  if (!normalized || normalized.startsWith('/') || /^[A-Za-z]:/.test(normalized) || normalized.split('/').some(part => part === '..' || part === '')) {
    throw new Error(`${label} must be a relative path inside the task: ${value}`)
  }
  return normalized
}
