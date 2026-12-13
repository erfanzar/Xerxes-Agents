// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from 'node:fs'
import { stat } from 'node:fs/promises'
import { basename, resolve } from 'node:path'

import { ValidationError } from '../core/errors.js'
import { CTRL_C, defaultInteractiveShell, interruptViaTerminalWrite, isWindows, shellCommandArgv } from '../core/hostPlatform.js'
import { errorMessage } from '../core/parse.js'
import type { TerminalHandle, TerminalRegistry } from '../runtime/terminalRegistry.js'
import { WorkspacePathResolver } from '../tools/pathSafety.js'

const TIOCSCTTY: Partial<Record<NodeJS.Platform, number>> = { darwin: 0x20007461, freebsd: 0x20007461, openbsd: 0x20007461, linux: 0x540e }
let perlPath: string | null | undefined

function controllingTerminalHelper(): string | null {
  if (perlPath === undefined) perlPath = ['/usr/bin/perl', '/bin/perl', '/usr/local/bin/perl', '/opt/homebrew/bin/perl'].find(p => existsSync(p)) ?? null
  return perlPath
}

export function withControllingTerminal(argv: readonly string[], platform: NodeJS.Platform = process.platform): { argv: string[]; claimed: boolean } {
  const request = TIOCSCTTY[platform]
  const perl = platform === 'win32' || request === undefined ? null : controllingTerminalHelper()
  if (!perl || !argv.length) return { argv: [...argv], claimed: false }
  return { argv: [perl, '-e', `ioctl(STDIN, ${request}, 0); exec { $ARGV[0] } @ARGV or die "xerxes: cannot start $ARGV[0]: $!\\n"`, ...argv], claimed: true }
}

const DEFAULT_MAX_PENDING_OUTPUT_CHARS = 1_000_000
const DEFAULT_MAX_OUTPUT_CHARS = 4_000
const DEFAULT_YIELD_MS = 1_000
const OUTPUT_SETTLE_MS = 50

export interface PtySessionSummary { readonly command: string; readonly exitCode: number | null; readonly running: boolean; readonly sessionId: string; readonly workdir: string }
export interface PtyOutput extends PtySessionSummary { readonly maxOutputChars: number; readonly outputTruncated: boolean; readonly stdout: string; readonly yieldTimeMs: number; readonly note?: string }

export interface PtySessionManagerOptions {
  readonly maxPendingOutputChars?: number
  readonly terminals?: TerminalRegistry
  readonly workspaceRoot?: string
  readonly activeWorkspaceRoot?: () => string | undefined
}

export interface CreatePtySessionOptions {
  readonly cols?: number; readonly env?: Readonly<Record<string, string | undefined>>; readonly label?: string; readonly quiet?: boolean
  readonly trustedWorkdir?: string; readonly ownerSessionId?: string; readonly login?: boolean
  readonly maxOutputChars?: number; readonly rows?: number; readonly shell?: string; readonly workdir?: string; readonly yieldTimeMs?: number
}

export interface WritePtySessionOptions { readonly chars?: string; readonly closeStdin?: boolean; readonly interrupt?: boolean; readonly maxOutputChars?: number; readonly yieldTimeMs?: number }

interface PtySession {
  readonly command: string; readonly owner?: string; readonly decoder: TextDecoder; readonly id: string
  readonly mirror?: TerminalHandle; readonly output: OutputBuffer; readonly process: Bun.Subprocess
  readonly terminal: Bun.Terminal; readonly terminalExited: Promise<void>; readonly markTerminalExited: () => void
  readonly ownsTerminal: boolean; readonly waiters: Set<() => void>; readonly workdir: string
}

export class PtySessionManager {
  private readonly maxPendingOutputChars: number
  private readonly paths: WorkspacePathResolver | undefined
  private readonly sessions = new Map<string, PtySession>()
  private readonly terminals: TerminalRegistry | undefined

  constructor(options: PtySessionManagerOptions = {}) {
    this.maxPendingOutputChars = requireInt(options.maxPendingOutputChars ?? DEFAULT_MAX_PENDING_OUTPUT_CHARS, 'maxPendingOutputChars', 1)
    this.paths = options.workspaceRoot === undefined ? undefined : new WorkspacePathResolver(options.workspaceRoot, options.activeWorkspaceRoot)
    this.terminals = options.terminals
  }

  async createSession(command: string, options: CreatePtySessionOptions = {}): Promise<PtyOutput> {
    const workdir = options.trustedWorkdir !== undefined ? await existingDirectory(options.trustedWorkdir) : await this.resolveWorkdir(options.workdir)
    const shell = options.shell ?? defaultInteractiveShell()
    const wrapped = withControllingTerminal(shellCommandArgv(shell, command, options.login ?? true))
    const id = `pty_${crypto.randomUUID().replaceAll('-', '').slice(0, 10)}`
    const output = new OutputBuffer(this.maxPendingOutputChars)
    const waiters = new Set<() => void>()
    const decoder = new TextDecoder()
    const mirror = options.ownerSessionId === undefined ? undefined : this.terminals?.open({
      id, kind: 'pty', ownerSessionId: options.ownerSessionId, command: command.trim() || basename(shell),
      ...(options.label ? { label: options.label } : {}), ...(options.quiet ? { quiet: true } : {}), cwd: workdir,
      control: {
        write: async chars => { this.requireSession(id).terminal.write(chars) },
        interrupt: async () => { this.sendInterrupt(this.requireSession(id)) },
        kill: async () => void (await this.close(id)),
      },
    })
    let markTerminalExited!: () => void
    const terminalExited = new Promise<void>(resolveExit => { markTerminalExited = resolveExit })
    let terminal: Bun.Terminal
    try {
      terminal = new Bun.Terminal({
        cols: options.cols ?? 80, rows: options.rows ?? 24,
        data: (_t, bytes) => { const text = decoder.decode(bytes, { stream: true }); output.append(text); mirror?.append(text); resolveWaiters(waiters) },
        exit: () => { markTerminalExited(); resolveWaiters(waiters) },
      })
    } catch (error) {
      mirror?.close(null)
      if (error instanceof Error && error.message.includes('PTY not supported')) {
        throw new Error('Interactive PTY sessions are unavailable in this Bun runtime on this platform. Use a non-interactive command, or run Xerxes in WSL2 or on a supported Linux/macOS host.')
      }
      throw error
    }
    let child: Bun.Subprocess
    try { child = Bun.spawn(wrapped.argv, { cwd: workdir, detached: !isWindows(), env: { ...process.env, ...options.env }, terminal }) }
    catch (error) { terminal.close(); mirror?.close(null); throw error }
    const session: PtySession = {
      id, command, ...(options.ownerSessionId === undefined ? {} : { owner: options.ownerSessionId }),
      workdir, process: child, terminal, terminalExited, markTerminalExited, ownsTerminal: wrapped.claimed, output, waiters, decoder, ...(mirror ? { mirror } : {}),
    }
    this.sessions.set(id, session)
    void child.exited.then(code => {
      const trailing = decoder.decode()
      if (trailing) { output.append(trailing); mirror?.append(trailing) }
      resolveWaiters(waiters)
      mirror?.close(typeof code === 'number' ? code : null)
    })
    return this.read(session, options.yieldTimeMs, options.maxOutputChars)
  }

  async write(sessionId: string, options: WritePtySessionOptions = {}): Promise<PtyOutput> {
    const session = this.requireSession(sessionId)
    const yieldTimeMs = requireInt(options.yieldTimeMs ?? DEFAULT_YIELD_MS, 'yieldTimeMs', 0)
    if (options.interrupt) this.sendInterrupt(session)
    if (options.chars) session.terminal.write(options.chars)
    if (options.closeStdin) {
      session.terminal.write('\u0004')
      if (session.process.exitCode === null && yieldTimeMs > 0) await waitForExit(session.process, yieldTimeMs)
    }
    return this.read(session, options.yieldTimeMs, options.maxOutputChars)
  }

  async close(sessionId: string): Promise<{ readonly closed: true; readonly exitCode: number | null; readonly sessionId: string }> {
    const session = this.requireSession(sessionId)
    if (session.process.exitCode === null) {
      if (!isWindows()) { session.process.kill('SIGHUP'); await waitForExit(session.process, 500) }
      if (session.process.exitCode === null) { session.process.kill('SIGTERM'); await waitForExit(session.process, 1_500) }
      if (session.process.exitCode === null) { session.process.kill('SIGKILL'); await session.process.exited }
    }
    if (!session.terminal.closed) session.terminal.close()
    session.markTerminalExited()
    session.mirror?.close(session.process.exitCode)
    this.sessions.delete(sessionId)
    return { sessionId, closed: true, exitCode: session.process.exitCode }
  }

  isAtPrompt(sessionId: string): boolean {
    const s = this.sessions.get(sessionId)
    if (!s || s.process.exitCode !== null) return true
    if (!s.ownsTerminal || isWindows()) return false
    try {
      const [fg, own] = Bun.spawnSync(['ps', '-o', 'tpgid=,pgid=', '-p', String(s.process.pid)], { stdout: 'pipe', stderr: 'ignore' }).stdout.toString().trim().split(/\s+/).map(Number)
      return fg !== undefined && Number.isInteger(fg) && fg > 0 && fg === own
    } catch { return false }
  }

  resizeForOwner(owner: string, sessionId: string, cols: number, rows: number): void {
    const s = this.requireOwned(owner, sessionId)
    if (s.terminal.closed) return
    s.terminal.resize(Math.max(1, Math.min(1000, Math.trunc(cols))), Math.max(1, Math.min(500, Math.trunc(rows))))
    if (!s.ownsTerminal && !isWindows() && s.process.exitCode === null) {
      try { process.kill(-s.process.pid, 'SIGWINCH') } catch { /* already gone */ }
    }
  }

  writeForOwner(owner: string, sessionId: string, options: WritePtySessionOptions = {}): Promise<PtyOutput> {
    return this.write(this.requireOwned(owner, sessionId).id, options)
  }

  closeForOwner(owner: string, sessionId: string): Promise<{ readonly closed: true; readonly exitCode: number | null; readonly sessionId: string }> {
    return this.close(this.requireOwned(owner, sessionId).id)
  }

  listForOwner(owner: string): PtySessionSummary[] {
    return this.listSessions().filter(summary => this.sessions.get(summary.sessionId)?.owner === owner)
  }

  async disposeOwner(owner: string): Promise<void> {
    await Promise.all([...this.sessions.values()].filter(s => s.owner === owner).map(s => this.close(s.id).catch(() => undefined)))
  }

  async disposeAll(): Promise<void> { await this.closeAll() }
  async closeAll(): Promise<void> { await Promise.all([...this.sessions.keys()].map(id => this.close(id))) }

  listSessions(): PtySessionSummary[] {
    return [...this.sessions.values()].sort((a, b) => a.id.localeCompare(b.id)).map(s => this.summary(s))
  }

  private sendInterrupt(session: PtySession): void {
    if (session.process.exitCode !== null) return
    if (interruptViaTerminalWrite()) session.terminal.write(CTRL_C)
    else session.process.kill('SIGINT')
  }

  private async read(session: PtySession, yieldTimeMs = DEFAULT_YIELD_MS, maxOutputChars = DEFAULT_MAX_OUTPUT_CHARS): Promise<PtyOutput> {
    const normYield = requireInt(yieldTimeMs, 'yieldTimeMs', 0)
    const normMax = requireInt(maxOutputChars, 'maxOutputChars', 0)
    if (!session.output.hasData() && session.process.exitCode === null && normYield > 0) await waitForSessionActivity(session, normYield)
    if (session.output.hasData() && session.process.exitCode === null && normYield > 0) await waitForExit(session.process, Math.min(normYield, OUTPUT_SETTLE_MS))
    if (session.process.exitCode !== null && normYield > 0) await settlePromise(session.terminalExited, Math.min(normYield, OUTPUT_SETTLE_MS))
    const drained = session.output.take(normMax)
    const summary = this.summary(session)
    return Object.freeze({
      ...summary, stdout: drained.text, outputTruncated: drained.truncated, yieldTimeMs: normYield, maxOutputChars: normMax,
      ...(summary.running ? { note: `Process is still running; poll with write_stdin(session_id='${session.id}', chars='').` } : {}),
    })
  }

  private summary(s: PtySession): PtySessionSummary {
    return Object.freeze({ sessionId: s.id, command: s.command, workdir: s.workdir, running: s.process.exitCode === null, exitCode: s.process.exitCode })
  }

  private requireOwned(owner: string, sessionId: string): PtySession {
    const s = this.sessions.get(sessionId)
    if (!s || s.owner !== owner) throw new ValidationError('session_id', 'PTY session not found', sessionId)
    return s
  }

  private requireSession(sessionId: string): PtySession {
    const s = this.sessions.get(sessionId)
    if (!s) throw new ValidationError('session_id', 'PTY session not found', sessionId)
    return s
  }

  private async resolveWorkdir(candidate: string | undefined): Promise<string> {
    const workdir = candidate?.trim() || '.'
    return existingDirectory(this.paths === undefined ? resolve(workdir) : await this.paths.resolve(workdir), workdir)
  }
}

class OutputBuffer {
  private dropped = false
  private chunks: string[] = []
  private head = 0
  private length = 0

  constructor(private readonly limit: number) {}

  append(value: string): void {
    if (!value) return
    this.chunks.push(value)
    this.length += value.length
    while (this.length > this.limit && this.head < this.chunks.length) {
      const first = this.chunks[this.head]!
      const excess = this.length - this.limit
      if (first.length <= excess) { this.head += 1; this.length -= first.length }
      else {
        const cut = splitsSurrogatePair(first, excess) ? excess + 1 : excess
        if (cut >= first.length) { this.head += 1; this.length -= first.length }
        else { this.chunks[this.head] = first.slice(cut); this.length -= cut }
      }
      this.dropped = true
    }
    this.compact()
  }

  hasData(): boolean { return this.length > 0 || this.dropped }

  take(maxChars: number): { readonly text: string; readonly truncated: boolean } {
    const prefix = this.dropped ? '[Earlier terminal output was discarded due to the session output limit.]\n' : ''
    this.dropped = false
    if (maxChars === 0) return { text: prefix, truncated: this.length > 0 }
    let remaining = Math.max(maxChars - prefix.length, 0)
    const values: string[] = [prefix]
    while (remaining > 0 && this.head < this.chunks.length) {
      const cur = this.chunks[this.head]!
      if (cur.length <= remaining) { this.head += 1; this.length -= cur.length; values.push(cur); remaining -= cur.length }
      else {
        const takeCount = splitsSurrogatePair(cur, remaining) ? remaining - 1 : remaining
        if (takeCount === 0) break
        values.push(cur.slice(0, takeCount))
        this.chunks[this.head] = cur.slice(takeCount)
        this.length -= takeCount
        remaining = 0
      }
    }
    this.compact()
    return { text: values.join(''), truncated: this.length > 0 }
  }

  private compact(): void {
    if (this.head === this.chunks.length) { this.chunks.length = 0; this.head = 0 }
    else if (this.head > 64 && this.head * 2 >= this.chunks.length) { this.chunks = this.chunks.slice(this.head); this.head = 0 }
  }
}

function splitsSurrogatePair(text: string, index: number): boolean {
  if (index <= 0 || index >= text.length) return false
  const hi = text.charCodeAt(index - 1), lo = text.charCodeAt(index)
  return hi >= 0xd800 && hi <= 0xdbff && lo >= 0xdc00 && lo <= 0xdfff
}

function resolveWaiters(waiters: Set<() => void>): void { for (const fn of waiters) fn(); waiters.clear() }

function waitForSessionActivity(session: PtySession, timeoutMs: number): Promise<void> {
  return new Promise(resolve => {
    const timer = setTimeout(() => { session.waiters.delete(wake); resolve() }, timeoutMs)
    const wake = () => { clearTimeout(timer); resolve() }
    session.waiters.add(wake)
    if (session.output.hasData() || session.process.exitCode !== null) wake()
  })
}

function waitForExit(proc: Bun.Subprocess, timeoutMs: number): Promise<void> {
  return new Promise(resolve => {
    const timer = setTimeout(resolve, timeoutMs)
    void proc.exited.then(() => { clearTimeout(timer); resolve() })
  })
}

function settlePromise(promise: Promise<unknown>, timeoutMs: number): Promise<void> {
  return new Promise(resolve => {
    const timer = setTimeout(resolve, timeoutMs)
    timer.unref?.()
    void promise.then(() => { clearTimeout(timer); resolve() })
  })
}

function requireInt(value: number, name: string, min: 0 | 1): number {
  if (!Number.isInteger(value) || value < min) throw new ValidationError(name, min === 1 ? 'must be a positive integer' : 'must be a non-negative integer', value)
  return value
}

async function existingDirectory(path: string, display = path): Promise<string> {
  const resolved = resolve(path)
  let metadata
  try { metadata = await stat(resolved) } catch (error) { throw new ValidationError('workdir', 'must refer to an existing directory', display, { cause: errorMessage(error) }) }
  if (!metadata.isDirectory()) throw new ValidationError('workdir', 'must refer to an existing directory', display)
  return resolved
}
