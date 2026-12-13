// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import { memoryGuardNote } from '../runtime/memoryGuard.js'
import { ProcessRegistry, sweepProcessGroupAfterExit, terminalExitCode, type ProcessRecord } from '../runtime/processRegistry.js'
import type { TerminalHandle, TerminalRegistry } from '../runtime/terminalRegistry.js'
import { BoundedOutputBuffer, capOutput, drainStream, PROCESS_GROUPS_AVAILABLE, raceBounded, type StreamDrain } from './processOutput.js'

const OUTPUT_CAPACITY_CHARS = 1_000_000
const KILL_GRACE_MS = 2_000

export const MAX_CHECK_WAIT_MS = 60_000
export const LEGACY_PRIVATE_BACKGROUND_SCOPE: unique symbol = Symbol('legacy-private-background-commands')

export type BackgroundCommandOwner = string | typeof LEGACY_PRIVATE_BACKGROUND_SCOPE

export interface BackgroundAdoptOptions {
  readonly child: Bun.Subprocess; readonly command: readonly string[]; readonly cwd: string
  readonly drains: readonly StreamDrain[]; readonly name?: string; readonly startedAt?: number
  readonly stderr: BoundedOutputBuffer; readonly stdout: BoundedOutputBuffer
}

export interface BackgroundStartOptions {
  readonly args?: readonly string[]; readonly command: string; readonly cwd: string
  readonly name?: string; readonly env?: Readonly<Record<string, string>>
}

export interface BackgroundStartResult {
  readonly command: readonly string[]; readonly cwd: string; readonly pid: number
  readonly procId: string; readonly running: true
}

export interface BackgroundCheckResult {
  readonly command: readonly string[]; readonly droppedOutput?: true; readonly exitCode: number | null
  readonly procId: string; readonly running: boolean; readonly stderr: string
  readonly stdout: string; readonly truncated: boolean
}

interface BackgroundEntry {
  readonly command: readonly string[]; readonly drains: readonly StreamDrain[]; readonly completion: Promise<void>
  readonly owner: BackgroundCommandOwner; readonly process: Bun.Subprocess; readonly startedAt: number
  readonly stderr: BoundedOutputBuffer; readonly stdout: BoundedOutputBuffer; readonly terminal?: TerminalHandle
}

type KillResult = { readonly exitCode: number | null; readonly procId: string; readonly signalled: boolean }

export class BackgroundCommandManager {
  private readonly entries = new Map<string, BackgroundEntry>()
  private readonly terminals: TerminalRegistry | undefined

  constructor(private readonly registry: ProcessRegistry = new ProcessRegistry(), terminals?: TerminalRegistry) {
    this.terminals = terminals
  }

  start(options: BackgroundStartOptions): BackgroundStartResult {
    return this.startForOwner(LEGACY_PRIVATE_BACKGROUND_SCOPE, options)
  }

  startForOwner(owner: BackgroundCommandOwner, options: BackgroundStartOptions): BackgroundStartResult {
    const argv = [options.command, ...(options.args ?? [])]
    const startedAt = Date.now()
    const child = Bun.spawn(argv, {
      cwd: options.cwd,
      ...(options.env ? { env: { ...process.env, ...options.env } } : {}),
      stdin: 'ignore', stdout: 'pipe', stderr: 'pipe',
      ...(PROCESS_GROUPS_AVAILABLE ? { detached: true } : {}),
    })
    const stdout = new BoundedOutputBuffer(OUTPUT_CAPACITY_CHARS)
    const stderr = new BoundedOutputBuffer(OUTPUT_CAPACITY_CHARS)
    return this.registerEntry(owner, child, argv, options.cwd, options.name, startedAt, stdout, stderr, terminal => [
      drainStream(child.stdout as ReadableStream<Uint8Array>, stdout, text => terminal?.append(text)),
      drainStream(child.stderr as ReadableStream<Uint8Array>, stderr, text => terminal?.append(text)),
    ])
  }

  adoptForOwner(owner: BackgroundCommandOwner, options: BackgroundAdoptOptions, onTerminal?: (terminal: TerminalHandle) => void): BackgroundStartResult {
    return this.registerEntry(
      owner, options.child, options.command, options.cwd, options.name, options.startedAt ?? Date.now(), options.stdout, options.stderr,
      terminal => {
        if (terminal) onTerminal?.(terminal)
        options.stdout.growCapacity(OUTPUT_CAPACITY_CHARS)
        options.stderr.growCapacity(OUTPUT_CAPACITY_CHARS)
        return options.drains
      },
    )
  }

  check(procId: string, maxOutputChars: number, waitMs = 0): Promise<BackgroundCheckResult> {
    return this.checkForOwner(LEGACY_PRIVATE_BACKGROUND_SCOPE, procId, maxOutputChars, waitMs)
  }

  async checkForOwner(owner: BackgroundCommandOwner, procId: string, maxOutputChars: number, waitMs = 0, signal?: AbortSignal, wake?: AbortSignal): Promise<BackgroundCheckResult> {
    const entry = this.require(procId, owner)
    if (waitMs > 0 && !signal?.aborted && !wake?.aborted) {
      let release: (() => void) | undefined
      const aborted = new Promise<void>(resolve => {
        release = () => resolve()
        signal?.addEventListener('abort', release, { once: true })
        wake?.addEventListener('abort', release, { once: true })
      })
      try {
        await raceBounded(Promise.race([entry.process.exited.then(() => undefined, () => undefined), aborted]), Math.min(waitMs, MAX_CHECK_WAIT_MS))
      } finally {
        if (release) { signal?.removeEventListener('abort', release); wake?.removeEventListener('abort', release) }
      }
    }
    signal?.throwIfAborted()
    const exitCode = terminalExitCode(entry.process)
    const running = exitCode === null
    if (!running) await raceBounded(Promise.all(entry.drains.map(d => d.done)).then(() => undefined), 50)
    const outText = entry.stdout.take(maxOutputChars)
    const errText = entry.stderr.take(maxOutputChars)
    const guardNote = running ? undefined : memoryGuardNote(entry.process.pid, entry.startedAt)
    const dropped = entry.stdout.dropped || entry.stderr.dropped
    return {
      procId, command: entry.command, running, exitCode,
      stdout: capOutput(outText.text, maxOutputChars).text,
      stderr: capOutput(errText.text, maxOutputChars).text + (guardNote ? (errText.text ? '\n' : '') + guardNote : ''),
      truncated: outText.truncated || errText.truncated,
      ...(dropped ? { droppedOutput: true as const } : {}),
    }
  }

  kill(procId: string, signal: 'SIGKILL' | 'SIGTERM' = 'SIGTERM'): Promise<KillResult> {
    return this.killForOwner(LEGACY_PRIVATE_BACKGROUND_SCOPE, procId, signal)
  }

  async killForOwner(owner: BackgroundCommandOwner, procId: string, signal: 'SIGKILL' | 'SIGTERM' = 'SIGTERM'): Promise<KillResult> {
    const entry = this.require(procId, owner)
    const signalled = this.registry.signal(procId, signal)
    if (signalled) {
      const finished = await this.exitedWithin(entry, KILL_GRACE_MS)
      if (!finished && signal === 'SIGTERM') {
        this.registry.signal(procId, 'SIGKILL')
        await this.exitedWithin(entry, KILL_GRACE_MS)
      }
    }
    if (terminalExitCode(entry.process) === null) {
      throw new Error('Command shutdown could not be confirmed; its handle is retained for inspection or another stop attempt')
    }
    if (signalled && PROCESS_GROUPS_AVAILABLE) await sweepProcessGroupAfterExit(entry.process)
    await entry.completion
    this.release(procId)
    return { procId, signalled, exitCode: terminalExitCode(entry.process) }
  }

  list(): readonly ProcessRecord[] { return this.listForOwner(LEGACY_PRIVATE_BACKGROUND_SCOPE) }
  listForOwner(owner: BackgroundCommandOwner): readonly ProcessRecord[] {
    return this.registry.list().filter(r => this.entries.get(r.procId)?.owner === owner)
  }

  disposeOwner(owner: BackgroundCommandOwner): Promise<void> { return this.disposeMatching(e => e.owner === owner) }
  disposeAll(): Promise<void> { return this.disposeMatching(() => true) }

  private registerEntry(
    owner: BackgroundCommandOwner, child: Bun.Subprocess, command: readonly string[], cwd: string,
    name: string | undefined, startedAt: number, stdout: BoundedOutputBuffer, stderr: BoundedOutputBuffer,
    attachDrains: (terminal: TerminalHandle | undefined) => readonly StreamDrain[],
  ): BackgroundStartResult {
    const cmdLine = command.join(' ')
    const procId = this.registry.register(child, {
      command: cmdLine, cwd,
      ...(name ? { name } : {}),
      ...(PROCESS_GROUPS_AVAILABLE ? { processGroupLeader: true } : {}),
    })
    let terminal: TerminalHandle | undefined
    try {
      terminal = this.terminals?.open({
        id: procId, kind: 'background',
        ownerSessionId: typeof owner === 'string' ? owner : 'legacy-private-background-commands',
        command: cmdLine, cwd, pid: child.pid,
        ...(name ? { label: name } : {}),
        control: { kill: async sig => void (await this.killForOwner(owner, procId, sig)) },
      })
    } catch (error) {
      try { this.registry.signal(procId, 'SIGKILL') } catch { /* already gone */ }
      this.registry.remove(procId)
      throw error
    }
    const drains = attachDrains(terminal)
    this.entries.set(procId, {
      command, completion: finishTerminal(child, drains, terminal), drains, owner, process: child, startedAt, stdout, stderr,
      ...(terminal ? { terminal } : {}),
    })
    return { procId, pid: child.pid, running: true, command, cwd }
  }

  private async exitedWithin(entry: BackgroundEntry, graceMs: number): Promise<boolean> {
    return (await raceBounded(entry.process.exited.then(() => true, () => true), graceMs)) === true
  }

  private async disposeMatching(match: (entry: BackgroundEntry) => boolean): Promise<void> {
    await Promise.all([...this.entries.entries()].filter(([, e]) => match(e)).map(async ([procId, e]) => {
      try { await this.killForOwner(e.owner, procId, 'SIGKILL') } catch { /* already gone */ }
    }))
  }

  private require(procId: string, owner: BackgroundCommandOwner): BackgroundEntry {
    const entry = this.entries.get(procId)
    if (entry === undefined || entry.owner !== owner) throw new ValidationError('proc_id', 'is not a known background command', procId)
    return entry
  }

  private release(procId: string): void {
    const entry = this.entries.get(procId)
    for (const drain of entry?.drains ?? []) drain.cancel()
    entry?.terminal?.close(terminalExitCode(entry.process))
    this.entries.delete(procId)
    this.registry.remove(procId)
  }
}

async function finishTerminal(child: Bun.Subprocess, drains: readonly StreamDrain[], terminal: TerminalHandle | undefined): Promise<void> {
  const code = await child.exited.then(c => c, () => null)
  const drained = await raceBounded(Promise.all(drains.map(d => d.done)).then(() => true), 1_000)
  if (!drained) {
    for (const drain of drains) drain.cancel()
    terminal?.append('\n[Output capture stopped: process exited but its output pipes remained open.]\n')
  }
  terminal?.close(code)
}
