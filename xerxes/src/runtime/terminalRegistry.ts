// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ActivityChanges } from './activityChanges.js'
import type { RunHistory, RunRecord } from './runHistory.js'
import { terminalOutputPage, type TerminalOutputCursor, type TerminalOutputPage } from './terminalOutput.js'

export type TerminalKind = 'background' | 'foreground' | 'pty'
export type TerminalSignal = 'SIGKILL' | 'SIGTERM'
export interface TerminalObservation { readonly text: string; readonly closed: boolean; readonly exitCode: number | null }
export interface TerminalControl { readonly interrupt?: () => Promise<void>; readonly write?: (chars: string) => Promise<void>; readonly kill?: (signal: TerminalSignal) => Promise<void> }
export interface TerminalHandle { append(text: string): void; close(exitCode: number | null): void; handOff(): string; readonly id: string }

export interface TerminalOpenOptions {
  readonly command: string; readonly control?: TerminalControl; readonly cwd: string; readonly ownerSessionId: string
  readonly id: string; readonly kind: TerminalKind; readonly label?: string; readonly quiet?: boolean; readonly pid?: number
}

export interface TerminalSummary {
  readonly canInterrupt: boolean; readonly canKill: boolean; readonly canWrite: boolean; readonly command: string; readonly cwd: string
  readonly endedAt?: number; readonly exitCode: number | null; readonly id: string; readonly kind: TerminalKind; readonly label: string
  readonly outputChars: number; readonly pid?: number; readonly running: boolean; readonly startedAt: number
}

export interface TerminalInspection extends TerminalSummary { readonly output: string; readonly outputTruncated: boolean }

export interface TerminalRegistryOptions {
  readonly runHistory?: RunHistory; readonly onRunComplete?: (run: RunRecord) => void; readonly onPersistenceError?: (error: unknown) => void
  readonly historyLimit?: number; readonly mirrorCapacity?: number; readonly now?: () => number
}

const DEFAULT_HISTORY_LIMIT = 40, DEFAULT_MIRROR_CAPACITY = 200_000, DEFAULT_INSPECT_CHARS = 20_000

interface TerminalEntry {
  readonly streamId: string; readonly observers: Set<(event: TerminalObservation) => void>; readonly command: string
  readonly control: TerminalControl; readonly cwd: string; endedAt: number | undefined; readonly ownerSessionId: string
  exitCode: number | null; readonly id: string; readonly kind: TerminalKind; readonly label: string; readonly mirror: TailBuffer
  readonly pid: number | undefined; running: boolean; cancellationAccepted: boolean; pendingKill: Promise<void> | undefined
  interruptAccepted: boolean; pendingInterrupt: Promise<void> | undefined; readonly startedAt: number
}

/** Session-scoped non-consuming mirror and control surface for every agent-driven terminal. */
export class TerminalRegistry {
  readonly activityChanges = new ActivityChanges()
  private readonly entries = new Map<string, TerminalEntry>()
  private readonly historyLimit: number
  private readonly mirrorCapacity: number
  private readonly now: () => number
  private readonly runHistory: RunHistory | undefined
  private readonly onRunComplete: ((run: RunRecord) => void) | undefined
  private readonly onPersistenceError: (error: unknown) => void

  constructor(options: TerminalRegistryOptions = {}) {
    this.historyLimit = positiveInteger(options.historyLimit ?? DEFAULT_HISTORY_LIMIT, 'historyLimit')
    this.mirrorCapacity = positiveInteger(options.mirrorCapacity ?? DEFAULT_MIRROR_CAPACITY, 'mirrorCapacity')
    this.now = options.now ?? (() => Date.now())
    this.runHistory = options.runHistory
    this.onRunComplete = options.onRunComplete
    this.onPersistenceError = options.onPersistenceError ?? (error => console.error('Terminal run history failed:', error))
  }

  open(options: TerminalOpenOptions): TerminalHandle {
    const id = options.id.trim(), ownerSessionId = options.ownerSessionId.trim()
    if (!id) throw new TypeError('terminal id must be a non-empty string')
    if (!ownerSessionId) throw new TypeError('terminal ownerSessionId must be a non-empty string')
    const run = this.runHistory?.start({ ownerSessionId, workspace: options.cwd, kind: 'terminal', sourceId: id, title: options.command, terminalKind: options.kind })
    const entry: TerminalEntry = {
      streamId: run?.id ?? crypto.randomUUID(), observers: new Set(), id, kind: options.kind, command: options.command,
      cwd: options.cwd, ownerSessionId, label: options.label?.trim() || firstWords(options.command), control: options.control ?? {},
      mirror: new TailBuffer(this.mirrorCapacity), running: true, cancellationAccepted: false, pendingKill: undefined,
      interruptAccepted: false, pendingInterrupt: undefined, exitCode: null, startedAt: this.now(), endedAt: undefined, pid: options.pid,
    }
    this.entries.delete(id); this.entries.set(id, entry); this.activityChanges.notify(); this.trim()
    const persistSafe = (fn: () => void): void => { try { fn() } catch (error) { this.onPersistenceError(error) } }
    if (run) persistSafe(() => this.runHistory?.checkpointTerminalOutput(ownerSessionId, run.id, '', 0))
    let checkpoint: ReturnType<typeof setTimeout> | undefined
    const clearCheckpoint = (): void => { if (checkpoint !== undefined) clearTimeout(checkpoint); checkpoint = undefined }
    const persist = (): void => {
      checkpoint = undefined
      if (!run || !entry.running) return
      const tail = entry.mirror.tail(this.mirrorCapacity)
      persistSafe(() => this.runHistory?.checkpointTerminalOutput(ownerSessionId, run.id, tail.text, entry.mirror.observed))
    }
    return {
      id,
      append: text => {
        if (!text) return
        entry.mirror.append(text)
        this.observe(entry, { text, closed: false, exitCode: null })
        if (run && entry.running && checkpoint === undefined) { checkpoint = setTimeout(persist, 250); checkpoint.unref?.() }
      },
      close: exitCode => {
        if (!entry.running) return
        entry.running = false
        entry.exitCode = typeof exitCode === 'number' && Number.isFinite(exitCode) ? exitCode : null
        entry.endedAt = this.now()
        this.activityChanges.notify()
        this.observe(entry, { text: '', closed: true, exitCode: entry.exitCode })
        entry.observers.clear()
        clearCheckpoint()
        if (run) {
          const tail = entry.mirror.tail(this.mirrorCapacity)
          const finish = (): void => persistSafe(() => {
            const interrupted = entry.interruptAccepted && entry.exitCode === 130
            const state = entry.cancellationAccepted ? 'cancelled' : interrupted ? 'interrupted' : entry.exitCode === 0 ? 'succeeded' : entry.exitCode === null ? 'interrupted' : 'failed'
            this.runHistory?.checkpointTerminalOutput(ownerSessionId, run.id, tail.text, entry.mirror.observed)
            const completed = this.runHistory?.finish(ownerSessionId, run.id, state, {
              output: tail.text, exitCode: entry.exitCode, outputTruncated: tail.truncated || entry.mirror.dropped,
              ...(entry.cancellationAccepted || interrupted || entry.exitCode === 0 ? {} : { error: entry.exitCode === null ? 'Process ended without an exit code' : `Process exited with code ${entry.exitCode}` }),
              notify: !options.quiet && (options.kind !== 'foreground' || entry.exitCode !== 0),
            })
            if (completed) this.onRunComplete?.(completed)
          })
          const pending = entry.pendingKill && entry.pendingInterrupt
            ? Promise.allSettled([entry.pendingKill, entry.pendingInterrupt]) : entry.pendingKill ?? entry.pendingInterrupt
          if (pending) void pending.then(finish, finish)
          else finish()
        }
        this.trim()
      },
      handOff: () => {
        if (!entry.running) return ''
        entry.running = false; clearCheckpoint()
        const output = entry.mirror.tail(this.mirrorCapacity).text
        if (this.entries.get(id) === entry) this.entries.delete(id)
        if (run) persistSafe(() => this.runHistory?.discard(ownerSessionId, run.id))
        this.observe(entry, { text: '', closed: true, exitCode: null })
        entry.observers.clear(); this.activityChanges.notify()
        return output
      },
    }
  }

  record(options: Omit<TerminalOpenOptions, 'control'> & { readonly exitCode: number | null; readonly output: string }): void {
    const h = this.open(options); h.append(options.output); h.close(options.exitCode)
  }

  list(ownerSessionId: string): TerminalSummary[] {
    const live = [...this.entries.values()].filter(e => e.ownerSessionId === ownerSessionId).map(summarize)
    const sources = new Set(live.map(e => e.id))
    const archived = this.runHistory?.list(ownerSessionId).filter(r => r.kind === 'terminal' && !sources.has(r.sourceId)) ?? []
    return [...archived.map(archivedTerminal), ...live]
  }

  hasRunning(ownerSessionId?: string): boolean {
    for (const e of this.entries.values()) if (e.running && (ownerSessionId === undefined || e.ownerSessionId === ownerSessionId)) return true
    return false
  }

  pidsLabelled(label: string): Set<number> {
    const pids = new Set<number>()
    for (const e of this.entries.values()) if (e.running && e.label === label && e.pid !== undefined) pids.add(e.pid)
    return pids
  }

  wasCancelled(ownerSessionId: string, id: string): boolean {
    const e = this.entries.get(id)
    if (e) return e.ownerSessionId === ownerSessionId && !e.running && e.cancellationAccepted
    const run = this.archivedRun(ownerSessionId, id)
    return run?.kind === 'terminal' && run.state === 'cancelled'
  }

  wasInterrupted(ownerSessionId: string, id: string): boolean {
    const e = this.entries.get(id)
    if (e) return e.ownerSessionId === ownerSessionId && !e.running && e.interruptAccepted && e.exitCode === 130
    const run = this.archivedRun(ownerSessionId, id)
    return run?.kind === 'terminal' && run.state === 'interrupted'
  }

  subscribe(ownerSessionId: string, id: string, observer: (event: TerminalObservation) => void): () => void {
    const e = this.entries.get(id)
    if (!e || e.ownerSessionId !== ownerSessionId) throw new Error('Unknown terminal')
    if (!e.running) throw new Error('Terminal already exited')
    e.observers.add(observer)
    return () => { e.observers.delete(observer) }
  }

  inspect(ownerSessionId: string, id: string, maxChars: number = DEFAULT_INSPECT_CHARS): TerminalInspection | undefined {
    const e = this.entries.get(id)
    if (e === undefined) {
      const run = this.archivedRun(ownerSessionId, id)
      if (!run || run.kind !== 'terminal') return undefined
      const limit = positiveInteger(maxChars, 'maxChars')
      return { ...archivedTerminal(run), output: run.output.slice(-limit), outputTruncated: run.outputTruncated || run.output.length > limit }
    }
    if (e.ownerSessionId !== ownerSessionId) return undefined
    const tail = e.mirror.tail(positiveInteger(maxChars, 'maxChars'))
    return Object.freeze({ ...summarize(e), output: tail.text, outputTruncated: tail.truncated || e.mirror.dropped })
  }

  readOutput(ownerSessionId: string, id: string, cursor?: TerminalOutputCursor, limit?: number): TerminalOutputPage {
    const e = this.entries.get(id)
    if (e) {
      if (e.ownerSessionId !== ownerSessionId) throw new Error('Unknown terminal')
      const tail = e.mirror.tail(this.mirrorCapacity).text
      const page = terminalOutputPage(e.streamId, tail, e.mirror.observed, e.running, cursor, limit)
      if (this.runHistory) {
        if (e.running) this.runHistory.checkpointTerminalOutput(ownerSessionId, e.streamId, tail, e.mirror.observed)
        else this.runHistory.terminalOutput(ownerSessionId, e.streamId, { streamId: e.streamId, offset: e.mirror.observed }, 1)
      }
      return page
    }
    if (!id.startsWith('run:') || !this.runHistory) throw new Error('Unknown terminal')
    return this.runHistory.terminalOutput(ownerSessionId, id.slice(4), cursor, limit)
  }

  async write(ownerSessionId: string, id: string, chars: string): Promise<void> {
    const e = this.liveEntry(ownerSessionId, id)
    if (!e.control.write) throw new Error('this terminal does not accept input')
    await e.control.write(chars)
  }

  async interrupt(ownerSessionId: string, id: string): Promise<void> {
    const e = this.liveEntry(ownerSessionId, id), fn = e.control.interrupt
    if (!fn) throw new Error('this terminal cannot be interrupted')
    return this.runPending(e, 'pendingInterrupt', fn, () => { e.interruptAccepted = true; if (!e.running) this.activityChanges.notify() })
  }

  async kill(ownerSessionId: string, id: string, signal: TerminalSignal = 'SIGTERM'): Promise<void> {
    const e = this.liveEntry(ownerSessionId, id), fn = e.control.kill
    if (!fn) throw new Error('this terminal cannot be killed from here')
    return this.runPending(e, 'pendingKill', () => fn(signal), () => { e.cancellationAccepted = true })
  }

  clear(): void { this.entries.clear(); this.activityChanges.notify() }

  private async runPending(e: TerminalEntry, key: 'pendingInterrupt' | 'pendingKill', run: () => Promise<void>, onAccept: () => void): Promise<void> {
    if (e[key]) return e[key]
    const pending = Promise.resolve().then(run).then(onAccept)
    e[key] = pending
    try { await pending } finally { e[key] = undefined }
  }

  private archivedRun(ownerSessionId: string, id: string): RunRecord | undefined {
    return id.startsWith('run:') ? this.runHistory?.inspect(ownerSessionId, id.slice(4)) : undefined
  }

  private liveEntry(ownerSessionId: string, id: string): TerminalEntry {
    const e = this.entries.get(id)
    if (e === undefined || e.ownerSessionId !== ownerSessionId) throw new Error(`unknown terminal: ${id}`)
    if (!e.running) throw new Error('this terminal has already exited')
    return e
  }

  private observe(entry: TerminalEntry, event: TerminalObservation): void {
    for (const o of entry.observers) try { o(event) } catch (error) { console.error('Terminal observer failed:', error) }
  }

  private trim(): void {
    let closed = 0
    for (const e of this.entries.values()) if (!e.running) closed += 1
    let excess = closed - this.historyLimit
    if (excess <= 0) return
    for (const [id, e] of this.entries) { if (excess === 0) break; if (!e.running) { this.entries.delete(id); excess -= 1 } }
  }
}

class TailBuffer {
  private chunks: string[] = []
  private headIndex = 0
  private droppedChars = 0
  private length = 0
  private total = 0

  constructor(private readonly capacity: number) {}
  get dropped(): boolean { return this.droppedChars > 0 }
  get observed(): number { return this.total }

  append(text: string): void {
    if (!text) return
    this.total += text.length
    if (text.length >= this.capacity) {
      const kept = text.slice(text.length - this.capacity)
      this.droppedChars += this.length + (text.length - kept.length)
      this.chunks = kept ? [kept] : []; this.headIndex = 0; this.length = kept.length; return
    }
    this.chunks.push(text); this.length += text.length
    while (this.length > this.capacity && this.headIndex < this.chunks.length) {
      const first = this.chunks[this.headIndex]
      if (first === undefined) break
      const excess = this.length - this.capacity
      if (first.length <= excess) { this.chunks[this.headIndex++] = ''; this.length -= first.length; this.droppedChars += first.length }
      else { this.chunks[this.headIndex] = first.slice(excess); this.length -= excess; this.droppedChars += excess }
    }
    if (this.headIndex >= 64 && this.headIndex * 2 >= this.chunks.length) { this.chunks = this.chunks.slice(this.headIndex); this.headIndex = 0 }
    else if (this.chunks.length - this.headIndex > 512) { const j = (this.headIndex > 0 ? this.chunks.slice(this.headIndex) : this.chunks).join(''); this.chunks = j ? [j] : []; this.headIndex = 0 }
  }

  tail(maxChars: number): { readonly text: string; readonly truncated: boolean } {
    const joined = this.headIndex > 0 ? this.chunks.slice(this.headIndex).join('') : this.chunks.length === 1 ? this.chunks[0]! : this.chunks.join('')
    if (this.headIndex > 0 || this.chunks.length > 1) { this.chunks = joined ? [joined] : []; this.headIndex = 0 }
    return joined.length <= maxChars ? { text: joined, truncated: false } : { text: joined.slice(joined.length - maxChars), truncated: true }
  }
}

const archivedTerminal = (run: RunRecord): TerminalSummary => ({
  id: `run:${run.id}`, kind: run.terminalKind ?? 'background', command: run.title, label: run.title, cwd: run.workspace,
  startedAt: run.startedAt, ...(run.endedAt === null ? {} : { endedAt: run.endedAt }), running: run.state === 'running',
  exitCode: run.exitCode, outputChars: run.output.length, canInterrupt: false, canKill: false, canWrite: false,
})

const summarize = (e: TerminalEntry): TerminalSummary => Object.freeze({
  id: e.id, kind: e.kind, label: e.label, command: e.command, cwd: e.cwd, running: e.running, exitCode: e.exitCode,
  startedAt: e.startedAt, outputChars: e.mirror.observed, canWrite: e.running && e.control.write !== undefined,
  canInterrupt: e.running && e.control.interrupt !== undefined, canKill: e.running && e.control.kill !== undefined,
  ...(e.pid === undefined ? {} : { pid: e.pid }), ...(e.endedAt === undefined ? {} : { endedAt: e.endedAt }),
})

const firstWords = (cmd: string, max = 48): string => { const l = cmd.replace(/\s+/g, ' ').trim(); return !l ? 'shell' : l.length > max ? `${l.slice(0, max - 1)}…` : l }
const positiveInteger = (v: number, name: string): number => { if (!Number.isInteger(v) || v < 1) throw new TypeError(`${name} must be a positive integer`); return v }
