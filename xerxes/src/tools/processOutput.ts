// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { deliverProcessSignal, sweepProcessGroupAfterExit } from '../runtime/processRegistry.js'

const DEFAULT_CAPACITY = 1_000_000
const OUTPUT_ABANDON_MS = 250

export const KILL_ESCALATION_GRACE_MS = 2_000
export const PROCESS_GROUPS_AVAILABLE = process.platform !== 'win32'

export class BoundedOutputBuffer {
  private chunks: string[] = []
  private droppedChars = 0
  private head = ''
  private length = 0
  private observedChars = 0

  constructor(private capacity: number = DEFAULT_CAPACITY, private readonly headCapacity = 0) {}

  get dropped(): boolean { return this.droppedChars > 0 }
  get size(): number { return this.length }
  growCapacity(capacity: number): void { this.capacity = Math.max(this.capacity, capacity) }

  append(text: string): void {
    if (!text) return
    if (this.head.length < this.headCapacity) this.head += text.slice(0, this.headCapacity - this.head.length)
    this.observedChars += text.length
    this.chunks.push(text)
    this.length += text.length
    while (this.length > this.capacity && this.chunks.length > 0) {
      const first = this.chunks[0]
      if (first === undefined) break
      const excess = this.length - this.capacity
      if (first.length <= excess) {
        this.chunks.shift(); this.length -= first.length; this.droppedChars += first.length
      } else {
        this.chunks[0] = first.slice(excess); this.length -= excess; this.droppedChars += excess
      }
    }
  }

  take(maxChars: number): { readonly text: string; readonly truncated: boolean } {
    const joined = this.chunks.join('')
    if (joined.length <= maxChars) { this.chunks = []; this.length = 0; return { text: joined, truncated: false } }
    const rest = joined.slice(maxChars)
    this.chunks = [rest]; this.length = rest.length
    return { text: joined.slice(0, maxChars), truncated: true }
  }

  peek(maxChars: number): { readonly text: string; readonly truncated: boolean } {
    const joined = this.chunks.join('')
    return joined.length <= maxChars ? { text: joined, truncated: false } : { text: joined.slice(0, maxChars), truncated: true }
  }

  summarize(maxChars: number): { readonly text: string; readonly truncated: boolean } {
    const joined = this.chunks.join('')
    if (!this.dropped && joined.length <= maxChars) return { text: joined, truncated: false }
    const head = this.head.slice(0, Math.floor(maxChars / 2))
    const tail = joined.slice(-(maxChars - head.length))
    return { text: `${head}\n…[${this.observedChars - head.length - tail.length} chars omitted]…\n${tail}`, truncated: true }
  }
}

export interface StreamDrain { cancel(): void; readonly done: Promise<void> }

export function drainStream(
  stream: ReadableStream<Uint8Array> | null | undefined,
  buffer: BoundedOutputBuffer,
  observer?: (text: string) => void,
): StreamDrain {
  if (!stream) return { done: Promise.resolve(), cancel: () => {} }
  const reader = stream.getReader()
  const decoder = new TextDecoder()
  let cancelled = false
  const emit = (text: string): void => {
    buffer.append(text)
    if (observer) { try { observer(text) } catch { /* mirror failure must not break drain */ } }
  }
  const done = (async () => {
    try {
      for (;;) {
        const { done: finished, value } = await reader.read()
        if (finished || cancelled) break
        if (value) emit(decoder.decode(value, { stream: true }))
      }
      if (!cancelled) { const tail = decoder.decode(); if (tail) emit(tail) }
    } catch { /* closed/errored pipe ends output normally */ } finally {
      try { reader.releaseLock() } catch { /* already released */ }
    }
  })()
  return { done, cancel: () => { cancelled = true; void reader.cancel().catch(() => {}) } }
}

export function capOutput(output: string, maxChars: number): { readonly text: string; readonly truncated: boolean } {
  return output.length <= maxChars ? { text: output, truncated: false } : { text: `${output.slice(0, maxChars)}\n…[truncated]…`, truncated: true }
}

export interface CollectableSubprocess {
  readonly exitCode: number | null; readonly exited: Promise<number>; readonly pid: number
  readonly stderr: ReadableStream<Uint8Array> | null; readonly stdout: ReadableStream<Uint8Array> | null
  kill(signal?: number | NodeJS.Signals): unknown
}

export interface CollectedSubprocessOutput {
  readonly exitCode: number | null; readonly stderr: string; readonly stdout: string; readonly timedOut: boolean
}

export async function raceBounded<T>(promise: Promise<T>, timeoutMs: number): Promise<T | null> {
  let timer: ReturnType<typeof setTimeout> | undefined
  try {
    return await Promise.race([promise, new Promise<null>(resolve => { timer = setTimeout(() => resolve(null), timeoutMs) })])
  } finally {
    if (timer !== undefined) clearTimeout(timer)
  }
}

export async function collectChildOutput(
  child: CollectableSubprocess,
  options: { readonly capacityChars?: number; readonly processGroupLeader?: boolean; readonly settleMs?: number; readonly timeoutMs?: number } = {},
): Promise<CollectedSubprocessOutput> {
  const capacity = options.capacityChars ?? DEFAULT_CAPACITY
  const stdoutBuffer = new BoundedOutputBuffer(capacity)
  const stderrBuffer = new BoundedOutputBuffer(capacity)
  const stdoutDrain = drainStream(child.stdout, stdoutBuffer)
  const stderrDrain = drainStream(child.stderr, stderrBuffer)
  const groupLeader = options.processGroupLeader ?? false
  let timedOut = false
  let timer: ReturnType<typeof setTimeout> | undefined
  let escalateTimer: ReturnType<typeof setTimeout> | undefined
  if (options.timeoutMs !== undefined) {
    timer = setTimeout(() => {
      timedOut = true
      try { deliverProcessSignal(child, 'SIGTERM', groupLeader) } catch { /* already gone */ }
      escalateTimer = setTimeout(() => {
        try { if (child.exitCode === null) deliverProcessSignal(child, 'SIGKILL', groupLeader) } catch { /* already gone */ }
      }, KILL_ESCALATION_GRACE_MS)
    }, options.timeoutMs)
  }
  try {
    const exitCode = await child.exited
    await raceBounded(Promise.all([stdoutDrain.done, stderrDrain.done]).then(() => undefined), options.settleMs ?? OUTPUT_ABANDON_MS)
    return {
      exitCode,
      stdout: stdoutBuffer.peek(Number.MAX_SAFE_INTEGER).text,
      stderr: stderrBuffer.peek(Number.MAX_SAFE_INTEGER).text,
      timedOut,
    }
  } finally {
    if (timer !== undefined) clearTimeout(timer)
    if (escalateTimer !== undefined) clearTimeout(escalateTimer)
    stdoutDrain.cancel(); stderrDrain.cancel()
    await sweepProcessGroupAfterExit(child)
  }
}
