// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Coalescing ~16ms micro-batcher for daemon -> renderer Electron IPC events. */

export const DAEMON_EVENT_CHANNEL = 'daemon:event'
export const DAEMON_EVENT_BATCH_CHANNEL = 'daemon:event-batch'

export interface DaemonEventFrame { readonly type: string; readonly payload: Record<string, unknown> }
export interface DaemonEventBatcherOptions {
  readonly sendSingle: (type: string, payload: Record<string, unknown>) => void
  readonly sendBatch: (frames: readonly DaemonEventFrame[]) => void
  readonly flushMs?: number
  readonly maxBatchSize?: number
  readonly setTimer?: (fn: () => void, ms: number) => ReturnType<typeof setTimeout>
  readonly clearTimer?: (handle: ReturnType<typeof setTimeout>) => void
}

const str = (p: Record<string, unknown>, k: string): string => (typeof p[k] === 'string' ? p[k] : '')

function sameNonTextFields(a: Record<string, unknown>, b: Record<string, unknown>, field: 'text' | 'think'): boolean {
  const keys = Object.keys(a)
  if (keys.length !== Object.keys(b).length) return false
  return keys.every(k => k === field || (Object.prototype.hasOwnProperty.call(b, k) && a[k] === b[k]))
}

function supersedeKeyOf(type: string, p: Record<string, unknown>): string | null {
  if (type === 'swarm_event' && p.kind === 'member_activity') {
    const member = str(p, 'member_name')
    return member ? `swarm_activity:${str(p, 'session_id')}\0${member}` : null
  }
  if (type === 'status_update' && p.goal_phase === undefined) return `status:${str(p, 'session_id')}\0${str(p, 'kind')}`
  if (type === 'subagent_event') {
    const kind = str(p, 'kind') || str(p, 'event_type')
    if (kind === 'heartbeat' || kind === 'progress') {
      const id = str(p, 'agent_id') || str(p, 'id') || str(p, 'subagent_id')
      return id ? `subagent:${str(p, 'session_id')}\0${id}\0${kind}` : null
    }
  }
  return null
}

function deltaFieldOf(type: string, p: Record<string, unknown>): 'text' | 'think' | null {
  if (type === 'text_part' && typeof p.text === 'string') return 'text'
  if (type === 'think_part') return typeof p.think === 'string' ? 'think' : (typeof p.text === 'string' ? 'text' : null)
  return null
}

export class DaemonEventBatcher {
  private readonly sendSingle: DaemonEventBatcherOptions['sendSingle']
  private readonly sendBatch: DaemonEventBatcherOptions['sendBatch']
  private readonly flushMs: number
  private readonly maxBatchSize: number
  private readonly setTimer: (fn: () => void, ms: number) => ReturnType<typeof setTimeout>
  private readonly clearTimer: (handle: ReturnType<typeof setTimeout>) => void
  private queue: Array<{ type: string; payload: Record<string, unknown> }> = []
  private supersedeIndex = new Map<string, number>()
  private timer: ReturnType<typeof setTimeout> | undefined
  private disposed = false

  constructor(options: DaemonEventBatcherOptions) {
    this.sendSingle = options.sendSingle; this.sendBatch = options.sendBatch
    this.flushMs = Math.max(0, options.flushMs ?? 16)
    this.maxBatchSize = Math.max(1, options.maxBatchSize ?? 128)
    this.setTimer = options.setTimer ?? ((fn, ms) => { const h = setTimeout(fn, ms); h.unref?.(); return h })
    this.clearTimer = options.clearTimer ?? (h => clearTimeout(h))
  }

  get pendingCount(): number { return this.queue.length }

  push(type: string, payload: Record<string, unknown>): void {
    if (this.disposed) return
    const deltaField = deltaFieldOf(type, payload)
    if (deltaField !== null) {
      const last = this.queue.at(-1)
      if (last && last.type === type && typeof last.payload[deltaField] === 'string' && sameNonTextFields(last.payload, payload, deltaField)) {
        last.payload = { ...last.payload, [deltaField]: (last.payload[deltaField] as string) + (payload[deltaField] as string) }
        return
      }
      this.enqueue(type, payload)
      return
    }
    const key = supersedeKeyOf(type, payload)
    if (key !== null) {
      const idx = this.supersedeIndex.get(key), prev = idx === undefined ? undefined : this.queue[idx]
      if (prev) {
        const merged = type === 'swarm_event' && prev.payload.status !== undefined && payload.status === undefined
          ? { ...payload, status: prev.payload.status } : payload
        this.queue[idx!] = { type, payload: merged }
        return
      }
      this.supersedeIndex.set(key, this.queue.length)
      this.enqueue(type, payload)
      return
    }
    if (this.queue.length > 0) this.flush()
    if (!this.disposed) this.sendSingle(type, payload)
  }

  flush(): void {
    if (this.timer !== undefined) { this.clearTimer(this.timer); this.timer = undefined }
    if (this.disposed || this.queue.length === 0) { this.queue = []; this.supersedeIndex.clear(); return }
    const batch = this.queue; this.queue = []; this.supersedeIndex.clear()
    if (batch.length === 1) this.sendSingle(batch[0]!.type, batch[0]!.payload)
    else this.sendBatch(batch)
  }

  dispose(): void {
    this.disposed = true
    if (this.timer !== undefined) { this.clearTimer(this.timer); this.timer = undefined }
    this.queue = []; this.supersedeIndex.clear()
  }

  private enqueue(type: string, payload: Record<string, unknown>): void {
    this.queue.push({ type, payload })
    if (this.queue.length >= this.maxBatchSize) { this.flush(); return }
    if (this.timer === undefined) this.timer = this.setTimer(() => { this.timer = undefined; this.flush() }, this.flushMs)
  }
}
