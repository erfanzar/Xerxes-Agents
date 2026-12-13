// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomUUID } from 'node:crypto'
import { isAbsolute } from 'node:path'
import type { JsonRpcPayload } from '../protocol/jsonRpc.js'
import { resolveProjectDirectory } from './paths.js'
import { EVENT_BATCH_BYTES, EVENT_HARD_BYTES, eventBytes, TransportEventJournal, type EventGapReason, type TransportEvent } from './transportEventJournal.js'

const BACKPRESSURE_RETRY_MS = 20, MAX_SUBSCRIPTION_QUEUED_EVENTS = 10_000
const SUMMARY_HIDDEN_EVENTS = new Set(['text_part', 'think_part', 'thinking_part', 'text_delta', 'thinking_delta'])
const cachedEventBytes = new WeakMap<object, number>()

interface Subscription {
  readonly id: string; readonly owner: object; readonly projects: Set<string>; readonly sessions: Set<string> | undefined
  readonly detail: 'summary' | 'conversation'; readonly maxBytes: number; readonly send: (type: string, payload: JsonRpcPayload) => void
  cursor: string; watermark: number; queuedBytes: number; queuedEvents: number; paused: boolean; timer: ReturnType<typeof setTimeout> | undefined
}

export class EventSubscriptions {
  private readonly subscriptions = new Map<string, Subscription>()
  private readonly unlisten: () => void

  constructor(private readonly journal: TransportEventJournal, private readonly maxQueueBytes = EVENT_HARD_BYTES, private readonly blocked: (owner: object) => boolean = () => false) {
    this.unlisten = journal.listen(events => {
      for (const sub of this.subscriptions.values()) {
        if (!events) { this.gap(sub, 'journal_unavailable'); continue }
        if (sub.paused) continue
        for (const ev of events) if (ev.sequence > sub.watermark && this.accepts(sub, ev)) { sub.queuedBytes += queuedEventBytes(ev, sub.maxBytes); sub.queuedEvents += 1 }
        if (sub.queuedBytes > this.maxQueueBytes || sub.queuedEvents > MAX_SUBSCRIPTION_QUEUED_EVENTS) this.gap(sub, 'retention')
        else this.schedule(sub)
      }
    })
  }

  subscribe(owner: object, params: JsonRpcPayload, send: Subscription['send']): JsonRpcPayload {
    if ([...this.subscriptions.values()].filter(s => s.owner === owner).length >= 32) throw new Error('Too many event subscriptions')
    const projects = strings(params.project_dirs, 'project_dirs')
    if (!projects.length || projects.some(p => !isAbsolute(p))) throw new Error('project_dirs must contain absolute paths')
    if (params.detail !== 'summary' && params.detail !== 'conversation') throw new Error('detail must be summary or conversation')
    const after = optionalCursor(params.after_cursor), checked = this.journal.checkCursor(after)
    const sub: Subscription = {
      id: randomUUID(), owner, projects: new Set(projects.map(p => resolveProjectDirectory(p))),
      sessions: params.session_ids === undefined ? undefined : new Set(strings(params.session_ids, 'session_ids')),
      detail: params.detail, maxBytes: byteLimit(params.max_batch_bytes), send,
      cursor: after ?? this.journal.watermark, watermark: this.journal.sequence, queuedBytes: 0, queuedEvents: 0, paused: Boolean(checked.reason), timer: undefined,
    }
    this.subscriptions.set(sub.id, sub)
    if (checked.reason) sub.timer = setTimeout(() => { sub.timer = undefined; this.gap(sub, checked.reason!) }, 0)
    else this.schedule(sub)
    return { ok: true, subscription_id: sub.id, stream_id: this.journal.streamId, watermark: this.journal.watermark, oldest_cursor: this.journal.oldestCursor, reset_required: Boolean(checked.reason) }
  }

  read(owner: object, params: JsonRpcPayload): JsonRpcPayload {
    const sub = this.owned(owner, params.subscription_id), after = optionalCursor(params.after_cursor) ?? sub.cursor
    const page = this.journal.read(after, { limit: integer(params.limit, 500, 1, 500), maxBytes: Math.min(sub.maxBytes, byteLimit(params.max_bytes)), accepts: e => this.accepts(sub, e) })
    if (page.reason) this.gap(sub, page.reason, after)
    else if (sub.paused) { sub.paused = false; sub.cursor = page.next_cursor; sub.watermark = this.journal.sequence; sub.queuedBytes = sub.queuedEvents = 0; this.schedule(sub) }
    return { ok: true, events: page.events, next_cursor: page.next_cursor, has_more: page.has_more, watermark: page.watermark, reset_required: page.reset_required }
  }

  unsubscribe(owner: object, params: JsonRpcPayload): JsonRpcPayload { this.remove(this.owned(owner, params.subscription_id)); return { ok: true } }
  disconnect(owner: object): void { for (const sub of this.subscriptions.values()) if (sub.owner === owner) this.remove(sub) }
  hasSessionSubscription(sessionId: string): boolean { for (const sub of this.subscriptions.values()) if (sub.sessions?.has(sessionId)) return true; return false }
  close(): void { this.unlisten(); for (const sub of this.subscriptions.values()) this.remove(sub) }

  private owned(owner: object, id: unknown): Subscription {
    const sub = typeof id === 'string' ? this.subscriptions.get(id) : undefined
    if (!sub || sub.owner !== owner) throw new Error('Unknown event subscription on this connection')
    return sub
  }
  private accepts(sub: Subscription, ev: TransportEvent): boolean {
    if (!sub.projects.has(ev.project_dir)) return false
    if (sub.sessions && (ev.session_id === undefined || !sub.sessions.has(ev.session_id))) return false
    if (sub.detail === 'conversation') return true
    if (ev.type === 'swarm_event' && ev.payload.kind === 'member_activity') return false
    return !SUMMARY_HIDDEN_EVENTS.has(detailEventType(ev.type, ev.payload))
  }
  private schedule(sub: Subscription, delayMs = 0): void {
    if (sub.timer || sub.paused || !this.subscriptions.has(sub.id)) return
    sub.timer = setTimeout(() => { sub.timer = undefined; this.pump(sub) }, delayMs)
  }
  private pump(sub: Subscription): void {
    if (sub.paused || !this.subscriptions.has(sub.id)) return
    if (this.blocked(sub.owner)) { this.schedule(sub, BACKPRESSURE_RETRY_MS); return }
    const checked = this.journal.checkCursor(sub.cursor)
    if (checked.reason) { this.gap(sub, checked.reason); return }
    const through = checked.sequence < sub.watermark ? sub.watermark : this.journal.sequence
    const page = this.journal.read(sub.cursor, { maxBytes: sub.maxBytes, through, accepts: e => this.accepts(sub, e) })
    if (page.reason) { this.gap(sub, page.reason); return }
    let drainedBytes = 0, drainedEvents = 0
    for (const ev of page.events) if (ev.sequence > sub.watermark) { drainedBytes += queuedEventBytes(ev, sub.maxBytes); drainedEvents += 1 }
    sub.queuedBytes = Math.max(0, sub.queuedBytes - drainedBytes); sub.queuedEvents = Math.max(0, sub.queuedEvents - drainedEvents); sub.cursor = page.next_cursor
    if (page.events.length) this.send(sub, 'event_batch', { subscription_id: sub.id, events: page.events, through_cursor: page.next_cursor })
    if (page.has_more || sub.cursor !== this.journal.watermark) this.schedule(sub)
    else { sub.watermark = this.journal.sequence; sub.queuedBytes = sub.queuedEvents = 0 }
  }
  private gap(sub: Subscription, reason: EventGapReason, requested = sub.cursor): void {
    if (sub.timer) clearTimeout(sub.timer)
    sub.timer = undefined; sub.paused = true; sub.queuedBytes = sub.queuedEvents = 0
    this.send(sub, 'event_gap', { subscription_id: sub.id, requested_cursor: requested, oldest_cursor: this.journal.oldestCursor, watermark: this.journal.watermark, reason })
  }
  private send(sub: Subscription, type: string, payload: JsonRpcPayload): void {
    try { sub.send(type, payload) } catch (error) { this.remove(sub); console.error('Daemon event subscriber disconnected after delivery failure:', error) }
  }
  private remove(sub: Subscription): void { if (sub.timer) clearTimeout(sub.timer); this.subscriptions.delete(sub.id) }
}

function queuedEventBytes(event: { readonly payload: JsonRpcPayload }, maxBytes: number): number {
  if (event.payload.truncated === true && typeof event.payload.original_bytes === 'number') return Math.min(event.payload.original_bytes, maxBytes)
  let size = cachedEventBytes.get(event)
  if (size === undefined) { size = eventBytes(event); cachedEventBytes.set(event, size) }
  return Math.min(size, maxBytes)
}
function detailEventType(type: string, payload: JsonRpcPayload, depth = 0): string {
  if (depth >= 4) return type
  if (type === 'cron_event' && typeof payload.event_type === 'string') { const n = record(payload.payload); return n ? detailEventType(payload.event_type, n, depth + 1) : payload.event_type }
  const n = type === 'subagent_event' ? record(payload.event) : undefined
  return n && typeof n.type === 'string' ? detailEventType(n.type, record(n.payload) ?? {}, depth + 1) : type
}
const record = (v: unknown): JsonRpcPayload | undefined => (typeof v === 'object' && v !== null && !Array.isArray(v) ? v as JsonRpcPayload : undefined)
const strings = (v: unknown, name: string): string[] => { if (!Array.isArray(v) || v.length > 200 || v.some(i => typeof i !== 'string' || !i || i.length > 4096)) throw new Error(`${name} must be a bounded string array`); return v as string[] }
const optionalCursor = (v: unknown): string | undefined => { if (v === undefined) return undefined; if (typeof v !== 'string' || !v || v.length > 200) throw new Error('Invalid event cursor'); return v }
const byteLimit = (v: unknown): number => integer(v, EVENT_BATCH_BYTES, 1024, EVENT_HARD_BYTES)
const integer = (v: unknown, fallback: number, min: number, max: number): number => { if (v === undefined) return fallback; if (typeof v !== 'number' || !Number.isSafeInteger(v) || v < min || v > max) throw new Error(`Expected integer between ${min} and ${max}`); return v }
