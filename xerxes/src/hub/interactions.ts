// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { redactInteractionPayload } from '../daemon/collaboration.js'
import { hasScope, type AccessTarget, type HubGrant, type HubPrincipal } from '../security/principal.js'
import type { CursorScope } from './cursor.js'
import { HUB_LIMITS, isRecord } from './protocol.js'

export type HubInteractionVisibility = 'full' | 'questions' | 'none'
export const INTERACTION_REQUEST_TYPES: ReadonlySet<string> = new Set(['approval_request', 'permission_request', 'question_request'])
export const INTERACTION_RESOLVED_TYPES: ReadonlySet<string> = new Set([
  'approval_response', 'permission_response', 'question_response', 'permission_resolved', 'question_resolved', 'interaction_resolved',
])
export const MAX_PENDING_FRAMES = 20
export const PENDING_INDEX_MAX_BYTES = 8 * 1024 * 1024
const MAX_UNWRAP_DEPTH = 4

export function hubInteractionVisibility(principal: HubPrincipal, grants: readonly HubGrant[], target: AccessTarget, now: number): HubInteractionVisibility {
  if (hasScope(principal, grants, target, 'permission.respond', now)) return 'full'
  if (hasScope(principal, grants, target, 'question.respond', now) || hasScope(principal, grants, target, 'question.delegated', now)) return 'questions'
  return 'none'
}

export function unwrapInteractionEvent(type: string, payload: Readonly<Record<string, unknown>>): { readonly type: string; readonly payload: Readonly<Record<string, unknown>> } {
  let current = { type, payload }
  for (let depth = 0; depth < MAX_UNWRAP_DEPTH && current.type === 'cron_event'; depth += 1) {
    const inner = current.payload.payload
    if (typeof current.payload.event_type !== 'string' || !isRecord(inner)) break
    current = { type: current.payload.event_type, payload: inner }
  }
  return current
}

export const isInteractionRequestEvent = (type: string, payload: Readonly<Record<string, unknown>>): boolean =>
  INTERACTION_REQUEST_TYPES.has(unwrapInteractionEvent(type, payload).type)

export function interactionPayloadFor(type: string, payload: Readonly<Record<string, unknown>>, visibility: HubInteractionVisibility, depth = 0): Readonly<Record<string, unknown>> {
  if (visibility === 'full') return payload
  if (type === 'cron_event') {
    const inner = payload.payload
    if (typeof payload.event_type !== 'string' || !isRecord(inner)) return payload
    if (depth >= MAX_UNWRAP_DEPTH) {
      return { ...(payload.job_id === undefined ? {} : { job_id: payload.job_id }), event_type: payload.event_type, payload: { redacted: true }, redacted: true }
    }
    const shown = interactionPayloadFor(payload.event_type, inner, visibility, depth + 1)
    return shown === inner ? payload : { ...payload, payload: shown }
  }
  if (!INTERACTION_REQUEST_TYPES.has(type) || (visibility === 'questions' && type === 'question_request')) return payload
  return redactInteractionPayload(type === 'question_request' ? 'question_request' : 'approval_request', { ...payload })
}

export function redactEventsFor<T extends { readonly type: string; readonly workspace_id: string; readonly session_id?: string; readonly payload: Readonly<Record<string, unknown>> }>(
  events: readonly T[], visibility: (target: AccessTarget) => HubInteractionVisibility,
): T[] {
  return events.map(event => {
    if (!isInteractionRequestEvent(event.type, event.payload)) return event
    const payload = interactionPayloadFor(event.type, event.payload, visibility({ workspaceId: event.workspace_id, ...(event.session_id === undefined ? {} : { sessionId: event.session_id }) }))
    return payload === event.payload ? event : { ...event, payload }
  })
}

export interface PendingFrame { readonly type: string; readonly payload: Readonly<Record<string, unknown>> }
export interface PendingEventSource {
  watermark(): number
  read(afterSequence: number, filter: CursorScope, limit?: number, maxBytes?: number): {
    readonly events: readonly { readonly type: string; readonly payload: Readonly<Record<string, unknown>> }[]
    readonly throughSequence: number; readonly hasMore: boolean; readonly gap?: string; readonly oldestSequence?: number
  }
}

interface PendingEntry {
  through: number; readonly fromOrigin: boolean; anchored: boolean; caughtUp: boolean; overflowed: boolean
  bytes: number; readonly pending: Map<string, { readonly frame: PendingFrame; readonly bytes: number }>
}

const freshEntry = (through: number, fromOrigin: boolean): PendingEntry =>
  ({ through, fromOrigin, anchored: false, caughtUp: false, overflowed: false, bytes: 0, pending: new Map() })

function deleteFrame(entry: PendingEntry, id: string): void {
  const stored = entry.pending.get(id)
  if (stored !== undefined) { entry.pending.delete(id); entry.bytes -= stored.bytes }
}

export class PendingInteractionIndex {
  private readonly entries = new Map<string, PendingEntry>()
  private readonly windowEvents: number
  private readonly maxPages: number
  private readonly maxEntries: number
  private readonly maxBytes: number
  private readonly maxEntryBytes: number
  private totalBytes = 0

  constructor(private readonly events: PendingEventSource, options: { readonly windowEvents?: number; readonly maxPages?: number; readonly maxEntries?: number; readonly maxBytes?: number } = {}) {
    this.windowEvents = options.windowEvents ?? 50_000
    this.maxPages = options.maxPages ?? 40
    this.maxEntries = options.maxEntries ?? 256
    this.maxBytes = options.maxBytes ?? PENDING_INDEX_MAX_BYTES
    this.maxEntryBytes = Math.max(1, Math.floor(this.maxBytes / 4))
  }

  get heldBytes(): number { return this.totalBytes }
  get size(): number { return this.entries.size }

  frames(workspaceId: string, sessionId: string): { readonly frames: PendingFrame[]; readonly complete: boolean } {
    const key = `${workspaceId}\0${sessionId}`
    let entry = this.entries.get(key)
    if (entry !== undefined) { this.entries.delete(key); this.totalBytes -= entry.bytes }
    if (entry === undefined || !this.advance(entry, workspaceId, sessionId)) entry = this.scan(workspaceId, sessionId)
    this.entries.set(key, entry); this.totalBytes += entry.bytes
    while (this.entries.size > 1 && (this.entries.size > this.maxEntries || this.totalBytes > this.maxBytes)) {
      const oldest = this.entries.keys().next().value!
      this.totalBytes -= this.entries.get(oldest)!.bytes; this.entries.delete(oldest)
    }
    if (!entry.caughtUp) return { frames: [], complete: false }
    const frames = [...entry.pending.values()].map(s => s.frame)
    return { frames: frames.slice(-MAX_PENDING_FRAMES), complete: (entry.anchored || entry.fromOrigin) && !entry.overflowed && frames.length <= MAX_PENDING_FRAMES }
  }

  private scan(workspaceId: string, sessionId: string): PendingEntry {
    const start = Math.max(0, this.events.watermark() - this.windowEvents), entry = freshEntry(start, start === 0)
    if (this.advance(entry, workspaceId, sessionId)) return entry
    const oldest = this.events.read(start, { workspaceIds: [workspaceId], sessionIds: [sessionId] }, 1, HUB_LIMITS.normalFrameBytes).oldestSequence
    const retry = freshEntry(Math.max(start, (oldest ?? start + 1) - 1), false)
    if (this.advance(retry, workspaceId, sessionId)) return retry
    retry.caughtUp = false
    return retry
  }

  private advance(entry: PendingEntry, workspaceId: string, sessionId: string): boolean {
    for (let page = 0; page < this.maxPages; page += 1) {
      const read = this.events.read(entry.through, { workspaceIds: [workspaceId], sessionIds: [sessionId] }, HUB_LIMITS.maxBatchEvents, HUB_LIMITS.normalFrameBytes)
      if (read.gap !== undefined) return false
      for (const raw of read.events) {
        if (raw.type === 'turn_begin' || raw.type === 'turn_end') { entry.pending.clear(); entry.bytes = 0; entry.overflowed = false; entry.anchored = true; continue }
        const event = unwrapInteractionEvent(raw.type, raw.payload), id = event.payload.request_id ?? event.payload.id
        if (typeof id !== 'string' || id === '' || id.length > HUB_LIMITS.maxIdLength) continue
        if (INTERACTION_REQUEST_TYPES.has(event.type)) {
          deleteFrame(entry, id)
          const frame: PendingFrame = { type: event.type, payload: event.payload }, bytes = Buffer.byteLength(JSON.stringify(frame))
          entry.pending.set(id, { frame, bytes }); entry.bytes += bytes
          while (entry.pending.size > 1 && (entry.pending.size > MAX_PENDING_FRAMES * 2 || entry.bytes > this.maxEntryBytes)) {
            deleteFrame(entry, entry.pending.keys().next().value!); entry.overflowed = true
          }
        } else if (INTERACTION_RESOLVED_TYPES.has(event.type)) deleteFrame(entry, id)
      }
      entry.through = read.throughSequence
      if (!read.hasMore) { entry.caughtUp = true; return true }
    }
    entry.caughtUp = false
    return true
  }
}

export function fitPendingFrames(frames: readonly PendingFrame[], maxBytes: number): PendingFrame[] {
  const kept: PendingFrame[] = []
  let bytes = 2
  for (let i = frames.length - 1; i >= 0; i -= 1) {
    const size = Buffer.byteLength(JSON.stringify(frames[i])) + 1
    if (bytes + size > maxBytes) break
    kept.unshift(frames[i]!); bytes += size
  }
  return kept
}
