// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { canSeeWorkspace, grantedSessionIds, hasScope, type HubGrant, type HubPrincipal } from '../security/principal.js'
import { cursorScopeKey, encodeCursor, resolveClientCursor, type CursorScope } from './cursor.js'
import { HubEventStore } from './eventStore.js'
import { HUB_LIMITS, HubProtocolError, encodeHubFrame, hubEvent, readIdList, type HubEvent, type HubEventFrame, type HubGapReason, type HubStreamGap } from './protocol.js'

export interface SubscriptionSink {
  send(frame: HubEventFrame): void | Promise<void>
  sendPreEncoded?(frame: HubEventFrame, encoded: string, bytes: number): void | Promise<void>
  sendRaw?(encoded: string): void | Promise<void>
  close(code: number, reason?: string): void
}
export interface SubscriptionRequest extends CursorScope { readonly afterCursor?: string }
export interface SubscriptionResult { readonly subscriptionId: string; readonly watermark: string; readonly oldest: string; readonly resetRequired: boolean }
export interface SubscriptionManagerOptions {
  readonly clock?: () => number; readonly maxQueueBytes?: number; readonly maxBatchBytes?: number; readonly pageEventLimit?: number
  readonly grantsForPrincipal?: (principalId: string) => readonly HubGrant[]
  readonly grantsVersion?: () => number | undefined
}
interface Outbound { readonly frame: HubEventFrame; readonly encoded: string; readonly bytes: number; readonly throughSequence?: number }
interface Subscription {
  readonly id: string; readonly principal: HubPrincipal; grants: readonly HubGrant[]
  readonly scope: CursorScope; readonly scopeKey: string; readonly workspaceSet: ReadonlySet<string>
  readonly sessionSet: ReadonlySet<string> | undefined; readonly initialAccess: string; readonly sink: SubscriptionSink
  readonly watermark: number; readonly oldest: number; readonly queue: Outbound[]; queueHead: number
  grantsEpoch: number | undefined; grantsRef: readonly HubGrant[]; grantsLen: number; nextGrantExpiryMs: number; allScopedEventsVisible: boolean
  scanSequence: number; backfillThrough: number | null; lastSentSequence: number; ackedSequence: number; ackedCursor: string | undefined
  queuedBytes: number; sending: boolean; scheduled: boolean; active: boolean
}
interface SharedBatchCache {
  readonly key: string; readonly events: readonly HubEvent[]; readonly joinedEventsJson: string
  readonly throughSequence: number; readonly throughCursor: string; readonly envelopePrefixBytes: number
}

export class SubscriptionManager {
  private readonly subscriptions = new Map<string, Subscription>()
  private readonly clock: () => number
  private readonly maxQueueBytes: number
  private readonly maxBatchBytes: number
  private readonly pageEventLimit: number
  private readonly detach: () => void
  private sharedBatch: SharedBatchCache | undefined
  private closed = false

  constructor(private readonly store: HubEventStore, private readonly options: SubscriptionManagerOptions = {}) {
    this.clock = options.clock ?? Date.now
    this.maxQueueBytes = options.maxQueueBytes ?? HUB_LIMITS.maxFrameBytes
    this.maxBatchBytes = options.maxBatchBytes ?? HUB_LIMITS.normalFrameBytes
    this.pageEventLimit = options.pageEventLimit ?? HUB_LIMITS.maxBatchEvents
    if (!Number.isSafeInteger(this.maxQueueBytes) || this.maxQueueBytes < 1) throw new RangeError('maxQueueBytes must be positive')
    if (!Number.isSafeInteger(this.maxBatchBytes) || this.maxBatchBytes < 2048 || this.maxBatchBytes > HUB_LIMITS.maxFrameBytes) throw new RangeError('maxBatchBytes must be between 2048 and the Hub frame cap')
    if (!Number.isSafeInteger(this.pageEventLimit) || this.pageEventLimit < 1 || this.pageEventLimit > HUB_LIMITS.maxBatchEvents) throw new RangeError('invalid pageEventLimit')
    this.detach = store.onEvents(() => {
      this.sharedBatch = undefined
      for (const s of this.subscriptions.values()) this.schedule(s)
    })
  }

  subscribe(principal: HubPrincipal, grants: readonly HubGrant[], request: SubscriptionRequest, sink: SubscriptionSink): SubscriptionResult {
    if (this.closed) throw new HubProtocolError('unavailable', 'subscription manager is closed')
    const workspaceIds = readIdList(request.workspaceIds, 'workspaceIds', { required: true })
    if (workspaceIds.length === 0) throw new HubProtocolError('invalid_request', 'at least one workspace is required')
    const sessionIds = request.sessionIds === undefined ? undefined : readIdList(request.sessionIds, 'sessionIds')
    const scope: CursorScope = { workspaceIds, ...(sessionIds === undefined ? {} : { sessionIds }) }, now = this.clock()
    const currentGrants = this.options.grantsForPrincipal?.(principal.id) ?? grants
    for (const wsId of scope.workspaceIds) {
      if (canSeeWorkspace(principal, currentGrants, wsId, now) && hasScope(principal, currentGrants, { workspaceId: wsId }, 'session.read', now)) continue
      const allowed = grantedSessionIds(principal, currentGrants, wsId, now)
      if (allowed.length === 0 || (scope.sessionIds !== undefined && !scope.sessionIds.some(id => allowed.includes(id)))) throw new HubProtocolError('forbidden', `no readable sessions in workspace ${wsId}`)
    }
    const scopeKey = cursorScopeKey(scope), resolved = resolveClientCursor(request.afterCursor, { streamId: this.store.streamId, scopeKey })
    const watermark = this.store.watermark(), oldest = this.store.oldestSequence()
    let sequence = resolved.kind === 'after' ? resolved.sequence : 0
    if (sequence > watermark) throw new HubProtocolError('invalid_request', 'cursor is ahead of this Hub stream')
    const reason: HubGapReason | undefined = resolved.kind === 'stream_replaced' ? 'stream_replaced' : sequence < oldest - 1 ? 'retention' : undefined
    if (reason) sequence = watermark
    const sub: Subscription = {
      id: crypto.randomUUID(), principal, grants, scope, scopeKey,
      workspaceSet: new Set(workspaceIds), sessionSet: sessionIds === undefined ? undefined : new Set(sessionIds),
      initialAccess: accessFingerprint(principal, currentGrants, scope, now), sink, watermark, oldest, queue: [], queueHead: 0,
      grantsEpoch: this.options.grantsVersion?.(), grantsRef: currentGrants, grantsLen: currentGrants.length,
      nextGrantExpiryMs: earliestGrantExpiry(principal.id, currentGrants, now),
      allScopedEventsVisible: computeAllScopedVisible(principal, currentGrants, scope, now),
      scanSequence: sequence, backfillThrough: watermark, lastSentSequence: sequence, ackedSequence: sequence, ackedCursor: request.afterCursor,
      queuedBytes: 0, sending: false, scheduled: false, active: true,
    }
    this.subscriptions.set(sub.id, sub); this.schedule(sub)
    if (reason) { const frame = this.gapFrame(sub, reason, request.afterCursor); this.add(sub, frame, encodeHubFrame(frame, this.maxBatchBytes), undefined, true) }
    return { subscriptionId: sub.id, watermark: this.cursor(sub, watermark), oldest: this.cursor(sub, oldest - 1), resetRequired: reason !== undefined }
  }

  ack(subscriptionId: string, cursor: string): void {
    const sub = this.get(subscriptionId), resolved = resolveClientCursor(cursor, { streamId: this.store.streamId, scopeKey: sub.scopeKey })
    if (resolved.kind !== 'after' || resolved.sequence > sub.lastSentSequence) throw new HubProtocolError('invalid_request', 'ack does not name a delivered position in this subscription')
    if (resolved.sequence >= sub.ackedSequence) { sub.ackedSequence = resolved.sequence; sub.ackedCursor = cursor }
  }

  lastAckedCursor(subscriptionId: string): string | undefined { return this.get(subscriptionId).ackedCursor }
  unsubscribe(subscriptionId: string): void { const s = this.subscriptions.get(subscriptionId); if (s) this.remove(s) }

  updateGrants(principalId: string, grants: readonly HubGrant[]): void {
    for (const s of this.subscriptions.values()) {
      if (s.principal.id !== principalId) continue
      s.grants = grants; s.grantsEpoch = undefined; this.schedule(s)
    }
  }

  revokePrincipal(principalId: string): void {
    for (const s of [...this.subscriptions.values()]) {
      if (s.principal.id === principalId) this.terminate(s, 1008, 'principal revoked', hubEvent('hub.revoked', { principal_id: principalId }))
    }
  }

  close(): void {
    if (this.closed) return
    this.closed = true; this.detach()
    for (const s of [...this.subscriptions.values()]) this.terminate(s, 1001, 'Hub subscriptions closed')
  }

  private checkAccess(sub: Subscription): boolean {
    const now = this.clock(), epoch = this.options.grantsVersion?.()
    if (epoch !== undefined && epoch === sub.grantsEpoch && now < sub.nextGrantExpiryMs) return true
    const current = this.options.grantsForPrincipal?.(sub.principal.id) ?? sub.grants
    if (epoch === undefined && current === sub.grantsRef && current.length === sub.grantsLen && now < sub.nextGrantExpiryMs) return true
    if (accessFingerprint(sub.principal, current, sub.scope, now) === sub.initialAccess) {
      sub.grantsEpoch = epoch; sub.grantsRef = current; sub.grantsLen = current.length
      sub.nextGrantExpiryMs = earliestGrantExpiry(sub.principal.id, current, now)
      sub.allScopedEventsVisible = computeAllScopedVisible(sub.principal, current, sub.scope, now)
      return true
    }
    this.terminate(sub, 1008, 'subscription access changed', this.gapFrame(sub, 'scope_changed'))
    return false
  }

  private visible(sub: Subscription, ev: HubEvent): boolean {
    if (!sub.workspaceSet.has(ev.workspace_id)) return false
    if (sub.sessionSet !== undefined && (ev.session_id === undefined || !sub.sessionSet.has(ev.session_id))) return false
    return sub.allScopedEventsVisible || hasScope(sub.principal, sub.grantsRef, { workspaceId: ev.workspace_id, ...(ev.session_id === undefined ? {} : { sessionId: ev.session_id }) }, 'session.read', this.clock())
  }

  private schedule(sub: Subscription): void {
    if (!sub.active || sub.scheduled) return
    sub.scheduled = true
    queueMicrotask(() => {
      sub.scheduled = false
      if (!sub.active) return
      try { this.pump(sub); this.drain(sub) }
      catch { this.terminate(sub, 1011, 'Hub journal unavailable', this.gapFrame(sub, 'journal_unavailable')) }
    })
  }

  private pump(sub: Subscription): void {
    while (sub.active) {
      if (!this.checkAccess(sub)) return
      const through = sub.backfillThrough ?? this.store.watermark()
      if (sub.scanSequence >= through) { if (sub.backfillThrough !== null) { sub.backfillThrough = null; continue } return }
      if (sub.allScopedEventsVisible) {
        const key = `${sub.scopeKey}:${sub.scanSequence}:${through}`
        let shared = this.sharedBatch?.key === key ? this.sharedBatch : undefined
        if (shared === undefined) {
          const page = this.store.readWithJson(sub.scanSequence, sub.scope, this.pageEventLimit, this.maxBatchBytes - 1024, through, sub.scopeKey)
          if (page.gap) { this.terminate(sub, 1008, 'Hub replay expired', this.gapFrame(sub, 'retention')); return }
          const throughCursor = this.cursor(sub, page.throughSequence)
          shared = { key, events: page.events, joinedEventsJson: page.eventJsons.join(','), throughSequence: page.throughSequence, throughCursor, envelopePrefixBytes: 112 + (page.bytes - 2) + throughCursor.length }
          this.sharedBatch = shared
        }
        const frame = hubEvent('hub.event_batch', { subscription_id: sub.id, events: shared.events, through_cursor: shared.throughCursor })
        const encoded = `{"v":1,"kind":"event","type":"hub.event_batch","payload":{"subscription_id":"${sub.id}","events":[${shared.joinedEventsJson}],"through_cursor":"${shared.throughCursor}"}}`
        sub.scanSequence = shared.throughSequence
        if (!this.add(sub, frame, encoded, shared.throughSequence, false, shared.envelopePrefixBytes + sub.id.length)) return
        continue
      }
      const page = this.store.readWithJson(sub.scanSequence, sub.scope, this.pageEventLimit, this.maxBatchBytes - 1024, through, sub.scopeKey)
      if (page.gap) { this.terminate(sub, 1008, 'Hub replay expired', this.gapFrame(sub, 'retention')); return }
      const events: HubEvent[] = [], jsons: string[] = []
      for (let i = 0; i < page.events.length; i += 1) { if (this.visible(sub, page.events[i]!)) { events.push(page.events[i]!); jsons.push(page.eventJsons[i]!) } }
      const throughCursor = this.cursor(sub, page.throughSequence)
      const frame = hubEvent('hub.event_batch', { subscription_id: sub.id, events, through_cursor: throughCursor })
      const encoded = `{"v":1,"kind":"event","type":"hub.event_batch","payload":{"subscription_id":"${sub.id}","events":[${jsons.join(',')}],"through_cursor":"${throughCursor}"}}`
      sub.scanSequence = page.throughSequence
      if (!this.add(sub, frame, encoded, page.throughSequence)) return
    }
  }

  private add(sub: Subscription, frame: HubEventFrame, encoded: string, throughSequence?: number, defer = false, knownBytes?: number): boolean {
    const bytes = knownBytes ?? Buffer.byteLength(encoded)
    if (bytes > this.maxBatchBytes) throw new HubProtocolError('frame_too_large', `frame of ${bytes} bytes exceeds ${this.maxBatchBytes}`)
    if (sub.queuedBytes + bytes > this.maxQueueBytes) { this.terminate(sub, 1013, 'slow client; resume from last applied cursor'); return false }
    sub.queue.push({ frame, encoded, bytes, ...(throughSequence === undefined ? {} : { throughSequence }) }); sub.queuedBytes += bytes
    if (defer) return true
    this.drain(sub); return sub.active
  }

  private emitToSink(sink: SubscriptionSink, frame: HubEventFrame, encoded?: string, bytes?: number): void | Promise<void> {
    if (sink.sendPreEncoded !== undefined) { const enc = encoded ?? encodeHubFrame(frame, this.maxBatchBytes); return sink.sendPreEncoded(frame, enc, bytes ?? Buffer.byteLength(enc)) }
    if (sink.sendRaw !== undefined) return sink.sendRaw(encoded ?? encodeHubFrame(frame, this.maxBatchBytes))
    return sink.send(frame)
  }

  private drain(sub: Subscription): void {
    if (sub.sending || !sub.active) return
    while (sub.queueHead < sub.queue.length && sub.active) {
      if (!this.checkAccess(sub)) return
      const item = sub.queue[sub.queueHead++]!
      if (sub.queueHead === sub.queue.length) { sub.queue.length = 0; sub.queueHead = 0 }
      else if (sub.queueHead >= 64) { sub.queue.splice(0, sub.queueHead); sub.queueHead = 0 }
      if (!sub.allScopedEventsVisible && item.frame.type === 'hub.event_batch' && (item.frame.payload.events as readonly HubEvent[]).some(ev => !this.visible(sub, ev))) {
        this.terminate(sub, 1008, 'subscription access changed', this.gapFrame(sub, 'scope_changed')); return
      }
      if (item.throughSequence !== undefined) sub.lastSentSequence = item.throughSequence
      sub.sending = true
      let pending: void | Promise<void>
      try { pending = this.emitToSink(sub.sink, item.frame, item.encoded, item.bytes) }
      catch { this.terminate(sub, 1011, 'client transport failed'); return }
      if (pending !== undefined) {
        Promise.resolve(pending).then(() => {
          if (!sub.active) return
          sub.queuedBytes -= item.bytes; sub.sending = false
          try { this.drain(sub) } catch { this.terminate(sub, 1011, 'client delivery failed') }
        }, () => { this.terminate(sub, 1011, 'client transport failed') })
        return
      }
      sub.queuedBytes -= item.bytes; sub.sending = false
    }
  }

  private gapFrame(sub: Subscription, reason: HubGapReason, requestedCursor?: string): HubEventFrame {
    let watermark = sub.watermark, oldest = sub.oldest
    try { watermark = this.store.watermark(); oldest = this.store.oldestSequence() } catch { /* keep last */ }
    const gap: HubStreamGap = {
      subscription_id: sub.id, reason, ...(requestedCursor === undefined ? {} : { requested_cursor: requestedCursor }),
      oldest_cursor: this.cursor(sub, oldest - 1), watermark: this.cursor(sub, watermark),
    }
    return hubEvent('hub.stream_gap', { ...gap })
  }

  private cursor(sub: Subscription, seq: number): string { return encodeCursor({ streamId: this.store.streamId, sequence: seq, scopeKey: sub.scopeKey }) }
  private get(id: string): Subscription { const v = this.subscriptions.get(id); if (!v) throw new HubProtocolError('not_found', 'subscription not found'); return v }
  private remove(sub: Subscription): void { sub.active = false; sub.queue.length = 0; sub.queueHead = 0; sub.queuedBytes = 0; this.subscriptions.delete(sub.id) }

  private terminate(sub: Subscription, code: number, reason: string, finalFrame?: HubEventFrame): void {
    if (!sub.active) return
    this.remove(sub)
    try {
      if (finalFrame) { const p = this.emitToSink(sub.sink, finalFrame); if (p !== undefined) Promise.resolve(p).catch(() => {}) }
    } catch { /* closing mandatory */ }
    finally { sub.sink.close(code, reason) }
  }
}

function accessFingerprint(principal: HubPrincipal, grants: readonly HubGrant[], scope: CursorScope, now: number): string {
  const relevant = grants.filter(g => g.principalId === principal.id && (g.resource.type === 'hub' || scope.workspaceIds.includes(g.resource.workspaceId)) && (g.expiresAt === undefined || Date.parse(g.expiresAt) > now)).map(g => JSON.stringify(g)).sort()
  const effective = scope.workspaceIds.map(wsId => [wsId, hasScope(principal, grants, { workspaceId: wsId }, 'session.read', now), grantedSessionIds(principal, grants, wsId, now)])
  return JSON.stringify([relevant, effective, principal.kind === 'user' ? [...(principal.deviceScopeCeiling ?? [])].sort() : 'agent'])
}

function earliestGrantExpiry(principalId: string, grants: readonly HubGrant[], now: number): number {
  let earliest = Number.POSITIVE_INFINITY
  for (const g of grants) { if (g.principalId === principalId && g.expiresAt !== undefined) { const ts = Date.parse(g.expiresAt); if (Number.isFinite(ts) && ts > now && ts < earliest) earliest = ts } }
  return earliest
}

function computeAllScopedVisible(principal: HubPrincipal, grants: readonly HubGrant[], scope: CursorScope, now: number): boolean {
  for (const g of grants) { if (g.principalId === principal.id && g.effect === 'deny') return false }
  return scope.workspaceIds.every(wsId => hasScope(principal, grants, { workspaceId: wsId }, 'session.read', now))
}
