// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import {
  HUB_LIMITS, HUB_PROTOCOL_VERSION, HubProtocolError, encodeHubFrame, isHubMethod, isRecord, parseHubServerFrame,
  type HubActor, type HubCommandAction, type HubCommandResult, type HubCommandState, type HubErrorCode, type HubEvent, type HubEventType, type HubGapReason, type HubMethod, type HubRequestFrame,
} from '../hub/protocol.js'
import { EventCursorTracker, newCommandId, type ApplyOutcome, type BridgeScope, type ClientBridge, type ConnectionStatus } from './bridge.js'
import { arr, compactObj, num, oneOf, rec, str } from './wireSchema.js'

/** Single resilient WebSocket to the Hub: request correlation, backoff reconnect, resumable subscriptions, exact-once mutations. Browser-safe. */

export type RequestFailure = HubErrorCode | 'timeout' | 'disconnected' | 'offline'

export class HubRequestError extends Error {
  readonly code: RequestFailure
  readonly uncertain: boolean
  constructor(code: RequestFailure, message: string, uncertain = false) {
    super(message)
    this.name = 'HubRequestError'
    this.code = code
    this.uncertain = uncertain
  }
}

export interface SocketHandlers { open(): void; message(data: string): void; binary(): void; close(code: number, reason: string): void; error(): void }
export interface SocketLike { send(data: string): void; close(code?: number, reason?: string): void }
export type SocketFactory = (url: string, handlers: SocketHandlers) => SocketLike
export interface Timers { setTimeout(callback: () => void, ms: number): unknown; clearTimeout(handle: unknown): void }
export type SessionCheck = 'ok' | 'denied' | 'unavailable'
export interface BackoffOptions { readonly baseMs: number; readonly maxMs: number }
export type LinkCheck = 'live' | 'reconnecting' | 'skipped'
export interface ResetBoundary { readonly sequence?: number; readonly cursor?: string; readonly fromStart?: boolean }
export type ResetReason = HubGapReason | 'sequence_gap' | 'apply_failed'
export interface SubscriptionSpec { readonly workspaceIds: readonly string[]; readonly sessionIds?: readonly string[] }
export interface SubscriptionHandle { dispose(): void; cursor(): string | undefined }
export interface HelloInfo { readonly userId?: string; readonly displayName?: string }

export interface HubConnectionOptions {
  readonly url: string
  readonly socketFactory?: SocketFactory
  readonly ensureSession?: () => Promise<SessionCheck>
  readonly requestTimeoutMs?: number
  readonly backoff?: BackoffOptions
  readonly random?: () => number
  readonly timers?: Timers
  readonly commandStatusWaitMs?: number
  readonly maxFrameBytes?: number
  readonly onProtocolError?: (error: Error) => void
  readonly contiguousSequences?: boolean
  readonly connectTimeoutMs?: number
  readonly probeTimeoutMs?: number
  readonly heartbeatMs?: number
}

export interface SubscriptionHandlers {
  apply(event: HubEvent, info: { readonly replay: boolean }): void
  reset(info: { readonly reason: ResetReason }): Promise<ResetBoundary | undefined> | ResetBoundary | undefined
  error?(error: HubRequestError): void
  caughtUp?(): void
}

export interface CommandInput {
  readonly workspaceId: string
  readonly sessionId?: string
  readonly action: HubCommandAction
  readonly args: Readonly<Record<string, unknown>>
  readonly commandId?: string
  readonly expectedRevision?: number
}

type NoticeListener = (type: HubEventType, payload: Readonly<Record<string, unknown>>) => void
interface Pending { readonly method: string; readonly resolve: (value: Readonly<Record<string, unknown>>) => void; readonly reject: (error: HubRequestError) => void; readonly timer: unknown }
interface Sub {
  readonly spec: SubscriptionSpec; readonly handlers: SubscriptionHandlers; readonly tracker: EventCursorTracker
  baseCursor: string | undefined; applied: string | undefined; watermark: string | undefined
  replaying: boolean; serverId: string | undefined; resetting: boolean; resetPromise: Promise<void> | undefined; disposed: boolean; starting: Promise<void> | undefined
}

export class ScopedCursorTracker extends EventCursorTracker {
  override classify(event: HubEvent): ApplyOutcome {
    const outcome = super.classify(event)
    return outcome.kind === 'gap' ? { kind: 'applied' } : outcome
  }
}

const DEFAULT_BACKOFF: BackoffOptions = { baseMs: 500, maxMs: 8_000 }
const DEFAULT_CONNECT_TIMEOUT_MS = 20_000
const DEFAULT_PROBE_TIMEOUT_MS = 4_000
const DEAD_LINK_TIMEOUTS = 2
const EPOCH_ISO = new Date(0).toISOString()
const COMMAND_STATES: ReadonlySet<string> = new Set<HubCommandState>(['accepted', 'rejected', 'unknown', 'pending_confirmation'])
const GAP_REASONS: ReadonlySet<string> = new Set<HubGapReason>(['retention', 'stream_replaced', 'journal_unavailable', 'scope_changed'])
const SCOPED_METHODS: ReadonlySet<string> = new Set(['hub.history', 'hub.command', 'hub.presence.update'])

export function backoffDelay(attempt: number, options: BackoffOptions = DEFAULT_BACKOFF, random: () => number = Math.random): number {
  const step = Math.min(options.maxMs, options.baseMs * 2 ** Math.max(0, attempt - 1))
  return Math.round(step / 2 + random() * (step / 2))
}

export const hubWebSocketUrl = (location: { readonly protocol: string; readonly host: string }): string =>
  `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/api/hub/v1/ws`

export const browserSocketFactory: SocketFactory = (url, handlers) => {
  const socket = new WebSocket(url)
  socket.addEventListener('open', () => handlers.open())
  socket.addEventListener('message', event => { if (typeof event.data === 'string') handlers.message(event.data); else handlers.binary() })
  socket.addEventListener('close', event => handlers.close(event.code, event.reason))
  socket.addEventListener('error', () => handlers.error())
  return { send: text => socket.send(text), close: (code, reason) => socket.close(code, reason) }
}

const browserTimers: Timers = {
  setTimeout: (cb, ms) => globalThis.setTimeout(cb, ms),
  clearTimeout: h => globalThis.clearTimeout(h as ReturnType<typeof setTimeout>),
}

export function asActor(value: unknown): HubActor | undefined {
  const item = rec(value), kind = item.principal_kind, id = str(item.principal_id), name = str(item.display_name)
  if ((kind !== 'user' && kind !== 'agent') || !id || !name) return undefined
  return {
    principal_kind: kind, principal_id: id, display_name: name,
    ...compactObj({ user_id: str(item.user_id), device_id: str(item.device_id), requested_by: str(item.requested_by), confirmed_by: str(item.confirmed_by) }),
  }
}

export function asHubEvent(raw: unknown): HubEvent | undefined {
  const item = rec(raw), eventId = str(item.event_id), cursor = str(item.cursor), workspaceId = str(item.workspace_id), type = str(item.type), sequence = num(item.sequence)
  if (!eventId || !cursor || !workspaceId || !type || sequence === undefined || !isRecord(item.payload)) return undefined
  return {
    event_id: eventId, sequence, cursor, workspace_id: workspaceId, type, payload: item.payload,
    occurred_at: str(item.occurred_at) ?? EPOCH_ISO,
    ...compactObj({ session_id: str(item.session_id), actor: asActor(item.actor) }),
  }
}

export function parseCommandResult(value: Readonly<Record<string, unknown>>, commandId: string): HubCommandResult {
  const state = oneOf<HubCommandState>(value.state, COMMAND_STATES, 'unknown')
  const error = rec(value.error), message = str(error.message)
  return {
    ok: value.ok === true && state !== 'rejected' && state !== 'unknown',
    command_id: str(value.command_id) ?? commandId, state,
    ...compactObj({
      result: isRecord(value.result) ? value.result : undefined,
      error: message ? { code: (str(error.code) ?? 'internal') as HubErrorCode, message } : undefined,
    }),
  }
}

export class HubConnection {
  private readonly options: HubConnectionOptions
  private readonly factory: SocketFactory
  private readonly timers: Timers
  private readonly random: () => number
  private readonly maxFrameBytes: number
  private readonly pending = new Map<string, Pending>()
  private readonly subs = new Set<Sub>()
  private readonly byServerId = new Map<string, Sub>()
  private readonly statusListeners = new Set<(status: ConnectionStatus) => void>()
  private readonly eventListeners = new Set<(event: HubEvent) => void>()
  private readonly noticeListeners = new Set<NoticeListener>()
  private readonly resumeListeners = new Set<() => void>()
  private current: ConnectionStatus = { state: 'closed' }
  private socket: SocketLike | undefined
  private generation = 0
  private attempt = 0
  private nextRequest = 0
  private reconnectTimer: unknown
  private connectTimer: unknown
  private heartbeatTimer: unknown
  private stopped = true
  private revoked = false
  private helloRetried = false
  private lastError: string | undefined
  private hello: HelloInfo = {}
  private visible = true
  private parked = false
  private consecutiveTimeouts = 0
  private framesSinceBeat = false
  private probe: Promise<LinkCheck> | undefined
  private probeNotifies = false

  constructor(options: HubConnectionOptions) {
    this.options = options
    this.factory = options.socketFactory ?? browserSocketFactory
    this.timers = options.timers ?? browserTimers
    this.random = options.random ?? Math.random
    this.maxFrameBytes = options.maxFrameBytes ?? HUB_LIMITS.maxFrameBytes
  }

  status(): ConnectionStatus { return this.current }
  helloInfo(): HelloInfo { return this.hello }
  onStatus(listener: (status: ConnectionStatus) => void): () => void { this.statusListeners.add(listener); return () => { this.statusListeners.delete(listener) } }
  onEvent(listener: (event: HubEvent) => void): () => void { this.eventListeners.add(listener); return () => { this.eventListeners.delete(listener) } }
  onNotice(listener: NoticeListener): () => void { this.noticeListeners.add(listener); return () => { this.noticeListeners.delete(listener) } }
  onLinkVerified(listener: () => void): () => void { this.resumeListeners.add(listener); return () => { this.resumeListeners.delete(listener) } }

  private clearTimer(handle: unknown): undefined { if (handle !== undefined) this.timers.clearTimeout(handle); return undefined }
  private cancelAllTimers(): void {
    this.reconnectTimer = this.clearTimer(this.reconnectTimer)
    this.connectTimer = this.clearTimer(this.connectTimer)
    this.heartbeatTimer = this.clearTimer(this.heartbeatTimer)
  }

  connect(): void {
    if (this.revoked || !this.stopped) return
    this.stopped = false; this.attempt = 0
    this.setStatus({ state: 'connecting' })
    void this.open()
  }

  reconnectNow(): void {
    if (this.revoked) return
    this.stopped = false; this.parked = false
    this.cancelAllTimers()
    this.generation += 1
    this.dropSocket(1000, 'client reconnect')
    this.failPending(new HubRequestError('disconnected', 'Connection restarted', true))
    this.attempt = 0; this.consecutiveTimeouts = 0
    this.setStatus({ state: 'connecting' })
    void this.open()
  }

  setVisible(visible: boolean): void {
    this.visible = visible
    if (visible) return
    this.heartbeatTimer = this.clearTimer(this.heartbeatTimer)
    if (this.reconnectTimer !== undefined) { this.reconnectTimer = this.clearTimer(this.reconnectTimer); this.parked = true }
  }

  resume(): void {
    this.visible = true
    if (this.revoked || this.stopped) return
    if (this.current.state === 'reconnecting' || this.parked) { this.reconnectNow(); return }
    if (this.current.state === 'live') void this.verifyLink(undefined, { notify: true })
  }

  verifyLink(timeoutMs?: number, options: { readonly notify?: boolean } = {}): Promise<LinkCheck> {
    if (this.revoked || this.stopped) return Promise.resolve('skipped')
    if (this.current.state === 'reconnecting') { this.reconnectNow(); return Promise.resolve('reconnecting') }
    if (this.current.state !== 'live') return Promise.resolve('skipped')
    if (options.notify === true) this.probeNotifies = true
    if (this.probe) return this.probe
    const generation = this.generation
    const probe = this.rawRequest('hub.hello', { protocol: HUB_PROTOCOL_VERSION, client: 'xerxes-mobile' }, timeoutMs ?? this.options.probeTimeoutMs ?? DEFAULT_PROBE_TIMEOUT_MS)
      .then((): LinkCheck => 'live', (error: unknown): LinkCheck => {
        const silent = !(error instanceof HubRequestError) || error.code === 'timeout' || error.code === 'disconnected' || error.code === 'offline'
        if (!silent) return 'live'
        if (this.stopped || this.revoked) return 'skipped'
        if (generation !== this.generation) return 'reconnecting'
        this.lastError = 'The connection stopped answering'
        this.reconnectNow()
        return 'reconnecting'
      })
      .then(result => {
        const notify = this.probeNotifies
        this.probeNotifies = false
        if (result === 'live') {
          if (this.heartbeatTimer === undefined) this.scheduleHeartbeat()
          if (notify) for (const listener of [...this.resumeListeners]) listener()
        }
        return result
      })
      .finally(() => { if (this.probe === probe) this.probe = undefined })
    this.probe = probe
    return probe
  }

  close(): void {
    this.stopped = true; this.parked = false; this.generation += 1
    this.cancelAllTimers()
    this.dropSocket(1000, 'client closed')
    this.failPending(new HubRequestError('disconnected', 'Connection closed', true))
    for (const sub of this.subs) this.detach(sub)
    if (!this.revoked) this.setStatus({ state: 'closed' })
  }

  request(method: HubMethod, params: Readonly<Record<string, unknown>> = {}, options: { readonly timeoutMs?: number } = {}): Promise<Readonly<Record<string, unknown>>> {
    if (this.current.state !== 'live' && this.current.state !== 'replaying') {
      return Promise.reject(new HubRequestError('offline', 'Offline. Reconnect to continue.'))
    }
    return this.rawRequest(method, params, options.timeoutMs)
  }

  async command(input: CommandInput): Promise<HubCommandResult> {
    const commandId = input.commandId ?? newCommandId()
    if (this.current.state !== 'live') {
      return { ok: false, command_id: commandId, state: 'rejected', error: { code: 'unavailable', message: 'Offline. Nothing was sent.' } }
    }
    const params: Record<string, unknown> = {
      workspace_id: input.workspaceId, command_id: commandId, action: input.action, args: input.args,
      ...compactObj({ session_id: input.sessionId, expected_revision: input.expectedRevision }),
    }
    try {
      return parseCommandResult(await this.rawRequest('hub.command', params), commandId)
    } catch (error) {
      if (!(error instanceof HubRequestError)) throw error
      if (!error.uncertain) return { ok: false, command_id: commandId, state: 'rejected', error: { code: error.code as HubErrorCode, message: error.message } }
      return this.commandOutcome(commandId, { workspaceId: input.workspaceId, ...compactObj({ sessionId: input.sessionId }) })
    }
  }

  async commandOutcome(commandId: string, scope: { readonly workspaceId: string; readonly sessionId?: string }): Promise<HubCommandResult> {
    const statusParams = { workspace_id: scope.workspaceId, command_id: commandId, ...compactObj({ session_id: scope.sessionId }) }
    const waitMs = this.options.commandStatusWaitMs ?? 20_000
    const unknown: HubCommandResult = {
      ok: false, command_id: commandId, state: 'unknown',
      error: { code: 'unavailable', message: 'Could not confirm whether this was applied. Check the task before trying again.' },
    }
    if (!(await this.waitForLive(waitMs))) return unknown
    for (let attempt = 0; attempt < 3; attempt += 1) {
      try {
        const result = parseCommandResult(await this.rawRequest('hub.command.status', statusParams), commandId)
        return result.state !== 'unknown' ? result : unknown
      } catch (error) {
        if (!(error instanceof HubRequestError) || !error.uncertain || !(await this.waitForLive(waitMs))) return unknown
      }
    }
    return unknown
  }

  subscribe(spec: SubscriptionSpec, handlers: SubscriptionHandlers, initial?: { readonly cursor?: string }): SubscriptionHandle {
    const sub: Sub = {
      spec, handlers,
      tracker: this.options.contiguousSequences === true ? new EventCursorTracker() : new ScopedCursorTracker(),
      baseCursor: initial?.cursor, applied: undefined, watermark: undefined, replaying: initial?.cursor === undefined,
      serverId: undefined, resetting: false, resetPromise: undefined, disposed: false, starting: undefined,
    }
    this.subs.add(sub)
    if (this.current.state === 'live' || this.current.state === 'replaying') void this.ensureStarted(sub)
    return {
      dispose: () => {
        if (sub.disposed) return
        const serverId = sub.serverId
        this.detach(sub)
        if (serverId && this.socket) void this.rawRequest('hub.events.unsubscribe', { subscription_id: serverId }).catch(() => undefined)
      },
      cursor: () => sub.applied ?? sub.tracker.cursor ?? sub.baseCursor,
    }
  }

  async watermark(spec: SubscriptionSpec): Promise<string> {
    const result = await this.request('hub.events.read', { workspace_ids: spec.workspaceIds, ...compactObj({ session_ids: spec.sessionIds }), limit: 1 })
    const mark = str(result.watermark)
    if (!mark) throw new HubRequestError('internal', 'The Hub did not report a stream position.')
    return mark
  }

  bridge(scope: BridgeScope): ClientBridge {
    const unsubscribers = new Set<() => void>()
    const track = (u: () => void): (() => void) => { unsubscribers.add(u); return () => { unsubscribers.delete(u); u() } }
    return {
      scope,
      call: (method, params = {}) => {
        if (!isHubMethod(method)) return Promise.reject(new HubRequestError('invalid_request', `unknown hub method ${method}`))
        const scoped = SCOPED_METHODS.has(method) ? { workspace_id: scope.workspaceId, ...compactObj({ session_id: scope.sessionId }), ...params } : params
        return this.request(method, scoped)
      },
      onEvent: listener => track(this.onEvent(event => {
        if (event.workspace_id !== scope.workspaceId) return
        if (scope.sessionId !== undefined && event.session_id !== scope.sessionId) return
        listener(event)
      })),
      onStatus: listener => track(this.onStatus(listener)),
      status: () => this.current,
      dispose: () => { for (const u of [...unsubscribers]) u(); unsubscribers.clear() },
    }
  }

  // ── lifecycle & transport ──────────────────────────────────────────

  private async checkSession(): Promise<SessionCheck> {
    if (!this.options.ensureSession) return 'ok'
    try { return await this.options.ensureSession() } catch { return 'unavailable' }
  }

  private async open(): Promise<void> {
    const generation = ++this.generation
    if (this.options.ensureSession) {
      const check = await this.checkSession()
      if (generation !== this.generation || this.stopped) return
      if (check === 'denied') { this.markRevoked('Signed out. Pair this device again.'); return }
    }
    if (generation !== this.generation || this.stopped) return
    this.connectTimer = this.clearTimer(this.connectTimer)
    this.connectTimer = this.timers.setTimeout(() => {
      this.connectTimer = undefined
      if (generation !== this.generation || this.stopped || this.revoked || this.current.state === 'live') return
      this.generation += 1; this.lastError = 'The Hub did not answer'
      this.dropSocket(1000, 'connect timeout')
      this.failPending(new HubRequestError('disconnected', 'Connection timed out', true))
      this.scheduleReconnect()
    }, this.options.connectTimeoutMs ?? DEFAULT_CONNECT_TIMEOUT_MS)
    this.socket = this.factory(this.options.url, {
      open: () => { if (generation === this.generation) void this.onOpen(generation) },
      message: data => { if (generation === this.generation) this.onMessage(data) },
      binary: () => { if (generation === this.generation) this.report(new HubProtocolError('invalid_request', 'binary frames are not part of the hub protocol')) },
      close: (code, reason) => { if (generation === this.generation) this.onClose(code, reason) },
      error: () => { if (generation === this.generation) this.lastError = 'Connection error' },
    })
  }

  private scheduleHeartbeat(): void {
    const period = this.options.heartbeatMs
    if (period === undefined || period <= 0) return
    this.heartbeatTimer = this.clearTimer(this.heartbeatTimer)
    this.framesSinceBeat = false
    this.heartbeatTimer = this.timers.setTimeout(() => {
      this.heartbeatTimer = undefined
      if (this.stopped || this.revoked || this.current.state !== 'live' || !this.visible) return
      if (!this.framesSinceBeat) void this.verifyLink()
      else this.scheduleHeartbeat()
    }, period)
  }

  private async onOpen(generation: number): Promise<void> {
    this.setStatus({ state: 'replaying' })
    try {
      const result = await this.rawRequest('hub.hello', { protocol: HUB_PROTOCOL_VERSION, client: 'xerxes-mobile' })
      const principal = rec(result.principal)
      this.hello = compactObj({ userId: str(principal.id), displayName: str(principal.display_name) })
    } catch (error) {
      if (generation !== this.generation) return
      if (error instanceof HubRequestError && (error.code === 'unauthorized' || error.code === 'forbidden')) {
        if (this.options.ensureSession && !this.helloRetried) {
          this.helloRetried = true
          const check = await this.checkSession()
          if (generation !== this.generation || this.stopped) return
          if (check === 'denied') { this.markRevoked('Signed out. Pair this device again.'); return }
          this.lastError = 'Session expired; reconnecting'
          this.dropSocket(1000, 'session refresh')
          this.scheduleReconnect()
          return
        }
        this.markRevoked('Signed out. Pair this device again.')
        return
      }
      this.lastError = error instanceof Error ? error.message : 'Hello failed'
      this.dropSocket(1000, 'hello failed')
      this.scheduleReconnect()
      return
    }
    if (generation !== this.generation) return
    await Promise.all([...this.subs].map(async sub => { await this.ensureStarted(sub); await sub.resetPromise }))
    if (generation !== this.generation || this.stopped) return
    this.connectTimer = this.clearTimer(this.connectTimer)
    this.attempt = 0; this.consecutiveTimeouts = 0; this.helloRetried = false; this.lastError = undefined
    this.setStatus({ state: 'live' })
    this.scheduleHeartbeat()
  }

  private onClose(code: number, reason: string): void {
    this.connectTimer = this.clearTimer(this.connectTimer)
    this.heartbeatTimer = this.clearTimer(this.heartbeatTimer)
    this.socket = undefined; this.byServerId.clear()
    for (const sub of this.subs) sub.serverId = undefined
    this.failPending(new HubRequestError('disconnected', 'Connection lost', true))
    if (this.stopped || this.revoked) { if (!this.revoked) this.setStatus({ state: 'closed' }); return }
    this.lastError = reason || `Connection closed (${code})`
    this.scheduleReconnect()
  }

  private scheduleReconnect(): void {
    if (this.stopped || this.revoked) return
    this.cancelAllTimers()
    this.attempt += 1
    this.setStatus({ state: 'reconnecting', attempt: this.attempt, ...compactObj({ lastError: this.lastError }) })
    if (!this.visible) { this.parked = true; return }
    const delay = backoffDelay(this.attempt, this.options.backoff ?? DEFAULT_BACKOFF, this.random)
    this.reconnectTimer = this.timers.setTimeout(() => {
      this.reconnectTimer = undefined
      if (!this.visible) { this.parked = true; return }
      void this.open()
    }, delay)
  }

  private markRevoked(reason: string): void {
    this.revoked = true; this.stopped = true; this.generation += 1; this.parked = false
    this.cancelAllTimers()
    this.dropSocket(1000, 'revoked')
    this.failPending(new HubRequestError('disconnected', 'Connection closed', true))
    for (const sub of this.subs) this.detach(sub)
    this.setStatus({ state: 'revoked', reason })
  }

  private dropSocket(code: number, reason: string): void {
    const socket = this.socket
    this.socket = undefined; this.byServerId.clear()
    for (const sub of this.subs) sub.serverId = undefined
    if (socket) { try { socket.close(code, reason) } catch { /* already closing */ } }
  }

  private setStatus(next: ConnectionStatus): void {
    if (this.current.state === next.state && JSON.stringify(this.current) === JSON.stringify(next)) return
    this.current = next
    for (const listener of [...this.statusListeners]) listener(next)
  }

  private waitForLive(timeoutMs: number): Promise<boolean> {
    if (this.current.state === 'live') return Promise.resolve(true)
    if (this.current.state === 'revoked' || this.current.state === 'closed') return Promise.resolve(false)
    return new Promise(resolve => {
      let timer: unknown
      const done = (value: boolean): void => { this.timers.clearTimeout(timer); unsubscribe(); resolve(value) }
      const unsubscribe = this.onStatus(s => { if (s.state === 'live') done(true); else if (s.state === 'revoked' || s.state === 'closed') done(false) })
      timer = this.timers.setTimeout(() => done(false), timeoutMs)
    })
  }

  // ── requests & inbound frames ──────────────────────────────────────

  private rawRequest(method: HubMethod, params: Readonly<Record<string, unknown>>, timeoutMs?: number): Promise<Readonly<Record<string, unknown>>> {
    const socket = this.socket
    if (!socket) return Promise.reject(new HubRequestError('offline', 'Offline. Reconnect to continue.'))
    const id = `c${++this.nextRequest}`
    const frame: HubRequestFrame = { v: HUB_PROTOCOL_VERSION, kind: 'request', id, method, params }
    let text: string
    try { text = encodeHubFrame(frame, this.maxFrameBytes) }
    catch (error) { return Promise.reject(new HubRequestError(error instanceof HubProtocolError ? error.code : 'invalid_request', error instanceof Error ? error.message : 'invalid frame')) }
    return new Promise((resolve, reject) => {
      const generation = this.generation
      const timer = this.timers.setTimeout(() => {
        this.pending.delete(id)
        reject(new HubRequestError('timeout', `${method} timed out`, true))
        if (generation !== this.generation || this.current.state !== 'live') return
        this.consecutiveTimeouts += 1
        if (this.consecutiveTimeouts >= DEAD_LINK_TIMEOUTS && !this.stopped && !this.revoked) {
          this.lastError = 'The connection stopped answering'
          this.reconnectNow()
        }
      }, timeoutMs ?? this.options.requestTimeoutMs ?? 15_000)
      this.pending.set(id, { method, resolve, reject, timer })
      try { socket.send(text) }
      catch { this.timers.clearTimeout(timer); this.pending.delete(id); reject(new HubRequestError('disconnected', 'Connection lost', true)) }
    })
  }

  private failPending(error: HubRequestError): void {
    const entries = [...this.pending.values()]
    this.pending.clear()
    for (const entry of entries) { this.timers.clearTimeout(entry.timer); entry.reject(error) }
  }

  private onMessage(text: string): void {
    let frame
    try { frame = parseHubServerFrame(text, this.maxFrameBytes) }
    catch (error) { this.report(error instanceof Error ? error : new Error('unreadable frame')); return }
    this.framesSinceBeat = true; this.consecutiveTimeouts = 0
    if (frame.kind === 'response') {
      if (frame.id === null) { if (!frame.ok) this.report(new HubProtocolError(frame.error.code, frame.error.message)); return }
      const entry = this.pending.get(frame.id)
      if (!entry) return
      this.pending.delete(frame.id); this.timers.clearTimeout(entry.timer)
      if (frame.ok) entry.resolve(frame.result)
      else entry.reject(new HubRequestError(frame.error.code, frame.error.message))
      return
    }
    switch (frame.type) {
      case 'hub.event_batch': this.onBatch(frame.payload); return
      case 'hub.stream_gap': this.onGap(frame.payload); return
      case 'hub.revoked': this.markRevoked(str(frame.payload.reason) ?? 'This device was signed out.'); return
      default:
        for (const listener of [...this.noticeListeners]) {
          try { listener(frame.type, frame.payload) } catch (error) { this.report(error instanceof Error ? error : new Error('notice listener failed')) }
        }
    }
  }

  private onBatch(payload: Readonly<Record<string, unknown>>): void {
    const sub = this.byServerId.get(str(payload.subscription_id) ?? '')
    if (!sub || sub.resetting || sub.disposed) return
    for (const raw of arr(payload.events)) {
      const event = asHubEvent(raw)
      if (!event) { this.report(new HubProtocolError('invalid_request', 'malformed event in batch')); void this.reset(sub, 'apply_failed'); return }
      const outcome = sub.tracker.classify(event)
      if (outcome.kind === 'duplicate') continue
      if (outcome.kind === 'gap') { void this.reset(sub, 'sequence_gap'); return }
      try { sub.handlers.apply(event, { replay: sub.replaying }) }
      catch (error) { this.report(error instanceof Error ? error : new Error('apply failed')); void this.reset(sub, 'apply_failed'); return }
      sub.tracker.commit(event)
      for (const listener of [...this.eventListeners]) {
        try { listener(event) } catch (error) { this.report(error instanceof Error ? error : new Error('event listener failed')) }
      }
    }
    const through = str(payload.through_cursor)
    if (through) sub.applied = through
    if (through && sub.replaying && through === sub.watermark) { sub.replaying = false; sub.handlers.caughtUp?.() }
    if (through && sub.serverId) void this.rawRequest('hub.events.ack', { subscription_id: sub.serverId, cursor: through }).catch(() => undefined)
  }

  private onGap(payload: Readonly<Record<string, unknown>>): void {
    const sub = this.byServerId.get(str(payload.subscription_id) ?? '')
    if (!sub || sub.resetting || sub.disposed) return
    void this.reset(sub, oneOf<HubGapReason>(payload.reason, GAP_REASONS, 'retention'), str(payload.watermark))
  }

  // ── subscriptions ──────────────────────────────────────────────────

  private ensureStarted(sub: Sub, resume?: { readonly preferred: string | undefined; readonly fallback: string | undefined }): Promise<void> {
    if (sub.disposed || sub.resetting || sub.serverId) return Promise.resolve()
    sub.starting ??= this.startSub(sub, resume).finally(() => { sub.starting = undefined })
    return sub.starting
  }

  private async startSub(sub: Sub, resume?: { readonly preferred: string | undefined; readonly fallback: string | undefined }): Promise<void> {
    const preferred = resume ? resume.preferred : sub.applied ?? sub.tracker.cursor ?? sub.baseCursor
    const attempt = (cursor: string | undefined) => this.rawRequest('hub.events.subscribe', {
      workspace_ids: sub.spec.workspaceIds,
      ...compactObj({ session_ids: sub.spec.sessionIds, after_cursor: cursor }),
    })
    let result: Readonly<Record<string, unknown>>
    try {
      try { result = await attempt(preferred) }
      catch (error) {
        if (error instanceof HubRequestError && error.code === 'invalid_request' && preferred !== undefined) {
          if (resume === undefined) { void this.reset(sub, 'scope_changed'); return }
          if (resume.fallback === undefined || resume.fallback === preferred) throw error
          result = await attempt(resume.fallback)
        } else throw error
      }
    } catch (error) { if (error instanceof HubRequestError) sub.handlers.error?.(error); return }
    const serverId = str(result.subscription_id)
    if (sub.disposed) { if (serverId) void this.rawRequest('hub.events.unsubscribe', { subscription_id: serverId }).catch(() => undefined); return }
    if (!serverId) { sub.handlers.error?.(new HubRequestError('internal', 'subscribe returned no subscription id')); return }
    sub.serverId = serverId
    this.byServerId.set(serverId, sub)
    const watermark = str(result.watermark)
    sub.watermark = watermark
    if (sub.replaying && watermark !== undefined && str(result.oldest_cursor) === watermark) { sub.replaying = false; sub.handlers.caughtUp?.() }
    if (result.reset_required === true && resume === undefined) void this.reset(sub, 'retention', watermark)
  }

  private reset(sub: Sub, reason: ResetReason, watermark?: string): Promise<void> {
    if (sub.resetting || sub.disposed) return sub.resetPromise ?? Promise.resolve()
    sub.resetting = true
    const run = this.runReset(sub, reason, watermark).finally(() => { if (sub.resetPromise === run) sub.resetPromise = undefined })
    sub.resetPromise = run
    return run
  }

  private async runReset(sub: Sub, reason: ResetReason, watermark?: string): Promise<void> {
    const oldId = sub.serverId
    if (oldId) {
      this.byServerId.delete(oldId); sub.serverId = undefined
      void this.rawRequest('hub.events.unsubscribe', { subscription_id: oldId }).catch(() => undefined)
    }
    let boundary: ResetBoundary | undefined
    try { boundary = await sub.handlers.reset({ reason }) }
    catch (error) { this.report(error instanceof Error ? error : new Error('snapshot reset failed')) }
    if (sub.disposed) return
    if (boundary?.sequence !== undefined && boundary.cursor !== undefined) sub.tracker.reset({ sequence: boundary.sequence, cursor: boundary.cursor })
    else sub.tracker.reset()
    const fromStart = boundary?.fromStart === true
    sub.baseCursor = fromStart ? undefined : boundary?.cursor ?? watermark
    sub.replaying = sub.baseCursor === undefined
    sub.applied = undefined; sub.resetting = false
    await sub.starting
    if (sub.disposed) return
    if (this.current.state === 'live' || this.current.state === 'replaying') {
      await this.ensureStarted(sub, { preferred: sub.baseCursor, fallback: fromStart ? undefined : watermark })
    }
  }

  private detach(sub: Sub): void {
    sub.disposed = true
    if (sub.serverId) this.byServerId.delete(sub.serverId)
    sub.serverId = undefined
    this.subs.delete(sub)
  }

  private report(error: Error): void { this.options.onProtocolError?.(error) }
}
