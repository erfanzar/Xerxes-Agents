// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import * as nodeZlib from 'node:zlib'
import { ProviderError } from '../core/errors.js'

export interface WebSocketLike {
  readonly readyState: number
  send(data: string): void
  close(code?: number, reason?: string): void
  addEventListener(type: 'close' | 'error' | 'message' | 'open', listener: (event: WebSocketEventLike) => void): void
  removeEventListener?(type: 'close' | 'error' | 'message' | 'open', listener: (event: WebSocketEventLike) => void): void
}

export interface WebSocketEventLike {
  readonly type?: string
  readonly data?: unknown
  readonly code?: number
  readonly reason?: string
  readonly error?: unknown
}

export interface CodexWebSocketOptions {
  readonly baseUrl: string
  readonly headers: Record<string, string>
  readonly sessionId?: string
  readonly accountId?: string
  readonly transport?: 'auto' | 'sse' | 'websocket' | 'websocket-cached'
  readonly connectTimeoutMs?: number
  readonly idleTimeoutMs?: number
  readonly poolMaxAgeMs?: number
  readonly poolIdleTimeoutMs?: number
  readonly signal?: AbortSignal
  readonly webSocketFactory?: (url: string, init: { headers: Record<string, string> }) => WebSocketLike
}

export class CodexWsApiError extends ProviderError {
  readonly code: string
  readonly closeCode: number | undefined
  constructor(code: string, message: string, closeCode?: number) {
    super('codex', `Codex WebSocket ${code}: ${message}`, undefined, { code, ...(closeCode === undefined ? {} : { closeCode }) })
    this.code = code
    this.closeCode = closeCode
  }
}

export function codexWebSocketFallbackNote(error: unknown): string {
  const detail = error instanceof CodexWsApiError
    ? `${error.code}${error.closeCode === undefined ? '' : ` (close ${error.closeCode})`}`
    : error instanceof Error ? error.name || 'error' : 'error'
  return detail.replace(/[^\x20-\x7e]/g, '').trim().slice(0, 120) || 'error'
}

export class CodexWsProtocolError extends ProviderError {
  constructor(message: string) {
    super('codex', `Codex WebSocket protocol error: ${message}`)
  }
}

const CONNECT_TIMEOUT_DEFAULT_MS = 15_000
const IDLE_TIMEOUT_DEFAULT_MS = 120_000
const POOL_MAX_AGE_MS = 55 * 60_000
const POOL_IDLE_CLOSE_MS = 5 * 60_000
const TERMINAL_EVENT_TYPES: ReadonlySet<string> = new Set(['response.completed', 'response.done', 'response.incomplete'])

export function resolveCodexWebSocketUrl(baseUrl: string): string {
  const trimmed = baseUrl.trim().replace(/\/+$/, '')
  if (!trimmed) throw new CodexWsApiError('invalid_base_url', 'baseUrl must not be empty')
  const url = new URL(trimmed)
  const path = url.pathname.replace(/\/+$/, '')
  url.pathname = path.endsWith('/codex/responses') ? path : path.endsWith('/codex') ? `${path}/responses` : `${path}/codex/responses`
  if (url.protocol === 'https:') url.protocol = 'wss:'
  else if (url.protocol === 'http:') url.protocol = 'ws:'
  return url.toString()
}

export const CODEX_SSE_COMPRESSION_HEADER: Readonly<Record<string, string>> = Object.freeze({ 'content-encoding': 'zstd' })

export function compressRequestBodyZstd(body: string): Uint8Array | undefined {
  const input = Buffer.from(body, 'utf8')
  const bunObj = (globalThis as { Bun?: { zstdCompressSync?: (data: string | Uint8Array, level?: number) => Uint8Array } }).Bun
  try {
    const out = bunObj?.zstdCompressSync?.(input)
    if (out instanceof Uint8Array && out.length > 0) return out
  } catch { /* fall through */ }
  try {
    const fn = (nodeZlib as { zstdCompressSync?: (data: Uint8Array, opts?: { level?: number }) => Uint8Array }).zstdCompressSync
    const out = fn?.(input, { level: 3 })
    if (out instanceof Uint8Array && out.length > 0) return out
  } catch { /* send uncompressed */ }
  return undefined
}

type SocketSignal =
  | { readonly kind: 'open' }
  | { readonly kind: 'message'; readonly data: unknown }
  | { readonly kind: 'close'; readonly code: number; readonly reason: string }
  | { readonly kind: 'error'; readonly error: unknown }

class SocketHandle {
  readonly socket: WebSocketLike
  private queued: SocketSignal[] = []
  private head = 0
  private readonly resolvers: Array<(signal: SocketSignal) => void> = []

  constructor(socket: WebSocketLike) {
    this.socket = socket
    socket.addEventListener('open', () => this.push({ kind: 'open' }))
    socket.addEventListener('message', e => this.push({ kind: 'message', data: e.data }))
    socket.addEventListener('close', e => this.push({
      kind: 'close',
      code: typeof e.code === 'number' ? e.code : 1006,
      reason: typeof e.reason === 'string' ? e.reason : '',
    }))
    socket.addEventListener('error', e => this.push({ kind: 'error', error: e.error }))
  }

  private push(signal: SocketSignal): void {
    const resolver = this.resolvers.shift()
    if (resolver) resolver(signal)
    else this.queued.push(signal)
  }

  drain(): void {
    this.queued = []
    this.head = 0
  }

  next(): { promise: Promise<SocketSignal>; cancel: () => void } {
    if (this.head < this.queued.length) {
      const value = this.queued[this.head++]!
      if (this.head >= 64 && this.head * 2 >= this.queued.length) {
        this.queued = this.queued.slice(this.head)
        this.head = 0
      }
      return { promise: Promise.resolve(value), cancel: () => undefined }
    }
    let resolver!: (signal: SocketSignal) => void
    const promise = new Promise<SocketSignal>(resolve => { resolver = resolve })
    this.resolvers.push(resolver)
    return {
      promise,
      cancel: () => {
        const idx = this.resolvers.indexOf(resolver)
        if (idx >= 0) this.resolvers.splice(idx, 1)
      },
    }
  }
}

type WaitOutcome = { readonly kind: 'signal'; readonly signal: SocketSignal } | { readonly kind: 'timeout' } | { readonly kind: 'aborted' }

async function waitOutcome(handle: SocketHandle, timeoutMs: number, signal: AbortSignal | undefined): Promise<WaitOutcome> {
  if (signal?.aborted) return { kind: 'aborted' }
  const req = handle.next()
  return new Promise<WaitOutcome>(resolve => {
    let done = false
    const finish = (outcome: WaitOutcome) => {
      if (done) return
      done = true
      clearTimeout(timer)
      req.cancel()
      if (signal && onAbort) signal.removeEventListener('abort', onAbort)
      resolve(outcome)
    }
    const timer = setTimeout(() => finish({ kind: 'timeout' }), timeoutMs)
    ;(timer as unknown as { unref?: () => void }).unref?.()
    const onAbort = signal ? () => finish({ kind: 'aborted' }) : undefined
    if (signal && onAbort) signal.addEventListener('abort', onAbort, { once: true })
    req.promise.then(value => finish({ kind: 'signal', signal: value }))
  })
}

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const stringAt = (r: Record<string, unknown>, k: string): string | undefined => typeof r[k] === 'string' && r[k] ? r[k] : undefined
const closeSocket = (s: WebSocketLike, code: number, reason: string): void => { try { s.close(code, reason) } catch { /* ignore */ } }

interface PoolEntry {
  readonly handle: SocketHandle
  busy: boolean
  createdAt: number
  idleTimer: ReturnType<typeof setTimeout> | undefined
}

const poolBySession = new Map<string, Map<string, PoolEntry>>()
const sseFallbackSessions = new Set<string>()
const continuationBySession = new Map<string, CodexWsContinuation>()
const stats = { connectionsCreated: 0, connectionsReused: 0, failures: 0 }

export interface CodexWebSocketDebugStats {
  readonly connectionsCreated: number
  readonly connectionsReused: number
  readonly failures: number
  readonly fallbackSessions: number
}

const accountKeyOf = (o: CodexWebSocketOptions): string =>
  o.accountId?.trim() || o.headers.Authorization || o.headers.authorization || ''

function clearIdleTimer(entry: PoolEntry): void {
  if (entry.idleTimer !== undefined) { clearTimeout(entry.idleTimer); entry.idleTimer = undefined }
}

type PoolAcquisition = { readonly kind: 'reuse'; readonly handle: SocketHandle } | { readonly kind: 'fresh-cacheable' | 'fresh-throwaway' }

function acquireFromPool(sessionKey: string, accountKey: string, options: CodexWebSocketOptions): PoolAcquisition {
  const entry = poolBySession.get(sessionKey)?.get(accountKey)
  if (!entry) return { kind: 'fresh-cacheable' }
  if (entry.busy) return { kind: 'fresh-throwaway' }
  const maxAgeMs = options.poolMaxAgeMs ?? POOL_MAX_AGE_MS
  if (entry.handle.socket.readyState !== 1 || Date.now() - entry.createdAt >= maxAgeMs) {
    const reason = entry.handle.socket.readyState !== 1 ? 'stale' : 'evicted'
    discardFromPool(sessionKey, accountKey, entry.handle)
    closeSocket(entry.handle.socket, 1000, reason)
    return { kind: 'fresh-cacheable' }
  }
  clearIdleTimer(entry)
  entry.busy = true
  entry.handle.drain()
  return { kind: 'reuse', handle: entry.handle }
}

function cacheInPool(sessionKey: string, accountKey: string, handle: SocketHandle): void {
  let entries = poolBySession.get(sessionKey)
  if (!entries) { entries = new Map(); poolBySession.set(sessionKey, entries) }
  entries.set(accountKey, { handle, busy: true, createdAt: Date.now(), idleTimer: undefined })
}

function releaseToPool(sessionKey: string, accountKey: string, handle: SocketHandle, options: CodexWebSocketOptions): void {
  const entry = poolBySession.get(sessionKey)?.get(accountKey)
  if (!entry || entry.handle !== handle) return
  if (Date.now() - entry.createdAt >= (options.poolMaxAgeMs ?? POOL_MAX_AGE_MS)) {
    discardFromPool(sessionKey, accountKey, handle)
    closeSocket(handle.socket, 1000, 'evicted')
    return
  }
  entry.busy = false
  const timer = setTimeout(() => {
    entry.idleTimer = undefined
    if (entry.busy) return
    discardFromPool(sessionKey, accountKey, handle)
    closeSocket(handle.socket, 1000, 'idle_timeout')
  }, options.poolIdleTimeoutMs ?? POOL_IDLE_CLOSE_MS)
  ;(timer as unknown as { unref?: () => void }).unref?.()
  entry.idleTimer = timer
}

function discardFromPool(sessionKey: string | undefined, accountKey: string, handle: SocketHandle): void {
  if (!sessionKey) return
  const entries = poolBySession.get(sessionKey)
  const entry = entries?.get(accountKey)
  if (entry && entry.handle === handle) { clearIdleTimer(entry); entries?.delete(accountKey) }
  if (entries && entries.size === 0) {
    poolBySession.delete(sessionKey)
    continuationBySession.delete(sessionKey)
  }
}

export function closeCodexWebSocketSessions(sessionId?: string): void {
  const targets = sessionId !== undefined ? [sessionId] : [...poolBySession.keys()]
  if (sessionId === undefined) continuationBySession.clear()
  for (const key of targets) {
    const entries = poolBySession.get(key)
    poolBySession.delete(key)
    continuationBySession.delete(key)
    for (const entry of entries?.values() ?? []) { clearIdleTimer(entry); closeSocket(entry.handle.socket, 1000, 'session_closed') }
  }
}

export function getCodexWebSocketDebugStats(_sessionId?: string): CodexWebSocketDebugStats {
  void _sessionId
  return { ...stats, fallbackSessions: sseFallbackSessions.size }
}

export function isCodexRetryableWebSocketError(error: unknown): boolean {
  return error instanceof CodexWsApiError && (error.code === 'websocket_connection_limit_reached' || error.closeCode === 1009)
}

export function recordCodexWebSocketFallback(sessionId: string): void {
  const key = sessionId.trim()
  if (key) sseFallbackSessions.add(key)
}

export function codexWebSocketFallbackActive(sessionId: string): boolean {
  return sseFallbackSessions.has(sessionId.trim())
}

export function clearCodexWebSocketFallback(sessionId?: string): void {
  if (sessionId === undefined) sseFallbackSessions.clear()
  else sseFallbackSessions.delete(sessionId.trim())
}

function defaultWebSocketFactory(url: string, init: { headers: Record<string, string> }): WebSocketLike {
  const Ctor = (globalThis as { WebSocket?: new (u: string, i?: { headers?: Record<string, string> }) => WebSocketLike }).WebSocket
  if (typeof Ctor !== 'function') throw new CodexWsApiError('websocket_unavailable', 'no global WebSocket implementation')
  return new Ctor(url, { headers: init.headers })
}

function apiErrorFromEvent(event: Record<string, unknown>): CodexWsApiError {
  const error = isRecord(event.error) ? event.error : {}
  const fallback = stringAt(event, 'type') === 'response.failed' ? 'response_failed' : 'unknown_error'
  const code = stringAt(event, 'code') ?? stringAt(error, 'code') ?? fallback
  const message = stringAt(event, 'message') ?? stringAt(error, 'message') ?? JSON.stringify(event).slice(0, 500)
  return new CodexWsApiError(code, message)
}

/** Stream one Codex response over a (possibly pooled) WebSocket. */
export async function* streamCodexWebSocket(
  requestBody: Record<string, unknown>,
  options: CodexWebSocketOptions,
): AsyncGenerator<Record<string, unknown>> {
  if (options.transport === 'sse') throw new CodexWsApiError('transport_mismatch', "streamCodexWebSocket cannot serve transport 'sse'")
  const url = resolveCodexWebSocketUrl(options.baseUrl)
  const sessionKey = options.sessionId?.trim() || undefined
  const accountKey = accountKeyOf(options)
  const idleTimeoutMs = options.idleTimeoutMs ?? IDLE_TIMEOUT_DEFAULT_MS

  let handle: SocketHandle | undefined
  let pooled = false
  let settled = false

  function fail(closeReason: string | undefined, error: Error): never {
    stats.failures += 1
    settled = true
    if (handle) {
      discardFromPool(sessionKey, accountKey, handle)
      if (closeReason !== undefined) closeSocket(handle.socket, 1000, closeReason)
    }
    throw error
  }

  try {
    const acquisition = sessionKey ? acquireFromPool(sessionKey, accountKey, options) : undefined
    if (acquisition?.kind === 'reuse') {
      handle = acquisition.handle
      pooled = true
      stats.connectionsReused += 1
    } else {
      const socket = (options.webSocketFactory ?? defaultWebSocketFactory)(url, { headers: options.headers })
      handle = new SocketHandle(socket)
      stats.connectionsCreated += 1
      await connectSocket(handle, options)
      if (sessionKey && acquisition?.kind === 'fresh-cacheable') {
        cacheInPool(sessionKey, accountKey, handle)
        pooled = true
      }
    }

    handle.socket.send(JSON.stringify({ type: 'response.create', ...requestBody }))

    for (;;) {
      const outcome = await waitOutcome(handle, idleTimeoutMs, options.signal)
      if (outcome.kind === 'aborted') fail('aborted', new Error('aborted'))
      if (outcome.kind === 'timeout') fail('idle_timeout', new CodexWsApiError('idle_timeout', `no event for ${idleTimeoutMs}ms`))
      const sig = outcome.signal
      if (sig.kind === 'open') continue
      if (sig.kind === 'close') {
        fail(undefined, new CodexWsApiError('websocket_closed', `connection closed before a terminal event (code ${sig.code}${sig.reason ? ` ${sig.reason}` : ''})`, sig.code))
      }
      if (sig.kind === 'error') fail('stream_error', new CodexWsApiError('websocket_error', 'socket errored mid-stream'))

      const frame = typeof sig.data === 'string' ? sig.data : ''
      let event: unknown
      try { event = JSON.parse(frame) } catch { fail('protocol_error', new CodexWsProtocolError(`malformed JSON frame: ${frame.slice(0, 200)}`)) }
      if (!isRecord(event)) fail('protocol_error', new CodexWsProtocolError(`event is not an object: ${frame.slice(0, 200)}`))
      const type = stringAt(event, 'type') ?? ''
      if (type === 'error' || type === 'response.failed') fail('api_error', apiErrorFromEvent(event))
      yield event
      if (TERMINAL_EVENT_TYPES.has(type)) {
        settled = true
        if (pooled && sessionKey) releaseToPool(sessionKey, accountKey, handle, options)
        else closeSocket(handle.socket, 1000, 'done')
        return
      }
    }
  } finally {
    if (handle && !settled) {
      settled = true
      discardFromPool(sessionKey, accountKey, handle)
      closeSocket(handle.socket, 1000, 'consumer_detached')
    }
  }
}

async function connectSocket(handle: SocketHandle, options: CodexWebSocketOptions): Promise<void> {
  const timeoutMs = options.connectTimeoutMs ?? CONNECT_TIMEOUT_DEFAULT_MS
  for (;;) {
    if (handle.socket.readyState === 1) return
    if (handle.socket.readyState === 3) {
      stats.failures += 1
      throw new CodexWsApiError('websocket_closed', 'connection closed before it opened')
    }
    const outcome = await waitOutcome(handle, timeoutMs, options.signal)
    if (outcome.kind === 'aborted') { closeSocket(handle.socket, 1000, 'aborted'); throw new Error('aborted') }
    if (outcome.kind === 'timeout') {
      stats.failures += 1
      closeSocket(handle.socket, 1000, 'connect_timeout')
      throw new CodexWsApiError('connect_timeout', `no open frame within ${timeoutMs}ms`)
    }
    const sig = outcome.signal
    if (sig.kind === 'open') return
    if (sig.kind === 'close') {
      stats.failures += 1
      throw new CodexWsApiError('websocket_closed', `connection closed before it opened (code ${sig.code})`, sig.code)
    }
    if (sig.kind === 'error') {
      stats.failures += 1
      throw new CodexWsApiError('websocket_error', 'connection errored before it opened')
    }
  }
}

export interface CodexWsContinuation {
  readonly lastRequestBody: Record<string, unknown>
  readonly lastResponseId: string
  readonly lastResponseItems: readonly Record<string, unknown>[]
}

export function continuationFromResponse(
  body: Record<string, unknown>,
  responseId: string,
  assistantItems: readonly Record<string, unknown>[],
): CodexWsContinuation | undefined {
  const trimmed = responseId.trim()
  return trimmed ? { lastRequestBody: body, lastResponseId: trimmed, lastResponseItems: [...assistantItems] } : undefined
}

export function rememberCodexContinuation(sessionId: string, continuation: CodexWsContinuation): void {
  const key = sessionId.trim()
  if (key && poolBySession.has(key)) continuationBySession.set(key, continuation)
}

export function codexContinuationFor(sessionId: string): CodexWsContinuation | undefined {
  return continuationBySession.get(sessionId.trim())
}

export function forgetCodexContinuation(sessionId: string): void {
  continuationBySession.delete(sessionId.trim())
}

function stableStringify(value: unknown): string {
  const normalize = (v: unknown): unknown => {
    if (Array.isArray(v)) return v.map(normalize)
    if (isRecord(v)) {
      const sorted: Record<string, unknown> = {}
      for (const k of Object.keys(v).sort()) sorted[k] = normalize(v[k])
      return sorted
    }
    return v
  }
  return JSON.stringify(normalize(value))
}

export function buildCachedWebSocketRequestBody(
  body: Record<string, unknown>,
  continuation: CodexWsContinuation,
): { body: Record<string, unknown>; usedDelta: boolean } {
  const withoutVolatile = (v: Record<string, unknown>): Record<string, unknown> => {
    const { input: _i, previous_response_id: _p, ...rest } = v
    return rest
  }
  try {
    if (stableStringify(withoutVolatile(body)) !== stableStringify(withoutVolatile(continuation.lastRequestBody))) {
      return { body, usedDelta: false }
    }
    const baseInput = Array.isArray(continuation.lastRequestBody.input) ? continuation.lastRequestBody.input : []
    const prefix = [...baseInput, ...continuation.lastResponseItems]
    const input = body.input
    if (!Array.isArray(input) || input.length <= prefix.length) return { body, usedDelta: false }
    for (let i = 0; i < prefix.length; i += 1) {
      if (stableStringify(input[i]) !== stableStringify(prefix[i])) return { body, usedDelta: false }
    }
    return {
      body: { ...body, previous_response_id: continuation.lastResponseId, input: input.slice(prefix.length) },
      usedDelta: true,
    }
  } catch {
    return { body, usedDelta: false }
  }
}
