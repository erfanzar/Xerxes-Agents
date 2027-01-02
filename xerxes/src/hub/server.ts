// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { realpath, stat } from 'node:fs/promises'
import { basename, extname, resolve, sep } from 'node:path'
import type { ServerWebSocket } from 'bun'
import { parseUsageReport, type UsageProfileView } from '../auth/usageView.js'
import { HUB_SPEECH_MAX_BYTES, HUB_SPEECH_MEDIA_TYPE, HUB_SPEECH_PATH } from '../client/hubSpeech.js'
import { VOICE_MODELS_PATH_PREFIX } from '../client/voiceModelManifest.js'
import { canSeeWorkspace, effectiveScopes, grantedSessionIds, hasScope, type AccessTarget, type HubGrant, type HubScope } from '../security/principal.js'
import { resolveSessionKey, type CommandBackend, type HubCommandRouter } from './commandRouter.js'
import { cursorScopeKey, encodeCursor, resolveClientCursor, type CursorScope } from './cursor.js'
import { HubEventStoreError, type HubEventStore } from './eventStore.js'
import { originAllowed, type HubExposure } from './exposure.js'
import type { AuthenticatedContext, HubHttpRequestInfo, HubIdentityPort } from './identityPort.js'
import { PendingInteractionIndex, fitPendingFrames, hubInteractionVisibility, interactionPayloadFor, isInteractionRequestEvent, redactEventsFor, type HubInteractionVisibility, type PendingFrame } from './interactions.js'
import { aggregateUsage, type WorkspaceProjection } from './projections.js'
import {
  HUB_LIMITS, HUB_PROTOCOL_VERSION, HubProtocolError, encodeHubFrame, hubError, hubEvent, hubResponse,
  isHubSlackMethod, isRecord, parseHubRequestFrame, readId, readIdList,
  type HubCommandResult, type HubEvent, type HubEventFrame, type HubEventType, type HubMethod, type HubRequestFrame, type HubResponseFrame, type HubServerFrame,
} from './protocol.js'
import type { PoolHealth } from './runtimePool.js'
import { SLACK_CALLBACK_PATH } from './slack/integration.js'
import type { SubscriptionManager, SubscriptionSink } from './subscriptions.js'
import { HubSpeechError, SPEECH_UNAVAILABLE, type HubSpeech, type HubSpeechFailure } from './voice/builtInSpeech.js'
import { VoiceModelsUnavailable, type HubVoiceModelStore } from './voice/modelStore.js'
import { voiceSocketData, type HubVoiceRoute, type VoiceSocketData } from './voice/route.js'

export const HUB_WS_PATH = '/api/hub/v1/ws'
const HUB_TARGET: AccessTarget = Object.freeze({ workspaceId: '\u0000hub' })
const MAX_SUBSCRIPTIONS_PER_CONNECTION = 8, MAX_INFLIGHT_PER_CONNECTION = 16, MAX_PRESENCE_ENTRIES = 5000
const PRESENCE_STATES = ['viewing', 'typing', 'idle'] as const
const HISTORY_PENDING_BYTES = 64 * 1024, SNAPSHOT_PENDING_BYTES = 16 * 1024, SNAPSHOT_PENDING_FRAMES = 5
const AGENT_SCAN_EVENTS = 20_000, AGENT_SCAN_PAGES = 40, AGENT_ARGS_CHARS = 8000, AGENT_OUTPUT_CHARS = 16_000, AGENT_TEXT_CHARS = 8000

export interface HubWorkspaceView {
  list(): readonly { readonly id: string; readonly label: string }[]
  health(workspaceId: string): PoolHealth | undefined
  projection(workspaceId: string): WorkspaceProjection | undefined
  readOnly?(workspaceId: string): boolean
}
export interface HubMethodContext { readonly context: AuthenticatedContext; readonly grants: readonly HubGrant[]; readonly signal?: AbortSignal }
export type HubMethodHandler = (context: HubMethodContext, params: Readonly<Record<string, unknown>>) => Record<string, unknown> | Promise<Record<string, unknown>>
export interface RateWindow { readonly limit: number; readonly windowMs: number }
export interface HubServerOptions {
  readonly hubId: string; readonly exposure: HubExposure; readonly store: HubEventStore; readonly subscriptions: SubscriptionManager
  readonly workspaces: HubWorkspaceView; readonly backend: Pick<CommandBackend, 'call'>
  readonly identity?: HubIdentityPort; readonly router?: HubCommandRouter; readonly staticRoot?: string; readonly clock?: () => number
  readonly maxBufferedBytes?: number; readonly maxConnections?: number; readonly maxConnectionsPerPrincipal?: number
  readonly rateLimit?: { readonly principal?: RateWindow; readonly api?: RateWindow; readonly assets?: RateWindow }
  readonly presenceTtlMs?: number; readonly methodHandlers?: Readonly<Partial<Record<HubMethod, HubMethodHandler>>>
  readonly slack?: Pick<import('./slack/integration.js').HubSlackIntegration, 'callback' | 'handlers'>
  readonly voice?: HubVoiceRoute; readonly voiceModels?: HubVoiceModelStore; readonly speech?: HubSpeech
  readonly setRequestTimeout?: (request: Request, seconds: number) => void
  readonly ready?: () => boolean; readonly onError?: (error: unknown, context: string) => void
}

interface SubscriptionScope { readonly workspaceIds: readonly string[]; readonly sessionIds?: readonly string[] }
interface Conn {
  readonly kind: 'hub'; readonly id: string; readonly context: AuthenticatedContext; readonly address: string
  ws: ServerWebSocket<Conn> | undefined; readonly subs: Map<string, SubscriptionScope>; inflight: number; closed: boolean; readonly slackAbort: AbortController
}
type SocketData = Conn | VoiceSocketData
const isHubSocket = (ws: ServerWebSocket<SocketData>): ws is ServerWebSocket<Conn> => ws.data.kind === 'hub'
const isVoiceSocket = (ws: ServerWebSocket<SocketData>): ws is ServerWebSocket<VoiceSocketData> => ws.data.kind === 'voice'
interface Handled { readonly result: Record<string, unknown>; readonly after?: () => void }
interface PresenceEntry { readonly principalKind: 'user' | 'agent'; readonly principalId: string; readonly displayName: string; readonly state: string; readonly updatedAt: number; readonly expiresAt: number; readonly connId: string }

class SlidingWindow {
  private readonly buckets = new Map<string, { times: number[]; head: number }>()
  allow(key: string, window: RateWindow, now: number): boolean {
    let b = this.buckets.get(key)
    if (!b) { b = { times: [], head: 0 }; this.buckets.set(key, b) }
    const cutoff = now - window.windowMs, times = b.times
    let head = b.head
    while (head < times.length && times[head]! <= cutoff) head += 1
    if (head > 0 && (head === times.length || head >= 64)) { times.splice(0, head); head = 0 }
    b.head = head
    if (times.length - head >= window.limit) return false
    times.push(now)
    if (this.buckets.size > 5000) for (const [k, e] of this.buckets) { const newest = e.times.at(-1); if (newest === undefined || newest <= cutoff) this.buckets.delete(k) }
    return true
  }
}

const json = (status: number, body: unknown, headers: Record<string, string> = {}): Response =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json; charset=utf-8', ...headers } })
const SPEECH_RATE: RateWindow = { limit: 60, windowMs: 60_000 }
const SPEECH_STATUS: Readonly<Record<HubSpeechFailure, number>> = { speech_unavailable: 503, speech_busy: 503, speech_timeout: 504, speech_language: 422, speech_failed: 500, invalid_audio: 400 }

/** The whole body, or undefined as soon as it is larger than allowed. */
async function readBounded(request: Request, maxBytes: number): Promise<Uint8Array | undefined> {
  if (Number(request.headers.get('content-length') ?? 0) > maxBytes) return undefined
  const reader = request.body?.getReader(), chunks: Uint8Array[] = []
  let size = 0
  for (let part = await reader?.read(); reader && part && !part.done; part = await reader.read()) {
    if ((size += part.value.byteLength) > maxBytes) { void reader.cancel().catch(() => undefined); return undefined }
    chunks.push(part.value)
  }
  const bytes = new Uint8Array(size)
  let offset = 0
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.byteLength }
  return bytes
}
const isHashedAsset = (path: string): boolean => path.startsWith('/assets/') && /[-.][A-Za-z0-9_]{8,}\.(?:js|mjs|css|woff2?|png|jpe?g|svg|webp|ico|map)$/.test(basename(path))

type AgentStepKind = 'text' | 'thinking' | 'tool' | 'notice'
interface AgentStep { kind: AgentStepKind; text?: string; name?: string; args?: string; output?: string; state?: 'working' | 'done' | 'error' }

function clipText(value: string, max: number): string {
  if (value.length <= max) return value
  let cut = Math.max(0, max - 1)
  if (cut > 0 && cut < value.length && value.charCodeAt(cut - 1) >= 0xd800 && value.charCodeAt(cut - 1) <= 0xdbff && value.charCodeAt(cut) >= 0xdc00 && value.charCodeAt(cut) <= 0xdfff) cut -= 1
  return `${value.slice(0, cut)}…`
}
const stringField = (v: unknown): string | undefined => (typeof v === 'string' && v !== '' ? v : undefined)
const numberField = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : undefined)
function readIntParam(v: unknown, field: string, min: number, max: number, fallback: number): number {
  if (v === undefined) return fallback
  if (typeof v !== 'number' || !Number.isInteger(v) || v < min || v > max) throw new HubProtocolError('invalid_request', `${field} must be an integer from ${min} to ${max}`)
  return v
}

export function agentRowFromSnapshot(row: Readonly<Record<string, unknown>>): Record<string, unknown> | undefined {
  const id = stringField(row.id), status = stringField(row.status)
  if (!id || !status) return undefined
  const name = stringField(row.name) ?? stringField(row.agent_id) ?? 'agent'
  const model = stringField(row.model), startedAt = stringField(row.created_at), updatedAt = stringField(row.updated_at)
  const toolCalls = numberField(row.tool_count), summary = stringField(row.summary), error = stringField(row.error)
  return {
    id, name: clipText(name, 200), title: clipText(stringField(row.title) ?? name, 400), status: clipText(status, 40),
    ...(model ? { model: clipText(model, 200) } : {}), ...(startedAt ? { started_at: startedAt } : {}), ...(updatedAt ? { updated_at: updatedAt } : {}),
    ...(toolCalls === undefined ? {} : { tool_calls: toolCalls }), ...(summary ? { summary: clipText(summary, 2000) } : {}), ...(error ? { error: clipText(error, 2000) } : {}),
  }
}

export function agentStepsFromEvents(events: readonly { readonly type: string; readonly payload: Readonly<Record<string, unknown>> }[], agentId: string): AgentStep[] {
  const steps: AgentStep[] = [], tools = new Map<string, AgentStep>()
  for (const event of events) {
    if (event.type !== 'subagent_event' || event.payload.agent_id !== agentId || !isRecord(event.payload.event)) continue
    const nested = event.payload.event, inner = isRecord(nested.payload) ? nested.payload : {}, last = steps.at(-1)
    if (nested.type === 'text_part' || nested.type === 'think_part') {
      const kind: AgentStepKind = nested.type === 'text_part' ? 'text' : 'thinking'
      const text = stringField(nested.type === 'text_part' ? inner.text_full ?? inner.text : inner.think)
      if (!text) continue
      if (last?.kind === kind) last.text = clipText(`${last.text ?? ''}${text}`, AGENT_TEXT_CHARS)
      else steps.push({ kind, text: clipText(text, AGENT_TEXT_CHARS) })
    } else if (nested.type === 'tool_call') {
      const step: AgentStep = { kind: 'tool', name: clipText(stringField(inner.name) ?? 'tool', 200), state: 'working' }
      const args = stringField(inner.arguments_full) ?? stringField(inner.arguments)
      if (args) step.args = clipText(args, AGENT_ARGS_CHARS)
      steps.push(step)
      const id = stringField(inner.id); if (id) tools.set(id, step)
    } else if (nested.type === 'tool_result') {
      const output = stringField(inner.result_full) ?? stringField(inner.return_value) ?? stringField(inner.result) ?? '', id = stringField(inner.tool_call_id)
      let step = id ? tools.get(id) : undefined
      if (!step) { step = { kind: 'tool', name: clipText(stringField(inner.name) ?? 'tool', 200) }; steps.push(step) }
      if (output) step.output = clipText(output, AGENT_OUTPUT_CHARS)
      step.state = inner.permitted === false || output.startsWith('Tool execution failed:') ? 'error' : 'done'
    } else if (nested.type === 'turn_begin') steps.push({ kind: 'notice', text: 'started', state: 'working' })
    else if (nested.type === 'turn_end') {
      const status = stringField(inner.status) ?? 'finished', summary = stringField(inner.summary), failed = status === 'failed' || status === 'error'
      steps.push({ kind: 'notice', text: clipText(summary ? `${status}: ${summary}` : status, 2000), state: failed ? 'error' : 'done' })
      for (const s of tools.values()) if (s.state === 'working') s.state = failed ? 'error' : 'done'
    }
  }
  return steps
}

export class HubServer {
  private server: Bun.Server<SocketData> | undefined
  private readonly conns = new Set<Conn>()
  private readonly voiceSockets = new Set<ServerWebSocket<VoiceSocketData>>()
  private readonly presence = new Map<string, Map<string, PresenceEntry>>()
  private readonly limiter = new SlidingWindow()
  private readonly pending: PendingInteractionIndex
  private readonly sortedSessionsCache = new WeakMap<WorkspaceProjection, readonly WorkspaceProjection['sessions'][string][]>()
  private readonly clock: () => number
  private readonly maxBufferedBytes: number
  private readonly presenceTtlMs: number
  private cachedBaseHeaders: readonly [string, string][] | undefined
  private cachedRealRoot: string | undefined
  private sweepTimer: ReturnType<typeof setInterval> | undefined
  private offRevoked: (() => void) | undefined
  private allClosed: (() => void) | undefined
  private stopping = false

  constructor(private readonly options: HubServerOptions) {
    this.clock = options.clock ?? Date.now
    this.maxBufferedBytes = options.maxBufferedBytes ?? HUB_LIMITS.maxFrameBytes
    this.presenceTtlMs = options.presenceTtlMs ?? 30_000
    if (!Number.isSafeInteger(this.maxBufferedBytes) || this.maxBufferedBytes < 1) throw new RangeError('maxBufferedBytes must be positive')
    if (!Number.isSafeInteger(this.presenceTtlMs) || this.presenceTtlMs < 1) throw new RangeError('presenceTtlMs must be positive')
    this.pending = new PendingInteractionIndex(options.store)
  }

  get port(): number { if (!this.server?.port) throw new Error('Hub server is not listening'); return this.server.port }
  get connectionCount(): number { return this.conns.size }
  get identityConfigured(): boolean { return this.options.identity !== undefined }
  get ready(): boolean { return this.server !== undefined && !this.stopping && this.identityConfigured && (this.options.ready?.() ?? true) }
  get allowedOrigins(): readonly string[] { return this.options.exposure.allowedOrigins(this.port) }

  start(): { readonly port: number; readonly hostname: string; readonly origins: readonly string[] } {
    if (this.server) throw new Error('Hub server already started')
    const { exposure, voice } = this.options
    this.server = Bun.serve<SocketData>({
      hostname: exposure.hostname, port: exposure.port,
      ...(exposure.tls === undefined ? {} : { tls: { cert: exposure.tls.cert, key: exposure.tls.key } }),
      fetch: (request, server) => this.fetch(request, server),
      websocket: {
        open: ws => {
          if (isVoiceSocket(ws)) { if (this.stopping) { ws.close(1001, 'Hub shutting down'); return } this.voiceSockets.add(ws); voice?.websocket.open(ws) }
          else if (isHubSocket(ws)) this.onOpen(ws)
        },
        message: (ws, message) => { if (isVoiceSocket(ws)) voice?.websocket.message(ws, message); else if (isHubSocket(ws)) this.onMessage(ws.data, message) },
        close: (ws, code, reason) => {
          if (isVoiceSocket(ws)) { this.voiceSockets.delete(ws); voice?.websocket.close(ws, code, reason); this.checkDrained() }
          else if (isHubSocket(ws)) this.onClose(ws.data)
        },
        maxPayloadLength: Math.max(HUB_LIMITS.maxFrameBytes * 2, voice?.limits.maxPayloadLength ?? 0), idleTimeout: 120, sendPings: true,
      },
    })
    const connect = ["'self'", ...this.allowedOrigins.map(o => o.replace(/^http/, 'ws'))].join(' ')
    this.cachedBaseHeaders = [
      ['content-security-policy', `default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; img-src 'self' data:; font-src 'self'; connect-src ${connect}; manifest-src 'self'; worker-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'`],
      ['x-content-type-options', 'nosniff'], ['referrer-policy', 'no-referrer'], ['x-frame-options', 'DENY'],
      ['cross-origin-opener-policy', 'same-origin'], ['permissions-policy', 'microphone=(self)'],
    ]
    this.offRevoked = this.options.identity?.onRevoked(e => this.revoke(e))
    this.sweepTimer = setInterval(() => this.sweepPresence(), Math.max(1000, Math.floor(this.presenceTtlMs / 3)))
    this.sweepTimer.unref?.()
    return { port: this.port, hostname: exposure.hostname, origins: this.allowedOrigins }
  }

  async stop(): Promise<void> {
    const server = this.server
    if (!server || this.stopping) return
    this.stopping = true; clearInterval(this.sweepTimer); this.offRevoked?.()
    try { this.options.voice?.close() } catch (e) { this.options.onError?.(e, 'close voice route') }
    const drained = new Promise<void>(r => { this.allClosed = r })
    this.checkDrained()
    for (const c of this.conns) try { c.ws?.close(1001, 'Hub shutting down') } catch (e) { this.options.onError?.(e, 'close socket') }
    await Promise.race([drained, Bun.sleep(250)])
    await Promise.race([server.stop(true).catch(() => undefined), Bun.sleep(250)])
    this.server = undefined; this.cachedBaseHeaders = undefined; this.cachedRealRoot = undefined
  }

  private secure(response: Response, cache = 'no-store'): Response {
    const headers = new Headers(response.headers)
    for (const [k, v] of this.cachedBaseHeaders ?? []) headers.set(k, v)
    if (!headers.has('cache-control')) headers.set('cache-control', cache)
    return new Response(response.body, { status: response.status, statusText: response.statusText, headers })
  }

  private httpInfo(request: Request, address: string): HubHttpRequestInfo {
    const cookie = request.headers.get('cookie'), origin = request.headers.get('origin')
    const host = request.headers.get('host'), csrf = request.headers.get('x-xerxes-csrf')
    return {
      method: request.method, url: request.url, remoteAddress: address,
      ...(cookie !== null ? { cookie } : {}), ...(origin !== null ? { origin } : {}), ...(host !== null ? { host } : {}), ...(csrf !== null ? { csrfToken: csrf } : {}),
    }
  }

  private healthz(request: Request): Response {
    if (request.method !== 'GET' && request.method !== 'HEAD') return this.secure(json(405, { error: 'method_not_allowed' }, { allow: 'GET, HEAD' }))
    const rows = this.options.workspaces.list()
    let online = 0, degraded = 0
    for (const row of rows) { const h = this.options.workspaces.health(row.id); if (h?.state === 'online') online += 1; if (!h || h.state !== 'online' || h.degraded) degraded += 1 }
    return this.secure(request.method === 'HEAD' ? new Response(null, { status: 200 }) : json(200, {
      status: this.identityConfigured ? (degraded > 0 ? 'degraded' : 'ok') : 'identity_unavailable',
      live: true, ready: this.ready, identity: this.identityConfigured ? 'configured' : 'missing',
      workspaces: { total: rows.length, online, degraded },
    }))
  }

  private async fetch(request: Request, server: Bun.Server<SocketData>): Promise<Response | undefined> {
    try {
      const path = new URL(request.url).pathname
      if (path === '/healthz') return this.healthz(request)
      const identity = this.options.identity
      if (!identity) return this.secure(json(503, { error: 'identity_unavailable', message: 'The Hub has no identity subsystem; it refuses every request except /healthz.' }))
      if (this.stopping) return this.secure(json(503, { error: 'shutting_down' }))
      const address = server.requestIP(request)?.address ?? 'unknown', api = path.startsWith('/api/')
      const window = api ? (this.options.rateLimit?.api ?? { limit: 240, windowMs: 60_000 }) : (this.options.rateLimit?.assets ?? { limit: 1200, windowMs: 60_000 })
      if (!this.limiter.allow(`${api ? 'api' : 'asset'}:${address}`, window, this.clock())) return this.secure(json(429, { error: 'rate_limited' }, { 'retry-after': String(Math.ceil(window.windowMs / 1000)) }))
      const info = this.httpInfo(request, address)
      if (path === SLACK_CALLBACK_PATH && this.options.slack) return this.secure(await this.options.slack.callback(request))
      if (path === HUB_WS_PATH) return await this.upgrade(request, server, info, address)
      if (this.options.voice && path === this.options.voice.path) return await this.upgrade(request, server, info, address, this.options.voice)
      const rawPath = /^https?:\/\/[^/]+([^?#]*)/u.exec(request.url)?.[1] ?? path
      if (rawPath.startsWith(VOICE_MODELS_PATH_PREFIX) || path.startsWith(VOICE_MODELS_PATH_PREFIX) || path === '/api/hub/v1/voice/models') return await this.serveVoiceModels(request, info, rawPath, server)
      if (path === HUB_SPEECH_PATH) return await this.serveSpeech(request, info, server)
      const handled = await identity.handleHttp(request, info)
      if (handled !== undefined) return this.secure(handled)
      return api ? this.secure(json(404, { error: 'not_found' })) : await this.serveStatic(request, path)
    } catch (e) { this.options.onError?.(e, 'http'); return this.secure(json(500, { error: 'internal' })) }
  }

  /** Speech from the owner's own devices. Recordings and what was said stay in memory and are never logged. */
  private async serveSpeech(request: Request, info: HubHttpRequestInfo, server: Bun.Server<SocketData>): Promise<Response> {
    const refuse = (status: number, error: string, message: string, headers: Record<string, string> = {}): Response => this.secure(json(status, { error, message }, headers))
    let context: AuthenticatedContext | null
    try { context = await this.options.identity!.authenticate(info) }
    catch (e) { this.options.onError?.(e, 'authenticate speech'); return refuse(503, 'authentication_unavailable', 'The Hub could not check who is signed in. Try again.') }
    if (!context) return refuse(401, 'unauthorized', 'Sign in to the Hub again to use voice.')
    const { principal } = context, speech = this.options.speech
    if (principal.kind !== 'user' || !principal.hubOwner) return refuse(403, 'forbidden', 'Only the Hub owner can use voice on this Hub.')
    if (request.method === 'GET') return this.secure(json(200, speech?.available ? { available: true } : { available: false, message: SPEECH_UNAVAILABLE }))
    if (request.method !== 'POST') return refuse(405, 'method_not_allowed', 'Unsupported method.', { allow: 'GET, POST' })
    if (!originAllowed(request.headers.get('origin'), this.allowedOrigins)) return refuse(403, 'origin_not_allowed', 'This page may not send speech to the Hub.')
    if (!speech?.available) return refuse(503, 'speech_unavailable', SPEECH_UNAVAILABLE)
    if (request.headers.get('content-type') !== HUB_SPEECH_MEDIA_TYPE) return refuse(415, 'unsupported_audio', 'The Hub cannot read this kind of recording.')
    if (!this.limiter.allow(`speech:${principal.id}`, SPEECH_RATE, this.clock())) return refuse(429, 'rate_limited', 'Too many recordings in a minute. Wait a moment and try again.', { 'retry-after': '60' })
    if (this.options.setRequestTimeout) this.options.setRequestTimeout(request, 60); else server.timeout(request, 60)
    try {
      const audio = await readBounded(request, HUB_SPEECH_MAX_BYTES)
      if (!audio) return refuse(413, 'recording_too_long', 'The recording is longer than 30 seconds.')
      return this.secure(json(200, { text: await speech.transcribe(audio, request.signal) }))
    } catch (e) {
      const failure = e instanceof HubSpeechError ? e : new HubSpeechError('speech_failed', 'The recording did not arrive completely. Try again.')
      if (!request.signal.aborted && (failure.code === 'speech_failed' || failure.code === 'speech_timeout')) this.options.onError?.(failure, 'speech recognition')
      return refuse(SPEECH_STATUS[failure.code], failure.code, failure.message)
    }
  }

  private async serveVoiceModels(request: Request, info: HubHttpRequestInfo, rawPath: string, server: Bun.Server<SocketData>): Promise<Response> {
    let context: AuthenticatedContext | null
    try { context = await this.options.identity!.authenticate(info) }
    catch (e) { this.options.onError?.(e, 'authenticate voice models'); return this.secure(json(503, { error: 'authentication_unavailable' })) }
    if (!context) return this.secure(json(401, { error: 'unauthorized' }))
    if (request.method !== 'GET' && request.method !== 'HEAD') return this.secure(json(405, { error: 'method_not_allowed' }, { allow: 'GET, HEAD' }))
    const models = this.options.voiceModels
    try {
      if (rawPath === '/api/hub/v1/voice/models' && models) {
        return request.method !== 'GET' ? this.secure(json(405, { error: 'method_not_allowed' }, { allow: 'GET' })) : this.secure(json(200, await models.status()))
      }
      let relative: string
      try { relative = decodeURIComponent(rawPath.slice(VOICE_MODELS_PATH_PREFIX.length)) } catch { return this.secure(json(404, { error: 'not_found' })) }
      const resolved = models?.resolve(relative)
      if (!resolved) return this.secure(json(404, { error: 'not_found' }))
      if (this.options.setRequestTimeout) this.options.setRequestTimeout(request, 0); else server.timeout(request, 0)
      const file = await models!.openFile(resolved)
      const etag = `"${resolved.file.sha256}"`
      const headers = { 'content-length': String(resolved.file.size), 'content-type': resolved.file.path.endsWith('.json') ? 'application/json' : 'application/octet-stream', 'cache-control': 'private, max-age=31536000, immutable', etag }
      const matches = request.headers.get('if-none-match')?.split(',').some(t => t.trim() === etag || t.trim() === `W/${etag}` || t.trim() === '*')
      return this.secure(new Response(matches || request.method === 'HEAD' ? null : file, { status: matches ? 304 : 200, headers }))
    } catch (e) {
      const sanitized = e instanceof VoiceModelsUnavailable ? e : new VoiceModelsUnavailable()
      this.options.onError?.(sanitized, 'voice model download')
      return this.secure(json(503, { error: 'voice_models_unavailable', reason: sanitized.reason }))
    }
  }

  private async upgrade(request: Request, server: Bun.Server<SocketData>, info: HubHttpRequestInfo, address: string, voice?: HubVoiceRoute): Promise<Response | undefined> {
    if (request.method !== 'GET' || request.headers.get('upgrade')?.toLowerCase() !== 'websocket') return this.secure(json(426, { error: 'websocket_required' }, { upgrade: 'websocket' }))
    if (!originAllowed(request.headers.get('origin'), this.allowedOrigins)) return this.secure(json(403, { error: 'origin_not_allowed' }))
    let context: AuthenticatedContext | null
    try { context = await (voice ? voice.authenticateUpgrade(request, info) : this.options.identity!.authenticate(info)) }
    catch (e) { this.options.onError?.(e, voice ? 'authenticate voice' : 'authenticate'); return this.secure(json(503, { error: 'authentication_unavailable' })) }
    if (!context) return this.secure(json(401, { error: 'unauthorized' }))
    if (voice) return server.upgrade(request, { data: voiceSocketData(context) }) ? undefined : this.secure(json(400, { error: 'upgrade_failed' }))
    let perPrincipal = 0
    for (const c of this.conns) if (c.context.principal.id === context.principal.id) perPrincipal += 1
    if (this.conns.size >= (this.options.maxConnections ?? 512) || perPrincipal >= (this.options.maxConnectionsPerPrincipal ?? 16)) {
      return this.secure(json(429, { error: 'too_many_connections' }, { 'retry-after': '5' }))
    }
    const conn: Conn = { kind: 'hub', id: crypto.randomUUID(), context, address, ws: undefined, subs: new Map(), inflight: 0, closed: false, slackAbort: new AbortController() }
    return server.upgrade(request, { data: conn }) ? undefined : this.secure(json(400, { error: 'upgrade_failed' }))
  }

  private async serveStatic(request: Request, path: string): Promise<Response> {
    if (request.method !== 'GET' && request.method !== 'HEAD') return this.secure(json(405, { error: 'method_not_allowed' }, { allow: 'GET, HEAD' }))
    const root = this.options.staticRoot
    if (root === undefined) return this.secure(json(404, { error: 'not_found', message: 'The phone bundle is not installed on this Hub.' }))
    let decoded: string
    try { decoded = decodeURIComponent(path) } catch { return this.secure(json(400, { error: 'bad_path' })) }
    if (decoded.includes('\0') || decoded.includes('\\') || decoded.split('/').includes('..')) return this.secure(json(400, { error: 'bad_path' }))
    const realRoot = this.cachedRealRoot ?? (this.cachedRealRoot = await realpath(resolve(root)).catch(() => undefined))
    if (!realRoot) return this.secure(json(404, { error: 'not_found', message: 'The phone bundle is not installed on this Hub.' }))
    const wanted = decoded === '/' ? '/index.html' : decoded
    let file = await this.insideRoot(realRoot, wanted)
    if (!file) {
      if (extname(wanted) !== '' && !(request.headers.get('accept') ?? '').includes('text/html')) return this.secure(json(404, { error: 'not_found' }))
      file = await this.insideRoot(realRoot, '/index.html')
      if (!file) return this.secure(json(404, { error: 'not_found', message: 'The phone bundle has no index.html.' }))
    }
    const servedPath = file.slice(realRoot.length).split(sep).join('/')
    const cache = basename(file) === 'index.html' ? 'no-store' : isHashedAsset(servedPath) ? 'public, max-age=31536000, immutable' : 'no-cache'
    const bun = Bun.file(file), headers = { 'content-type': bun.type, 'cache-control': cache }
    return this.secure(request.method === 'HEAD' ? new Response(null, { status: 200, headers }) : new Response(bun, { status: 200, headers }), cache)
  }

  private async insideRoot(realRoot: string, requested: string): Promise<string | undefined> {
    const candidate = resolve(realRoot, `.${requested}`)
    if (candidate !== realRoot && !candidate.startsWith(realRoot + sep)) return undefined
    try { const real = await realpath(candidate); return real.startsWith(realRoot + sep) && (await stat(real)).isFile() ? real : undefined } catch { return undefined }
  }

  private onOpen(ws: ServerWebSocket<Conn>): void { ws.data.ws = ws; if (this.stopping) ws.close(1001, 'Hub shutting down'); else this.conns.add(ws.data) }

  private onClose(conn: Conn): void {
    conn.closed = true; conn.slackAbort.abort()
    for (const id of conn.subs.keys()) try { this.options.subscriptions.unsubscribe(id) } catch (e) { this.options.onError?.(e, 'unsubscribe on close') }
    conn.subs.clear(); this.conns.delete(conn)
    const touched = new Set<string>()
    for (const [target, entries] of this.presence) {
      for (const [k, e] of entries) if (e.connId === conn.id) { entries.delete(k); touched.add(target) }
      if (entries.size === 0) this.presence.delete(target)
    }
    for (const target of touched) { const [wsId, sessId] = target.split('\0'); if (wsId && sessId) this.broadcastPresence(wsId, sessId) }
    this.checkDrained()
  }

  private checkDrained(): void { if (this.stopping && this.conns.size === 0 && this.voiceSockets.size === 0) this.allClosed?.() }

  private sendRaw(conn: Conn, text: string, knownBytes?: number): boolean {
    const ws = conn.ws
    if (!ws || conn.closed || ws.readyState !== 1) return false
    const bytes = knownBytes ?? Buffer.byteLength(text)
    if (ws.getBufferedAmount() + bytes > this.maxBufferedBytes || ws.send(text) === 0) { ws.close(1013, 'slow client; resume from the last applied cursor'); return false }
    return true
  }

  private encodeSafe(frame: HubServerFrame): { readonly text: string; readonly bytes: number } | undefined {
    try { const text = encodeHubFrame(frame); return { text, bytes: Buffer.byteLength(text) } }
    catch (e) {
      if (frame.kind !== 'response') { this.options.onError?.(e, 'event frame'); return undefined }
      const text = encodeHubFrame(hubError(frame.id, 'frame_too_large', 'the response exceeds the Hub frame limit'))
      return { text, bytes: Buffer.byteLength(text) }
    }
  }

  private sendFrame(conn: Conn, frame: HubServerFrame): boolean {
    if (!conn.ws || conn.closed || conn.ws.readyState !== 1) return false
    const enc = this.encodeSafe(frame)
    return enc !== undefined && this.sendRaw(conn, enc.text, enc.bytes)
  }

  private grants(conn: Conn): readonly HubGrant[] { return this.options.identity?.grantsFor(conn.context.principal.id) ?? [] }

  private onMessage(conn: Conn, raw: string | Buffer): void {
    if (typeof raw !== 'string') { conn.ws?.close(1003, 'text frames only'); return }
    let frame: HubRequestFrame
    try { frame = parseHubRequestFrame(raw) }
    catch (e) { this.sendFrame(conn, e instanceof HubProtocolError ? hubError(e.requestId, e.code, e.message) : hubError(null, 'invalid_request', 'unreadable frame')); return }
    if (!this.limiter.allow(`principal:${conn.context.principal.id}`, this.options.rateLimit?.principal ?? { limit: 240, windowMs: 10_000 }, this.clock())) {
      this.sendFrame(conn, hubError(frame.id, 'rate_limited', 'too many requests; slow down')); return
    }
    if (conn.inflight >= MAX_INFLIGHT_PER_CONNECTION) { this.sendFrame(conn, hubError(frame.id, 'rate_limited', 'too many requests in flight')); return }
    let outcome: Handled | Promise<Handled>
    try { outcome = this.handle(conn, frame) } catch (e) { this.sendFrame(conn, this.errorFrame(frame.id, e)); return }
    if (outcome instanceof Promise) {
      conn.inflight += 1
      outcome.then(h => this.deliver(conn, frame.id, h), (e: unknown) => { this.sendFrame(conn, this.errorFrame(frame.id, e)) }).finally(() => { conn.inflight -= 1 })
    } else this.deliver(conn, frame.id, outcome)
  }

  private deliver(conn: Conn, id: string, handled: Handled): void { if (this.sendFrame(conn, hubResponse(id, handled.result))) handled.after?.() }

  private errorFrame(id: string, e: unknown): HubResponseFrame {
    if (e instanceof HubProtocolError) return hubError(id, e.code, e.message)
    if (e instanceof HubEventStoreError) { this.options.onError?.(e, 'event store'); return hubError(id, 'unavailable', 'the event journal is unavailable') }
    this.options.onError?.(e, 'request'); return hubError(id, 'internal', 'internal error')
  }

  private access(conn: Conn, target: AccessTarget, scope: HubScope): boolean { return hasScope(conn.context.principal, this.grants(conn), target, scope, this.clock()) }
  private require(conn: Conn, target: AccessTarget, scope: HubScope): void { if (!this.access(conn, target, scope)) throw new HubProtocolError('forbidden', `not permitted: ${scope} is required`) }
  private exactKeys(params: Readonly<Record<string, unknown>>, allowed: readonly string[]): void {
    for (const k of Object.keys(params)) if (!allowed.includes(k)) throw new HubProtocolError('invalid_request', `unknown parameter ${JSON.stringify(k.slice(0, 40))}`)
  }
  private ownSubscription(conn: Conn, value: unknown): string { const id = readId(value, 'subscription_id'); if (!conn.subs.has(id)) throw new HubProtocolError('not_found', 'subscription not found'); return id }

  private handle(conn: Conn, frame: HubRequestFrame): Handled | Promise<Handled> {
    const p = frame.params
    if (isHubSlackMethod(frame.method)) {
      const h = this.options.slack?.handlers[frame.method]
      if (!h) throw new HubProtocolError('unknown_method', 'Slack is not available on this Hub')
      return Promise.resolve(h({ context: conn.context, grants: [], signal: conn.slackAbort.signal }, p)).then(result => ({ result }))
    }
    const custom = this.options.methodHandlers?.[frame.method]
    if (custom) return Promise.resolve(custom({ context: conn.context, grants: this.grants(conn) }, p)).then(result => ({ result }))
    switch (frame.method) {
      case 'hub.hello': return { result: this.hello(conn) }
      case 'hub.workspaces.list': return { result: this.listWorkspaces(conn) }
      case 'hub.snapshot': return { result: this.snapshot(conn, p) }
      case 'hub.events.subscribe': return { result: this.subscribe(conn, p) }
      case 'hub.events.read': return { result: this.readEvents(conn, p) }
      case 'hub.events.ack': {
        this.exactKeys(p, ['subscription_id', 'cursor']); const id = this.ownSubscription(conn, p.subscription_id)
        if (typeof p.cursor !== 'string') throw new HubProtocolError('invalid_request', 'cursor must be a string')
        this.options.subscriptions.ack(id, p.cursor); return { result: {} }
      }
      case 'hub.events.unsubscribe': {
        this.exactKeys(p, ['subscription_id']); const id = this.ownSubscription(conn, p.subscription_id)
        this.options.subscriptions.unsubscribe(id); conn.subs.delete(id); return { result: {} }
      }
      case 'hub.history': return this.history(conn, p).then(result => ({ result }))
      case 'hub.usage': return this.usage(conn, p).then(result => ({ result }))
      case 'hub.command': return this.command(conn, p)
      case 'hub.command.status': {
        if (!this.options.router) throw new HubProtocolError('unsupported', 'commands are not available on this Hub')
        return { result: { ...this.options.router.status(conn.context, p) } }
      }
      case 'hub.presence.update': return this.updatePresence(conn, p)
      case 'agents.list': return this.agentsList(conn, p).then(result => ({ result }))
      case 'agents.inspect': return this.agentsInspect(conn, p).then(result => ({ result }))
      case 'hub.task.options': return this.taskOptions(conn, p).then(result => ({ result }))
      case 'hub.workspace.diff': return this.workspaceDiff(conn, p).then(result => ({ result }))
      default: throw new HubProtocolError('unsupported', `${frame.method} is not available on this endpoint`)
    }
  }

  private hello(conn: Conn): Record<string, unknown> {
    const p = conn.context.principal
    return {
      protocol_version: HUB_PROTOCOL_VERSION, hub_id: this.options.hubId, stream_id: this.options.store.streamId,
      principal: { kind: p.kind, id: p.id, display_name: p.displayName, ...(p.kind === 'user' ? { device_id: p.deviceId, hub_owner: p.hubOwner } : {}) },
      hub_scopes: [...effectiveScopes(p, this.grants(conn), HUB_TARGET, this.clock())].sort(),
      limits: { max_frame_bytes: HUB_LIMITS.maxFrameBytes, normal_frame_bytes: HUB_LIMITS.normalFrameBytes, max_batch_events: HUB_LIMITS.maxBatchEvents },
      presence_ttl_ms: this.presenceTtlMs, server_time: new Date(this.clock()).toISOString(),
    }
  }

  private visibleWorkspaces(conn: Conn): { id: string; label: string; broad: boolean; sessionIds: string[] }[] {
    const grants = this.grants(conn), p = conn.context.principal, now = this.clock()
    const rows: { id: string; label: string; broad: boolean; sessionIds: string[] }[] = []
    for (const ws of this.options.workspaces.list()) {
      const broad = canSeeWorkspace(p, grants, ws.id, now), sessionIds = broad ? [] : grantedSessionIds(p, grants, ws.id, now)
      if (broad || sessionIds.length > 0) rows.push({ id: ws.id, label: ws.label, broad, sessionIds })
    }
    return rows
  }

  private listWorkspaces(conn: Conn): Record<string, unknown> {
    const grants = this.grants(conn), now = this.clock()
    return {
      workspaces: this.visibleWorkspaces(conn).map(r => {
        const h = this.options.workspaces.health(r.id)
        return {
          id: r.id, label: r.label, health: h?.state ?? 'offline', degraded: h?.degraded ?? false,
          read_only: h?.state === 'online' && this.options.workspaces.readOnly?.(r.id) === true,
          access: r.broad ? 'workspace' : 'sessions',
          ...(r.broad ? { scopes: [...effectiveScopes(conn.context.principal, grants, { workspaceId: r.id }, now)].sort() } : { session_ids: r.sessionIds }),
        }
      }),
    }
  }

  private sortedSessionsOf(proj: WorkspaceProjection | undefined): readonly WorkspaceProjection['sessions'][string][] {
    if (!proj) return []
    let sorted = this.sortedSessionsCache.get(proj)
    if (!sorted) { sorted = Object.values(proj.sessions).sort((a, b) => Date.parse(b.updated_at) - Date.parse(a.updated_at)); this.sortedSessionsCache.set(proj, sorted) }
    return sorted
  }

  private snapshot(conn: Conn, params: Readonly<Record<string, unknown>>): Record<string, unknown> {
    this.exactKeys(params, ['workspace_ids', 'limit'])
    const requested = readIdList(params.workspace_ids, 'workspace_ids'), limit = readIntParam(params.limit, 'limit', 1, 200, 100)
    const visible = this.visibleWorkspaces(conn).filter(r => requested.length === 0 || requested.includes(r.id))
    if (requested.length > 0 && visible.length === 0) throw new HubProtocolError('forbidden', 'no readable workspaces in the request')
    const pendingCache = new Map<string, PendingFrame[]>()
    const pendingOf = (wsId: string, sessId: string): PendingFrame[] => {
      const k = `${wsId}\0${sessId}`; let frames = pendingCache.get(k)
      if (!frames) {
        try { frames = this.pendingFor(conn, wsId, sessId, SNAPSHOT_PENDING_BYTES, SNAPSHOT_PENDING_FRAMES).frames }
        catch (e) { if (!(e instanceof HubEventStoreError)) throw e; this.options.onError?.(e, 'pending interactions'); frames = [] }
        pendingCache.set(k, frames)
      }
      return frames
    }
    const prepared = visible.map(r => {
      const sorted = this.sortedSessionsOf(this.options.workspaces.projection(r.id)), h = this.options.workspaces.health(r.id)
      return { id: r.id, label: r.label, health: h?.state ?? 'offline', degraded: h?.degraded ?? false, all: r.broad ? sorted : sorted.filter(s => r.sessionIds.includes(s.id)) }
    })
    const build = (cap: number, includePending = true) => {
      let truncated = false
      const workspaces = prepared.map(r => {
        if (r.all.length > cap) truncated = true
        const sessions = r.all.slice(0, cap).map(s => {
          if (s.status !== 'needs_you' && s.pending_interaction_count === 0) return s
          if (!includePending) { truncated = true; return s }
          const frames = pendingOf(r.id, s.id)
          return frames.length === 0 ? s : { ...s, pending_interactions: frames }
        })
        return { id: r.id, label: r.label, health: r.health, degraded: r.degraded, sessions }
      })
      return { workspaces, truncated }
    }
    let cap = limit, built = build(cap), builtBytes = Buffer.byteLength(JSON.stringify(built))
    while (builtBytes > HUB_LIMITS.normalFrameBytes && cap > 1) { cap = Math.max(1, Math.floor(cap / 2)); built = build(cap); builtBytes = Buffer.byteLength(JSON.stringify(built)) }
    if (builtBytes > HUB_LIMITS.normalFrameBytes) { built = build(1, false); builtBytes = Buffer.byteLength(JSON.stringify(built)) }
    if (builtBytes > HUB_LIMITS.normalFrameBytes) { cap = 0; built = build(0, false) }
    return {
      workspaces: built.workspaces, truncated: built.truncated || cap < limit, generated_at: new Date(this.clock()).toISOString(),
      watermark: encodeCursor({ streamId: this.options.store.streamId, sequence: this.options.store.watermark(), scopeKey: 'snapshot' }),
    }
  }

  private parseScope(params: Readonly<Record<string, unknown>>): CursorScope {
    const workspaceIds = readIdList(params.workspace_ids, 'workspace_ids', { required: true })
    if (workspaceIds.length === 0) throw new HubProtocolError('invalid_request', 'at least one workspace is required')
    const sessionIds = params.session_ids === undefined ? undefined : readIdList(params.session_ids, 'session_ids')
    return { workspaceIds, ...(sessionIds === undefined ? {} : { sessionIds }) }
  }

  private subscribe(conn: Conn, params: Readonly<Record<string, unknown>>): Record<string, unknown> {
    this.exactKeys(params, ['workspace_ids', 'session_ids', 'after_cursor'])
    const scope = this.parseScope(params)
    if (params.after_cursor !== undefined && typeof params.after_cursor !== 'string') throw new HubProtocolError('invalid_request', 'after_cursor must be a string')
    if (conn.subs.size >= MAX_SUBSCRIPTIONS_PER_CONNECTION) throw new HubProtocolError('rate_limited', `at most ${MAX_SUBSCRIPTIONS_PER_CONNECTION} subscriptions per connection`)
    const sink: SubscriptionSink = {
      send: frame => { this.sendFrame(conn, this.redactFrame(conn, frame)) },
      sendPreEncoded: (frame, encoded, bytes) => { if (this.frameNeedsRedaction(frame)) this.sendFrame(conn, this.redactFrame(conn, frame)); else this.sendRaw(conn, encoded, bytes) },
      close: (code, reason) => { try { conn.ws?.close(code, reason) } catch (e) { this.options.onError?.(e, 'close subscription') } },
    }
    const res = this.options.subscriptions.subscribe(conn.context.principal, this.grants(conn), {
      workspaceIds: scope.workspaceIds, ...(scope.sessionIds === undefined ? {} : { sessionIds: scope.sessionIds }),
      ...(params.after_cursor === undefined ? {} : { afterCursor: params.after_cursor }),
    }, sink)
    conn.subs.set(res.subscriptionId, scope)
    return { subscription_id: res.subscriptionId, watermark: res.watermark, oldest_cursor: res.oldest, reset_required: res.resetRequired }
  }

  private readEvents(conn: Conn, params: Readonly<Record<string, unknown>>): Record<string, unknown> {
    this.exactKeys(params, ['workspace_ids', 'session_ids', 'after_cursor', 'limit'])
    const scope = this.parseScope(params), grants = this.grants(conn), p = conn.context.principal, now = this.clock()
    for (const wsId of scope.workspaceIds) {
      if (canSeeWorkspace(p, grants, wsId, now) && hasScope(p, grants, { workspaceId: wsId }, 'session.read', now)) continue
      const allowed = grantedSessionIds(p, grants, wsId, now)
      if (allowed.length === 0 || (scope.sessionIds !== undefined && !scope.sessionIds.some(id => allowed.includes(id)))) throw new HubProtocolError('forbidden', 'no readable sessions in the requested workspaces')
    }
    if (params.after_cursor !== undefined && typeof params.after_cursor !== 'string') throw new HubProtocolError('invalid_request', 'after_cursor must be a string')
    const limit = readIntParam(params.limit, 'limit', 1, HUB_LIMITS.maxBatchEvents, 100), store = this.options.store, scopeKey = cursorScopeKey(scope)
    const cursor = (seq: number): string => encodeCursor({ streamId: store.streamId, sequence: seq, scopeKey })
    const resolved = resolveClientCursor(params.after_cursor, { streamId: store.streamId, scopeKey }), watermark = store.watermark()
    if (resolved.kind === 'stream_replaced') return { events: [], through_cursor: cursor(watermark), has_more: false, gap: 'stream_replaced', watermark: cursor(watermark) }
    const after = resolved.kind === 'after' ? resolved.sequence : Math.max(0, store.oldestSequence() - 1)
    if (after > watermark) throw new HubProtocolError('invalid_request', 'cursor is ahead of this Hub stream')
    const page = store.read(after, scope, limit, HUB_LIMITS.normalFrameBytes - 1024)
    if (page.gap) return { events: [], through_cursor: cursor(watermark), has_more: false, gap: 'retention', oldest_cursor: cursor(page.oldestSequence - 1), watermark: cursor(watermark) }
    const events = page.events.filter(ev => hasScope(p, grants, { workspaceId: ev.workspace_id, ...(ev.session_id === undefined ? {} : { sessionId: ev.session_id }) }, 'session.read', now))
    return { events: redactEventsFor(events, this.visibility(conn)), through_cursor: cursor(page.throughSequence), has_more: page.hasMore, watermark: cursor(page.watermark) }
  }

  private visibility(conn: Conn): (target: AccessTarget) => HubInteractionVisibility {
    const grants = this.grants(conn), now = this.clock()
    return target => hubInteractionVisibility(conn.context.principal, grants, target, now)
  }
  private frameNeedsRedaction(frame: HubEventFrame): boolean {
    if (frame.type !== 'hub.event_batch' || !Array.isArray(frame.payload.events)) return false
    for (const ev of frame.payload.events as readonly HubEvent[]) if (isInteractionRequestEvent(ev.type, ev.payload)) return true
    return false
  }
  private redactFrame(conn: Conn, frame: HubEventFrame): HubEventFrame {
    return this.frameNeedsRedaction(frame) ? hubEvent('hub.event_batch', { ...frame.payload, events: redactEventsFor(frame.payload.events as readonly HubEvent[], this.visibility(conn)) }) : frame
  }
  private pendingFor(conn: Conn, wsId: string, sessId: string, maxBytes: number, maxFrames: number): { readonly frames: PendingFrame[]; readonly complete: boolean } {
    const found = this.pending.frames(wsId, sessId), vis = hubInteractionVisibility(conn.context.principal, this.grants(conn), { workspaceId: wsId, sessionId: sessId }, this.clock())
    const shown = found.frames.map(f => ({ type: f.type, payload: interactionPayloadFor(f.type, f.payload, vis) })), kept = fitPendingFrames(shown.slice(-maxFrames), maxBytes)
    return { frames: kept, complete: found.complete && kept.length === shown.length }
  }

  private async resolveActiveSession(conn: Conn, params: Readonly<Record<string, unknown>>, allowedKeys: readonly string[]): Promise<{ workspaceId: string; sessionId: string; key: string }> {
    this.exactKeys(params, allowedKeys)
    const workspaceId = readId(params.workspace_id, 'workspace_id'), sessionId = readId(params.session_id, 'session_id')
    this.require(conn, { workspaceId, sessionId }, 'session.read')
    if (!this.options.workspaces.list().some(r => r.id === workspaceId)) throw new HubProtocolError('not_found', 'unknown workspace')
    const key = await resolveSessionKey(this.options.backend, workspaceId, sessionId)
    if (key === undefined) throw new HubProtocolError('not_found', 'the session is not active in this workspace')
    return { workspaceId, sessionId, key }
  }

  private async agentRows(workspaceId: string, sessionId: string): Promise<{ readonly key: string; readonly rows: Record<string, unknown>[] }> {
    if (!this.options.workspaces.list().some(r => r.id === workspaceId)) throw new HubProtocolError('not_found', 'unknown workspace')
    const listed = await this.options.backend.call(workspaceId, 'session.active_list', {})
    if (listed.state !== 'accepted') throw new HubProtocolError('unavailable', 'workspace is not available; try again when it is online')
    const session = (Array.isArray(listed.result.sessions) ? listed.result.sessions : []).find(r => isRecord(r) && r.id === sessionId)
    if (!isRecord(session) || typeof session.key !== 'string' || !session.key) throw new HubProtocolError('not_found', 'the session is not active in this workspace')
    const rows: Record<string, unknown>[] = []
    for (const v of Array.isArray(session.subagent_snapshots) ? session.subagent_snapshots : []) { const r = isRecord(v) ? agentRowFromSnapshot(v) : undefined; if (r) rows.push(r) }
    return { key: session.key, rows }
  }

  private async agentsList(conn: Conn, params: Readonly<Record<string, unknown>>): Promise<Record<string, unknown>> {
    this.exactKeys(params, ['workspace_id', 'session_id'])
    const wsId = readId(params.workspace_id, 'workspace_id'), sessId = readId(params.session_id, 'session_id')
    this.require(conn, { workspaceId: wsId, sessionId: sessId }, 'session.read')
    const { rows } = await this.agentRows(wsId, sessId)
    let agents = rows
    while (agents.length > 1 && Buffer.byteLength(JSON.stringify({ agents })) > HUB_LIMITS.normalFrameBytes) agents = agents.slice(Math.ceil(agents.length / 2))
    return { agents, ...(agents.length < rows.length ? { truncated: true } : {}) }
  }

  private async agentsInspect(conn: Conn, params: Readonly<Record<string, unknown>>): Promise<Record<string, unknown>> {
    this.exactKeys(params, ['workspace_id', 'session_id', 'agent_id', 'limit'])
    const wsId = readId(params.workspace_id, 'workspace_id'), sessId = readId(params.session_id, 'session_id'), agentId = readId(params.agent_id, 'agent_id')
    const limit = readIntParam(params.limit, 'limit', 1, 200, 60)
    this.require(conn, { workspaceId: wsId, sessionId: sessId }, 'session.read')
    const { key, rows } = await this.agentRows(wsId, sessId), agent = rows.find(r => r.id === agentId)
    if (!agent) throw new HubProtocolError('not_found', 'no such agent in this task')
    const store = this.options.store, windowStart = Math.max(0, store.watermark() - AGENT_SCAN_EVENTS)
    let after = Math.max(windowStart, store.oldestSequence() - 1), scanComplete = windowStart <= store.oldestSequence() - 1
    const matching: { readonly type: string; readonly payload: Readonly<Record<string, unknown>> }[] = []
    for (let page = 0; ; page += 1) {
      if (page >= AGENT_SCAN_PAGES) { scanComplete = false; break }
      const read = store.read(after, { workspaceIds: [wsId], sessionIds: [sessId] }, HUB_LIMITS.maxBatchEvents, HUB_LIMITS.normalFrameBytes)
      if (read.gap) { scanComplete = false; break }
      for (const ev of read.events) if (ev.type === 'subagent_event' && ev.payload.agent_id === agentId) matching.push(ev)
      after = read.throughSequence; if (!read.hasMore) break
    }
    const steps = agentStepsFromEvents(matching, agentId)
    const inspected = await this.options.backend.call(wsId, 'subagent.inspect', { session_key: key, task: agentId })
    if (inspected.state === 'accepted' && inspected.result.ok === true && isRecord(inspected.result.agent)) {
      const prompt = stringField(inspected.result.agent.prompt), output = stringField(inspected.result.agent.output)
      if (prompt) steps.unshift({ kind: 'notice', text: `Task: ${clipText(prompt, 2000)}` })
      const status = typeof agent.status === 'string' ? agent.status : '', last = steps.filter(s => s.kind === 'text').at(-1)
      if (status !== 'running' && status !== 'queued' && output && !(last?.text && output.trim().endsWith(last.text.trim().slice(-200)))) steps.push({ kind: 'text', text: clipText(output, AGENT_OUTPUT_CHARS) })
    }
    let shown = steps.slice(-limit)
    const build = (): Record<string, unknown> => ({ agent, steps: shown, truncated: !scanComplete || shown.length < steps.length })
    while (shown.length > 1 && Buffer.byteLength(JSON.stringify(build())) > HUB_LIMITS.normalFrameBytes) shown = shown.slice(Math.ceil(shown.length / 2))
    return build()
  }

  private async history(conn: Conn, params: Readonly<Record<string, unknown>>): Promise<Record<string, unknown>> {
    this.exactKeys(params, ['workspace_id', 'session_id', 'before', 'limit'])
    const wsId = readId(params.workspace_id, 'workspace_id'), sessId = readId(params.session_id, 'session_id')
    this.require(conn, { workspaceId: wsId, sessionId: sessId }, 'session.read')
    if (!this.options.workspaces.list().some(r => r.id === wsId)) throw new HubProtocolError('not_found', 'unknown workspace')
    let limit = readIntParam(params.limit, 'limit', 1, 40, 10)
    const before = params.before
    if (before !== undefined && !(typeof before === 'number' && Number.isFinite(before)) && !(typeof before === 'string' && before.length > 0 && before.length <= HUB_LIMITS.maxIdLength)) {
      throw new HubProtocolError('invalid_request', 'before must be a short string or number')
    }
    const key = await resolveSessionKey(this.options.backend, wsId, sessId)
    if (key === undefined) throw new HubProtocolError('not_found', 'the session is not active in this workspace')
    let pending: { readonly frames: PendingFrame[]; readonly complete: boolean } | undefined
    if (before === undefined) {
      try { pending = this.pendingFor(conn, wsId, sessId, HISTORY_PENDING_BYTES, 20) }
      catch (e) { if (!(e instanceof HubEventStoreError)) throw e; this.options.onError?.(e, 'pending interactions') }
    }
    const IMAGE_BUDGET = HUB_LIMITS.maxFrameBytes - 256 * 1024
    for (;;) {
      const outcome = await this.options.backend.call(wsId, 'session.history', { session_key: key, history_limit: limit, ...(before === undefined ? {} : { before }) })
      if (outcome.state !== 'accepted') throw new HubProtocolError('unavailable', outcome.error.message)
      const acp = isRecord(outcome.result.acp) ? outcome.result.acp : undefined
      const result = { history: outcome.result.history ?? null, session_id: sessId, ...(acp ? { acp } : {}), ...(pending ? { pending_interactions: pending.frames, pending_complete: pending.complete } : {}) }
      const bytes = Buffer.byteLength(JSON.stringify(result))
      if (bytes <= HUB_LIMITS.normalFrameBytes) return result
      if (inlineImageSlots(result.history).length > 0) {
        if (bytes <= IMAGE_BUDGET) return result
        const compacted = { ...result, history: compactHistoryImages(result.history, IMAGE_BUDGET) }
        if (Buffer.byteLength(JSON.stringify(compacted)) <= IMAGE_BUDGET) return compacted
      }
      if (limit === 1) throw new HubProtocolError('frame_too_large', 'a single history page exceeds the Hub frame budget')
      limit = Math.max(1, Math.floor(limit / 2))
    }
  }

  private async taskOptions(conn: Conn, params: Readonly<Record<string, unknown>>): Promise<Record<string, unknown>> {
    const { workspaceId, key } = await this.resolveActiveSession(conn, params, ['workspace_id', 'session_id'])
    const statusRes = await this.options.backend.call(workspaceId, 'session.status', { session_key: key, history_limit: 0 })
    if (statusRes.state !== 'accepted') throw new HubProtocolError('unavailable', statusRes.error.message)
    const session = isRecord(statusRes.result.session) ? statusRes.result.session : {}
    const acp = (isRecord(session.acp_binding) ? session.acp_binding : undefined) ?? (isRecord(session.saved_acp_binding) ? session.saved_acp_binding : undefined)
    const goalText = typeof session.goal === 'string' ? session.goal : isRecord(session.goal) && typeof session.goal.objective === 'string' ? session.goal.objective : undefined
    const titleText = stringField(session.title)
    if (acp && typeof acp.agent_id === 'string' && acp.agent_id && acp.agent_id !== 'xerxes' && acp.transport !== 'native') {
      const agentId = acp.agent_id, name = stringField(acp.name) ?? agentId
      const mapNamed = <T>(raw: unknown, max: number, build: (id: string, label: string, d?: string) => T): T[] =>
        (Array.isArray(raw) ? raw : []).flatMap(e => isRecord(e) && typeof e.id === 'string' && e.id ? [build(e.id, stringField(e.name) ?? e.id, stringField(e.description))] : []).slice(0, max)
      const models = mapNamed(acp.models, 200, (id, label) => ({ profile: agentId, model: id, label }))
      const efforts = mapNamed(acp.thought_levels, 40, (id, label, d) => ({ effort: id, label, ...(d ? { description: d } : {}) }))
      const modes = mapNamed(acp.modes, 40, (id, label, d) => ({ id, label, ...(d ? { description: d } : {}) }))
      const curModel = stringField(acp.current_model) ?? stringField(session.model), curEffort = stringField(acp.thought_level), curMode = stringField(acp.current_mode)
      return {
        models, efforts, modes, ...(efforts.length === 0 ? { effort_note: `${name} does not expose selectable reasoning levels for this model.` } : {}),
        effective: { ...(curModel ? { model: curModel } : {}), ...(curEffort ? { effort: curEffort } : {}), ...(curMode ? { mode: curMode, plan_mode: curMode.toLowerCase() === 'plan' } : {}), ...(goalText ? { goal: goalText } : {}), ...(titleText ? { title: titleText } : {}) },
        acp: { agent_id: agentId, name, connected: acp.connected === true, ...(curModel ? { current_model: curModel } : {}), ...(curMode ? { current_mode: curMode } : {}), ...(curEffort ? { thought_level: curEffort } : {}) },
      }
    }
    const profileName = stringField(session.profile_name), fallback = { state: 'rejected' as const, error: { code: 'unavailable', message: 'unavailable' } }
    const [reasoningRes, modelsRes] = await Promise.all([
      this.options.backend.call(workspaceId, 'reasoning_levels', { session_key: key }).catch(() => fallback),
      this.options.backend.call(workspaceId, 'fetch_models', { session_key: key, ...(profileName ? { profile_name: profileName } : {}) }).catch(() => fallback),
    ])
    const resolvedProfile = (modelsRes.state === 'accepted' ? stringField(modelsRes.result.profile) : undefined) ?? profileName ?? 'default'
    const catalogLabels = new Map<string, string>()
    if (modelsRes.state === 'accepted' && Array.isArray(modelsRes.result.catalog)) {
      for (const item of modelsRes.result.catalog) { if (isRecord(item)) { const id = stringField(item.id) ?? stringField(item.model), lbl = stringField(item.display_name) ?? stringField(item.label); if (id && lbl) catalogLabels.set(id, lbl) } }
    }
    const seen = new Set<string>(), models: Array<{ readonly profile: string; readonly model: string; readonly label: string }> = []
    const pushModel = (id: string): void => { if (id && !seen.has(id) && models.length < 200) { seen.add(id); models.push({ profile: resolvedProfile, model: id, label: catalogLabels.get(id) ?? id }) } }
    if (modelsRes.state === 'accepted' && Array.isArray(modelsRes.result.models)) for (const e of modelsRes.result.models) { if (typeof e === 'string') pushModel(e); else if (isRecord(e) && typeof e.id === 'string') pushModel(e.id) }
    const currentModel = stringField(session.model); if (currentModel) pushModel(currentModel)
    const efforts: Array<{ readonly effort: string; readonly label: string; readonly description?: string }> = []
    let effortNote: string | undefined, currentEffort = stringField(session.reasoning_effort)
    if (reasoningRes.state === 'accepted') {
      currentEffort = stringField(reasoningRes.result.current) ?? currentEffort; effortNote = stringField(reasoningRes.result.note)
      for (const item of Array.isArray(reasoningRes.result.levels) ? reasoningRes.result.levels : []) {
        if (typeof item === 'string' && item) efforts.push({ effort: item, label: item })
        else if (isRecord(item) && typeof item.effort === 'string' && item.effort) { const d = stringField(item.description); efforts.push({ effort: item.effort, label: stringField(item.label) ?? item.effort, ...(d ? { description: d } : {}) }) }
      }
    }
    const planMode = session.plan_mode === true
    return {
      models, efforts, modes: [{ id: 'code', label: 'Code', description: 'Run tools and edit files' }, { id: 'plan', label: 'Plan', description: 'Inspect and plan before editing' }],
      ...(effortNote ? { effort_note: effortNote } : {}),
      effective: { ...(currentModel ? { model: currentModel } : {}), ...(currentEffort ? { effort: currentEffort } : {}), mode: planMode ? 'plan' : (stringField(session.mode) ?? 'code'), plan_mode: planMode, ...(goalText ? { goal: goalText } : {}), ...(titleText ? { title: titleText } : {}) },
    }
  }

  private async workspaceDiff(conn: Conn, params: Readonly<Record<string, unknown>>): Promise<Record<string, unknown>> {
    if (params.path !== undefined && (typeof params.path !== 'string' || !params.path || params.path.length > 512 || /[\0\r\n]/.test(params.path))) throw new HubProtocolError('invalid_request', 'path must be a short workspace-relative file path')
    const { workspaceId, key } = await this.resolveActiveSession(conn, params, ['workspace_id', 'session_id', 'path'])
    const out = await this.options.backend.call(workspaceId, 'workspace.diff', { session_key: key, untracked_limit: 50, ...(typeof params.path === 'string' ? { path: params.path } : {}) })
    if (out.state !== 'accepted') throw new HubProtocolError('unavailable', out.error.message)
    if (out.result.kind === 'clean') return { kind: 'clean' }
    if (out.result.kind === 'error') return { kind: 'error', message: typeof out.result.message === 'string' ? out.result.message : 'Could not collect git diff.' }
    const raw = isRecord(out.result.diff) ? out.result.diff : {}
    const base = { files: typeof raw.files === 'number' ? raw.files : 0, insertions: typeof raw.insertions === 'number' ? raw.insertions : 0, deletions: typeof raw.deletions === 'number' ? raw.deletions : 0, untracked: Array.isArray(raw.untracked) ? raw.untracked.filter((i): i is string => typeof i === 'string').slice(0, 50) : [], untracked_truncated: raw.untrackedTruncated === true }
    const budget = HUB_LIMITS.normalFrameBytes - 4096
    let kept = Array.isArray(raw.lines) ? raw.lines : [], truncated = raw.truncated === true, payload: Record<string, unknown> = { kind: 'ok', diff: { ...base, lines: kept, truncated } }
    while (kept.length > 0 && Buffer.byteLength(JSON.stringify(payload)) > budget) { kept = kept.slice(0, Math.floor(kept.length / 2)); truncated = true; payload = { kind: 'ok', diff: { ...base, lines: kept, truncated } } }
    return payload
  }

  private async usage(conn: Conn, params: Readonly<Record<string, unknown>>): Promise<Record<string, unknown>> {
    this.exactKeys(params, ['workspace_ids'])
    const requested = readIdList(params.workspace_ids, 'workspace_ids'), known = this.options.workspaces.list().map(r => r.id)
    const allowed = (requested.length === 0 ? known : requested.filter(id => known.includes(id))).filter(id => this.access(conn, { workspaceId: id }, 'usage.read'))
    if (requested.length > 0 && allowed.length === 0) throw new HubProtocolError('forbidden', 'not permitted: usage.read is required')
    const groups = new Map<string, string[]>()
    for (const id of allowed) { const rt = this.options.workspaces.health(id)?.runtimeId ?? `workspace:${id}`; groups.set(rt, [...(groups.get(rt) ?? []), id]) }
    const unavailable: string[] = [], rows: Record<string, unknown>[] = [], profiles: UsageProfileView[] = []
    // Plan limits and balances describe the owner's accounts, so usage.read alone does not show them.
    const owner = conn.context.principal.kind === 'user' && conn.context.principal.hubOwner
    let since: number | undefined
    const merged = new Map<string, { model: string; profile?: string; calls: number; input_tokens: number; output_tokens: number; cache_read_tokens: number; cache_write_tokens: number; cost_usd?: number; cost_basis?: string; local?: boolean }>()
    await Promise.all([...groups.entries()].map(async ([rt, ids]) => {
      const first = ids[0]!, listed = await this.options.backend.call(first, 'session.active_list', {})
      const sessKey = (listed.state === 'accepted' && Array.isArray(listed.result.sessions) ? listed.result.sessions.find(r => isRecord(r) && typeof r.key === 'string' && r.key) as { key: string } | undefined : undefined)?.key ?? 'hub:usage'
      const out = await this.options.backend.call(first, 'usage.report', { session_key: sessKey })
      if (out.state !== 'accepted') { unavailable.push(...ids); return }
      if (owner) profiles.push(...parseUsageReport({ profiles: out.result.profiles }).profiles)
      const from = numberField(out.result.models_since)
      if (from !== undefined) since = Math.min(since ?? from, from)
      for (const m of Array.isArray(out.result.models) ? out.result.models : []) {
        if (!isRecord(m) || typeof m.model !== 'string') continue
        const basis = m.cost_basis === 'subscription' ? 'subscription' : undefined, profile = typeof m.profile === 'string' ? m.profile : undefined
        const key = JSON.stringify([m.model, profile ?? null, basis ?? null])
        const prev = merged.get(key) ?? { model: m.model, ...(profile ? { profile } : {}), calls: 0, input_tokens: 0, output_tokens: 0, cache_read_tokens: 0, cache_write_tokens: 0, ...(basis ? { cost_basis: basis } : {}), ...(typeof m.local === 'boolean' ? { local: m.local } : {}) }
        if (prev.local !== m.local) delete prev.local
        const inTok = numberField(m.input_tokens) ?? 0, outTok = numberField(m.output_tokens) ?? 0, cost = numberField(m.cost_usd)
        prev.calls += numberField(m.calls) ?? 0; prev.input_tokens += inTok; prev.output_tokens += outTok
        prev.cache_read_tokens += numberField(m.cache_read_tokens) ?? 0; prev.cache_write_tokens += numberField(m.cache_write_tokens) ?? 0
        if (cost !== undefined) prev.cost_usd = (prev.cost_usd ?? 0) + cost
        merged.set(key, prev)
        rows.push({ id: `${rt}\0${key}`, input_tokens: inTok, output_tokens: outTok, ...(typeof m.cost_usd === 'number' ? { cost_usd: m.cost_usd } : {}), ...(basis ? { cost_basis: basis } : {}) })
      }
    }))
    return { totals: aggregateUsage(rows), by_model: [...merged.values()].sort((a, b) => b.input_tokens + b.output_tokens - (a.input_tokens + a.output_tokens)), runtimes: groups.size, unavailable_workspaces: unavailable.sort(), ...(since === undefined ? {} : { models_since: since }), ...(owner ? { profiles } : {}) }
  }

  private command(conn: Conn, params: Readonly<Record<string, unknown>>): Promise<Handled> {
    if (!this.options.router) throw new HubProtocolError('unsupported', 'commands are not available on this Hub')
    return this.options.router.execute(conn.context, params).then(result => ({ result: { ...result }, after: () => this.emitCommandResult(conn, params, result) }))
  }

  private emitCommandResult(conn: Conn, params: Readonly<Record<string, unknown>>, result: HubCommandResult): void {
    const enc = this.encodeSafe(hubEvent('hub.command_result', { ...(typeof params.workspace_id === 'string' ? { workspace_id: params.workspace_id } : {}), ...(typeof params.session_id === 'string' ? { session_id: params.session_id } : {}), ...result }))
    if (enc) for (const other of this.conns) if (other.context.principal.id === conn.context.principal.id) this.sendRaw(other, enc.text, enc.bytes)
  }

  private updatePresence(conn: Conn, params: Readonly<Record<string, unknown>>): Handled {
    this.exactKeys(params, ['workspace_id', 'session_id', 'state'])
    const wsId = readId(params.workspace_id, 'workspace_id'), sessId = readId(params.session_id, 'session_id'), state = params.state === undefined ? 'viewing' : params.state
    if (typeof state !== 'string' || !(PRESENCE_STATES as readonly string[]).includes(state)) throw new HubProtocolError('invalid_request', `state must be one of ${PRESENCE_STATES.join(', ')}`)
    this.require(conn, { workspaceId: wsId, sessionId: sessId }, 'presence.read')
    const target = `${wsId}\0${sessId}`, p = conn.context.principal, key = `${p.id}\0${conn.id}`
    let total = 0; for (const entries of this.presence.values()) total += entries.size
    if (total >= MAX_PRESENCE_ENTRIES && !this.presence.get(target)?.has(key)) throw new HubProtocolError('rate_limited', 'too many presence entries')
    const entries = this.presence.get(target) ?? new Map<string, PresenceEntry>(), now = this.clock()
    entries.set(key, { principalKind: p.kind, principalId: p.id, displayName: p.displayName, state, updatedAt: now, expiresAt: now + this.presenceTtlMs, connId: conn.id })
    this.presence.set(target, entries)
    return { result: { ttl_ms: this.presenceTtlMs }, after: () => this.broadcastPresence(wsId, sessId) }
  }

  private participants(target: string): Record<string, unknown>[] {
    const now = this.clock(), latest = new Map<string, PresenceEntry>()
    for (const e of this.presence.get(target)?.values() ?? []) if (e.expiresAt > now) { const prev = latest.get(e.principalId); if (!prev || e.updatedAt >= prev.updatedAt) latest.set(e.principalId, e) }
    return [...latest.values()].sort((a, b) => a.principalId.localeCompare(b.principalId)).map(e => ({ principal_kind: e.principalKind, principal_id: e.principalId, display_name: e.displayName, state: e.state, updated_at: new Date(e.updatedAt).toISOString() }))
  }

  private broadcastPresence(wsId: string, sessId: string): void {
    const enc = this.encodeSafe(hubEvent('hub.presence', { workspace_id: wsId, session_id: sessId, participants: this.participants(`${wsId}\0${sessId}`) }))
    if (!enc) return
    for (const c of this.conns) {
      if (c.closed) continue
      let covered = false
      for (const s of c.subs.values()) if (s.workspaceIds.includes(wsId) && (s.sessionIds === undefined || s.sessionIds.includes(sessId))) { covered = true; break }
      if (covered && this.access(c, { workspaceId: wsId, sessionId: sessId }, 'presence.read')) this.sendRaw(c, enc.text, enc.bytes)
    }
  }

  sendEventToPrincipals(principalIds: readonly string[], type: HubEventType, payload: Readonly<Record<string, unknown>>): number {
    const wanted = new Set(principalIds), enc = this.encodeSafe(hubEvent(type, payload))
    if (!enc) return 0
    let sent = 0
    for (const c of this.conns) if (!c.closed && wanted.has(c.context.principal.id) && this.sendRaw(c, enc.text, enc.bytes)) sent += 1
    return sent
  }

  sendEventToAll(type: HubEventType, build: (context: AuthenticatedContext) => Readonly<Record<string, unknown>> | undefined): number {
    let sent = 0
    for (const c of this.conns) { if (!c.closed && c.context.principal.kind === 'user') { const p = build(c.context); if (p !== undefined && this.sendFrame(c, hubEvent(type, p))) sent += 1 } }
    return sent
  }

  sweepPresence(): void {
    const now = this.clock()
    for (const [target, entries] of [...this.presence]) {
      let removed = false
      for (const [k, e] of entries) if (e.expiresAt <= now) { entries.delete(k); removed = true }
      if (entries.size === 0) this.presence.delete(target)
      if (removed) { const [wsId, sessId] = target.split('\0'); if (wsId && sessId) this.broadcastPresence(wsId, sessId) }
    }
  }

  private revoke(event: { readonly principalId: string; readonly deviceId?: string; readonly browserSessionId?: string; readonly reason: string }): void {
    for (const c of [...this.conns]) {
      const p = c.context.principal
      if (p.id !== event.principalId) continue
      if (event.deviceId !== undefined && !(p.kind === 'user' && p.deviceId === event.deviceId)) continue
      if (event.browserSessionId !== undefined && c.context.browserSessionId !== event.browserSessionId) continue
      c.slackAbort.abort()
      this.sendFrame(c, hubEvent('hub.revoked' satisfies HubEventType, { principal_id: p.id, reason: 'revoked' }))
      for (const id of c.subs.keys()) this.options.subscriptions.unsubscribe(id)
      c.subs.clear(); c.ws?.close(1008, 'access revoked')
    }
  }
}

function inlineImageSlots(history: unknown): Array<{ readonly list: unknown[]; readonly index: number; readonly bytes: number }> {
  const slots: Array<{ readonly list: unknown[]; readonly index: number; readonly bytes: number }> = []
  if (!isRecord(history) || !Array.isArray(history.actions)) return slots
  for (const a of history.actions) {
    if (!isRecord(a) || !Array.isArray(a.messages)) continue
    for (const m of a.messages) {
      if (!isRecord(m) || !Array.isArray(m.content)) continue
      const parts = m.content as unknown[]
      for (let i = 0; i < parts.length; i += 1) {
        const part = parts[i]
        if (isRecord(part) && part.type === 'image_url' && isRecord(part.image_url) && typeof part.image_url.url === 'string' && part.image_url.url.startsWith('data:image/')) {
          slots.push({ list: parts, index: i, bytes: Buffer.byteLength(part.image_url.url) })
        }
      }
    }
  }
  return slots
}

function compactHistoryImages(history: unknown, maxBytes: number): unknown {
  const clone = structuredClone(history)
  let bytes = Buffer.byteLength(JSON.stringify(clone))
  for (const slot of inlineImageSlots(clone)) {
    if (bytes <= maxBytes) break
    slot.list[slot.index] = { type: 'image_url', image_url: { url: '' } }
    bytes -= slot.bytes
  }
  return clone
}
