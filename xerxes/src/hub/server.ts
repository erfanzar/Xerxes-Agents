// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { realpath } from 'node:fs/promises'
import { basename, extname, resolve, sep } from 'node:path'
import type { ServerWebSocket } from 'bun'
import { VOICE_MODELS_PATH_PREFIX } from '../client/voiceModelManifest.js'
import { VoiceModelsUnavailable, type HubVoiceModelStore } from './voice/modelStore.js'

import {
  canSeeWorkspace, effectiveScopes, grantedSessionIds, hasScope,
  type AccessTarget, type HubGrant, type HubScope,
} from '../security/principal.js'
import { cursorScopeKey, encodeCursor, resolveClientCursor, type CursorScope } from './cursor.js'
import { resolveSessionKey, type CommandBackend, type HubCommandRouter } from './commandRouter.js'
import { HubEventStoreError, type HubEventStore } from './eventStore.js'
import { originAllowed, type HubExposure } from './exposure.js'
import type { AuthenticatedContext, HubHttpRequestInfo, HubIdentityPort } from './identityPort.js'
import {
  PendingInteractionIndex, fitPendingFrames, hubInteractionVisibility, interactionPayloadFor, isInteractionRequestEvent, redactEventsFor,
  type HubInteractionVisibility, type PendingFrame,
} from './interactions.js'
import { aggregateUsage, type WorkspaceProjection } from './projections.js'
import {
  HUB_LIMITS, HUB_PROTOCOL_VERSION, HubProtocolError, encodeHubFrame, hubError, hubEvent, hubResponse,
  isHubSlackMethod, isRecord, parseHubRequestFrame, readId, readIdList, utf8ByteLength,
  type HubCommandResult, type HubEvent, type HubEventFrame, type HubEventType, type HubMethod, type HubRequestFrame, type HubResponseFrame, type HubServerFrame,
} from './protocol.js'
import type { PoolHealth } from './runtimePool.js'
import { SLACK_CALLBACK_PATH } from './slack/integration.js'
import type { SubscriptionManager, SubscriptionSink } from './subscriptions.js'
import { voiceSocketData, type HubVoiceRoute, type VoiceSocketData } from './voice/route.js'

/**
 * Bun.serve front door of the Hub: HTTP (health, identity routes, static phone
 * bundle) and one authenticated WebSocket per client speaking Hub protocol v1.
 *
 * Authority comes only from `identity.authenticate`. Grants are re-read for
 * every request, so a revoked or narrowed grant takes effect immediately.
 * `X-Forwarded-*` headers are never consulted.
 */

export const HUB_WS_PATH = '/api/hub/v1/ws'
const HUB_TARGET: AccessTarget = Object.freeze({ workspaceId: '\u0000hub' })
const MAX_SUBSCRIPTIONS_PER_CONNECTION = 8
const MAX_INFLIGHT_PER_CONNECTION = 16
const MAX_PRESENCE_ENTRIES = 5000
const PRESENCE_STATES = ['viewing', 'typing', 'idle'] as const

export interface HubWorkspaceView {
  list(): readonly { readonly id: string; readonly label: string }[]
  health(workspaceId: string): PoolHealth | undefined
  projection(workspaceId: string): WorkspaceProjection | undefined
  /** True when the workspace's daemon cannot verify signed commands; omitted means writable. */
  readOnly?(workspaceId: string): boolean
}

export interface HubMethodContext {
  readonly context: AuthenticatedContext
  readonly grants: readonly HubGrant[]
  /** Present on socket-bound private Slack RPCs. */
  readonly signal?: AbortSignal
}
/** Plug-in for methods owned by the identity or supervisor subsystems. */
export type HubMethodHandler = (context: HubMethodContext, params: Readonly<Record<string, unknown>>) => Record<string, unknown> | Promise<Record<string, unknown>>

export interface RateWindow { readonly limit: number; readonly windowMs: number }

export interface HubServerOptions {
  readonly hubId: string
  readonly exposure: HubExposure
  readonly store: HubEventStore
  readonly subscriptions: SubscriptionManager
  readonly workspaces: HubWorkspaceView
  readonly backend: Pick<CommandBackend, 'call'>
  /** Absent means fail closed: every request except GET /healthz is refused. */
  readonly identity?: HubIdentityPort
  readonly router?: HubCommandRouter
  /** Directory of the built phone bundle (index.html plus hashed assets). */
  readonly staticRoot?: string
  readonly clock?: () => number
  /** Outbound bytes a socket may have buffered before it is closed with 1013. */
  readonly maxBufferedBytes?: number
  readonly maxConnections?: number
  readonly maxConnectionsPerPrincipal?: number
  readonly rateLimit?: { readonly principal?: RateWindow; readonly api?: RateWindow; readonly assets?: RateWindow }
  readonly presenceTtlMs?: number
  readonly methodHandlers?: Readonly<Partial<Record<HubMethod, HubMethodHandler>>>
  readonly slack?: Pick<import('./slack/integration.js').HubSlackIntegration, 'callback' | 'handlers'>
  /** Voice endpoint; absent means the voice path is not served (the phone hides its talk button). */
  readonly voice?: HubVoiceRoute
  /** Same-origin on-phone model cache, independent of provider-backed voice. */
  readonly voiceModels?: HubVoiceModelStore
  /** HTTP timeout port for embedding hosts/tests; defaults to Bun's per-request timeout. */
  readonly setRequestTimeout?: (request: Request, seconds: number) => void
  readonly ready?: () => boolean
  readonly onError?: (error: unknown, context: string) => void
}

interface SubscriptionScope { readonly workspaceIds: readonly string[]; readonly sessionIds?: readonly string[] }
interface Conn {
  readonly kind: 'hub'
  readonly id: string
  readonly context: AuthenticatedContext
  readonly address: string
  ws: ServerWebSocket<Conn> | undefined
  readonly subs: Map<string, SubscriptionScope>
  inflight: number
  closed: boolean
  readonly slackAbort: AbortController
}
/** One Bun.serve carries both the Hub protocol socket and the voice socket. */
type SocketData = Conn | VoiceSocketData
function isHubSocket(ws: ServerWebSocket<SocketData>): ws is ServerWebSocket<Conn> { return ws.data.kind === 'hub' }
function isVoiceSocket(ws: ServerWebSocket<SocketData>): ws is ServerWebSocket<VoiceSocketData> { return ws.data.kind === 'voice' }
interface Handled { readonly result: Record<string, unknown>; readonly after?: () => void }
interface PresenceEntry {
  readonly principalKind: 'user' | 'agent'
  readonly principalId: string
  readonly displayName: string
  readonly state: string
  readonly updatedAt: number
  readonly expiresAt: number
  readonly connId: string
}

class SlidingWindow {
  private readonly hits = new Map<string, number[]>()
  allow(key: string, window: RateWindow, now: number): boolean {
    const fresh = (this.hits.get(key) ?? []).filter(time => now - time < window.windowMs)
    if (fresh.length >= window.limit) { this.hits.set(key, fresh); return false }
    fresh.push(now)
    this.hits.set(key, fresh)
    if (this.hits.size > 5000) {
      for (const [other, times] of this.hits) {
        const newest = times.at(-1)
        if (newest === undefined || now - newest >= window.windowMs) this.hits.delete(other)
      }
    }
    return true
  }
}

function json(status: number, body: unknown, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json; charset=utf-8', ...headers } })
}

/**
 * Files whose name carries a content hash can be cached forever; nothing else can. Only the app
 * bundle under `/assets/` is built with `[name]-[hash]` names: a name such as
 * `voice-ort/ort-wasm-simd-threaded.mjs` merely looks hashed and must be revalidated.
 */
function isHashedAsset(path: string): boolean {
  return path.startsWith('/assets/') && /[-.][A-Za-z0-9_]{8,}\.(?:js|mjs|css|woff2?|png|jpe?g|svg|webp|ico|map)$/.test(basename(path))
}

/** Budget of pending cards in one history page or one snapshot session. */
const HISTORY_PENDING_BYTES = 64 * 1024
const SNAPSHOT_PENDING_BYTES = 16 * 1024
const SNAPSHOT_PENDING_FRAMES = 5
/** Subagent inspection: journal window and clip sizes (see agents.inspect in docs/hub-protocol.md). */
const AGENT_SCAN_EVENTS = 20_000
const AGENT_SCAN_PAGES = 40
const AGENT_ARGS_CHARS = 8000
const AGENT_OUTPUT_CHARS = 16_000
const AGENT_TEXT_CHARS = 8000

type AgentStepKind = 'text' | 'thinking' | 'tool' | 'notice'
interface AgentStep {
  kind: AgentStepKind
  text?: string
  name?: string
  args?: string
  output?: string
  state?: 'working' | 'done' | 'error'
}

function clipText(value: string, max: number): string {
  if (value.length <= max) return value
  let cut = Math.max(0, max - 1)
  if (cut > 0 && cut < value.length) {
    const high = value.charCodeAt(cut - 1)
    const low = value.charCodeAt(cut)
    if (high >= 0xd800 && high <= 0xdbff && low >= 0xdc00 && low <= 0xdfff) cut -= 1
  }
  return `${value.slice(0, cut)}…`
}
function stringField(value: unknown): string | undefined {
  return typeof value === 'string' && value !== '' ? value : undefined
}
function numberField(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : undefined
}

/** One daemon subagent snapshot as the phone's agent row. */
export function agentRowFromSnapshot(row: Readonly<Record<string, unknown>>): Record<string, unknown> | undefined {
  const id = stringField(row.id)
  const status = stringField(row.status)
  if (id === undefined || status === undefined) return undefined
  const name = stringField(row.name) ?? stringField(row.agent_id) ?? 'agent'
  const model = stringField(row.model)
  const startedAt = stringField(row.created_at)
  const updatedAt = stringField(row.updated_at)
  const toolCalls = numberField(row.tool_count)
  const summary = stringField(row.summary)
  const error = stringField(row.error)
  return {
    id, name: clipText(name, 200), title: clipText(stringField(row.title) ?? name, 400), status: clipText(status, 40),
    ...(model === undefined ? {} : { model: clipText(model, 200) }),
    ...(startedAt === undefined ? {} : { started_at: startedAt }),
    ...(updatedAt === undefined ? {} : { updated_at: updatedAt }),
    ...(toolCalls === undefined ? {} : { tool_calls: toolCalls }),
    ...(summary === undefined ? {} : { summary: clipText(summary, 2000) }),
    ...(error === undefined ? {} : { error: clipText(error, 2000) }),
  }
}

/** A failed tool result as the daemon reports it. */
function toolFailed(payload: Readonly<Record<string, unknown>>, output: string): boolean {
  return payload.permitted === false || output.startsWith('Tool execution failed:')
}

/**
 * The steps of one subagent, rebuilt from its `subagent_event`s in the Hub journal (oldest first).
 * Tool calls and their results become one step; consecutive text or thinking merges.
 */
export function agentStepsFromEvents(events: readonly { readonly type: string; readonly payload: Readonly<Record<string, unknown>> }[], agentId: string): AgentStep[] {
  const steps: AgentStep[] = []
  const tools = new Map<string, AgentStep>()
  for (const event of events) {
    if (event.type !== 'subagent_event' || event.payload.agent_id !== agentId || !isRecord(event.payload.event)) continue
    const nested = event.payload.event
    const inner = isRecord(nested.payload) ? nested.payload : {}
    const last = steps.at(-1)
    switch (nested.type) {
      case 'text_part':
      case 'think_part': {
        const kind: AgentStepKind = nested.type === 'text_part' ? 'text' : 'thinking'
        // A subagent text burst carries the whole burst in `text_full`; `text` is only its short tail.
        const text = stringField(nested.type === 'text_part' ? inner.text_full ?? inner.text : inner.think)
        if (text === undefined) break
        // Consecutive bursts are contiguous text of one reply.
        if (last?.kind === kind) last.text = clipText(`${last.text ?? ''}${text}`, AGENT_TEXT_CHARS)
        else steps.push({ kind, text: clipText(text, AGENT_TEXT_CHARS) })
        break
      }
      case 'tool_call': {
        const step: AgentStep = { kind: 'tool', name: clipText(stringField(inner.name) ?? 'tool', 200), state: 'working' }
        // Prefer the exact input (`arguments_full`, subagent events); `arguments` may be a preview.
        const args = stringField(inner.arguments_full) ?? stringField(inner.arguments)
        if (args !== undefined) step.args = clipText(args, AGENT_ARGS_CHARS)
        steps.push(step)
        const id = stringField(inner.id)
        if (id !== undefined) tools.set(id, step)
        break
      }
      case 'tool_result': {
        // Prefer the exact result (`result_full`, subagent events); `return_value` may be a preview.
        const output = stringField(inner.result_full) ?? stringField(inner.return_value) ?? stringField(inner.result) ?? ''
        const id = stringField(inner.tool_call_id)
        let step = id === undefined ? undefined : tools.get(id)
        if (step === undefined) {
          step = { kind: 'tool', name: clipText(stringField(inner.name) ?? 'tool', 200) }
          steps.push(step)
        }
        if (output !== '') step.output = clipText(output, AGENT_OUTPUT_CHARS)
        step.state = toolFailed(inner, output) ? 'error' : 'done'
        break
      }
      case 'turn_begin':
        steps.push({ kind: 'notice', text: 'started', state: 'working' })
        break
      case 'turn_end': {
        const status = stringField(inner.status) ?? 'finished'
        const summary = stringField(inner.summary)
        const failed = status === 'failed' || status === 'error'
        steps.push({ kind: 'notice', text: clipText(summary === undefined ? status : `${status}: ${summary}`, 2000), state: failed ? 'error' : 'done' })
        // A tool still marked running when its agent ended never finished.
        for (const step of tools.values()) if (step.state === 'working') step.state = failed ? 'error' : 'done'
        break
      }
    }
  }
  return steps
}

export class HubServer {
  private server: Bun.Server<SocketData> | undefined
  private readonly conns = new Set<Conn>()
  /** Open voice sockets, tracked so shutdown waits for their close frames too. */
  private readonly voiceSockets = new Set<ServerWebSocket<VoiceSocketData>>()
  private readonly presence = new Map<string, Map<string, PresenceEntry>>()
  private readonly limiter = new SlidingWindow()
  /** Pending questions/permissions per task, rebuilt incrementally from the journal. */
  private readonly pending: PendingInteractionIndex
  private readonly clock: () => number
  private readonly maxBufferedBytes: number
  private readonly presenceTtlMs: number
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

  get port(): number {
    if (!this.server?.port) throw new Error('Hub server is not listening')
    return this.server.port
  }
  get connectionCount(): number { return this.conns.size }
  get identityConfigured(): boolean { return this.options.identity !== undefined }
  get ready(): boolean { return this.server !== undefined && !this.stopping && this.identityConfigured && (this.options.ready?.() ?? true) }
  get allowedOrigins(): readonly string[] { return this.options.exposure.allowedOrigins(this.port) }

  start(): { readonly port: number; readonly hostname: string; readonly origins: readonly string[] } {
    if (this.server) throw new Error('Hub server already started')
    const exposure = this.options.exposure
    const voice = this.options.voice
    this.server = Bun.serve<SocketData>({
      hostname: exposure.hostname,
      port: exposure.port,
      ...(exposure.tls === undefined ? {} : { tls: { cert: exposure.tls.cert, key: exposure.tls.key } }),
      fetch: (request, server) => this.fetch(request, server),
      websocket: {
        open: ws => {
          if (isVoiceSocket(ws)) {
            if (this.stopping) { ws.close(1001, 'Hub shutting down'); return }
            this.voiceSockets.add(ws)
            voice?.websocket.open(ws)
          } else if (isHubSocket(ws)) this.onOpen(ws)
        },
        message: (ws, message) => {
          if (isVoiceSocket(ws)) voice?.websocket.message(ws, message)
          else if (isHubSocket(ws)) this.onMessage(ws.data, message)
        },
        close: (ws, code, reason) => {
          if (isVoiceSocket(ws)) {
            this.voiceSockets.delete(ws)
            voice?.websocket.close(ws, code, reason)
            this.checkDrained()
          } else if (isHubSocket(ws)) this.onClose(ws.data)
        },
        // Frames over the Hub cap are answered with frame_too_large rather than a reset;
        // the voice session enforces its own (smaller) per-frame bound.
        maxPayloadLength: Math.max(HUB_LIMITS.maxFrameBytes * 2, voice?.limits.maxPayloadLength ?? 0),
        idleTimeout: 120,
        sendPings: true,
      },
    })
    this.offRevoked = this.options.identity?.onRevoked(event => this.revoke(event))
    this.sweepTimer = setInterval(() => this.sweepPresence(), Math.max(1000, Math.floor(this.presenceTtlMs / 3)))
    this.sweepTimer.unref?.()
    return { port: this.port, hostname: exposure.hostname, origins: this.allowedOrigins }
  }

  async stop(): Promise<void> {
    const server = this.server
    if (!server || this.stopping) return
    this.stopping = true
    clearInterval(this.sweepTimer)
    this.offRevoked?.()
    try { this.options.voice?.close() } catch (error) { this.options.onError?.(error, 'close voice route') }
    const drained = new Promise<void>(resolveDrained => { this.allClosed = resolveDrained })
    this.checkDrained()
    for (const conn of this.conns) {
      try { conn.ws?.close(1001, 'Hub shutting down') } catch (error) { this.options.onError?.(error, 'close socket') }
    }
    // Let close frames reach peers, but never let a stalled peer block shutdown.
    await Promise.race([drained, Bun.sleep(250)])
    await Promise.race([server.stop(true).catch(() => undefined), Bun.sleep(250)])
    this.server = undefined
  }

  // ---------------------------------------------------------------- HTTP

  private baseHeaders(): Record<string, string> {
    const connect = ["'self'", ...this.allowedOrigins.map(origin => origin.replace(/^http/, 'ws'))].join(' ')
    return {
      'content-security-policy': [
        "default-src 'self'", "script-src 'self' 'wasm-unsafe-eval'", "style-src 'self'", "img-src 'self' data:", "font-src 'self'",
        `connect-src ${connect}`, "manifest-src 'self'", "worker-src 'self'", "object-src 'none'",
        "base-uri 'none'", "form-action 'self'", "frame-ancestors 'none'",
      ].join('; '),
      'x-content-type-options': 'nosniff',
      'referrer-policy': 'no-referrer',
      'x-frame-options': 'DENY',
      'cross-origin-opener-policy': 'same-origin',
      'permissions-policy': 'microphone=(self)',
    }
  }

  private secure(response: Response, cache = 'no-store'): Response {
    const headers = new Headers(response.headers)
    for (const [name, value] of Object.entries(this.baseHeaders())) headers.set(name, value)
    if (!headers.has('cache-control')) headers.set('cache-control', cache)
    return new Response(response.body, { status: response.status, statusText: response.statusText, headers })
  }

  private httpInfo(request: Request, address: string): HubHttpRequestInfo {
    const cookie = request.headers.get('cookie')
    const origin = request.headers.get('origin')
    const host = request.headers.get('host')
    const csrf = request.headers.get('x-xerxes-csrf')
    return {
      method: request.method,
      url: request.url,
      ...(cookie === null ? {} : { cookie }),
      ...(origin === null ? {} : { origin }),
      ...(host === null ? {} : { host }),
      ...(csrf === null ? {} : { csrfToken: csrf }),
      remoteAddress: address,
    }
  }

  private healthz(request: Request): Response {
    if (request.method !== 'GET' && request.method !== 'HEAD') return this.secure(json(405, { error: 'method_not_allowed' }, { allow: 'GET, HEAD' }))
    const rows = this.options.workspaces.list()
    let online = 0
    let degraded = 0
    for (const row of rows) {
      const health = this.options.workspaces.health(row.id)
      if (health?.state === 'online') online += 1
      if (health === undefined || health.state !== 'online' || health.degraded) degraded += 1
    }
    const body = {
      status: this.identityConfigured ? (degraded > 0 ? 'degraded' : 'ok') : 'identity_unavailable',
      live: true,
      ready: this.ready,
      identity: this.identityConfigured ? 'configured' : 'missing',
      workspaces: { total: rows.length, online, degraded },
    }
    return this.secure(request.method === 'HEAD' ? new Response(null, { status: 200 }) : json(200, body))
  }

  private async fetch(request: Request, server: Bun.Server<SocketData>): Promise<Response | undefined> {
    try {
      const url = new URL(request.url)
      const path = url.pathname
      if (path === '/healthz') return this.healthz(request)
      const identity = this.options.identity
      if (identity === undefined) {
        return this.secure(json(503, { error: 'identity_unavailable', message: 'The Hub has no identity subsystem; it refuses every request except /healthz.' }))
      }
      if (this.stopping) return this.secure(json(503, { error: 'shutting_down' }))
      const address = server.requestIP(request)?.address ?? 'unknown'
      const api = path.startsWith('/api/')
      const limits = this.options.rateLimit
      const window = api ? (limits?.api ?? { limit: 240, windowMs: 60_000 }) : (limits?.assets ?? { limit: 1200, windowMs: 60_000 })
      if (!this.limiter.allow(`${api ? 'api' : 'asset'}:${address}`, window, this.clock())) {
        return this.secure(json(429, { error: 'rate_limited' }, { 'retry-after': String(Math.ceil(window.windowMs / 1000)) }))
      }
      const info = this.httpInfo(request, address)
      if (path === SLACK_CALLBACK_PATH && this.options.slack !== undefined) return this.secure(await this.options.slack.callback(request))
      if (path === HUB_WS_PATH) return await this.upgrade(request, server, info, address)
      if (this.options.voice !== undefined && path === this.options.voice.path) return await this.upgradeVoice(request, server, info, this.options.voice)
      // Keep the original path for traversal rejection: URL.pathname normalizes dot segments.
      const rawPath = /^https?:\/\/[^/]+([^?#]*)/u.exec(request.url)?.[1] ?? path
      if (rawPath.startsWith(VOICE_MODELS_PATH_PREFIX) || path.startsWith(VOICE_MODELS_PATH_PREFIX) || path === '/api/hub/v1/voice/models') {
        return await this.serveVoiceModels(request, info, rawPath, server)
      }
      const handled = await identity.handleHttp(request, info)
      if (handled !== undefined) return this.secure(handled)
      if (api) return this.secure(json(404, { error: 'not_found' }))
      return await this.serveStatic(request, path)
    } catch (error) {
      this.options.onError?.(error, 'http')
      return this.secure(json(500, { error: 'internal' }))
    }
  }

  private async serveVoiceModels(request: Request, info: HubHttpRequestInfo, rawPath: string, server: Bun.Server<SocketData>): Promise<Response> {
    let context: AuthenticatedContext | null
    try { context = await this.options.identity!.authenticate(info) } catch (error) {
      this.options.onError?.(error, 'authenticate voice models')
      return this.secure(json(503, { error: 'authentication_unavailable' }))
    }
    if (context === null) return this.secure(json(401, { error: 'unauthorized' }))
    if (request.method !== 'GET' && request.method !== 'HEAD') return this.secure(json(405, { error: 'method_not_allowed' }, { allow: 'GET, HEAD' }))
    const models = this.options.voiceModels
    try {
      if (rawPath === '/api/hub/v1/voice/models' && models !== undefined) {
        if (request.method !== 'GET') return this.secure(json(405, { error: 'method_not_allowed' }, { allow: 'GET' }))
        return this.secure(json(200, await models.status()))
      }
      let relative: string
      try { relative = decodeURIComponent(rawPath.slice(VOICE_MODELS_PATH_PREFIX.length)) } catch { return this.secure(json(404, { error: 'not_found' })) }
      const resolved = models?.resolve(relative)
      if (resolved === undefined) return this.secure(json(404, { error: 'not_found' }))
      // Only authenticated, allowlisted file GET/HEAD requests may outlive Bun's
      // idle deadline. Queueing and verification share the store's own deadline.
      if (this.options.setRequestTimeout) this.options.setRequestTimeout(request, 0)
      else server.timeout(request, 0)
      const file = await models!.openFile(resolved)
      const headers = {
        'content-length': String(resolved.file.size),
        'content-type': resolved.file.path.endsWith('.json') ? 'application/json' : 'application/octet-stream',
        'cache-control': 'private, max-age=31536000, immutable',
        etag: `"${resolved.file.sha256}"`,
      }
      const matches = request.headers.get('if-none-match')?.split(',').some(tag => tag.trim() === headers.etag || tag.trim() === `W/${headers.etag}` || tag.trim() === '*')
      if (matches) return this.secure(new Response(null, { status: 304, headers }))
      return this.secure(new Response(request.method === 'HEAD' ? null : file, { status: 200, headers }))
    } catch (error) {
      // Report only the fixed reason and sanitized cause, never the original error.
      const sanitized = error instanceof VoiceModelsUnavailable ? error : new VoiceModelsUnavailable()
      this.options.onError?.(sanitized, 'voice model download')
      return this.secure(json(503, { error: 'voice_models_unavailable', reason: sanitized.reason }))
    }
  }

  private async upgradeVoice(request: Request, server: Bun.Server<SocketData>, info: HubHttpRequestInfo, voice: HubVoiceRoute): Promise<Response | undefined> {
    if (request.method !== 'GET' || request.headers.get('upgrade')?.toLowerCase() !== 'websocket') {
      return this.secure(json(426, { error: 'websocket_required' }, { upgrade: 'websocket' }))
    }
    if (!originAllowed(request.headers.get('origin'), this.allowedOrigins)) return this.secure(json(403, { error: 'origin_not_allowed' }))
    let context: AuthenticatedContext | null
    try { context = await voice.authenticateUpgrade(request, info) } catch (error) {
      this.options.onError?.(error, 'authenticate voice')
      return this.secure(json(503, { error: 'authentication_unavailable' }))
    }
    if (context === null) return this.secure(json(401, { error: 'unauthorized' }))
    if (!server.upgrade(request, { data: voiceSocketData(context) })) return this.secure(json(400, { error: 'upgrade_failed' }))
    return undefined
  }

  private async upgrade(request: Request, server: Bun.Server<SocketData>, info: HubHttpRequestInfo, address: string): Promise<Response | undefined> {
    const identity = this.options.identity!
    if (request.method !== 'GET' || request.headers.get('upgrade')?.toLowerCase() !== 'websocket') {
      return this.secure(json(426, { error: 'websocket_required' }, { upgrade: 'websocket' }))
    }
    if (!originAllowed(request.headers.get('origin'), this.allowedOrigins)) return this.secure(json(403, { error: 'origin_not_allowed' }))
    let context: AuthenticatedContext | null
    try { context = await identity.authenticate(info) } catch (error) {
      this.options.onError?.(error, 'authenticate')
      return this.secure(json(503, { error: 'authentication_unavailable' }))
    }
    if (context === null) return this.secure(json(401, { error: 'unauthorized' }))
    const perPrincipal = [...this.conns].filter(conn => conn.context.principal.id === context!.principal.id).length
    if (this.conns.size >= (this.options.maxConnections ?? 512) || perPrincipal >= (this.options.maxConnectionsPerPrincipal ?? 16)) {
      return this.secure(json(429, { error: 'too_many_connections' }, { 'retry-after': '5' }))
    }
    const conn: Conn = { kind: 'hub', id: crypto.randomUUID(), context, address, ws: undefined, subs: new Map(), inflight: 0, closed: false, slackAbort: new AbortController() }
    if (!server.upgrade(request, { data: conn })) return this.secure(json(400, { error: 'upgrade_failed' }))
    return undefined
  }

  private async serveStatic(request: Request, path: string): Promise<Response> {
    if (request.method !== 'GET' && request.method !== 'HEAD') return this.secure(json(405, { error: 'method_not_allowed' }, { allow: 'GET, HEAD' }))
    const root = this.options.staticRoot
    if (root === undefined) return this.secure(json(404, { error: 'not_found', message: 'The phone bundle is not installed on this Hub.' }))
    let decoded: string
    try { decoded = decodeURIComponent(path) } catch { return this.secure(json(400, { error: 'bad_path' })) }
    if (decoded.includes('\0') || decoded.includes('\\') || decoded.split('/').includes('..')) return this.secure(json(400, { error: 'bad_path' }))
    const realRoot = await realpath(resolve(root)).catch(() => undefined)
    if (realRoot === undefined) return this.secure(json(404, { error: 'not_found', message: 'The phone bundle is not installed on this Hub.' }))
    const wanted = decoded === '/' ? '/index.html' : decoded
    let file = await this.insideRoot(realRoot, wanted)
    if (file === undefined) {
      // App routes (no extension, or an HTML navigation) fall back to the shell; missing assets stay 404.
      const navigation = extname(wanted) === '' || (request.headers.get('accept') ?? '').includes('text/html')
      if (!navigation || extname(wanted) !== '' && !(request.headers.get('accept') ?? '').includes('text/html')) {
        return this.secure(json(404, { error: 'not_found' }))
      }
      file = await this.insideRoot(realRoot, '/index.html')
      if (file === undefined) return this.secure(json(404, { error: 'not_found', message: 'The phone bundle has no index.html.' }))
    }
    const name = basename(file)
    // The served file's path below the bundle root, with '/' separators on every platform.
    const servedPath = file.slice(realRoot.length).split(sep).join('/')
    const cache = name === 'index.html' ? 'no-store' : isHashedAsset(servedPath) ? 'public, max-age=31536000, immutable' : 'no-cache'
    const bun = Bun.file(file)
    const headers: Record<string, string> = { 'content-type': bun.type, 'cache-control': cache }
    return this.secure(request.method === 'HEAD' ? new Response(null, { status: 200, headers }) : new Response(bun, { status: 200, headers }), cache)
  }

  private async insideRoot(realRoot: string, requested: string): Promise<string | undefined> {
    const candidate = resolve(realRoot, `.${requested}`)
    if (candidate !== realRoot && !candidate.startsWith(realRoot + sep)) return undefined
    let real: string
    try { real = await realpath(candidate) } catch { return undefined }
    if (!real.startsWith(realRoot + sep)) return undefined
    const file = Bun.file(real)
    return (await file.exists()) && file.size >= 0 && !(await isDirectory(real)) ? real : undefined
  }

  // ----------------------------------------------------------- WebSocket

  private onOpen(ws: ServerWebSocket<Conn>): void {
    const conn = ws.data
    conn.ws = ws
    if (this.stopping) { ws.close(1001, 'Hub shutting down'); return }
    this.conns.add(conn)
  }

  private onClose(conn: Conn): void {
    conn.closed = true
    conn.slackAbort.abort()
    for (const id of conn.subs.keys()) {
      try { this.options.subscriptions.unsubscribe(id) } catch (error) { this.options.onError?.(error, 'unsubscribe on close') }
    }
    conn.subs.clear()
    this.conns.delete(conn)
    const touched: string[] = []
    for (const [target, entries] of this.presence) {
      for (const [key, entry] of entries) if (entry.connId === conn.id) { entries.delete(key); if (!touched.includes(target)) touched.push(target) }
      if (entries.size === 0) this.presence.delete(target)
    }
    for (const target of touched) { const [workspaceId, sessionId] = target.split('\0'); if (workspaceId && sessionId) this.broadcastPresence(workspaceId, sessionId) }
    this.checkDrained()
  }

  /** During shutdown, resolve once every Hub and voice socket has closed. */
  private checkDrained(): void {
    if (this.stopping && this.conns.size === 0 && this.voiceSockets.size === 0) this.allClosed?.()
  }

  private sendFrame(conn: Conn, frame: HubServerFrame): boolean {
    const ws = conn.ws
    if (!ws || conn.closed || ws.readyState !== 1) return false
    let text: string
    try { text = encodeHubFrame(frame) } catch (error) {
      if (frame.kind !== 'response') { this.options.onError?.(error, 'event frame'); return false }
      text = encodeHubFrame(hubError(frame.id, 'frame_too_large', 'the response exceeds the Hub frame limit'))
    }
    if (ws.getBufferedAmount() + utf8ByteLength(text) > this.maxBufferedBytes) {
      ws.close(1013, 'slow client; resume from the last applied cursor')
      return false
    }
    if (ws.send(text) === 0) { ws.close(1013, 'slow client; resume from the last applied cursor'); return false }
    return true
  }

  private grants(conn: Conn): readonly HubGrant[] {
    return this.options.identity?.grantsFor(conn.context.principal.id) ?? []
  }

  private onMessage(conn: Conn, raw: string | Buffer): void {
    if (typeof raw !== 'string') { conn.ws?.close(1003, 'text frames only'); return }
    let frame: HubRequestFrame
    try { frame = parseHubRequestFrame(raw) } catch (error) {
      if (error instanceof HubProtocolError) this.sendFrame(conn, hubError(error.requestId, error.code, error.message))
      else this.sendFrame(conn, hubError(null, 'invalid_request', 'unreadable frame'))
      return
    }
    const window = this.options.rateLimit?.principal ?? { limit: 240, windowMs: 10_000 }
    if (!this.limiter.allow(`principal:${conn.context.principal.id}`, window, this.clock())) {
      this.sendFrame(conn, hubError(frame.id, 'rate_limited', 'too many requests; slow down'))
      return
    }
    if (conn.inflight >= MAX_INFLIGHT_PER_CONNECTION) {
      this.sendFrame(conn, hubError(frame.id, 'rate_limited', 'too many requests in flight'))
      return
    }
    let outcome: Handled | Promise<Handled>
    try { outcome = this.handle(conn, frame) } catch (error) { this.sendFrame(conn, this.errorFrame(frame.id, error)); return }
    if (outcome instanceof Promise) {
      conn.inflight += 1
      outcome.then(
        handled => this.deliver(conn, frame.id, handled),
        (error: unknown) => { this.sendFrame(conn, this.errorFrame(frame.id, error)) },
      ).finally(() => { conn.inflight -= 1 })
    } else {
      // Synchronous methods answer before anything they scheduled (subscribe's first batch).
      this.deliver(conn, frame.id, outcome)
    }
  }

  private deliver(conn: Conn, id: string, handled: Handled): void {
    if (this.sendFrame(conn, hubResponse(id, handled.result))) handled.after?.()
  }

  private errorFrame(id: string, error: unknown): HubResponseFrame {
    if (error instanceof HubProtocolError) return hubError(id, error.code, error.message)
    if (error instanceof HubEventStoreError) {
      this.options.onError?.(error, 'event store')
      return hubError(id, 'unavailable', 'the event journal is unavailable')
    }
    this.options.onError?.(error, 'request')
    return hubError(id, 'internal', 'internal error')
  }

  private access(conn: Conn, target: AccessTarget, scope: HubScope): boolean {
    return hasScope(conn.context.principal, this.grants(conn), target, scope, this.clock())
  }

  private require(conn: Conn, target: AccessTarget, scope: HubScope): void {
    if (!this.access(conn, target, scope)) throw new HubProtocolError('forbidden', `not permitted: ${scope} is required`)
  }

  private handle(conn: Conn, frame: HubRequestFrame): Handled | Promise<Handled> {
    const params = frame.params
    if (isHubSlackMethod(frame.method)) {
      const handler = this.options.slack?.handlers[frame.method]
      if (!handler) throw new HubProtocolError('unknown_method', 'Slack is not available on this Hub')
      return Promise.resolve(handler({ context: conn.context, grants: [], signal: conn.slackAbort.signal }, params)).then(result => ({ result }))
    }
    const custom = this.options.methodHandlers?.[frame.method]
    if (custom !== undefined) {
      return Promise.resolve(custom({ context: conn.context, grants: this.grants(conn) }, params)).then(result => ({ result }))
    }
    switch (frame.method) {
      case 'hub.hello': return { result: this.hello(conn) }
      case 'hub.workspaces.list': return { result: this.listWorkspaces(conn) }
      case 'hub.snapshot': return { result: this.snapshot(conn, params) }
      case 'hub.events.subscribe': return { result: this.subscribe(conn, params) }
      case 'hub.events.read': return { result: this.readEvents(conn, params) }
      case 'hub.events.ack': {
        this.exactKeys(params, ['subscription_id', 'cursor'])
        const id = this.ownSubscription(conn, params.subscription_id)
        if (typeof params.cursor !== 'string') throw new HubProtocolError('invalid_request', 'cursor must be a string')
        this.options.subscriptions.ack(id, params.cursor)
        return { result: {} }
      }
      case 'hub.events.unsubscribe': {
        this.exactKeys(params, ['subscription_id'])
        const id = this.ownSubscription(conn, params.subscription_id)
        this.options.subscriptions.unsubscribe(id)
        conn.subs.delete(id)
        return { result: {} }
      }
      case 'hub.history': return this.history(conn, params).then(result => ({ result }))
      case 'hub.usage': return this.usage(conn, params).then(result => ({ result }))
      case 'hub.command': return this.command(conn, params)
      case 'hub.command.status': {
        if (!this.options.router) throw new HubProtocolError('unsupported', 'commands are not available on this Hub')
        return { result: { ...this.options.router.status(conn.context, params) } }
      }
      case 'hub.presence.update': return this.updatePresence(conn, params)
      case 'agents.list': return this.agentsList(conn, params).then(result => ({ result }))
      case 'agents.inspect': return this.agentsInspect(conn, params).then(result => ({ result }))
      case 'hub.task.options': return this.taskOptions(conn, params).then(result => ({ result }))
      case 'hub.workspace.diff': return this.workspaceDiff(conn, params).then(result => ({ result }))
      default:
        throw new HubProtocolError('unsupported', `${frame.method} is not available on this endpoint`)
    }
  }

  private exactKeys(params: Readonly<Record<string, unknown>>, allowed: readonly string[]): void {
    for (const key of Object.keys(params)) {
      if (!allowed.includes(key)) throw new HubProtocolError('invalid_request', `unknown parameter ${JSON.stringify(key.slice(0, 40))}`)
    }
  }

  private ownSubscription(conn: Conn, value: unknown): string {
    const id = readId(value, 'subscription_id')
    if (!conn.subs.has(id)) throw new HubProtocolError('not_found', 'subscription not found')
    return id
  }

  // ------------------------------------------------------------- methods

  private hello(conn: Conn): Record<string, unknown> {
    const principal = conn.context.principal
    const scopes = [...effectiveScopes(principal, this.grants(conn), HUB_TARGET, this.clock())].sort()
    return {
      protocol_version: HUB_PROTOCOL_VERSION,
      hub_id: this.options.hubId,
      stream_id: this.options.store.streamId,
      principal: {
        kind: principal.kind,
        id: principal.id,
        display_name: principal.displayName,
        ...(principal.kind === 'user' ? { device_id: principal.deviceId, hub_owner: principal.hubOwner } : {}),
      },
      hub_scopes: scopes,
      limits: { max_frame_bytes: HUB_LIMITS.maxFrameBytes, normal_frame_bytes: HUB_LIMITS.normalFrameBytes, max_batch_events: HUB_LIMITS.maxBatchEvents },
      presence_ttl_ms: this.presenceTtlMs,
      server_time: new Date(this.clock()).toISOString(),
    }
  }

  /** Workspace ids the caller may see, with whether access is workspace-wide or limited to named sessions. */
  private visibleWorkspaces(conn: Conn): { id: string; label: string; broad: boolean; sessionIds: string[] }[] {
    const grants = this.grants(conn)
    const principal = conn.context.principal
    const now = this.clock()
    const rows: { id: string; label: string; broad: boolean; sessionIds: string[] }[] = []
    for (const workspace of this.options.workspaces.list()) {
      const broad = canSeeWorkspace(principal, grants, workspace.id, now)
      const sessionIds = broad ? [] : grantedSessionIds(principal, grants, workspace.id, now)
      if (broad || sessionIds.length > 0) rows.push({ id: workspace.id, label: workspace.label, broad, sessionIds })
    }
    return rows
  }

  private listWorkspaces(conn: Conn): Record<string, unknown> {
    const grants = this.grants(conn)
    const now = this.clock()
    const workspaces = this.visibleWorkspaces(conn).map(row => {
      const health = this.options.workspaces.health(row.id)
      return {
        id: row.id,
        label: row.label,
        health: health?.state ?? 'offline',
        degraded: health?.degraded ?? false,
        read_only: health?.state === 'online' && this.options.workspaces.readOnly?.(row.id) === true,
        access: row.broad ? 'workspace' : 'sessions',
        ...(row.broad
          ? { scopes: [...effectiveScopes(conn.context.principal, grants, { workspaceId: row.id }, now)].sort() }
          : { session_ids: row.sessionIds }),
      }
    })
    return { workspaces }
  }

  private snapshot(conn: Conn, params: Readonly<Record<string, unknown>>): Record<string, unknown> {
    this.exactKeys(params, ['workspace_ids', 'limit'])
    const requested = readIdList(params.workspace_ids, 'workspace_ids')
    let limit = 100
    if (params.limit !== undefined) {
      if (typeof params.limit !== 'number' || !Number.isInteger(params.limit) || params.limit < 1 || params.limit > 200) {
        throw new HubProtocolError('invalid_request', 'limit must be an integer from 1 to 200')
      }
      limit = params.limit
    }
    const visible = this.visibleWorkspaces(conn).filter(row => requested.length === 0 || requested.includes(row.id))
    if (requested.length > 0 && visible.length === 0) throw new HubProtocolError('forbidden', 'no readable workspaces in the request')
    // Pending cards of tasks that need a person, looked up once per snapshot (redacted per recipient).
    const pendingCache = new Map<string, PendingFrame[]>()
    const pendingOf = (workspaceId: string, sessionId: string): PendingFrame[] => {
      const key = `${workspaceId}\0${sessionId}`
      let frames = pendingCache.get(key)
      if (frames === undefined) {
        try { frames = this.pendingFor(conn, workspaceId, sessionId, SNAPSHOT_PENDING_BYTES, SNAPSHOT_PENDING_FRAMES).frames } catch (error) {
          if (!(error instanceof HubEventStoreError)) throw error
          this.options.onError?.(error, 'pending interactions')
          frames = []
        }
        pendingCache.set(key, frames)
      }
      return frames
    }
    const build = (cap: number, includePending = true): { workspaces: unknown[]; truncated: boolean } => {
      let truncated = false
      const workspaces = visible.map(row => {
        const projection = this.options.workspaces.projection(row.id)
        const all = Object.values(projection?.sessions ?? {})
          .filter(session => row.broad || row.sessionIds.includes(session.id))
          .sort((a, b) => Date.parse(b.updated_at) - Date.parse(a.updated_at))
        if (all.length > cap) truncated = true
        const health = this.options.workspaces.health(row.id)
        const sessions = all.slice(0, cap).map(session => {
          if (session.status !== 'needs_you' && session.pending_interaction_count === 0) return session
          if (!includePending) {
            truncated = true
            return session
          }
          const frames = pendingOf(row.id, session.id)
          return frames.length === 0 ? session : { ...session, pending_interactions: frames }
        })
        return { id: row.id, label: row.label, health: health?.state ?? 'offline', degraded: health?.degraded ?? false, sessions }
      })
      return { workspaces, truncated }
    }
    let cap = limit
    let built = build(cap)
    // Keep the snapshot inside one normal frame by shrinking the per-workspace session cap.
    while (utf8ByteLength(JSON.stringify(built)) > HUB_LIMITS.normalFrameBytes && cap > 1) {
      cap = Math.max(1, Math.floor(cap / 2))
      built = build(cap)
    }
    if (utf8ByteLength(JSON.stringify(built)) > HUB_LIMITS.normalFrameBytes) {
      built = build(1, false)
    }
    if (utf8ByteLength(JSON.stringify(built)) > HUB_LIMITS.normalFrameBytes) {
      cap = 0
      built = build(0, false)
    }
    return { workspaces: built.workspaces, truncated: built.truncated || cap < limit, generated_at: new Date(this.clock()).toISOString(), watermark: encodeCursor({ streamId: this.options.store.streamId, sequence: this.options.store.watermark(), scopeKey: 'snapshot' }) }
  }

  private parseScope(params: Readonly<Record<string, unknown>>): CursorScope {
    const workspaceIds = readIdList(params.workspace_ids, 'workspace_ids', { required: true })
    if (workspaceIds.length === 0) throw new HubProtocolError('invalid_request', 'at least one workspace is required')
    const sessionIds = params.session_ids === undefined ? undefined : readIdList(params.session_ids, 'session_ids')
    return { workspaceIds, ...(sessionIds === undefined ? {} : { sessionIds }) }
  }

  private assertReadable(conn: Conn, scope: CursorScope): void {
    const grants = this.grants(conn)
    const principal = conn.context.principal
    const now = this.clock()
    for (const workspaceId of scope.workspaceIds) {
      const broad = canSeeWorkspace(principal, grants, workspaceId, now) && hasScope(principal, grants, { workspaceId }, 'session.read', now)
      if (broad) continue
      const allowed = grantedSessionIds(principal, grants, workspaceId, now)
      if (allowed.length === 0 || (scope.sessionIds !== undefined && !scope.sessionIds.some(id => allowed.includes(id)))) {
        throw new HubProtocolError('forbidden', 'no readable sessions in the requested workspaces')
      }
    }
  }

  private subscribe(conn: Conn, params: Readonly<Record<string, unknown>>): Record<string, unknown> {
    this.exactKeys(params, ['workspace_ids', 'session_ids', 'after_cursor'])
    const scope = this.parseScope(params)
    if (params.after_cursor !== undefined && typeof params.after_cursor !== 'string') throw new HubProtocolError('invalid_request', 'after_cursor must be a string')
    if (conn.subs.size >= MAX_SUBSCRIPTIONS_PER_CONNECTION) throw new HubProtocolError('rate_limited', `at most ${MAX_SUBSCRIPTIONS_PER_CONNECTION} subscriptions per connection`)
    const sink: SubscriptionSink = {
      // Redaction never grows a frame, so the subscription's byte accounting stays an upper bound.
      send: frame => { this.sendFrame(conn, this.redactFrame(conn, frame)) },
      close: (code, reason) => { try { conn.ws?.close(code, reason) } catch (error) { this.options.onError?.(error, 'close subscription') } },
    }
    const result = this.options.subscriptions.subscribe(conn.context.principal, this.grants(conn), {
      workspaceIds: scope.workspaceIds,
      ...(scope.sessionIds === undefined ? {} : { sessionIds: scope.sessionIds }),
      ...(params.after_cursor === undefined ? {} : { afterCursor: params.after_cursor }),
    }, sink)
    conn.subs.set(result.subscriptionId, scope)
    return { subscription_id: result.subscriptionId, watermark: result.watermark, oldest_cursor: result.oldest, reset_required: result.resetRequired }
  }

  private readEvents(conn: Conn, params: Readonly<Record<string, unknown>>): Record<string, unknown> {
    this.exactKeys(params, ['workspace_ids', 'session_ids', 'after_cursor', 'limit'])
    const scope = this.parseScope(params)
    this.assertReadable(conn, scope)
    if (params.after_cursor !== undefined && typeof params.after_cursor !== 'string') throw new HubProtocolError('invalid_request', 'after_cursor must be a string')
    let limit = 100
    if (params.limit !== undefined) {
      if (typeof params.limit !== 'number' || !Number.isInteger(params.limit) || params.limit < 1 || params.limit > HUB_LIMITS.maxBatchEvents) {
        throw new HubProtocolError('invalid_request', `limit must be an integer from 1 to ${HUB_LIMITS.maxBatchEvents}`)
      }
      limit = params.limit
    }
    const store = this.options.store
    const scopeKey = cursorScopeKey(scope)
    const cursor = (sequence: number): string => encodeCursor({ streamId: store.streamId, sequence, scopeKey })
    const resolved = resolveClientCursor(params.after_cursor, { streamId: store.streamId, scopeKey })
    const watermark = store.watermark()
    if (resolved.kind === 'stream_replaced') {
      return { events: [], through_cursor: cursor(watermark), has_more: false, gap: 'stream_replaced', watermark: cursor(watermark) }
    }
    const after = resolved.kind === 'after' ? resolved.sequence : Math.max(0, store.oldestSequence() - 1)
    if (after > watermark) throw new HubProtocolError('invalid_request', 'cursor is ahead of this Hub stream')
    const page = store.read(after, scope, limit, HUB_LIMITS.normalFrameBytes - 1024)
    if (page.gap) {
      return { events: [], through_cursor: cursor(watermark), has_more: false, gap: 'retention', oldest_cursor: cursor(page.oldestSequence - 1), watermark: cursor(watermark) }
    }
    const grants = this.grants(conn)
    const now = this.clock()
    const events = page.events.filter(event => hasScope(conn.context.principal, grants, {
      workspaceId: event.workspace_id, ...(event.session_id === undefined ? {} : { sessionId: event.session_id }),
    }, 'session.read', now))
    return { events: redactEventsFor(events, this.visibility(conn)), through_cursor: cursor(page.throughSequence), has_more: page.hasMore, watermark: cursor(page.watermark) }
  }

  // ------------------------------------------------- interaction visibility

  /** What this connection may see of a pending question or permission request, per task. */
  private visibility(conn: Conn): (target: AccessTarget) => HubInteractionVisibility {
    const grants = this.grants(conn)
    const now = this.clock()
    return target => hubInteractionVisibility(conn.context.principal, grants, target, now)
  }

  private redactFrame(conn: Conn, frame: HubEventFrame): HubEventFrame {
    if (frame.type !== 'hub.event_batch' || !Array.isArray(frame.payload.events)) return frame
    const events = frame.payload.events as readonly HubEvent[]
    if (!events.some(event => isInteractionRequestEvent(event.type, event.payload))) return frame
    return hubEvent('hub.event_batch', { ...frame.payload, events: redactEventsFor(events, this.visibility(conn)) })
  }

  /**
   * The cards a task waits on, as this connection may see them, newest kept within the budget.
   * `complete` is false when older cards may exist that the journal could not show.
   */
  private pendingFor(conn: Conn, workspaceId: string, sessionId: string, maxBytes: number, maxFrames: number): { readonly frames: PendingFrame[]; readonly complete: boolean } {
    const found = this.pending.frames(workspaceId, sessionId)
    const visibility = hubInteractionVisibility(conn.context.principal, this.grants(conn), { workspaceId, sessionId }, this.clock())
    const shown = found.frames.map(frame => ({ type: frame.type, payload: interactionPayloadFor(frame.type, frame.payload, visibility) }))
    const kept = fitPendingFrames(shown.slice(-maxFrames), maxBytes)
    return { frames: kept, complete: found.complete && kept.length === shown.length }
  }

  // ------------------------------------------------------------- agents

  /** The session's subagents from the daemon's live session list (one summary-only call). */
  private async agentRows(workspaceId: string, sessionId: string): Promise<{ readonly key: string; readonly rows: Record<string, unknown>[] }> {
    if (!this.options.workspaces.list().some(row => row.id === workspaceId)) throw new HubProtocolError('not_found', 'unknown workspace')
    const listed = await this.options.backend.call(workspaceId, 'session.active_list', {})
    if (listed.state !== 'accepted') throw new HubProtocolError('unavailable', 'workspace is not available; try again when it is online')
    const sessions = Array.isArray(listed.result.sessions) ? listed.result.sessions : []
    const session = sessions.find(row => isRecord(row) && row.id === sessionId)
    if (!isRecord(session) || typeof session.key !== 'string' || session.key === '') throw new HubProtocolError('not_found', 'the session is not active in this workspace')
    const snapshots = Array.isArray(session.subagent_snapshots) ? session.subagent_snapshots : []
    const rows = snapshots.flatMap(value => {
      const row = isRecord(value) ? agentRowFromSnapshot(value) : undefined
      return row === undefined ? [] : [row]
    })
    return { key: session.key, rows }
  }

  private async agentsList(conn: Conn, params: Readonly<Record<string, unknown>>): Promise<Record<string, unknown>> {
    this.exactKeys(params, ['workspace_id', 'session_id'])
    const workspaceId = readId(params.workspace_id, 'workspace_id')
    const sessionId = readId(params.session_id, 'session_id')
    this.require(conn, { workspaceId, sessionId }, 'session.read')
    const { rows } = await this.agentRows(workspaceId, sessionId)
    // Newest rows survive when a very large team does not fit one frame.
    let agents = rows
    while (agents.length > 1 && utf8ByteLength(JSON.stringify({ agents })) > HUB_LIMITS.normalFrameBytes) agents = agents.slice(Math.ceil(agents.length / 2))
    return { agents, ...(agents.length < rows.length ? { truncated: true } : {}) }
  }

  private async agentsInspect(conn: Conn, params: Readonly<Record<string, unknown>>): Promise<Record<string, unknown>> {
    this.exactKeys(params, ['workspace_id', 'session_id', 'agent_id', 'limit'])
    const workspaceId = readId(params.workspace_id, 'workspace_id')
    const sessionId = readId(params.session_id, 'session_id')
    const agentId = readId(params.agent_id, 'agent_id')
    let limit = 60
    if (params.limit !== undefined) {
      if (typeof params.limit !== 'number' || !Number.isInteger(params.limit) || params.limit < 1 || params.limit > 200) {
        throw new HubProtocolError('invalid_request', 'limit must be an integer from 1 to 200')
      }
      limit = params.limit
    }
    this.require(conn, { workspaceId, sessionId }, 'session.read')
    const { key, rows } = await this.agentRows(workspaceId, sessionId)
    const agent = rows.find(row => row.id === agentId)
    if (agent === undefined) throw new HubProtocolError('not_found', 'no such agent in this task')

    // The agent's steps from the Hub journal (its subagent_events), bounded window and pages.
    const store = this.options.store
    const windowStart = Math.max(0, store.watermark() - AGENT_SCAN_EVENTS)
    let after = Math.max(windowStart, store.oldestSequence() - 1)
    let scanComplete = windowStart <= store.oldestSequence() - 1
    const matching: { readonly type: string; readonly payload: Readonly<Record<string, unknown>> }[] = []
    for (let page = 0; ; page += 1) {
      if (page >= AGENT_SCAN_PAGES) { scanComplete = false; break }
      const read = store.read(after, { workspaceIds: [workspaceId], sessionIds: [sessionId] }, HUB_LIMITS.maxBatchEvents, HUB_LIMITS.normalFrameBytes)
      if (read.gap) { scanComplete = false; break }
      for (const event of read.events) if (event.type === 'subagent_event' && event.payload.agent_id === agentId) matching.push(event)
      after = read.throughSequence
      if (!read.hasMore) break
    }
    const steps = agentStepsFromEvents(matching, agentId)

    // The daemon keeps the agent's task and final output even when the journal no longer does.
    const inspected = await this.options.backend.call(workspaceId, 'subagent.inspect', { session_key: key, task: agentId })
    if (inspected.state === 'accepted' && inspected.result.ok === true && isRecord(inspected.result.agent)) {
      const prompt = stringField(inspected.result.agent.prompt)
      const output = stringField(inspected.result.agent.output)
      if (prompt !== undefined) steps.unshift({ kind: 'notice', text: `Task: ${clipText(prompt, 2000)}` })
      const status = typeof agent.status === 'string' ? agent.status : ''
      const finished = status !== 'running' && status !== 'queued'
      const last = steps.filter(step => step.kind === 'text').at(-1)
      if (finished && output !== undefined && !(last?.text !== undefined && output.trim().endsWith(last.text.trim().slice(-200)))) {
        steps.push({ kind: 'text', text: clipText(output, AGENT_OUTPUT_CHARS) })
      }
    }

    let shown = steps.slice(-limit)
    const build = (): Record<string, unknown> => ({ agent, steps: shown, truncated: !scanComplete || shown.length < steps.length })
    // Shrink, never send an oversized frame: drop the oldest steps first.
    while (shown.length > 1 && utf8ByteLength(JSON.stringify(build())) > HUB_LIMITS.normalFrameBytes) shown = shown.slice(Math.ceil(shown.length / 2))
    return build()
  }

  private async history(conn: Conn, params: Readonly<Record<string, unknown>>): Promise<Record<string, unknown>> {
    this.exactKeys(params, ['workspace_id', 'session_id', 'before', 'limit'])
    const workspaceId = readId(params.workspace_id, 'workspace_id')
    const sessionId = readId(params.session_id, 'session_id')
    this.require(conn, { workspaceId, sessionId }, 'session.read')
    if (!this.options.workspaces.list().some(row => row.id === workspaceId)) throw new HubProtocolError('not_found', 'unknown workspace')
    let limit = 10
    if (params.limit !== undefined) {
      if (typeof params.limit !== 'number' || !Number.isInteger(params.limit) || params.limit < 1 || params.limit > 40) {
        throw new HubProtocolError('invalid_request', 'limit must be an integer from 1 to 40')
      }
      limit = params.limit
    }
    const before = params.before
    if (before !== undefined && !(typeof before === 'number' && Number.isFinite(before)) && !(typeof before === 'string' && before.length > 0 && before.length <= HUB_LIMITS.maxIdLength)) {
      throw new HubProtocolError('invalid_request', 'before must be a short string or number')
    }
    const key = await resolveSessionKey(this.options.backend, workspaceId, sessionId)
    if (key === undefined) throw new HubProtocolError('not_found', 'the session is not active in this workspace')
    // The latest page carries the cards the task waits on, so a task that needs a person always
    // opens with something to tap (redacted per recipient like the live events).
    let pending: { readonly frames: PendingFrame[]; readonly complete: boolean } | undefined
    if (before === undefined) {
      try { pending = this.pendingFor(conn, workspaceId, sessionId, HISTORY_PENDING_BYTES, 20) } catch (error) {
        if (!(error instanceof HubEventStoreError)) throw error
        this.options.onError?.(error, 'pending interactions')
      }
    }
    // Shrink the page rather than ever sending an oversized frame. When the
    // page carries inline image data URLs, allow up to the image history frame
    // budget (comfortably below maxFrameBytes) so screenshots remain visible on
    // mobile, and compact only oldest/largest inline images if a single action
    // still exceeds the ceiling.
    const IMAGE_HISTORY_FRAME_BYTES = HUB_LIMITS.maxFrameBytes - 256 * 1024
    for (;;) {
      const outcome = await this.options.backend.call(workspaceId, 'session.history', { session_key: key, history_limit: limit, ...(before === undefined ? {} : { before }) })
      if (outcome.state !== 'accepted') throw new HubProtocolError('unavailable', outcome.error.message)
      const acp = isRecord(outcome.result.acp) ? outcome.result.acp : undefined
      const result = {
        history: outcome.result.history ?? null, session_id: sessionId,
        ...(acp === undefined ? {} : { acp }),
        ...(pending === undefined ? {} : { pending_interactions: pending.frames, pending_complete: pending.complete }),
      }
      const bytes = utf8ByteLength(JSON.stringify(result))
      if (bytes <= HUB_LIMITS.normalFrameBytes) return result
      const hasInlineImages = historyHasInlineImages(result.history)
      if (hasInlineImages && bytes <= IMAGE_HISTORY_FRAME_BYTES) return result
      if (hasInlineImages) {
        // Prefer compacting oldest inline image data URLs first so recent text/tool
        // history stays intact instead of shrinking the page down to 1 action.
        const compacted = { ...result, history: compactHistoryImagesForBudget(result.history, IMAGE_HISTORY_FRAME_BYTES) }
        if (utf8ByteLength(JSON.stringify(compacted)) <= IMAGE_HISTORY_FRAME_BYTES) return compacted
      }
      if (limit === 1) {
        throw new HubProtocolError('frame_too_large', 'a single history page exceeds the Hub frame budget')
      }
      limit = Math.max(1, Math.floor(limit / 2))
    }
  }

  private async taskOptions(conn: Conn, params: Readonly<Record<string, unknown>>): Promise<Record<string, unknown>> {
    this.exactKeys(params, ['workspace_id', 'session_id'])
    const workspaceId = readId(params.workspace_id, 'workspace_id')
    const sessionId = readId(params.session_id, 'session_id')
    this.require(conn, { workspaceId, sessionId }, 'session.read')
    if (!this.options.workspaces.list().some(row => row.id === workspaceId)) throw new HubProtocolError('not_found', 'unknown workspace')
    const key = await resolveSessionKey(this.options.backend, workspaceId, sessionId)
    if (key === undefined) throw new HubProtocolError('not_found', 'the session is not active in this workspace')
    const statusRes = await this.options.backend.call(workspaceId, 'session.status', { session_key: key, history_limit: 0 })
    if (statusRes.state !== 'accepted') throw new HubProtocolError('unavailable', statusRes.error.message)
    const session = isRecord(statusRes.result.session) ? statusRes.result.session : {}
    const liveAcp = isRecord(session.acp_binding) ? session.acp_binding : undefined
    const savedAcp = !liveAcp && isRecord(session.saved_acp_binding) ? session.saved_acp_binding : undefined
    const acpBinding = liveAcp ?? savedAcp
    const isExternalAcp = acpBinding !== undefined
      && typeof acpBinding.agent_id === 'string'
      && acpBinding.agent_id !== ''
      && acpBinding.agent_id !== 'xerxes'
      && acpBinding.transport !== 'native'
    const goalText = typeof session.goal === 'string'
      ? session.goal
      : isRecord(session.goal) && typeof session.goal.objective === 'string'
        ? session.goal.objective
        : undefined
    const titleText = typeof session.title === 'string' && session.title ? session.title : undefined

    if (isExternalAcp && acpBinding) {
      const agentId = String(acpBinding.agent_id)
      const name = typeof acpBinding.name === 'string' && acpBinding.name ? acpBinding.name : agentId
      const connected = acpBinding.connected === true
      const rawModels = Array.isArray(acpBinding.models) ? acpBinding.models : []
      const models = rawModels.flatMap(entry => {
        if (!isRecord(entry) || typeof entry.id !== 'string' || !entry.id) return []
        const label = typeof entry.name === 'string' && entry.name ? entry.name : entry.id
        return [{ profile: agentId, model: entry.id, label }]
      }).slice(0, 200)
      const rawEfforts = Array.isArray(acpBinding.thought_levels) ? acpBinding.thought_levels : []
      const efforts = rawEfforts.flatMap(entry => {
        if (!isRecord(entry) || typeof entry.id !== 'string' || !entry.id) return []
        const label = typeof entry.name === 'string' && entry.name ? entry.name : entry.id
        const desc = typeof entry.description === 'string' && entry.description ? entry.description : undefined
        return [{ effort: entry.id, label, ...(desc === undefined ? {} : { description: desc }) }]
      }).slice(0, 40)
      const rawModes = Array.isArray(acpBinding.modes) ? acpBinding.modes : []
      const modes = rawModes.flatMap(entry => {
        if (!isRecord(entry) || typeof entry.id !== 'string' || !entry.id) return []
        const label = typeof entry.name === 'string' && entry.name ? entry.name : entry.id
        const desc = typeof entry.description === 'string' && entry.description ? entry.description : undefined
        return [{ id: entry.id, label, ...(desc === undefined ? {} : { description: desc }) }]
      }).slice(0, 40)
      const currentModel = typeof acpBinding.current_model === 'string' && acpBinding.current_model
        ? acpBinding.current_model
        : typeof session.model === 'string' && session.model
          ? session.model
          : undefined
      const currentEffort = typeof acpBinding.thought_level === 'string' && acpBinding.thought_level ? acpBinding.thought_level : undefined
      const currentMode = typeof acpBinding.current_mode === 'string' && acpBinding.current_mode ? acpBinding.current_mode : undefined
      return {
        models,
        efforts,
        modes,
        ...(efforts.length === 0 ? { effort_note: `${name} does not expose selectable reasoning levels for this model.` } : {}),
        effective: {
          ...(currentModel === undefined ? {} : { model: currentModel }),
          ...(currentEffort === undefined ? {} : { effort: currentEffort }),
          ...(currentMode === undefined ? {} : { mode: currentMode, plan_mode: currentMode.toLowerCase() === 'plan' }),
          ...(goalText === undefined ? {} : { goal: goalText }),
          ...(titleText === undefined ? {} : { title: titleText }),
        },
        acp: {
          agent_id: agentId,
          name,
          connected,
          ...(currentModel === undefined ? {} : { current_model: currentModel }),
          ...(currentMode === undefined ? {} : { current_mode: currentMode }),
          ...(currentEffort === undefined ? {} : { thought_level: currentEffort }),
        },
      }
    }

    const profileName = typeof session.profile_name === 'string' && session.profile_name ? session.profile_name : undefined
    const [reasoningRes, modelsRes] = await Promise.all([
      this.options.backend.call(workspaceId, 'reasoning_levels', { session_key: key }).catch(() => ({ state: 'rejected' as const, error: { code: 'unavailable', message: 'unavailable' } })),
      this.options.backend.call(workspaceId, 'fetch_models', { session_key: key, ...(profileName ? { profile_name: profileName } : {}) }).catch(() => ({ state: 'rejected' as const, error: { code: 'unavailable', message: 'unavailable' } })),
    ])

    const resolvedProfile = (modelsRes.state === 'accepted' && typeof modelsRes.result.profile === 'string' && modelsRes.result.profile)
      ? modelsRes.result.profile
      : (profileName ?? 'default')
    const catalogLabels = new Map<string, string>()
    if (modelsRes.state === 'accepted' && Array.isArray(modelsRes.result.catalog)) {
      for (const item of modelsRes.result.catalog) {
        if (!isRecord(item)) continue
        const id = typeof item.id === 'string' ? item.id : typeof item.model === 'string' ? item.model : undefined
        const label = typeof item.display_name === 'string' ? item.display_name : typeof item.label === 'string' ? item.label : undefined
        if (id && label) catalogLabels.set(id, label)
      }
    }
    const seenModels = new Set<string>()
    const models: Array<{ readonly profile: string; readonly model: string; readonly label: string }> = []
    const pushModel = (id: string): void => {
      if (!id || seenModels.has(id) || models.length >= 200) return
      seenModels.add(id)
      models.push({ profile: resolvedProfile, model: id, label: catalogLabels.get(id) ?? id })
    }
    if (modelsRes.state === 'accepted' && Array.isArray(modelsRes.result.models)) {
      for (const entry of modelsRes.result.models) {
        if (typeof entry === 'string') pushModel(entry)
        else if (isRecord(entry) && typeof entry.id === 'string') pushModel(entry.id)
      }
    }
    const currentModel = typeof session.model === 'string' && session.model ? session.model : undefined
    if (currentModel) pushModel(currentModel)

    const efforts: Array<{ readonly effort: string; readonly label: string; readonly description?: string }> = []
    let effortNote: string | undefined
    let currentEffort = typeof session.reasoning_effort === 'string' && session.reasoning_effort ? session.reasoning_effort : undefined
    if (reasoningRes.state === 'accepted') {
      if (typeof reasoningRes.result.current === 'string' && reasoningRes.result.current) currentEffort = reasoningRes.result.current
      if (typeof reasoningRes.result.note === 'string' && reasoningRes.result.note) effortNote = reasoningRes.result.note
      if (Array.isArray(reasoningRes.result.levels)) {
        for (const item of reasoningRes.result.levels) {
          if (typeof item === 'string' && item) {
            efforts.push({ effort: item, label: item })
          } else if (isRecord(item) && typeof item.effort === 'string' && item.effort) {
            const label = typeof item.label === 'string' && item.label ? item.label : item.effort
            const desc = typeof item.description === 'string' && item.description ? item.description : undefined
            efforts.push({ effort: item.effort, label, ...(desc === undefined ? {} : { description: desc }) })
          }
        }
      }
    }

    const planMode = session.plan_mode === true
    const currentMode = planMode ? 'plan' : (typeof session.mode === 'string' && session.mode ? session.mode : 'code')
    const modes = [
      { id: 'code', label: 'Code', description: 'Run tools and edit files' },
      { id: 'plan', label: 'Plan', description: 'Inspect and plan before editing' },
    ]
    return {
      models,
      efforts,
      modes,
      ...(effortNote === undefined ? {} : { effort_note: effortNote }),
      effective: {
        ...(currentModel === undefined ? {} : { model: currentModel }),
        ...(currentEffort === undefined ? {} : { effort: currentEffort }),
        mode: currentMode,
        plan_mode: planMode,
        ...(goalText === undefined ? {} : { goal: goalText }),
        ...(titleText === undefined ? {} : { title: titleText }),
      },
    }
  }

  private async workspaceDiff(conn: Conn, params: Readonly<Record<string, unknown>>): Promise<Record<string, unknown>> {
    this.exactKeys(params, ['workspace_id', 'session_id', 'path'])
    const workspaceId = readId(params.workspace_id, 'workspace_id')
    const sessionId = readId(params.session_id, 'session_id')
    let filePath: string | undefined
    if (params.path !== undefined) {
      if (typeof params.path !== 'string' || params.path.length === 0 || params.path.length > 512 || /[\0\r\n]/.test(params.path)) {
        throw new HubProtocolError('invalid_request', 'path must be a short workspace-relative file path')
      }
      filePath = params.path
    }
    this.require(conn, { workspaceId, sessionId }, 'session.read')
    if (!this.options.workspaces.list().some(row => row.id === workspaceId)) throw new HubProtocolError('not_found', 'unknown workspace')
    const key = await resolveSessionKey(this.options.backend, workspaceId, sessionId)
    if (key === undefined) throw new HubProtocolError('not_found', 'the session is not active in this workspace')
    const outcome = await this.options.backend.call(workspaceId, 'workspace.diff', {
      session_key: key,
      untracked_limit: 50,
      ...(filePath === undefined ? {} : { path: filePath }),
    })
    if (outcome.state !== 'accepted') throw new HubProtocolError('unavailable', outcome.error.message)
    const kind = outcome.result.kind
    if (kind === 'clean') return { kind: 'clean' }
    if (kind === 'error') {
      return { kind: 'error', message: typeof outcome.result.message === 'string' ? outcome.result.message : 'Could not collect git diff.' }
    }
    const rawDiff = isRecord(outcome.result.diff) ? outcome.result.diff : {}
    const allLines = Array.isArray(rawDiff.lines) ? rawDiff.lines : []
    const untracked = Array.isArray(rawDiff.untracked)
      ? rawDiff.untracked.filter((item): item is string => typeof item === 'string').slice(0, 50)
      : []
    const base = {
      files: typeof rawDiff.files === 'number' ? rawDiff.files : 0,
      insertions: typeof rawDiff.insertions === 'number' ? rawDiff.insertions : 0,
      deletions: typeof rawDiff.deletions === 'number' ? rawDiff.deletions : 0,
      untracked,
      untracked_truncated: rawDiff.untrackedTruncated === true,
    }
    const budget = HUB_LIMITS.normalFrameBytes - 4096
    let kept = allLines
    let truncated = rawDiff.truncated === true
    let payload: Record<string, unknown> = { kind: 'ok', diff: { ...base, lines: kept, truncated } }
    while (kept.length > 0 && utf8ByteLength(JSON.stringify(payload)) > budget) {
      kept = kept.slice(0, Math.floor(kept.length / 2))
      truncated = true
      payload = { kind: 'ok', diff: { ...base, lines: kept, truncated } }
    }
    return payload
  }

  private async usage(conn: Conn, params: Readonly<Record<string, unknown>>): Promise<Record<string, unknown>> {
    this.exactKeys(params, ['workspace_ids'])
    const requested = readIdList(params.workspace_ids, 'workspace_ids')
    const known = this.options.workspaces.list().map(row => row.id)
    const candidates = requested.length === 0 ? known : requested.filter(id => known.includes(id))
    const allowed = candidates.filter(id => this.access(conn, { workspaceId: id }, 'usage.read'))
    if (requested.length > 0 && allowed.length === 0) throw new HubProtocolError('forbidden', 'not permitted: usage.read is required')
    // Workspaces served by one daemon share one usage ledger: ask each runtime once.
    const groups = new Map<string, string[]>()
    for (const id of allowed) {
      const runtime = this.options.workspaces.health(id)?.runtimeId ?? `workspace:${id}`
      groups.set(runtime, [...(groups.get(runtime) ?? []), id])
    }
    const unavailable: string[] = []
    const rows: Record<string, unknown>[] = []
    const merged = new Map<string, { model: string; profile?: string; calls: number; input_tokens: number; output_tokens: number; cost_usd?: number; cost_basis?: string }>()
    await Promise.all([...groups.entries()].map(async ([runtime, ids]) => {
      const first = ids[0]!
      const sessionKey = await this.anySessionKey(first)
      const outcome = await this.options.backend.call(first, 'usage.report', { session_key: sessionKey })
      if (outcome.state !== 'accepted') { unavailable.push(...ids); return }
      const models = Array.isArray(outcome.result.models) ? outcome.result.models : []
      for (const model of models) {
        if (!isRecord(model) || typeof model.model !== 'string') continue
        const basis = model.cost_basis === 'subscription' ? 'subscription' : undefined
        const profile = typeof model.profile === 'string' ? model.profile : undefined
        const key = JSON.stringify([model.model, profile ?? null, basis ?? null])
        const previous = merged.get(key) ?? { model: model.model, ...(profile === undefined ? {} : { profile }), calls: 0, input_tokens: 0, output_tokens: 0, ...(basis === undefined ? {} : { cost_basis: basis }) }
        const number = (value: unknown): number => (typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : 0)
        previous.calls += number(model.calls)
        previous.input_tokens += number(model.input_tokens)
        previous.output_tokens += number(model.output_tokens)
        if (typeof model.cost_usd === 'number' && Number.isFinite(model.cost_usd) && model.cost_usd >= 0) previous.cost_usd = (previous.cost_usd ?? 0) + model.cost_usd
        merged.set(key, previous)
        rows.push({ id: `${runtime}\0${key}`, input_tokens: number(model.input_tokens), output_tokens: number(model.output_tokens), ...(typeof model.cost_usd === 'number' ? { cost_usd: model.cost_usd } : {}), ...(basis === undefined ? {} : { cost_basis: basis }) })
      }
    }))
    // Plan-paid cost stays separate from billable cost; aggregateUsage never mixes them.
    const totals = aggregateUsage(rows)
    return { totals, by_model: [...merged.values()].sort((a, b) => b.input_tokens + b.output_tokens - (a.input_tokens + a.output_tokens)), runtimes: groups.size, unavailable_workspaces: unavailable.sort() }
  }

  private async anySessionKey(workspaceId: string): Promise<string> {
    const listed = await this.options.backend.call(workspaceId, 'session.active_list', {})
    if (listed.state === 'accepted' && Array.isArray(listed.result.sessions)) {
      for (const row of listed.result.sessions) if (isRecord(row) && typeof row.key === 'string' && row.key) return row.key
    }
    return 'hub:usage'
  }

  private command(conn: Conn, params: Readonly<Record<string, unknown>>): Promise<Handled> {
    const router = this.options.router
    if (!router) throw new HubProtocolError('unsupported', 'commands are not available on this Hub')
    return router.execute(conn.context, params).then(result => ({
      result: { ...result },
      after: () => this.emitCommandResult(conn, params, result),
    }))
  }

  private emitCommandResult(conn: Conn, params: Readonly<Record<string, unknown>>, result: HubCommandResult): void {
    const frame = hubEvent('hub.command_result', {
      ...(typeof params.workspace_id === 'string' ? { workspace_id: params.workspace_id } : {}),
      ...(typeof params.session_id === 'string' ? { session_id: params.session_id } : {}),
      ...result,
    })
    for (const other of this.conns) if (other.context.principal.id === conn.context.principal.id) this.sendFrame(other, frame)
  }

  // ------------------------------------------------------------ presence

  private updatePresence(conn: Conn, params: Readonly<Record<string, unknown>>): Handled {
    // Unknown keys are refused, not dropped, so a client can never believe a draft was shared.
    this.exactKeys(params, ['workspace_id', 'session_id', 'state'])
    const workspaceId = readId(params.workspace_id, 'workspace_id')
    const sessionId = readId(params.session_id, 'session_id')
    const state = params.state === undefined ? 'viewing' : params.state
    if (typeof state !== 'string' || !(PRESENCE_STATES as readonly string[]).includes(state)) {
      throw new HubProtocolError('invalid_request', `state must be one of ${PRESENCE_STATES.join(', ')}`)
    }
    this.require(conn, { workspaceId, sessionId }, 'presence.read')
    const target = `${workspaceId}\0${sessionId}`
    let total = 0
    for (const entries of this.presence.values()) total += entries.size
    const principal = conn.context.principal
    const key = `${principal.id}\0${conn.id}`
    if (total >= MAX_PRESENCE_ENTRIES && !this.presence.get(target)?.has(key)) throw new HubProtocolError('rate_limited', 'too many presence entries')
    const entries = this.presence.get(target) ?? new Map<string, PresenceEntry>()
    const now = this.clock()
    entries.set(key, { principalKind: principal.kind, principalId: principal.id, displayName: principal.displayName, state, updatedAt: now, expiresAt: now + this.presenceTtlMs, connId: conn.id })
    this.presence.set(target, entries)
    return { result: { ttl_ms: this.presenceTtlMs }, after: () => this.broadcastPresence(workspaceId, sessionId) }
  }

  private participants(target: string): Record<string, unknown>[] {
    const now = this.clock()
    const latest = new Map<string, PresenceEntry>()
    for (const entry of this.presence.get(target)?.values() ?? []) {
      if (entry.expiresAt <= now) continue
      const previous = latest.get(entry.principalId)
      if (!previous || entry.updatedAt >= previous.updatedAt) latest.set(entry.principalId, entry)
    }
    return [...latest.values()].sort((a, b) => a.principalId.localeCompare(b.principalId)).map(entry => ({
      principal_kind: entry.principalKind, principal_id: entry.principalId, display_name: entry.displayName,
      state: entry.state, updated_at: new Date(entry.updatedAt).toISOString(),
    }))
  }

  private broadcastPresence(workspaceId: string, sessionId: string): void {
    const frame = hubEvent('hub.presence', { workspace_id: workspaceId, session_id: sessionId, participants: this.participants(`${workspaceId}\0${sessionId}`) })
    for (const conn of this.conns) {
      if (conn.closed) continue
      const covered = [...conn.subs.values()].some(scope => scope.workspaceIds.includes(workspaceId) && (scope.sessionIds === undefined || scope.sessionIds.includes(sessionId)))
      if (covered && this.access(conn, { workspaceId, sessionId }, 'presence.read')) this.sendFrame(conn, frame)
    }
  }

  /**
   * Push one event frame to every open connection of the named principals.
   * Used by the supervisor for thread and confirmation events; the caller has
   * already decided who may see the payload. Returns how many sockets got it.
   */
  sendEventToPrincipals(principalIds: readonly string[], type: HubEventType, payload: Readonly<Record<string, unknown>>): number {
    const wanted = new Set(principalIds)
    const frame = hubEvent(type, payload)
    let sent = 0
    for (const conn of this.conns) {
      if (conn.closed || !wanted.has(conn.context.principal.id)) continue
      if (this.sendFrame(conn, frame)) sent += 1
    }
    return sent
  }

  /**
   * Push one event to every connected person (not agents). The payload is built per
   * recipient, so it can differ by what that person may do. Returns how many sockets got it.
   */
  sendEventToAll(type: HubEventType, build: (context: AuthenticatedContext) => Readonly<Record<string, unknown>> | undefined): number {
    let sent = 0
    for (const conn of this.conns) {
      if (conn.closed || conn.context.principal.kind !== 'user') continue
      // A builder that returns undefined skips that person (they may not see this event).
      const payload = build(conn.context)
      if (payload === undefined) continue
      if (this.sendFrame(conn, hubEvent(type, payload))) sent += 1
    }
    return sent
  }

  /** Drop expired presence and tell subscribers. Runs on a timer; exposed for deterministic tests. */
  sweepPresence(): void {
    const now = this.clock()
    for (const [target, entries] of [...this.presence]) {
      let removed = false
      for (const [key, entry] of entries) if (entry.expiresAt <= now) { entries.delete(key); removed = true }
      if (entries.size === 0) this.presence.delete(target)
      if (removed) { const [workspaceId, sessionId] = target.split('\0'); if (workspaceId && sessionId) this.broadcastPresence(workspaceId, sessionId) }
    }
  }

  // ---------------------------------------------------------- revocation

  private revoke(event: { readonly principalId: string; readonly deviceId?: string; readonly browserSessionId?: string; readonly reason: string }): void {
    for (const conn of [...this.conns]) {
      const principal = conn.context.principal
      if (principal.id !== event.principalId) continue
      if (event.deviceId !== undefined && !(principal.kind === 'user' && principal.deviceId === event.deviceId)) continue
      if (event.browserSessionId !== undefined && conn.context.browserSessionId !== event.browserSessionId) continue
      conn.slackAbort.abort()
      // Tell the client why before closing; the reason text stays internal.
      this.sendFrame(conn, hubEvent('hub.revoked' satisfies HubEventType, { principal_id: principal.id, reason: 'revoked' }))
      for (const id of conn.subs.keys()) this.options.subscriptions.unsubscribe(id)
      conn.subs.clear()
      conn.ws?.close(1008, 'access revoked')
    }
  }
}

async function isDirectory(path: string): Promise<boolean> {
  try { return (await import('node:fs/promises').then(fs => fs.stat(path))).isDirectory() } catch { return false }
}

function historyHasInlineImages(history: unknown): boolean {
  if (!isRecord(history) || !Array.isArray(history.actions)) return false
  for (const action of history.actions) {
    if (!isRecord(action) || !Array.isArray(action.messages)) continue
    for (const message of action.messages) {
      if (!isRecord(message) || !Array.isArray(message.content)) continue
      for (const part of message.content) {
        if (isRecord(part) && part.type === 'image_url' && isRecord(part.image_url) && typeof part.image_url.url === 'string' && part.image_url.url.startsWith('data:image/')) {
          return true
        }
      }
    }
  }
  return false
}

/** Drop oldest/largest inline data-URL images in a single-action history copy until it fits the Hub frame budget. */
function compactHistoryImagesForBudget(history: unknown, maxBytes: number): unknown {
  if (!isRecord(history) || !Array.isArray(history.actions)) return history
  const clone = structuredClone(history) as Record<string, unknown>
  const actions = clone.actions as unknown[]
  const slots: Array<{ readonly list: unknown[]; readonly index: number; readonly bytes: number }> = []
  for (const action of actions) {
    if (!isRecord(action) || !Array.isArray(action.messages)) continue
    for (const message of action.messages) {
      if (!isRecord(message) || !Array.isArray(message.content)) continue
      const parts = message.content as unknown[]
      for (let i = 0; i < parts.length; i += 1) {
        const part = parts[i]
        if (isRecord(part) && part.type === 'image_url' && isRecord(part.image_url) && typeof part.image_url.url === 'string' && part.image_url.url.startsWith('data:image/')) {
          slots.push({ list: parts, index: i, bytes: utf8ByteLength(part.image_url.url) })
        }
      }
    }
  }
  let currentBytes = utf8ByteLength(JSON.stringify(clone))
  for (const slot of slots) {
    if (currentBytes <= maxBytes) break
    slot.list[slot.index] = { type: 'image_url', image_url: { url: '' } }
    currentBytes -= slot.bytes
  }
  return clone
}
