// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { timingSafeEqual } from 'node:crypto'
import type { ServerWebSocket } from 'bun'

import { daemonEvent, jsonRpcFailure, parseJsonRpcRequest, type JsonRpcId, type JsonRpcPayload } from '../protocol/jsonRpc.js'
import type { DaemonTransportConnection } from './transport.js'

const DEFAULT_MAX_MESSAGE_BYTES = 16 * 1024 * 1024
const DEFAULT_MAX_BUFFERED_BYTES = 8 * 1024 * 1024
const DEFAULT_MAX_INBOUND_QUEUE_BYTES = 32 * 1024 * 1024
const MAX_INBOUND_QUEUE_BYTES = 256 * 1024 * 1024
const DEFAULT_IDLE_TIMEOUT = 120
const SERVER_STOP_GRACE = 50
const WEBSOCKET_OPEN = 1

export interface DaemonWebSocketGatewayOptions {
  /** Token accepted from `Authorization: Bearer` or the `token` query parameter. */
  readonly authToken?: string
  /** Address to listen on. A loopback default prevents accidental remote exposure. */
  readonly host?: string
  /** Max queued outbound bytes allowed per client before it is disconnected. */
  readonly maxBufferedBytes?: number
  /** Max inbound bytes queued per client while serialized handlers drain. */
  readonly maxInboundQueueBytes?: number
  /** Max inbound or outbound JSON frame size. */
  readonly maxMessageBytes?: number
  /** WebSocket endpoint path. */
  readonly path?: string
  /** Seconds without traffic before Bun closes an idle client. */
  readonly idleTimeout?: number
  /** TCP port, or `0` to let the operating system choose one. */
  readonly port: number
}

export type DaemonWebSocketRequestHandler = (connection: DaemonTransportConnection, rawRequest: string) => Promise<void>
export type DaemonWebSocketDisconnectHandler = (connection: DaemonTransportConnection) => void

/** Bun-native WebSocket transport for the daemon's v35 JSON-RPC endpoint. */
export class DaemonWebSocketGateway {
  private readonly authToken: string | undefined
  private readonly clients = new Set<GatewayConnection>()
  private readonly host: string
  private readonly idleTimeout: number
  private readonly maxBufferedBytes: number
  private readonly maxInboundQueueBytes: number
  private readonly maxMessageBytes: number
  private readonly path: string
  private readonly port: number
  private server: Bun.Server<GatewayConnection> | undefined

  constructor(
    options: DaemonWebSocketGatewayOptions,
    private readonly handler: DaemonWebSocketRequestHandler,
    private readonly onDisconnect: DaemonWebSocketDisconnectHandler = () => undefined,
  ) {
    this.authToken = nonBlank(options.authToken)
    this.host = nonBlank(options.host) ?? '127.0.0.1'
    if (!isLoopbackHost(this.host) && !this.authToken) {
      throw new TypeError('non-loopback WebSocket listeners require authToken')
    }
    this.idleTimeout = boundedInteger(options.idleTimeout, DEFAULT_IDLE_TIMEOUT, 'idleTimeout', 1, 960)
    this.maxBufferedBytes = boundedInteger(options.maxBufferedBytes, DEFAULT_MAX_BUFFERED_BYTES, 'maxBufferedBytes', 1024, DEFAULT_MAX_MESSAGE_BYTES)
    this.maxMessageBytes = boundedInteger(options.maxMessageBytes, DEFAULT_MAX_MESSAGE_BYTES, 'maxMessageBytes', 1024, DEFAULT_MAX_MESSAGE_BYTES)
    this.maxInboundQueueBytes = boundedInteger(options.maxInboundQueueBytes, DEFAULT_MAX_INBOUND_QUEUE_BYTES, 'maxInboundQueueBytes', this.maxMessageBytes, MAX_INBOUND_QUEUE_BYTES)
    this.path = endpointPath(options.path)
    this.port = boundedInteger(options.port, 0, 'port', 0, 65_535)
  }

  get url(): URL | undefined {
    const serverUrl = this.server?.url
    if (!serverUrl) return undefined
    const url = new URL(serverUrl)
    url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
    url.pathname = this.path
    return url
  }

  get listeningPort(): number | undefined { return this.server?.port }
  get clientCount(): number { return this.clients.size }
  get inboundQueueByteLimit(): number { return this.maxInboundQueueBytes }

  start(): void {
    if (this.server) return
    if (!isLoopbackHost(this.host) && !this.authToken) {
      throw new TypeError('non-loopback WebSocket listeners require authToken')
    }
    this.server = Bun.serve<GatewayConnection>({
      hostname: this.host,
      port: this.port,
      fetch: (request, server) => this.upgrade(request, server),
      websocket: {
        open: ws => { ws.data.attach(ws); this.clients.add(ws.data) },
        message: (ws, message) => this.message(ws, message),
        close: ws => { this.clients.delete(ws.data); ws.data.detach(); this.onDisconnect(ws.data) },
        maxPayloadLength: DEFAULT_MAX_MESSAGE_BYTES,
        backpressureLimit: this.maxBufferedBytes,
        closeOnBackpressureLimit: true,
        idleTimeout: this.idleTimeout,
      },
    })
  }

  async stop(): Promise<void> {
    const server = this.server
    if (!server) return
    this.server = undefined
    for (const client of this.clients) client.close(1001, 'daemon shutting down')
    this.clients.clear()
    await Promise.race([server.stop(true).catch(() => undefined), Bun.sleep(SERVER_STOP_GRACE)])
  }

  /** Fan a daemon event to all currently connected remote clients (accepts optional pre-serialized JSON). */
  broadcast(
    type: string,
    payload: JsonRpcPayload,
    accepts: (connection: DaemonTransportConnection) => boolean = () => true,
    preSerialized?: string,
    preSerializedBytes?: number,
  ): void {
    if (this.clients.size === 0) return
    let serialized: string | undefined
    if (preSerialized !== undefined) {
      const bytes = preSerializedBytes ?? utf8Length(preSerialized)
      serialized = bytes <= this.maxMessageBytes ? preSerialized : undefined
    } else {
      serialized = this.serialize(daemonEvent(type, payload))
    }
    if (!serialized) return
    for (const client of this.clients) {
      if (accepts(client)) this.sendSerialized(client, serialized)
    }
  }

  private upgrade(request: Request, server: Bun.Server<GatewayConnection>): Response | undefined {
    if (new URL(request.url).pathname !== this.path) return new Response('Not Found', { status: 404 })
    if (request.headers.get('upgrade')?.toLowerCase() !== 'websocket') {
      return new Response('WebSocket Upgrade Required', { status: 426, headers: { Upgrade: 'websocket' } })
    }
    if (!websocketOriginAllowed(request)) return new Response('Origin not allowed', { status: 403 })
    if (!websocketRequestAuthorized(request, this.authToken)) {
      return new Response(null, { status: 401, headers: { 'WWW-Authenticate': 'Bearer realm="xerxes"' } })
    }
    return server.upgrade(request, { data: new GatewayConnection(this) })
      ? undefined
      : new Response('WebSocket upgrade failed', { status: 400 })
  }

  private message(websocket: ServerWebSocket<GatewayConnection>, message: string | Buffer<ArrayBuffer>): void {
    if (typeof message !== 'string') { websocket.close(1003, 'text JSON-RPC messages only'); return }
    const byteLength = utf8Length(message)
    if (byteLength > this.maxMessageBytes) { websocket.close(1009, 'message exceeds limit'); return }
    const connection = websocket.data
    let privateReply = false
    try {
      const method = parseJsonRpcRequest(message).method
      privateReply = method === 'provider.remote.reply' || method === 'provider.remote.release'
    } catch { /* The normal handler returns the protocol error. */ }
    const accepted = connection.enqueue(byteLength, async () => {
      try { await this.handler(connection, message) }
      catch { this.send(connection, jsonRpcFailure(null, -32000, 'Internal daemon error')) }
    }, privateReply)
    if (!accepted) websocket.close(1013, 'inbound queue limit reached')
  }

  send(connection: GatewayConnection, frame: object): void {
    const serialized = this.serialize(frame)
    if (!serialized) { this.sendOversizeFailure(connection, frame); return }
    this.sendSerialized(connection, serialized)
  }

  /** Drop an over-limit frame, emitting a correlated -32000 failure when a request id exists. */
  private sendOversizeFailure(connection: GatewayConnection, frame: object): void {
    const id = (frame as { id?: unknown }).id
    if (!((typeof id === 'string' && id.length > 0) || typeof id === 'number')) return
    console.error('Xerxes daemon dropping remote client: response exceeds the websocket message limit')
    try {
      const serializedFailure = JSON.stringify(jsonRpcFailure(id as JsonRpcId, -32000, 'response exceeds socket output limit'))
      if (serializedFailure) this.sendSerialized(connection, serializedFailure)
    } catch { /* fixed-shape failure frame */ }
    connection.close(1009, 'outbound message exceeds limit')
  }

  private sendSerialized(connection: GatewayConnection, serialized: string): void {
    const websocket = connection.websocket
    if (!websocket || websocket.readyState !== WEBSOCKET_OPEN) { this.clients.delete(connection); return }
    if (websocket.getBufferedAmount() >= this.maxBufferedBytes) { this.dropSlowClient(connection); return }
    const sent = websocket.sendText(serialized)
    if (sent <= 0 || websocket.getBufferedAmount() >= this.maxBufferedBytes) this.dropSlowClient(connection)
  }

  private dropSlowClient(connection: GatewayConnection): void {
    this.clients.delete(connection)
    connection.close(1013, 'client backpressure limit reached')
  }

  private serialize(frame: object): string | undefined {
    try {
      const serialized = JSON.stringify(frame)
      return serialized && utf8Length(serialized) <= this.maxMessageBytes ? serialized : undefined
    } catch { return undefined }
  }
}

/** True only when `host` syntactically refers to a local loopback interface. */
export function isLoopbackHost(host: string): boolean {
  const normalized = host.trim().toLowerCase()
  if (normalized === 'localhost' || normalized === '::1' || normalized === '[::1]'
    || normalized === '0:0:0:0:0:0:0:1' || normalized === '[0:0:0:0:0:0:0:1]') return true
  const ipv4Match = /^127\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(normalized)
  return Boolean(ipv4Match && ipv4Match.slice(1).every(o => { const v = Number.parseInt(o, 10); return v >= 0 && v <= 255 }))
}

/** Authenticate an upgrade request without exposing a timing oracle for tokens. */
export function websocketRequestAuthorized(request: Request, expectedToken?: string): boolean {
  const expected = nonBlank(expectedToken)
  if (!expected) return true
  const bearer = bearerToken(request.headers.get('authorization'))
  if (bearer && tokensMatch(bearer, expected)) return true
  const queryToken = new URL(request.url).searchParams.get('token')
  return queryToken !== null && tokensMatch(queryToken, expected)
}

/** Allow loopback and missing Origin headers; reject foreign browser origins. */
export function websocketOriginAllowed(request: Request): boolean {
  const origin = nonBlank(request.headers.get('origin') ?? undefined)
  if (!origin) return true
  try {
    const hostname = new URL(origin).hostname.toLowerCase()
    return hostname === 'localhost' || hostname === '127.0.0.1' || hostname === '[::1]' || hostname === '::1'
  } catch { return false }
}

class GatewayConnection implements DaemonTransportConnection {
  activeSessionKey = `ws:${crypto.randomUUID().replaceAll('-', '').slice(0, 12)}`
  private pending = Promise.resolve()
  private queuedBytes = 0
  websocket: ServerWebSocket<GatewayConnection> | undefined

  constructor(private readonly gateway: DaemonWebSocketGateway) {}
  attach(websocket: ServerWebSocket<GatewayConnection>): void { this.websocket = websocket }
  detach(): void { this.websocket = undefined }

  enqueue(byteLength: number, task: () => Promise<void>, concurrent = false): boolean {
    if (this.queuedBytes + byteLength > this.gateway.inboundQueueByteLimit) return false
    this.queuedBytes += byteLength
    const runIfAttached = async (): Promise<void> => {
      if (this.websocket?.readyState === WEBSOCKET_OPEN) await task()
    }
    const run = concurrent ? runIfAttached() : this.pending.then(runIfAttached, runIfAttached)
    if (!concurrent) this.pending = run
    const release = () => { this.queuedBytes -= byteLength }
    void run.then(release, release)
    return true
  }

  send(frame: object): void { this.gateway.send(this, frame) }
  close(code: number, reason: string): void {
    if (this.websocket?.readyState === WEBSOCKET_OPEN) this.websocket.close(code, reason)
  }
}

function endpointPath(value: string | undefined): string {
  const path = nonBlank(value) ?? '/'
  if (!path.startsWith('/') || path.includes('?') || path.includes('#')) {
    throw new Error('path must be an absolute path without a query or fragment')
  }
  return path
}

function boundedInteger(value: number | undefined, fallback: number, name: string, minimum: number, maximum: number): number {
  const candidate = value ?? fallback
  if (!Number.isInteger(candidate) || candidate < minimum || candidate > maximum) {
    throw new Error(`${name} must be an integer between ${minimum} and ${maximum}`)
  }
  return candidate
}

function nonBlank(value: string | undefined): string | undefined { return value?.trim() || undefined }
function bearerToken(value: string | null): string | undefined { return value ? /^Bearer\s+(.+)$/i.exec(value)?.[1]?.trim() || undefined : undefined }
function tokensMatch(actual: string, expected: string): boolean {
  const a = Buffer.from(actual), b = Buffer.from(expected)
  return a.byteLength === b.byteLength && timingSafeEqual(a, b)
}
const utf8Length = (value: string): number => Buffer.byteLength(value, 'utf8')
