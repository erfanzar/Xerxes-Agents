// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Xerxes Zero-Knowledge E2EE Cloudflare Worker + Durable Object Relay.
 *
 * - Serves the static Xerxes Mobile PWA (`ASSETS` binding) with strict CSP.
 * - Routes `/relay/v1/host/:roomId` and `/relay/v1/client/:roomId` to one
 *   SQLite-backed Durable Object per room using the WebSocket Hibernation API
 *   (so idle connections incur zero compute duration on the Free Plan).
 * - Never sees `roomKey`, session tokens, cookies, transcripts, or commands:
 *   all application payloads traverse this Worker as opaque AES-256-GCM frames.
 */

import {
  RELAY_HOST_HASH_KEY,
  RELAY_MAX_CLIENTS_PER_ROOM,
  announceClientJoined,
  announceClientLeft,
  announceHostOffline,
  announceHostOnline,
  clientOriginAllowed,
  newRelayClientId,
  parseRelayUpgradeRoute,
  relayJsonResponse,
  relaySecurityHeaders,
  routeRelayMessage,
  verifyOrPinHostSecret,
  type RelayPeerAttachment,
  type RelayPeerSocket,
  type RelayRoomHostEnv,
} from '../../xerxes/src/hub/relayRoomCore.js'

const WS_OPEN = 1

interface CfWebSocket extends RelayPeerSocket {
  readonly readyState?: number
  serializeAttachment(value: unknown): void
  deserializeAttachment(): unknown
}

interface CfWebSocketPair {
  0: CfWebSocket
  1: CfWebSocket
}

declare const WebSocketPair: {
  new (): CfWebSocketPair
}

interface CfDurableObjectStorage {
  get<T = unknown>(key: string): Promise<T | undefined>
  put(key: string, value: unknown): Promise<void>
}

interface CfDurableObjectState {
  readonly storage: CfDurableObjectStorage
  acceptWebSocket(ws: CfWebSocket, tags?: readonly string[]): void
  getWebSockets(tag?: string): CfWebSocket[]
}

interface CfDurableObjectStub {
  fetch(request: Request): Promise<Response>
}

interface CfDurableObjectNamespace {
  idFromName(name: string): unknown
  get(id: unknown): CfDurableObjectStub
}

interface CfAssetsFetcher {
  fetch(request: Request): Promise<Response>
}

export interface RelayWorkerEnv {
  readonly RELAY_ROOM: CfDurableObjectNamespace
  readonly ASSETS?: CfAssetsFetcher
}

interface StoredAttachment extends RelayPeerAttachment {
  readonly roomId: string
  /** Monotonic generation tag for host sockets so superseded closes never mark a newer host offline. */
  readonly hostGen?: number
  /** Marked before server-side close so superseded or already-disconnected sockets are never treated as active. */
  readonly closed?: boolean
}

function readAttachment(ws: CfWebSocket): StoredAttachment | undefined {
  const value = ws.deserializeAttachment()
  if (typeof value !== 'object' || value === null) return undefined
  const row = value as Record<string, unknown>
  if ((row.role !== 'host' && row.role !== 'client') || typeof row.roomId !== 'string') return undefined
  return {
    role: row.role,
    roomId: row.roomId,
    ...(typeof row.cid === 'string' ? { cid: row.cid } : {}),
    ...(typeof row.hostGen === 'number' ? { hostGen: row.hostGen } : {}),
    ...(row.closed === true ? { closed: true } : {}),
  }
}

function isOpenSocket(ws: CfWebSocket): boolean {
  return ws.readyState === undefined || ws.readyState === WS_OPEN
}

export class RelayRoom {
  constructor(private readonly ctx: CfDurableObjectState) {}

  private activeHostSocket(): CfWebSocket | undefined {
    let newest: CfWebSocket | undefined
    let newestGen = -1
    for (const candidate of this.ctx.getWebSockets('host')) {
      if (!isOpenSocket(candidate)) continue
      const att = readAttachment(candidate)
      if (att === undefined || att.closed === true) continue
      const gen = att.hostGen ?? 0
      if (gen >= newestGen) {
        newest = candidate
        newestGen = gen
      }
    }
    return newest
  }

  private clientSocketMap(): Map<string, CfWebSocket> {
    const map = new Map<string, CfWebSocket>()
    for (const ws of this.ctx.getWebSockets('client')) {
      if (!isOpenSocket(ws)) continue
      const attachment = readAttachment(ws)
      if (attachment?.cid !== undefined && attachment.closed !== true) {
        map.set(attachment.cid, ws)
      }
    }
    return map
  }

  /**
   * Idempotent disconnect handler invoked from `webSocketClose`, `webSocketError`,
   * and server-initiated `ws.close()` (in `workerd`, server-initiated closes and
   * `webSocketError` do not fire `webSocketClose`).
   */
  private handleDisconnected(ws: CfWebSocket): void {
    const attachment = readAttachment(ws)
    if (attachment === undefined || attachment.closed === true) return
    try { ws.serializeAttachment({ ...attachment, closed: true } satisfies StoredAttachment) } catch { /* ignore */ }
    if (attachment.role === 'host') {
      if (this.activeHostSocket() === undefined) announceHostOffline(this.clientSocketMap())
      return
    }
    if (attachment.cid !== undefined) {
      announceClientLeft(attachment.cid, this.activeHostSocket())
    }
  }

  private wrapSocket(ws: CfWebSocket): RelayPeerSocket {
    return {
      send: data => ws.send(data),
      close: (code, reason) => {
        this.handleDisconnected(ws)
        try { ws.close(code, reason) } catch { /* ignore */ }
      },
    }
  }

  private roomEnv(roomId: string): RelayRoomHostEnv {
    return {
      roomId,
      getHostSecretHash: () => this.ctx.storage.get<string>(RELAY_HOST_HASH_KEY),
      setHostSecretHash: hash => this.ctx.storage.put(RELAY_HOST_HASH_KEY, hash),
      getHostSocket: () => {
        const host = this.activeHostSocket()
        return host === undefined ? undefined : this.wrapSocket(host)
      },
      getClientSockets: () => {
        const map = new Map<string, RelayPeerSocket>()
        for (const [cid, ws] of this.clientSocketMap()) map.set(cid, this.wrapSocket(ws))
        return map
      },
    }
  }

  async fetch(request: Request): Promise<Response> {
    const url = new URL(request.url)
    const origin = url.origin
    const route = parseRelayUpgradeRoute(url.pathname)
    if (route === undefined) return relayJsonResponse(404, { error: 'not_found' }, origin)
    if (request.method !== 'GET' || request.headers.get('upgrade')?.toLowerCase() !== 'websocket') {
      return relayJsonResponse(426, { error: 'websocket_required' }, origin, { upgrade: 'websocket' })
    }

    const env = this.roomEnv(route.roomId)
    if (route.role === 'host') {
      const auth = await verifyOrPinHostSecret(env, request.headers.get('authorization'))
      if (!auth.ok) return relayJsonResponse(auth.status, { error: auth.error, message: auth.message }, origin)

      const pair = new WebSocketPair()
      const clientSide = pair[0]
      const serverSide = pair[1]
      const previousHosts = this.ctx.getWebSockets('host')
      let nextGen = 1
      for (const prev of previousHosts) {
        const prevAtt = readAttachment(prev)
        nextGen = Math.max(nextGen, (prevAtt?.hostGen ?? 0) + 1)
        // Mark superseded BEFORE accepting/closing so stale host frames & closes are ignored.
        if (prevAtt !== undefined && prevAtt.closed !== true) {
          try { prev.serializeAttachment({ ...prevAtt, closed: true } satisfies StoredAttachment) } catch { /* ignore */ }
        }
      }
      this.ctx.acceptWebSocket(serverSide, ['host'])
      serverSide.serializeAttachment({ role: 'host', roomId: route.roomId, hostGen: nextGen } satisfies StoredAttachment)

      for (const prev of previousHosts) {
        try { prev.close(1012, 'superseded by newer host connection') } catch { /* ignore */ }
      }
      announceHostOnline(route.roomId, this.wrapSocket(serverSide), env.getClientSockets())
      return new Response(null, { status: 101, webSocket: clientSide } as ResponseInit)
    }

    if (!clientOriginAllowed(request)) {
      return relayJsonResponse(403, { error: 'origin_not_allowed' }, origin)
    }
    const clients = this.clientSocketMap()
    if (clients.size >= RELAY_MAX_CLIENTS_PER_ROOM) {
      return relayJsonResponse(429, { error: 'too_many_clients' }, origin, { 'retry-after': '5' })
    }

    const cid = newRelayClientId()
    const pair = new WebSocketPair()
    const clientSide = pair[0]
    const serverSide = pair[1]
    this.ctx.acceptWebSocket(serverSide, ['client', `cid:${cid}`])
    serverSide.serializeAttachment({ role: 'client', roomId: route.roomId, cid } satisfies StoredAttachment)
    announceClientJoined(cid, this.wrapSocket(serverSide), env.getHostSocket())
    return new Response(null, { status: 101, webSocket: clientSide } as ResponseInit)
  }

  webSocketMessage(ws: CfWebSocket, message: string | ArrayBuffer): void {
    const attachment = readAttachment(ws)
    if (attachment === undefined || attachment.closed === true) {
      try { ws.close(1008, 'inactive session') } catch { /* ignore */ }
      return
    }
    if (attachment.role === 'host' && ws !== this.activeHostSocket()) {
      return
    }
    routeRelayMessage(this.roomEnv(attachment.roomId), this.wrapSocket(ws), attachment, message)
  }

  webSocketClose(ws: CfWebSocket): void {
    this.handleDisconnected(ws)
  }

  webSocketError(ws: CfWebSocket): void {
    this.handleDisconnected(ws)
    try { ws.close(1011, 'socket error') } catch { /* ignore */ }
  }
}

function withSecurityHeaders(response: Response, origin: string): Response {
  const headers = new Headers(response.headers)
  for (const [name, value] of Object.entries(relaySecurityHeaders(origin))) {
    headers.set(name, value)
  }
  if (!headers.has('cache-control')) headers.set('cache-control', 'no-store')
  return new Response(response.body, { status: response.status, statusText: response.statusText, headers })
}

export default {
  async fetch(request: Request, env: RelayWorkerEnv): Promise<Response> {
    const url = new URL(request.url)
    const origin = url.origin
    if (url.pathname === '/healthz') {
      if (request.method !== 'GET' && request.method !== 'HEAD') {
        return relayJsonResponse(405, { error: 'method_not_allowed' }, origin, { allow: 'GET, HEAD' })
      }
      return relayJsonResponse(200, { status: 'ok', mode: 'e2ee-relay', version: 1 }, origin)
    }

    const relayRoute = parseRelayUpgradeRoute(url.pathname)
    if (relayRoute !== undefined) {
      const id = env.RELAY_ROOM.idFromName(relayRoute.roomId)
      return env.RELAY_ROOM.get(id).fetch(request)
    }
    if (url.pathname.startsWith('/relay/')) {
      return relayJsonResponse(404, { error: 'not_found' }, origin)
    }

    // An unpaired browser opening `/` directly calls `/api/hub/v1/session/refresh`;
    // answering 401 `no_session` lands it cleanly on the SignedOut QR scanner screen.
    if (url.pathname.startsWith('/api/hub/v1/')) {
      return relayJsonResponse(
        401,
        { error: { code: 'unauthorized', reason: 'no_session', message: 'Scan a pairing QR code from your Xerxes desktop or CLI to connect.' } },
        origin,
      )
    }
    if (url.pathname.startsWith('/api/')) {
      return relayJsonResponse(404, { error: 'not_found' }, origin)
    }

    if (env.ASSETS === undefined) {
      return relayJsonResponse(404, { error: 'not_found', message: 'Static mobile assets are not bound to this Worker.' }, origin)
    }
    const assetResponse = await env.ASSETS.fetch(request)
    return withSecurityHeaders(assetResponse, origin)
  },
}
