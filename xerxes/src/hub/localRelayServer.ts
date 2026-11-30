// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Local Bun-native relay server implementing the exact same protocol as the
 * Cloudflare Worker + Durable Object (`relay/src/index.ts`), backed by the
 * shared `relayRoomCore.ts`.
 *
 * Used for offline end-to-end integration tests and local `--local-relay`
 * development without deploying to Cloudflare.
 */

import { realpath, stat } from 'node:fs/promises'
import { basename, extname, resolve, sep } from 'node:path'
import type { ServerWebSocket } from 'bun'

import { RELAY_MAX_FRAME_BYTES } from '../client/relayProtocol.js'
import {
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
} from './relayRoomCore.js'

interface LocalSocketData extends RelayPeerAttachment {
  readonly roomId: string
}

interface RoomState {
  hostSecretHash: string | undefined
  host: ServerWebSocket<LocalSocketData> | undefined
  readonly clients: Map<string, ServerWebSocket<LocalSocketData>>
}

export interface LocalRelayWireEvent {
  readonly roomId: string
  readonly role: 'host' | 'client'
  readonly kind: 'text' | 'binary'
  readonly payload: string | Uint8Array
}

export interface LocalRelayServerOptions {
  readonly hostname?: string
  readonly port?: number
  /** Optional static directory serving the built `dist/mobile` PWA bundle. */
  readonly staticRoot?: string
  /** Optional wire observer for zero-knowledge / E2EE tests. */
  readonly onWireMessage?: (event: LocalRelayWireEvent) => void
}

export interface LocalRelayServer {
  readonly origin: string
  readonly port: number
  stop(): Promise<void>
}

function asPeerSocket(ws: ServerWebSocket<LocalSocketData>): RelayPeerSocket {
  return {
    send: data => { ws.send(data) },
    close: (code, reason) => { ws.close(code, reason) },
  }
}

export function startLocalRelayServer(options: LocalRelayServerOptions = {}): LocalRelayServer {
  const hostname = options.hostname ?? '127.0.0.1'
  const port = options.port ?? 0
  const rooms = new Map<string, RoomState>()

  const roomOf = (roomId: string): RoomState => {
    let room = rooms.get(roomId)
    if (room === undefined) {
      room = { hostSecretHash: undefined, host: undefined, clients: new Map() }
      rooms.set(roomId, room)
    }
    return room
  }

  const roomEnv = (roomId: string, room: RoomState): RelayRoomHostEnv => ({
    roomId,
    getHostSecretHash: async () => room.hostSecretHash,
    setHostSecretHash: async hash => { room.hostSecretHash = hash },
    getHostSocket: () => (room.host === undefined ? undefined : asPeerSocket(room.host)),
    getClientSockets: () => {
      const map = new Map<string, RelayPeerSocket>()
      for (const [cid, ws] of room.clients) map.set(cid, asPeerSocket(ws))
      return map
    },
  })

  const serveStatic = async (request: Request, pathname: string, origin: string): Promise<Response> => {
    const root = options.staticRoot
    if (root === undefined) return relayJsonResponse(404, { error: 'not_found' }, origin)
    if (request.method !== 'GET' && request.method !== 'HEAD') {
      return relayJsonResponse(405, { error: 'method_not_allowed' }, origin, { allow: 'GET, HEAD' })
    }
    let decoded: string
    try { decoded = decodeURIComponent(pathname) } catch { return relayJsonResponse(400, { error: 'bad_path' }, origin) }
    if (decoded.includes('\0') || decoded.includes('\\') || decoded.split('/').includes('..')) {
      return relayJsonResponse(400, { error: 'bad_path' }, origin)
    }
    const realRoot = await realpath(resolve(root)).catch(() => undefined)
    if (realRoot === undefined) return relayJsonResponse(404, { error: 'not_found' }, origin)
    const wanted = decoded === '/' ? '/index.html' : decoded
    const pick = async (rel: string): Promise<string | undefined> => {
      const candidate = resolve(realRoot, `.${rel}`)
      if (candidate !== realRoot && !candidate.startsWith(realRoot + sep)) return undefined
      const real = await realpath(candidate).catch(() => undefined)
      if (real === undefined || !real.startsWith(realRoot + sep)) return undefined
      const info = await stat(real).catch(() => undefined)
      if (info === undefined || !info.isFile()) return undefined
      const file = Bun.file(real)
      return (await file.exists()) ? real : undefined
    }
    let filePath = await pick(wanted)
    if (filePath === undefined && (extname(wanted) === '' || (request.headers.get('accept') ?? '').includes('text/html'))) {
      filePath = await pick('/index.html')
    }
    if (filePath === undefined) return relayJsonResponse(404, { error: 'not_found' }, origin)
    const file = Bun.file(filePath)
    const headers: Record<string, string> = {
      'content-type': file.type,
      'cache-control': basename(filePath) === 'index.html' ? 'no-store' : 'no-cache',
      ...relaySecurityHeaders(origin),
    }
    return new Response(request.method === 'HEAD' ? null : file, { status: 200, headers })
  }

  const server = Bun.serve<LocalSocketData>({
    hostname,
    port,
    async fetch(request, srv) {
      const url = new URL(request.url)
      const origin = url.origin
      if (url.pathname === '/healthz') {
        return relayJsonResponse(200, { status: 'ok', mode: 'e2ee-relay', version: 1 }, origin)
      }
      const route = parseRelayUpgradeRoute(url.pathname)
      if (route !== undefined) {
        if (request.method !== 'GET' || request.headers.get('upgrade')?.toLowerCase() !== 'websocket') {
          return relayJsonResponse(426, { error: 'websocket_required' }, origin, { upgrade: 'websocket' })
        }
        const room = roomOf(route.roomId)
        if (route.role === 'host') {
          const auth = await verifyOrPinHostSecret(roomEnv(route.roomId, room), request.headers.get('authorization'))
          if (!auth.ok) return relayJsonResponse(auth.status, { error: auth.error, message: auth.message }, origin)
          if (!srv.upgrade(request, { data: { role: 'host', roomId: route.roomId } })) {
            return relayJsonResponse(400, { error: 'upgrade_failed' }, origin)
          }
          return undefined
        }
        if (!clientOriginAllowed(request)) {
          return relayJsonResponse(403, { error: 'origin_not_allowed' }, origin)
        }
        if (room.clients.size >= RELAY_MAX_CLIENTS_PER_ROOM) {
          return relayJsonResponse(429, { error: 'too_many_clients' }, origin, { 'retry-after': '5' })
        }
        const cid = newRelayClientId()
        if (!srv.upgrade(request, { data: { role: 'client', roomId: route.roomId, cid } })) {
          return relayJsonResponse(400, { error: 'upgrade_failed' }, origin)
        }
        return undefined
      }
      if (url.pathname.startsWith('/relay/')) {
        return relayJsonResponse(404, { error: 'not_found' }, origin)
      }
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
      return serveStatic(request, url.pathname, origin)
    },
    websocket: {
      maxPayloadLength: RELAY_MAX_FRAME_BYTES + 1024,
      open(ws) {
        const { roomId, role, cid } = ws.data
        const room = roomOf(roomId)
        if (role === 'host') {
          const previous = room.host
          room.host = ws
          if (previous !== undefined && previous !== ws) {
            try { previous.close(1012, 'superseded by newer host connection') } catch { /* ignore */ }
          }
          announceHostOnline(roomId, asPeerSocket(ws), roomEnv(roomId, room).getClientSockets())
        } else if (cid !== undefined) {
          room.clients.set(cid, ws)
          announceClientJoined(cid, asPeerSocket(ws), room.host === undefined ? undefined : asPeerSocket(room.host))
        }
      },
      message(ws, raw) {
        const { roomId, role, cid } = ws.data
        const room = roomOf(roomId)
        if (role === 'host' && room.host !== ws) return
        if (role === 'client' && (cid === undefined || room.clients.get(cid) !== ws)) return
        const payload = typeof raw === 'string' ? raw : new Uint8Array(raw)
        options.onWireMessage?.({
          roomId,
          role,
          kind: typeof raw === 'string' ? 'text' : 'binary',
          payload,
        })
        routeRelayMessage(
          roomEnv(roomId, room),
          asPeerSocket(ws),
          cid === undefined ? { role } : { role, cid },
          payload,
        )
      },
      close(ws) {
        const { roomId, role, cid } = ws.data
        const room = rooms.get(roomId)
        if (room === undefined) return
        if (role === 'host') {
          if (room.host === ws) {
            room.host = undefined
            announceHostOffline(roomEnv(roomId, room).getClientSockets())
          }
        } else if (cid !== undefined && room.clients.get(cid) === ws) {
          room.clients.delete(cid)
          announceClientLeft(cid, room.host === undefined ? undefined : asPeerSocket(room.host))
        }
      },
    },
  })

  const boundPort = server.port ?? port
  const origin = `http://${hostname.includes(':') ? `[${hostname}]` : hostname}:${boundPort}`
  return {
    origin,
    port: boundPort,
    async stop() {
      for (const room of rooms.values()) {
        try { room.host?.close(1001, 'relay shutting down') } catch { /* ignore */ }
        for (const client of room.clients.values()) {
          try { client.close(1001, 'relay shutting down') } catch { /* ignore */ }
        }
      }
      rooms.clear()
      // Bun's server.stop(true) can wait on a peer's close handshake; never block shutdown.
      await Promise.race([server.stop(true).catch(() => undefined), Bun.sleep(150)])
    },
  }
}
