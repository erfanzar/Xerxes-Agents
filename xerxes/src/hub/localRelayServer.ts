// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { realpath, stat } from 'node:fs/promises'
import { basename, extname, resolve, sep } from 'node:path'
import type { ServerWebSocket } from 'bun'
import { RELAY_MAX_FRAME_BYTES } from '../client/relayProtocol.js'
import {
  RELAY_MAX_CLIENTS_PER_ROOM, announceClientJoined, announceClientLeft, announceHostOffline,
  announceHostOnline, clientOriginAllowed, newRelayClientId, parseRelayUpgradeRoute,
  relayJsonResponse, relaySecurityHeaders, routeRelayMessage, verifyOrPinHostSecret,
  type RelayPeerAttachment, type RelayPeerSocket, type RelayRoomHostEnv,
} from './relayRoomCore.js'

interface LocalSocketData extends RelayPeerAttachment { readonly roomId: string }
interface RoomState { hostSecretHash: string | undefined; host: ServerWebSocket<LocalSocketData> | undefined; readonly clients: Map<string, ServerWebSocket<LocalSocketData>> }
export interface LocalRelayWireEvent { readonly roomId: string; readonly role: 'host' | 'client'; readonly kind: 'text' | 'binary'; readonly payload: string | Uint8Array }
export interface LocalRelayServerOptions { readonly hostname?: string; readonly port?: number; readonly staticRoot?: string; readonly onWireMessage?: (event: LocalRelayWireEvent) => void }
export interface LocalRelayServer { readonly origin: string; readonly port: number; stop(): Promise<void> }

const asPeer = (ws: ServerWebSocket<LocalSocketData>): RelayPeerSocket => ({ send: d => { ws.send(d) }, close: (c, r) => { ws.close(c, r) } })
const clientSockets = (room: RoomState): Map<string, RelayPeerSocket> => new Map([...room.clients].map(([cid, ws]) => [cid, asPeer(ws)]))

export function startLocalRelayServer(options: LocalRelayServerOptions = {}): LocalRelayServer {
  const hostname = options.hostname ?? '127.0.0.1', port = options.port ?? 0, rooms = new Map<string, RoomState>()
  const roomOf = (id: string): RoomState => rooms.get(id) ?? (rooms.set(id, { hostSecretHash: undefined, host: undefined, clients: new Map() }), rooms.get(id)!)
  const roomEnv = (roomId: string, room: RoomState): RelayRoomHostEnv => ({
    roomId, getHostSecretHash: async () => room.hostSecretHash, setHostSecretHash: async h => { room.hostSecretHash = h },
    getHostSocket: () => (room.host ? asPeer(room.host) : undefined), getClientSockets: () => clientSockets(room),
  })

  const serveStatic = async (req: Request, pathname: string, origin: string): Promise<Response> => {
    if (options.staticRoot === undefined) return relayJsonResponse(404, { error: 'not_found' }, origin)
    if (req.method !== 'GET' && req.method !== 'HEAD') return relayJsonResponse(405, { error: 'method_not_allowed' }, origin, { allow: 'GET, HEAD' })
    let decoded: string; try { decoded = decodeURIComponent(pathname) } catch { return relayJsonResponse(400, { error: 'bad_path' }, origin) }
    if (decoded.includes('\0') || decoded.includes('\\') || decoded.split('/').includes('..')) return relayJsonResponse(400, { error: 'bad_path' }, origin)
    const realRoot = await realpath(resolve(options.staticRoot)).catch(() => undefined)
    if (!realRoot) return relayJsonResponse(404, { error: 'not_found' }, origin)
    const wanted = decoded === '/' ? '/index.html' : decoded
    const pick = async (rel: string): Promise<string | undefined> => {
      const candidate = resolve(realRoot, `.${rel}`)
      if (candidate !== realRoot && !candidate.startsWith(realRoot + sep)) return undefined
      const real = await realpath(candidate).catch(() => undefined)
      return real?.startsWith(realRoot + sep) && (await stat(real).catch(() => undefined))?.isFile() && await Bun.file(real).exists() ? real : undefined
    }
    const filePath = await pick(wanted) ?? (extname(wanted) === '' || (req.headers.get('accept') ?? '').includes('text/html') ? await pick('/index.html') : undefined)
    if (!filePath) return relayJsonResponse(404, { error: 'not_found' }, origin)
    const file = Bun.file(filePath)
    return new Response(req.method === 'HEAD' ? null : file, {
      status: 200, headers: { 'content-type': file.type, 'cache-control': basename(filePath) === 'index.html' ? 'no-store' : 'no-cache', ...relaySecurityHeaders(origin) },
    })
  }

  const server = Bun.serve<LocalSocketData>({
    hostname, port,
    async fetch(req, srv) {
      const { pathname, origin } = new URL(req.url)
      if (pathname === '/healthz') return relayJsonResponse(200, { status: 'ok', mode: 'e2ee-relay', version: 1 }, origin)
      const route = parseRelayUpgradeRoute(pathname)
      if (route) {
        if (req.method !== 'GET' || req.headers.get('upgrade')?.toLowerCase() !== 'websocket') return relayJsonResponse(426, { error: 'websocket_required' }, origin, { upgrade: 'websocket' })
        const room = roomOf(route.roomId)
        if (route.role === 'host') {
          const auth = await verifyOrPinHostSecret(roomEnv(route.roomId, room), req.headers.get('authorization'))
          if (!auth.ok) return relayJsonResponse(auth.status, { error: auth.error, message: auth.message }, origin)
          return srv.upgrade(req, { data: { role: 'host', roomId: route.roomId } }) ? undefined : relayJsonResponse(400, { error: 'upgrade_failed' }, origin)
        }
        if (!clientOriginAllowed(req)) return relayJsonResponse(403, { error: 'origin_not_allowed' }, origin)
        if (room.clients.size >= RELAY_MAX_CLIENTS_PER_ROOM) return relayJsonResponse(429, { error: 'too_many_clients' }, origin, { 'retry-after': '5' })
        return srv.upgrade(req, { data: { role: 'client', roomId: route.roomId, cid: newRelayClientId() } }) ? undefined : relayJsonResponse(400, { error: 'upgrade_failed' }, origin)
      }
      if (pathname.startsWith('/api/hub/v1/')) return relayJsonResponse(401, { error: { code: 'unauthorized', reason: 'no_session', message: 'Scan a pairing QR code from your Xerxes desktop or CLI to connect.' } }, origin)
      if (pathname.startsWith('/relay/') || pathname.startsWith('/api/')) return relayJsonResponse(404, { error: 'not_found' }, origin)
      return serveStatic(req, pathname, origin)
    },
    websocket: {
      maxPayloadLength: RELAY_MAX_FRAME_BYTES + 1024,
      open(ws) {
        const { roomId, role, cid } = ws.data, room = roomOf(roomId)
        if (role === 'host') {
          const prev = room.host; room.host = ws
          if (prev && prev !== ws) try { prev.close(1012, 'superseded by newer host connection') } catch { /* ignore */ }
          announceHostOnline(roomId, asPeer(ws), clientSockets(room))
        } else if (cid !== undefined) { room.clients.set(cid, ws); announceClientJoined(cid, asPeer(ws), room.host ? asPeer(room.host) : undefined) }
      },
      message(ws, raw) {
        const { roomId, role, cid } = ws.data, room = roomOf(roomId)
        if ((role === 'host' && room.host !== ws) || (role === 'client' && (cid === undefined || room.clients.get(cid) !== ws))) return
        const payload = typeof raw === 'string' ? raw : new Uint8Array(raw)
        options.onWireMessage?.({ roomId, role, kind: typeof raw === 'string' ? 'text' : 'binary', payload })
        routeRelayMessage(roomEnv(roomId, room), asPeer(ws), cid === undefined ? { role } : { role, cid }, payload)
      },
      close(ws) {
        const { roomId, role, cid } = ws.data, room = rooms.get(roomId); if (!room) return
        if (role === 'host' && room.host === ws) { room.host = undefined; announceHostOffline(clientSockets(room)) }
        else if (role === 'client' && cid !== undefined && room.clients.get(cid) === ws) { room.clients.delete(cid); announceClientLeft(cid, room.host ? asPeer(room.host) : undefined) }
      },
    },
  })
  const boundPort = server.port ?? port
  return {
    origin: `http://${hostname.includes(':') ? `[${hostname}]` : hostname}:${boundPort}`, port: boundPort,
    async stop() {
      for (const room of rooms.values()) {
        try { room.host?.close(1001, 'relay shutting down') } catch { /* ignore */ }
        for (const c of room.clients.values()) try { c.close(1001, 'relay shutting down') } catch { /* ignore */ }
      }
      rooms.clear(); await Promise.race([server.stop(true).catch(() => undefined), Bun.sleep(150)])
    },
  }
}
