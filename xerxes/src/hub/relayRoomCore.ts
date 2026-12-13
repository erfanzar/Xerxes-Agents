// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

// Runtime-agnostic (Web Standards only): shared by Cloudflare Worker DO and local Bun relay.
import { constantTimeEqual, randomBase64url, sha256 } from '../client/relayCrypto.js'
import {
  RELAY_BINARY_TYPE_DATA, RELAY_BINARY_VERSION, RELAY_CLIENT_WS_PREFIX, RELAY_ENC_HEADER_BYTES,
  RELAY_GCM_TAG_BYTES, RELAY_HOST_WS_PREFIX, RELAY_MAX_CONTROL_BYTES, RELAY_MAX_FRAME_BYTES,
  RELAY_PROTOCOL_VERSION, decodeHostMuxBinary, encodeHostMuxBinary, isRelayClientId, isRelayRoomId,
  parseHandshakeMessage, parseHostControlFrame,
} from '../client/relayProtocol.js'

export const RELAY_MAX_CLIENTS_PER_ROOM = 16, RELAY_HOST_HASH_KEY = 'host_secret_hash_v1'
const HOST_SECRET_RE = /^[A-Za-z0-9_-]{32,128}$/, UTF8 = new TextEncoder()
export interface RelayPeerSocket { send(data: string | ArrayBuffer | Uint8Array): void; close(code?: number, reason?: string): void }
export interface RelayPeerAttachment { readonly role: 'host' | 'client'; readonly cid?: string }
export interface RelayRoomHostEnv {
  readonly roomId: string; getHostSecretHash(): Promise<string | undefined>; setHostSecretHash(hashHex: string): Promise<void>
  getHostSocket(): RelayPeerSocket | undefined; getClientSockets(): ReadonlyMap<string, RelayPeerSocket>
}
export type HostAuthResult = { readonly ok: true } | { readonly ok: false; readonly status: 401 | 403; readonly error: string; readonly message: string }

const hexToBytes = (hex: string): Uint8Array | undefined => {
  if (!/^[0-9a-f]{64}$/.test(hex)) return undefined
  const out = new Uint8Array(32); for (let i = 0; i < 32; i++) out[i] = Number.parseInt(hex.slice(i * 2, i * 2 + 2), 16)
  return out
}
const wire = (p: Record<string, unknown>): string => JSON.stringify({ v: RELAY_PROTOCOL_VERSION, ...p })
const safeSend = (s: RelayPeerSocket | undefined, data: string | Uint8Array): void => { if (s) try { s.send(data) } catch { /* closing */ } }
const isEnc = (b: Uint8Array): boolean => b.byteLength >= RELAY_ENC_HEADER_BYTES + RELAY_GCM_TAG_BYTES && b[0] === RELAY_BINARY_VERSION && b[1] === RELAY_BINARY_TYPE_DATA

export function extractBearerSecret(header: string | null): string | undefined {
  const token = header === null ? undefined : /^Bearer\s+(.+)$/i.exec(header.trim())?.[1]?.trim()
  return token !== undefined && HOST_SECRET_RE.test(token) ? token : undefined
}
export async function hashHostSecret(roomId: string, hostSecret: string): Promise<string> {
  return Array.from(await sha256(UTF8.encode(`xerxes-relay-host-v1|${roomId}|${hostSecret}`)), b => b.toString(16).padStart(2, '0')).join('')
}
export async function verifyOrPinHostSecret(env: Pick<RelayRoomHostEnv, 'roomId' | 'getHostSecretHash' | 'setHostSecretHash'>, auth: string | null): Promise<HostAuthResult> {
  const secret = extractBearerSecret(auth)
  if (secret === undefined) return { ok: false, status: 401, error: 'unauthorized', message: 'Missing or malformed host authorization token.' }
  const presentedHex = await hashHostSecret(env.roomId, secret), storedHex = await env.getHostSecretHash()
  if (storedHex === undefined) { await env.setHostSecretHash(presentedHex); return { ok: true } }
  const stored = hexToBytes(storedHex), presented = hexToBytes(presentedHex)
  return stored && presented && constantTimeEqual(stored, presented) ? { ok: true } : { ok: false, status: 403, error: 'forbidden', message: 'Room is owned by another host.' }
}
export function relaySecurityHeaders(origin: string): Record<string, string> {
  const ws = origin.startsWith('https:') ? `wss://${origin.slice(8)}` : `ws://${origin.slice(7)}`
  return {
    'content-security-policy': `default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; img-src 'self' data:; font-src 'self'; connect-src 'self' ${ws}; manifest-src 'self'; worker-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'`,
    'x-content-type-options': 'nosniff', 'referrer-policy': 'no-referrer', 'x-frame-options': 'DENY', 'cross-origin-opener-policy': 'same-origin', 'permissions-policy': 'microphone=(self)',
  }
}
export const relayJsonResponse = (status: number, body: unknown, origin: string, extra: Record<string, string> = {}): Response =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store', ...relaySecurityHeaders(origin), ...extra } })
export function parseRelayUpgradeRoute(pathname: string): { readonly role: 'host' | 'client'; readonly roomId: string } | undefined {
  const role = pathname.startsWith(RELAY_HOST_WS_PREFIX) ? 'host' : pathname.startsWith(RELAY_CLIENT_WS_PREFIX) ? 'client' : undefined
  if (!role) return undefined
  const roomId = pathname.slice((role === 'host' ? RELAY_HOST_WS_PREFIX : RELAY_CLIENT_WS_PREFIX).length)
  return isRelayRoomId(roomId) ? { role, roomId } : undefined
}
export function clientOriginAllowed(request: Request): boolean {
  const origin = request.headers.get('origin')
  if (origin === null) return true
  if (!origin) return false
  try { return origin === new URL(request.url).origin } catch { return false }
}
export const newRelayClientId = (): string => `c_${randomBase64url(9)}`
export function announceHostOnline(roomId: string, host: RelayPeerSocket, clients: ReadonlyMap<string, RelayPeerSocket>): void {
  safeSend(host, wire({ t: 'host_ready', room_id: roomId }))
  const online = wire({ t: 'host_status', online: true })
  for (const [cid, client] of clients) { safeSend(host, wire({ t: 'peer_open', cid })); safeSend(client, online) }
}
export function announceHostOffline(clients: ReadonlyMap<string, RelayPeerSocket>): void {
  const offline = wire({ t: 'host_status', online: false }); for (const c of clients.values()) safeSend(c, offline)
}
export function announceClientJoined(cid: string, client: RelayPeerSocket, host: RelayPeerSocket | undefined): void {
  safeSend(client, wire({ t: 'host_status', online: host !== undefined })); if (host) safeSend(host, wire({ t: 'peer_open', cid }))
}
export const announceClientLeft = (cid: string, host: RelayPeerSocket | undefined): void => { if (host) safeSend(host, wire({ t: 'peer_close', cid })) }

export function routeRelayMessage(
  env: Pick<RelayRoomHostEnv, 'getHostSocket' | 'getClientSockets'>, sender: RelayPeerSocket, attachment: RelayPeerAttachment, message: string | ArrayBuffer | Uint8Array,
): void {
  if (attachment.role === 'client') {
    const cid = attachment.cid; if (!isRelayClientId(cid)) return sender.close(1008, 'missing client id')
    const host = env.getHostSocket()
    if (typeof message === 'string') {
      if (message.length > RELAY_MAX_CONTROL_BYTES) return sender.close(1009, 'control frame too large')
      let parsed: unknown; try { parsed = JSON.parse(message) as unknown } catch { return sender.close(1003, 'invalid control frame') }
      const hs = parseHandshakeMessage(parsed)
      if (!hs || (hs.t !== 'hello' && hs.t !== 'finish' && hs.t !== 'error')) return sender.close(1003, 'unsupported client control frame')
      return safeSend(host ?? sender, host ? wire({ t: 'peer_msg', cid, msg: hs }) : wire({ t: 'host_status', online: false }))
    }
    const bytes = message instanceof Uint8Array ? message : new Uint8Array(message)
    if (bytes.byteLength > RELAY_MAX_FRAME_BYTES) return sender.close(1009, 'frame too large')
    if (!isEnc(bytes)) return sender.close(1003, 'invalid encrypted frame')
    return safeSend(host ?? sender, host ? encodeHostMuxBinary(cid, bytes) : wire({ t: 'host_status', online: false }))
  }
  const clients = env.getClientSockets()
  if (typeof message === 'string') {
    if (message.length > RELAY_MAX_CONTROL_BYTES) return sender.close(1009, 'control frame too large')
    const frame = parseHostControlFrame(message); if (!frame) return sender.close(1003, 'invalid host control frame')
    if (frame.t === 'peer_msg') {
      if (frame.msg.t !== 'hello_ack' && frame.msg.t !== 'error') return sender.close(1003, 'unsupported host peer_msg')
      safeSend(clients.get(frame.cid), JSON.stringify(frame.msg))
    } else if (frame.t === 'peer_close') try { clients.get(frame.cid)?.close(1008, 'closed by host') } catch { /* ignore */ }
    return
  }
  const bytes = message instanceof Uint8Array ? message : new Uint8Array(message)
  if (bytes.byteLength > RELAY_MAX_FRAME_BYTES + 65) return sender.close(1009, 'frame too large')
  const muxed = decodeHostMuxBinary(bytes); if (!muxed) return sender.close(1003, 'invalid multiplexed frame')
  if (!isEnc(muxed.payload)) return sender.close(1003, 'invalid encrypted payload')
  safeSend(clients.get(muxed.clientId), muxed.payload)
}
