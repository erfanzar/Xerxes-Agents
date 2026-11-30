// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Runtime-agnostic, zero-knowledge relay room router shared by the Cloudflare
 * Worker Durable Object (`relay/src/index.ts`) and the local Bun test relay
 * (`localRelayServer.ts`).
 *
 * Uses Web Standards APIs only (`crypto.subtle`, `Uint8Array`, `Response`,
 * `Headers`), so it runs identically in Cloudflare Workers and Bun without
 * Node compatibility flags.
 */

import { constantTimeEqual, randomBase64url, sha256 } from '../client/relayCrypto.js'
import {
  RELAY_BINARY_TYPE_DATA,
  RELAY_BINARY_VERSION,
  RELAY_CLIENT_WS_PREFIX,
  RELAY_ENC_HEADER_BYTES,
  RELAY_GCM_TAG_BYTES,
  RELAY_HOST_WS_PREFIX,
  RELAY_MAX_CONTROL_BYTES,
  RELAY_MAX_FRAME_BYTES,
  RELAY_PROTOCOL_VERSION,
  decodeHostMuxBinary,
  encodeHostMuxBinary,
  isRelayClientId,
  isRelayRoomId,
  parseHandshakeMessage,
  parseHostControlFrame,
} from '../client/relayProtocol.js'

export const RELAY_MAX_CLIENTS_PER_ROOM = 16
const HOST_SECRET_RE = /^[A-Za-z0-9_-]{32,128}$/
const HOST_HASH_STORAGE_KEY = 'host_secret_hash_v1'
const UTF8_ENCODER = new TextEncoder()

export interface RelayPeerSocket {
  send(data: string | ArrayBuffer | Uint8Array): void
  close(code?: number, reason?: string): void
}

export interface RelayPeerAttachment {
  readonly role: 'host' | 'client'
  readonly cid?: string
}

export interface RelayRoomHostEnv {
  readonly roomId: string
  getHostSecretHash(): Promise<string | undefined>
  setHostSecretHash(hashHex: string): Promise<void>
  getHostSocket(): RelayPeerSocket | undefined
  getClientSockets(): ReadonlyMap<string, RelayPeerSocket>
}

function bytesToHex(bytes: Uint8Array): string {
  let out = ''
  for (const byte of bytes) out += byte.toString(16).padStart(2, '0')
  return out
}

function hexToBytes(hex: string): Uint8Array | undefined {
  if (!/^[0-9a-f]{64}$/.test(hex)) return undefined
  const out = new Uint8Array(32)
  for (let index = 0; index < 32; index += 1) {
    out[index] = Number.parseInt(hex.slice(index * 2, index * 2 + 2), 16)
  }
  return out
}

export function extractBearerSecret(header: string | null): string | undefined {
  if (header === null) return undefined
  const match = /^Bearer\s+(.+)$/i.exec(header.trim())
  const token = match?.[1]?.trim()
  return token !== undefined && HOST_SECRET_RE.test(token) ? token : undefined
}

export async function hashHostSecret(roomId: string, hostSecret: string): Promise<string> {
  const digest = await sha256(UTF8_ENCODER.encode(`xerxes-relay-host-v1|${roomId}|${hostSecret}`))
  return bytesToHex(digest)
}

export type HostAuthResult =
  | { readonly ok: true }
  | { readonly ok: false; readonly status: 401 | 403; readonly error: string; readonly message: string }

/**
 * Verify (or pin on first use) the host's SHA-256 secret hash for this room.
 * The relay never persists the raw secret.
 */
export async function verifyOrPinHostSecret(
  env: Pick<RelayRoomHostEnv, 'roomId' | 'getHostSecretHash' | 'setHostSecretHash'>,
  authorizationHeader: string | null,
): Promise<HostAuthResult> {
  const secret = extractBearerSecret(authorizationHeader)
  if (secret === undefined) {
    return { ok: false, status: 401, error: 'unauthorized', message: 'Missing or malformed host authorization token.' }
  }
  const presentedHex = await hashHostSecret(env.roomId, secret)
  const storedHex = await env.getHostSecretHash()
  if (storedHex === undefined) {
    await env.setHostSecretHash(presentedHex)
    return { ok: true }
  }
  const storedBytes = hexToBytes(storedHex)
  const presentedBytes = hexToBytes(presentedHex)
  if (storedBytes === undefined || presentedBytes === undefined || !constantTimeEqual(storedBytes, presentedBytes)) {
    return { ok: false, status: 403, error: 'forbidden', message: 'Room is owned by another host.' }
  }
  return { ok: true }
}

export function relaySecurityHeaders(origin: string): Record<string, string> {
  const wsOrigin = origin.startsWith('https:')
    ? `wss://${origin.slice('https://'.length)}`
    : `ws://${origin.slice('http://'.length)}`
  return {
    'content-security-policy': [
      "default-src 'self'",
      "script-src 'self' 'wasm-unsafe-eval'",
      "style-src 'self'",
      "img-src 'self' data:",
      "font-src 'self'",
      `connect-src 'self' ${wsOrigin}`,
      "manifest-src 'self'",
      "worker-src 'self'",
      "object-src 'none'",
      "base-uri 'none'",
      "form-action 'self'",
      "frame-ancestors 'none'",
    ].join('; '),
    'x-content-type-options': 'nosniff',
    'referrer-policy': 'no-referrer',
    'x-frame-options': 'DENY',
    'cross-origin-opener-policy': 'same-origin',
    'permissions-policy': 'microphone=(self)',
  }
}

export function relayJsonResponse(status: number, body: unknown, origin: string, extraHeaders: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      'content-type': 'application/json; charset=utf-8',
      'cache-control': 'no-store',
      ...relaySecurityHeaders(origin),
      ...extraHeaders,
    },
  })
}

export function parseRelayUpgradeRoute(pathname: string): { readonly role: 'host' | 'client'; readonly roomId: string } | undefined {
  if (pathname.startsWith(RELAY_HOST_WS_PREFIX)) {
    const roomId = pathname.slice(RELAY_HOST_WS_PREFIX.length)
    return isRelayRoomId(roomId) ? { role: 'host', roomId } : undefined
  }
  if (pathname.startsWith(RELAY_CLIENT_WS_PREFIX)) {
    const roomId = pathname.slice(RELAY_CLIENT_WS_PREFIX.length)
    return isRelayRoomId(roomId) ? { role: 'client', roomId } : undefined
  }
  return undefined
}

export function clientOriginAllowed(request: Request): boolean {
  const origin = request.headers.get('origin')
  if (origin === null) return true
  if (origin === '') return false
  try {
    return origin === new URL(request.url).origin
  } catch {
    return false
  }
}

export function newRelayClientId(): string {
  return `c_${randomBase64url(9)}`
}

export const RELAY_HOST_HASH_KEY = HOST_HASH_STORAGE_KEY

function safeSend(socket: RelayPeerSocket | undefined, data: string | Uint8Array): void {
  if (socket === undefined) return
  try { socket.send(data) } catch { /* socket closing */ }
}

/** Notify waiting phones and announce waiting peers to a newly attached host. */
export function announceHostOnline(roomId: string, host: RelayPeerSocket, clients: ReadonlyMap<string, RelayPeerSocket>): void {
  safeSend(host, JSON.stringify({ v: RELAY_PROTOCOL_VERSION, t: 'host_ready', room_id: roomId }))
  const statusOnline = JSON.stringify({ v: RELAY_PROTOCOL_VERSION, t: 'host_status', online: true })
  for (const [cid, client] of clients) {
    safeSend(host, JSON.stringify({ v: RELAY_PROTOCOL_VERSION, t: 'peer_open', cid }))
    safeSend(client, statusOnline)
  }
}

/** Notify all waiting phones when the active host disconnects. */
export function announceHostOffline(clients: ReadonlyMap<string, RelayPeerSocket>): void {
  const statusOffline = JSON.stringify({ v: RELAY_PROTOCOL_VERSION, t: 'host_status', online: false })
  for (const client of clients.values()) safeSend(client, statusOffline)
}

/** Notify a newly connected phone of host availability, and inform the host. */
export function announceClientJoined(cid: string, client: RelayPeerSocket, host: RelayPeerSocket | undefined): void {
  safeSend(client, JSON.stringify({ v: RELAY_PROTOCOL_VERSION, t: 'host_status', online: host !== undefined }))
  if (host !== undefined) {
    safeSend(host, JSON.stringify({ v: RELAY_PROTOCOL_VERSION, t: 'peer_open', cid }))
  }
}

/** Inform the host that a phone disconnected. */
export function announceClientLeft(cid: string, host: RelayPeerSocket | undefined): void {
  if (host !== undefined) {
    safeSend(host, JSON.stringify({ v: RELAY_PROTOCOL_VERSION, t: 'peer_close', cid }))
  }
}

/** Route one message from a connected host or client socket. */
export function routeRelayMessage(
  env: Pick<RelayRoomHostEnv, 'getHostSocket' | 'getClientSockets'>,
  sender: RelayPeerSocket,
  attachment: RelayPeerAttachment,
  message: string | ArrayBuffer | Uint8Array,
): void {
  if (attachment.role === 'client') {
    const cid = attachment.cid
    if (!isRelayClientId(cid)) {
      sender.close(1008, 'missing client id')
      return
    }
    const host = env.getHostSocket()
    if (typeof message === 'string') {
      if (message.length > RELAY_MAX_CONTROL_BYTES) {
        sender.close(1009, 'control frame too large')
        return
      }
      let parsed: unknown
      try { parsed = JSON.parse(message) as unknown } catch {
        sender.close(1003, 'invalid control frame')
        return
      }
      const handshake = parseHandshakeMessage(parsed)
      if (handshake === undefined || (handshake.t !== 'hello' && handshake.t !== 'finish' && handshake.t !== 'error')) {
        sender.close(1003, 'unsupported client control frame')
        return
      }
      if (host === undefined) {
        safeSend(sender, JSON.stringify({ v: RELAY_PROTOCOL_VERSION, t: 'host_status', online: false }))
        return
      }
      safeSend(host, JSON.stringify({ v: RELAY_PROTOCOL_VERSION, t: 'peer_msg', cid, msg: handshake }))
      return
    }

    const bytes = message instanceof Uint8Array ? message : new Uint8Array(message)
    if (bytes.byteLength > RELAY_MAX_FRAME_BYTES) {
      sender.close(1009, 'frame too large')
      return
    }
    if (bytes.byteLength < RELAY_ENC_HEADER_BYTES + RELAY_GCM_TAG_BYTES || bytes[0] !== RELAY_BINARY_VERSION || bytes[1] !== RELAY_BINARY_TYPE_DATA) {
      sender.close(1003, 'invalid encrypted frame')
      return
    }
    if (host === undefined) {
      safeSend(sender, JSON.stringify({ v: RELAY_PROTOCOL_VERSION, t: 'host_status', online: false }))
      return
    }
    safeSend(host, encodeHostMuxBinary(cid, bytes))
    return
  }

  // Host -> Client
  const clients = env.getClientSockets()
  if (typeof message === 'string') {
    if (message.length > RELAY_MAX_CONTROL_BYTES) {
      sender.close(1009, 'control frame too large')
      return
    }
    const frame = parseHostControlFrame(message)
    if (frame === undefined) {
      sender.close(1003, 'invalid host control frame')
      return
    }
    if (frame.t === 'peer_msg') {
      if (frame.msg.t !== 'hello_ack' && frame.msg.t !== 'error') {
        sender.close(1003, 'unsupported host peer_msg')
        return
      }
      safeSend(clients.get(frame.cid), JSON.stringify(frame.msg))
      return
    }
    if (frame.t === 'peer_close') {
      try { clients.get(frame.cid)?.close(1008, 'closed by host') } catch { /* ignore */ }
      return
    }
    return
  }

  const bytes = message instanceof Uint8Array ? message : new Uint8Array(message)
  if (bytes.byteLength > RELAY_MAX_FRAME_BYTES + 65) {
    sender.close(1009, 'frame too large')
    return
  }
  const muxed = decodeHostMuxBinary(bytes)
  if (muxed === undefined) {
    sender.close(1003, 'invalid multiplexed frame')
    return
  }
  if (
    muxed.payload.byteLength < RELAY_ENC_HEADER_BYTES + RELAY_GCM_TAG_BYTES
    || muxed.payload[0] !== RELAY_BINARY_VERSION
    || muxed.payload[1] !== RELAY_BINARY_TYPE_DATA
  ) {
    sender.close(1003, 'invalid encrypted payload')
    return
  }
  safeSend(clients.get(muxed.clientId), muxed.payload)
}
