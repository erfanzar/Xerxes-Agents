// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Shared E2EE relay protocol definitions, validators, and binary codecs. Strictly browser-pure (`types: []`). */

import { compactObj, isPlainObject } from './wireSchema.js'

export const RELAY_PROTOCOL_VERSION = 1
export const RELAY_BINARY_VERSION = 1
export const RELAY_BINARY_TYPE_DATA = 1
export const RELAY_MAX_FRAME_BYTES = 1_572_864
export const RELAY_MAX_CONTROL_BYTES = 8_192
export const RELAY_ROOM_KEY_BYTES = 32
export const RELAY_NONCE_BYTES = 16
export const RELAY_ECDH_RAW_PUBLIC_BYTES = 65
export const RELAY_GCM_TAG_BYTES = 16
export const RELAY_ENC_HEADER_BYTES = 10
export const RELAY_HOST_WS_PREFIX = '/relay/v1/host/'
export const RELAY_CLIENT_WS_PREFIX = '/relay/v1/client/'
export const RELAY_WS_PATH = '/api/hub/v1/ws'

export const RELAY_ALLOWLISTED_HTTP_PATHS: readonly string[] = Object.freeze([
  '/api/hub/v1/pair/consume', '/api/hub/v1/session/refresh', '/api/hub/v1/session/logout', '/api/hub/v1/push/vapid-key', '/api/hub/v1/push/subscribe',
])
export const RELAY_ALLOWED_COOKIE_NAMES = ['__Host-xerxes_session', '__Host-xerxes_refresh'] as const
export type RelayCookieName = (typeof RELAY_ALLOWED_COOKIE_NAMES)[number]

const ROOM_ID_RE = /^[A-Za-z0-9_-]{16,64}$/
const CLIENT_ID_RE = /^[A-Za-z0-9_-]{1,64}$/
const PAIRING_ID_RE = /^[A-Za-z0-9_-]{4,100}$/
const PAIRING_CODE_RE = /^[A-Za-z0-9_-]{8,128}$/
const ROOM_KEY_B64URL_RE = /^[A-Za-z0-9_-]{43}$/
const SHORT_ID_RE = /^[A-Za-z0-9_-]{1,64}$/
const UTF8_ENCODER = new TextEncoder()
const UTF8_DECODER = new TextDecoder('utf-8', { fatal: true })

export const isRelayRoomId = (value: unknown): value is string => typeof value === 'string' && ROOM_ID_RE.test(value)
export const isRelayClientId = (value: unknown): value is string => typeof value === 'string' && CLIENT_ID_RE.test(value)
export const isRelayRoomKeyB64 = (value: unknown): value is string => typeof value === 'string' && ROOM_KEY_B64URL_RE.test(value)
export const isRelayHttpPathAllowed = (path: string): boolean => RELAY_ALLOWLISTED_HTTP_PATHS.includes(path)
export const isRelayCookieName = (name: string): name is RelayCookieName => name === '__Host-xerxes_session' || name === '__Host-xerxes_refresh'

const isLoopbackHost = (host: string): boolean => {
  const l = host.toLowerCase()
  return l === 'localhost' || l === '127.0.0.1' || l === '[::1]' || l === '::1'
}

export function normalizeRelayOrigin(raw: string): string {
  const trimmed = raw.trim()
  if (!trimmed) throw new Error('Relay origin is required')
  let url: URL
  try { url = new URL(trimmed.includes('://') ? trimmed : `https://${trimmed}`) }
  catch { throw new Error(`Invalid relay origin: ${JSON.stringify(raw)}`) }
  if (url.username || url.password) throw new Error('Relay origin must not contain credentials')
  if (url.search || url.hash) throw new Error('Relay origin must not contain a query or fragment')
  if (url.pathname && url.pathname !== '/') throw new Error('Relay origin must not contain a path')
  if (url.hostname.includes('*')) throw new Error('Relay origin must not contain wildcards')
  if (url.protocol === 'http:') {
    if (!isLoopbackHost(url.hostname)) throw new Error('Relay origin must use https:// (http:// is allowed only for loopback)')
  } else if (url.protocol !== 'https:') throw new Error('Relay origin must use https://')
  return url.origin
}

const wsOriginOf = (origin: string): string => {
  const n = normalizeRelayOrigin(origin)
  return n.startsWith('https:') ? `wss://${n.slice(8)}` : `ws://${n.slice(7)}`
}

export function relayHostWsUrl(origin: string, roomId: string): string {
  if (!isRelayRoomId(roomId)) throw new Error('Invalid relay room id')
  return `${wsOriginOf(origin)}${RELAY_HOST_WS_PREFIX}${roomId}`
}

export function relayClientWsUrl(origin: string, roomId: string): string {
  if (!isRelayRoomId(roomId)) throw new Error('Invalid relay room id')
  return `${wsOriginOf(origin)}${RELAY_CLIENT_WS_PREFIX}${roomId}`
}

// ── QR ticket ─────────────────────────────────────────────────────────

export interface RelayPairTicket { readonly roomId: string; readonly roomKey: string; readonly pairingId: string; readonly code: string }

export function encodeRelayPairFragment(t: RelayPairTicket): string {
  if (!isRelayRoomId(t.roomId)) throw new Error('Invalid relay room id')
  if (!isRelayRoomKeyB64(t.roomKey)) throw new Error('Invalid relay room key')
  if (!PAIRING_ID_RE.test(t.pairingId)) throw new Error('Invalid pairing id')
  if (!PAIRING_CODE_RE.test(t.code)) throw new Error('Invalid pairing code')
  return `r1.${t.roomId}.${t.roomKey}.${t.pairingId}.${t.code}`
}

export function parseRelayPairFragment(hash: string): RelayPairTicket | undefined {
  const body = hash.startsWith('#') ? hash.slice(1) : hash
  if (!body.startsWith('r1.') || body.length > 512) return undefined
  const parts = body.split('.')
  if (parts.length !== 5) return undefined
  const [, roomId, roomKey, pairingId, code] = parts
  if (!roomId || !roomKey || !pairingId || !code || !isRelayRoomId(roomId) || !isRelayRoomKeyB64(roomKey) || !PAIRING_ID_RE.test(pairingId) || !PAIRING_CODE_RE.test(code)) return undefined
  return { roomId, roomKey, pairingId, code }
}

// ── binary framing ────────────────────────────────────────────────────

export interface EncryptedRelayFrame { readonly seq: number; readonly ciphertext: Uint8Array<ArrayBuffer> }
export interface HostMuxBinaryFrame { readonly clientId: string; readonly payload: Uint8Array<ArrayBuffer> }

export function encodeEncryptedFrame(seq: number, ciphertext: Uint8Array): Uint8Array<ArrayBuffer> {
  if (!Number.isSafeInteger(seq) || seq < 1) throw new RangeError('Sequence number must be a positive safe integer')
  if (ciphertext.byteLength < RELAY_GCM_TAG_BYTES) throw new RangeError('Ciphertext shorter than GCM tag')
  const total = RELAY_ENC_HEADER_BYTES + ciphertext.byteLength
  if (total > RELAY_MAX_FRAME_BYTES) throw new RangeError('Encrypted relay frame exceeds maximum size')
  const buffer = new ArrayBuffer(total), out = new Uint8Array(buffer)
  out[0] = RELAY_BINARY_VERSION; out[1] = RELAY_BINARY_TYPE_DATA
  new DataView(buffer).setBigUint64(2, BigInt(seq), false)
  out.set(ciphertext, RELAY_ENC_HEADER_BYTES)
  return out
}

export function decodeEncryptedFrame(input: ArrayBuffer | Uint8Array): EncryptedRelayFrame | undefined {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input)
  if (bytes.byteLength < RELAY_ENC_HEADER_BYTES + RELAY_GCM_TAG_BYTES || bytes.byteLength > RELAY_MAX_FRAME_BYTES) return undefined
  if (bytes[0] !== RELAY_BINARY_VERSION || bytes[1] !== RELAY_BINARY_TYPE_DATA) return undefined
  const rawSeq = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getBigUint64(2, false)
  if (rawSeq < 1n || rawSeq > BigInt(Number.MAX_SAFE_INTEGER)) return undefined
  const copy = new Uint8Array(new ArrayBuffer(bytes.byteLength - RELAY_ENC_HEADER_BYTES))
  copy.set(bytes.subarray(RELAY_ENC_HEADER_BYTES))
  return { seq: Number(rawSeq), ciphertext: copy }
}

export function encodeHostMuxBinary(clientId: string, payload: Uint8Array): Uint8Array<ArrayBuffer> {
  if (!isRelayClientId(clientId)) throw new Error('Invalid relay client id')
  const cidBytes = UTF8_ENCODER.encode(clientId)
  if (cidBytes.byteLength < 1 || cidBytes.byteLength > 64) throw new RangeError('Invalid client id length')
  const total = 1 + cidBytes.byteLength + payload.byteLength
  if (total > RELAY_MAX_FRAME_BYTES + 65) throw new RangeError('Multiplexed relay frame exceeds maximum size')
  const buffer = new ArrayBuffer(total), out = new Uint8Array(buffer)
  out[0] = cidBytes.byteLength; out.set(cidBytes, 1); out.set(payload, 1 + cidBytes.byteLength)
  return out
}

export function decodeHostMuxBinary(input: ArrayBuffer | Uint8Array): HostMuxBinaryFrame | undefined {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input)
  if (bytes.byteLength < 2 || bytes.byteLength > RELAY_MAX_FRAME_BYTES + 65) return undefined
  const cidLen = bytes[0]!
  if (cidLen < 1 || cidLen > 64 || bytes.byteLength < 1 + cidLen + 1) return undefined
  let clientId: string
  try { clientId = UTF8_DECODER.decode(bytes.subarray(1, 1 + cidLen)) } catch { return undefined }
  if (!isRelayClientId(clientId)) return undefined
  const payload = new Uint8Array(new ArrayBuffer(bytes.byteLength - (1 + cidLen)))
  payload.set(bytes.subarray(1 + cidLen))
  return { clientId, payload }
}

// ── handshake, control & tunnel JSON ──────────────────────────────────

export type RelayHandshakeMessage =
  | { readonly v: 1; readonly t: 'hello'; readonly pk: string; readonly n: string; readonly mac: string }
  | { readonly v: 1; readonly t: 'hello_ack'; readonly pk: string; readonly n: string; readonly verify: string }
  | { readonly v: 1; readonly t: 'finish'; readonly verify: string }
  | { readonly v: 1; readonly t: 'error'; readonly code: string; readonly message: string }

export type RelayClientControlFrame = RelayHandshakeMessage | { readonly v: 1; readonly t: 'host_status'; readonly online: boolean }

export type RelayHostControlFrame =
  | { readonly v: 1; readonly t: 'host_ready'; readonly room_id: string }
  | { readonly v: 1; readonly t: 'peer_open'; readonly cid: string }
  | { readonly v: 1; readonly t: 'peer_close'; readonly cid: string }
  | { readonly v: 1; readonly t: 'peer_msg'; readonly cid: string; readonly msg: RelayHandshakeMessage }
  | { readonly v: 1; readonly t: 'error'; readonly code: string; readonly message: string }

export interface RelayCookieUpdate { readonly name: RelayCookieName; readonly value: string; readonly maxAge?: number }

export type RelayClientTunnelMessage =
  | { readonly ch: 'http_req'; readonly id: string; readonly method: 'GET' | 'POST' | 'DELETE'; readonly path: string; readonly csrf?: string; readonly cookie?: string; readonly body?: Readonly<Record<string, unknown>> }
  | { readonly ch: 'ws_open'; readonly sid: string; readonly cookie?: string }
  | { readonly ch: 'ws_msg'; readonly sid: string; readonly data: string }
  | { readonly ch: 'ws_close'; readonly sid: string; readonly code?: number; readonly reason?: string }
  | { readonly ch: 'ping'; readonly id: string }

export type RelayHostTunnelMessage =
  | { readonly ch: 'http_res'; readonly id: string; readonly status: number; readonly body: Readonly<Record<string, unknown>>; readonly cookies?: readonly RelayCookieUpdate[] }
  | { readonly ch: 'ws_opened'; readonly sid: string }
  | { readonly ch: 'ws_msg'; readonly sid: string; readonly data: string }
  | { readonly ch: 'ws_close'; readonly sid: string; readonly code: number; readonly reason: string }
  | { readonly ch: 'pong'; readonly id: string }

const boundedStr = (v: unknown, max: number): string | undefined => (typeof v === 'string' && v.length > 0 && v.length <= max ? v : undefined)
const parseShortId = (v: unknown): string | undefined => (typeof v === 'string' && SHORT_ID_RE.test(v) ? v : undefined)
const isCloseCode = (v: unknown): v is number => typeof v === 'number' && Number.isInteger(v) && v >= 1000 && v <= 4999
function parseJsonRecord(raw: string, maxLen?: number): Record<string, unknown> | undefined {
  if (maxLen !== undefined && raw.length > maxLen) return undefined
  try { const parsed: unknown = JSON.parse(raw); return isPlainObject(parsed) ? parsed : undefined } catch { return undefined }
}

export function parseHandshakeMessage(value: unknown): RelayHandshakeMessage | undefined {
  if (!isPlainObject(value) || value.v !== RELAY_PROTOCOL_VERSION) return undefined
  switch (value.t) {
    case 'hello': { const pk = boundedStr(value.pk, 128), n = boundedStr(value.n, 64), mac = boundedStr(value.mac, 64); return pk && n && mac ? { v: 1, t: 'hello', pk, n, mac } : undefined }
    case 'hello_ack': { const pk = boundedStr(value.pk, 128), n = boundedStr(value.n, 64), verify = boundedStr(value.verify, 64); return pk && n && verify ? { v: 1, t: 'hello_ack', pk, n, verify } : undefined }
    case 'finish': { const verify = boundedStr(value.verify, 64); return verify ? { v: 1, t: 'finish', verify } : undefined }
    case 'error': { const code = boundedStr(value.code, 64), message = boundedStr(value.message, 300); return code && message ? { v: 1, t: 'error', code, message } : undefined }
    default: return undefined
  }
}

export function parseClientControlFrame(raw: string): RelayClientControlFrame | undefined {
  const parsed = parseJsonRecord(raw, RELAY_MAX_CONTROL_BYTES)
  if (!parsed || parsed.v !== RELAY_PROTOCOL_VERSION) return undefined
  if (parsed.t === 'host_status' && typeof parsed.online === 'boolean') return { v: 1, t: 'host_status', online: parsed.online }
  return parseHandshakeMessage(parsed)
}

export function parseHostControlFrame(raw: string): RelayHostControlFrame | undefined {
  const parsed = parseJsonRecord(raw, RELAY_MAX_CONTROL_BYTES)
  if (!parsed || parsed.v !== RELAY_PROTOCOL_VERSION) return undefined
  switch (parsed.t) {
    case 'host_ready': return isRelayRoomId(parsed.room_id) ? { v: 1, t: 'host_ready', room_id: parsed.room_id } : undefined
    case 'peer_open': return isRelayClientId(parsed.cid) ? { v: 1, t: 'peer_open', cid: parsed.cid } : undefined
    case 'peer_close': return isRelayClientId(parsed.cid) ? { v: 1, t: 'peer_close', cid: parsed.cid } : undefined
    case 'peer_msg': {
      if (!isRelayClientId(parsed.cid)) return undefined
      const msg = parseHandshakeMessage(parsed.msg)
      return msg ? { v: 1, t: 'peer_msg', cid: parsed.cid, msg } : undefined
    }
    case 'error': { const code = boundedStr(parsed.code, 64), message = boundedStr(parsed.message, 300); return code && message ? { v: 1, t: 'error', code, message } : undefined }
    default: return undefined
  }
}

export function parseClientTunnelMessage(raw: string): RelayClientTunnelMessage | undefined {
  const p = parseJsonRecord(raw)
  if (!p) return undefined
  switch (p.ch) {
    case 'http_req': {
      const id = parseShortId(p.id), method = p.method, path = boundedStr(p.path, 256)
      if (!id || (method !== 'GET' && method !== 'POST' && method !== 'DELETE') || !path) return undefined
      const csrf = p.csrf === undefined ? undefined : boundedStr(p.csrf, 256)
      const cookie = p.cookie === undefined ? undefined : boundedStr(p.cookie, 4096)
      if ((p.csrf !== undefined && !csrf) || (p.cookie !== undefined && !cookie) || (p.body !== undefined && !isPlainObject(p.body))) return undefined
      return { ch: 'http_req', id, method, path, ...compactObj({ csrf, cookie, body: p.body as Record<string, unknown> | undefined }) }
    }
    case 'ws_open': {
      const sid = parseShortId(p.sid), cookie = p.cookie === undefined ? undefined : boundedStr(p.cookie, 4096)
      return sid && (p.cookie === undefined || cookie) ? { ch: 'ws_open', sid, ...compactObj({ cookie }) } : undefined
    }
    case 'ws_msg': {
      const sid = parseShortId(p.sid)
      return sid && typeof p.data === 'string' && p.data.length > 0 ? { ch: 'ws_msg', sid, data: p.data } : undefined
    }
    case 'ws_close': {
      const sid = parseShortId(p.sid)
      if (!sid || (p.code !== undefined && !isCloseCode(p.code))) return undefined
      if (p.reason !== undefined && typeof p.reason !== 'string') return undefined
      return { ch: 'ws_close', sid, ...compactObj({ code: p.code, reason: typeof p.reason === 'string' ? p.reason.slice(0, 200) : undefined }) }
    }
    case 'ping': { const id = parseShortId(p.id); return id ? { ch: 'ping', id } : undefined }
    default: return undefined
  }
}

export function parseHostTunnelMessage(raw: string): RelayHostTunnelMessage | undefined {
  const p = parseJsonRecord(raw)
  if (!p) return undefined
  switch (p.ch) {
    case 'http_res': {
      const id = parseShortId(p.id), status = p.status
      if (!id || typeof status !== 'number' || !Number.isInteger(status) || status < 200 || status > 599) return undefined
      let cookies: RelayCookieUpdate[] | undefined
      if (Array.isArray(p.cookies)) {
        cookies = []
        for (const item of p.cookies.slice(0, 4)) {
          if (!isPlainObject(item) || typeof item.name !== 'string' || !isRelayCookieName(item.name) || typeof item.value !== 'string' || item.value.length > 512) continue
          const maxAge = typeof item.maxAge === 'number' && Number.isFinite(item.maxAge) ? Math.max(0, Math.floor(item.maxAge)) : undefined
          cookies.push({ name: item.name, value: item.value, ...compactObj({ maxAge }) })
        }
      }
      return { ch: 'http_res', id, status, body: isPlainObject(p.body) ? p.body : {}, ...compactObj({ cookies }) }
    }
    case 'ws_opened': { const sid = parseShortId(p.sid); return sid ? { ch: 'ws_opened', sid } : undefined }
    case 'ws_msg': {
      const sid = parseShortId(p.sid)
      return sid && typeof p.data === 'string' && p.data.length > 0 ? { ch: 'ws_msg', sid, data: p.data } : undefined
    }
    case 'ws_close': {
      const sid = parseShortId(p.sid)
      return sid && isCloseCode(p.code) ? { ch: 'ws_close', sid, code: p.code, reason: typeof p.reason === 'string' ? p.reason.slice(0, 200) : '' } : undefined
    }
    case 'pong': { const id = parseShortId(p.id); return id ? { ch: 'pong', id } : undefined }
    default: return undefined
  }
}
