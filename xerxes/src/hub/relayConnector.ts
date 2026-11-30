// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Outbound host-side connector from a local loopback Hub (`127.0.0.1:<port>`)
 * to a zero-knowledge Cloudflare Worker E2EE relay (`wss://<relay>/relay/v1/host/<roomId>`).
 *
 * Security invariants:
 * - Authenticates to the relay Durable Object with `Authorization: Bearer <hostSecret>`.
 * - Verifies each peer's `c_hello` HMAC-SHA-256 under `roomKey` BEFORE generating ECDH keys.
 * - Evicts unauthenticated peers after `HANDSHAKE_TIMEOUT_MS` so idle sockets cannot exhaust slots.
 * - Derives per-peer forward-secret AES-256-GCM keys via ECDH P-256 + PSK + HKDF-SHA-256.
 * - Never exposes `roomKey`, session tokens, cookies, or Hub v1 frames to the relay.
 * - Forwards ONLY strictly allowlisted Hub HTTP paths and `/api/hub/v1/ws` to the
 *   local loopback Hub, filtering cookies exclusively to `__Host-xerxes_session` and
 *   `__Host-xerxes_refresh`.
 */

import {
  RelayCipher,
  decodeEcdhPublicKey,
  decodeNonce,
  decodeRoomKey,
  deriveRelaySession,
  generateEphemeralKeyPair,
  randomBase64url,
  verifyHelloMac,
  verifyTagB64,
} from '../client/relayCrypto.js'
import {
  RELAY_MAX_FRAME_BYTES,
  RELAY_NONCE_BYTES,
  RELAY_PROTOCOL_VERSION,
  RELAY_WS_PATH,
  decodeHostMuxBinary,
  encodeHostMuxBinary,
  isRelayCookieName,
  isRelayHttpPathAllowed,
  isRelayRoomId,
  normalizeRelayOrigin,
  parseClientTunnelMessage,
  parseHostControlFrame,
  relayHostWsUrl,
  type RelayClientTunnelMessage,
  type RelayCookieUpdate,
  type RelayHandshakeMessage,
  type RelayHostTunnelMessage,
} from '../client/relayProtocol.js'

const MAX_PEERS = 16
const MAX_VIRTUAL_SOCKETS_PER_PEER = 4
const MAX_INFLIGHT_HTTP_PER_PEER = 8
const HANDSHAKE_TIMEOUT_MS = 15_000
const LOCAL_HTTP_TIMEOUT_MS = 15_000
const RECONNECT_BASE_MS = 1_000
const RECONNECT_MAX_MS = 30_000
const COOKIE_VALUE_RE = /^[A-Za-z0-9._~-]{1,512}$/
const CSRF_RE = /^[A-Za-z0-9._~-]{1,256}$/
const UTF8_ENCODER = new TextEncoder()

/** WHATWG WebSocket.close only allows 1000 or 3000..4999 and reasons <= 123 UTF-8 bytes. */
function sanitizeCloseArgs(code?: number, reason?: string): { readonly code: number; readonly reason: string } {
  const safeCode = code === 1000 || (typeof code === 'number' && Number.isInteger(code) && code >= 3000 && code <= 4999)
    ? code
    : 1000
  let safeReason = reason ?? ''
  while (UTF8_ENCODER.encode(safeReason).byteLength > 123) {
    safeReason = safeReason.slice(0, -1)
  }
  return { code: safeCode, reason: safeReason }
}

export interface RelayConnectorSocketHandlers {
  open(): void
  text(data: string): void
  binary(data: Uint8Array): void
  close(code: number, reason: string): void
  error(message: string): void
}

export interface RelayConnectorSocket {
  sendText(data: string): void
  sendBinary(data: Uint8Array<ArrayBuffer>): void
  close(code?: number, reason?: string): void
}

export type RelayConnectorSocketFactory = (
  url: string,
  headers: Readonly<Record<string, string>>,
  handlers: RelayConnectorSocketHandlers,
) => RelayConnectorSocket

export type LocalHubFetch = (url: string, init: RequestInit) => Promise<Response>

export interface HubRelayConnectorOptions {
  readonly relayOrigin: string
  readonly roomId: string
  readonly hostSecret: string
  readonly roomKey: string
  /** Local loopback Hub origin, e.g. `http://127.0.0.1:8737`. */
  readonly localHubOrigin: string
  readonly createSocket?: RelayConnectorSocketFactory
  readonly localFetch?: LocalHubFetch
  readonly handshakeTimeoutMs?: number
  readonly onReady?: (roomId: string) => void
  readonly onDisconnect?: (code: number, reason: string) => void
  readonly onError?: (error: unknown, context: string) => void
  readonly random?: () => number
}

interface PeerState {
  readonly cid: string
  handshake: 'awaiting_hello' | 'processing_hello' | 'awaiting_finish' | 'ready'
  handshakeTimer: ReturnType<typeof setTimeout> | undefined
  expectedClientVerify: string | undefined
  cipher: RelayCipher | undefined
  sendChain: Promise<void>
  recvChain: Promise<void>
  inflightHttp: number
  readonly localSockets: Map<string, { socket: RelayConnectorSocket; opened: boolean; closed: boolean }>
}

// Bun's WebSocket supports request headers; DOM typings only list protocols.
const BunWebSocket = WebSocket as unknown as new (url: string, options: { headers: Record<string, string> }) => WebSocket

export const bunRelayConnectorSocketFactory: RelayConnectorSocketFactory = (url, headers, handlers) => {
  const socket = new BunWebSocket(url, { headers: { ...headers } })
  socket.binaryType = 'arraybuffer'
  socket.addEventListener('open', () => handlers.open())
  socket.addEventListener('message', event => {
    if (typeof event.data === 'string') {
      handlers.text(event.data)
    } else if (event.data instanceof ArrayBuffer) {
      handlers.binary(new Uint8Array(event.data))
    } else if (event.data instanceof Uint8Array) {
      handlers.binary(event.data)
    }
  })
  socket.addEventListener('close', event => handlers.close(event.code, event.reason))
  socket.addEventListener('error', () => handlers.error('WebSocket transport error'))
  return {
    sendText: data => socket.send(data),
    sendBinary: data => socket.send(data),
    close: (code, reason) => {
      const safe = sanitizeCloseArgs(code, reason)
      try {
        socket.close(safe.code, safe.reason)
      } catch {
        try { socket.close(1000) } catch { /* already closed */ }
      }
    },
  }
}

export function filterAllowedCookies(raw: string | undefined): string | undefined {
  if (raw === undefined || raw.trim() === '') return undefined
  const kept: string[] = []
  const seen = new Set<string>()
  for (const part of raw.split(';')) {
    const idx = part.indexOf('=')
    if (idx <= 0) continue
    const name = part.slice(0, idx).trim()
    const value = part.slice(idx + 1).trim()
    if (!isRelayCookieName(name) || seen.has(name) || !COOKIE_VALUE_RE.test(value)) continue
    seen.add(name)
    kept.push(`${name}=${value}`)
  }
  return kept.length > 0 ? kept.join('; ') : undefined
}

export function extractRelayCookiesFromResponse(response: Response): RelayCookieUpdate[] {
  const headers = response.headers as Headers & { getSetCookie?: () => string[] }
  const lines = typeof headers.getSetCookie === 'function' ? headers.getSetCookie() : []
  const out: RelayCookieUpdate[] = []
  for (const line of lines) {
    const parts = line.split(';').map(part => part.trim())
    const pair = parts[0]
    if (pair === undefined) continue
    const eq = pair.indexOf('=')
    if (eq <= 0) continue
    const name = pair.slice(0, eq).trim()
    const value = pair.slice(eq + 1).trim()
    if (!isRelayCookieName(name)) continue
    let maxAge: number | undefined
    for (const attr of parts.slice(1)) {
      const match = /^max-age\s*=\s*(-?\d+)$/i.exec(attr)
      if (match?.[1] !== undefined) {
        maxAge = Math.max(0, Number.parseInt(match[1], 10))
      }
    }
    out.push({ name, value, ...(maxAge === undefined ? {} : { maxAge }) })
  }
  return out
}

export class HubRelayConnector {
  private readonly relayOrigin: string
  private readonly roomId: string
  private readonly hostSecret: string
  private readonly roomKey: Uint8Array<ArrayBuffer>
  private readonly localHubOrigin: string
  private readonly localWsUrl: string
  private readonly forwardedOrigin: string
  private readonly relayWsUrl: string
  private readonly createSocket: RelayConnectorSocketFactory
  private readonly localFetch: LocalHubFetch
  private readonly handshakeTimeoutMs: number
  private readonly random: () => number

  private socket: RelayConnectorSocket | undefined
  private generation = 0
  private attempt = 0
  private reconnectTimer: ReturnType<typeof setTimeout> | undefined
  private stopped = false
  private readyFlag = false
  private readonly peers = new Map<string, PeerState>()
  private readonly readyWaiters = new Set<{ resolve: () => void; reject: (error: Error) => void }>()

  constructor(private readonly options: HubRelayConnectorOptions) {
    this.relayOrigin = normalizeRelayOrigin(options.relayOrigin)
    if (!isRelayRoomId(options.roomId)) throw new Error('Invalid relay room id')
    const decodedKey = decodeRoomKey(options.roomKey)
    if (decodedKey === undefined) throw new Error('Invalid relay room key')
    this.roomId = options.roomId
    this.hostSecret = options.hostSecret
    this.roomKey = decodedKey
    this.localHubOrigin = options.localHubOrigin.replace(/\/+$/, '')
    this.localWsUrl = `${this.localHubOrigin.replace(/^http/, 'ws')}${RELAY_WS_PATH}`
    // Production Cloudflare relays use https:// (registered in HubServer publicOrigins).
    // Local http:// test relays forward the loopback Hub's own origin so exposure stays strict HTTPS.
    this.forwardedOrigin = this.relayOrigin.startsWith('https://') ? this.relayOrigin : this.localHubOrigin
    this.relayWsUrl = relayHostWsUrl(this.relayOrigin, this.roomId)
    this.createSocket = options.createSocket ?? bunRelayConnectorSocketFactory
    this.localFetch = options.localFetch ?? ((url, init) => fetch(url, init))
    this.handshakeTimeoutMs = options.handshakeTimeoutMs ?? HANDSHAKE_TIMEOUT_MS
    this.random = options.random ?? Math.random
  }

  get connected(): boolean {
    return this.readyFlag
  }

  get peerCount(): number {
    return this.peers.size
  }

  get readyPeerCount(): number {
    let ready = 0
    for (const peer of this.peers.values()) {
      if (peer.handshake === 'ready') ready += 1
    }
    return ready
  }

  start(): void {
    if (this.stopped || this.socket !== undefined) return
    this.connect()
  }

  waitReady(timeoutMs = 15_000): Promise<void> {
    if (this.stopped) return Promise.reject(new Error('Relay connector stopped'))
    if (this.readyFlag) return Promise.resolve()
    return new Promise<void>((resolve, reject) => {
      let settled = false
      const waiter = {
        resolve: () => {
          if (settled) return
          settled = true
          clearTimeout(timer)
          this.readyWaiters.delete(waiter)
          resolve()
        },
        reject: (error: Error) => {
          if (settled) return
          settled = true
          clearTimeout(timer)
          this.readyWaiters.delete(waiter)
          reject(error)
        },
      }
      const timer = setTimeout(() => {
        waiter.reject(new Error(`Timed out connecting to relay ${this.relayOrigin}`))
      }, timeoutMs)
      timer.unref?.()
      this.readyWaiters.add(waiter)
    })
  }

  close(): void {
    if (this.stopped) return
    this.stopped = true
    if (this.reconnectTimer !== undefined) {
      clearTimeout(this.reconnectTimer)
      this.reconnectTimer = undefined
    }
    const current = this.socket
    this.teardownConnection()
    try { current?.close(1000, 'host shutting down') } catch { /* ignore */ }
    for (const waiter of [...this.readyWaiters]) waiter.reject(new Error('Relay connector stopped'))
    this.readyWaiters.clear()
  }

  private connect(): void {
    if (this.stopped || this.socket !== undefined) return
    const gen = ++this.generation
    this.readyFlag = false
    try {
      this.socket = this.createSocket(
        this.relayWsUrl,
        { authorization: `Bearer ${this.hostSecret}` },
        {
          open: () => {
            if (gen !== this.generation || this.stopped) return
            this.attempt = 0
          },
          text: data => {
            if (gen !== this.generation || this.stopped) return
            this.onControlText(gen, data)
          },
          binary: data => {
            if (gen !== this.generation || this.stopped) return
            this.onBinary(gen, data)
          },
          close: (code, reason) => {
            if (gen !== this.generation) return
            this.teardownConnection()
            this.options.onDisconnect?.(code, reason)
            if (!this.stopped) this.scheduleReconnect()
          },
          error: message => {
            if (gen !== this.generation) return
            this.options.onError?.(new Error(message), 'relay socket')
          },
        },
      )
    } catch (error) {
      this.options.onError?.(error, 'relay connect')
      this.scheduleReconnect()
    }
  }

  private scheduleReconnect(): void {
    if (this.stopped) return
    if (this.reconnectTimer !== undefined) clearTimeout(this.reconnectTimer)
    this.attempt += 1
    const step = Math.min(RECONNECT_MAX_MS, RECONNECT_BASE_MS * 2 ** Math.max(0, this.attempt - 1))
    const delay = Math.round(step / 2 + this.random() * (step / 2))
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = undefined
      if (!this.stopped) this.connect()
    }, delay)
    this.reconnectTimer.unref?.()
  }

  private teardownConnection(): void {
    this.generation += 1
    this.socket = undefined
    this.readyFlag = false
    for (const cid of [...this.peers.keys()]) this.dropPeer(cid, false)
  }

  private createPeer(gen: number, cid: string): PeerState {
    const peer: PeerState = {
      cid,
      handshake: 'awaiting_hello',
      handshakeTimer: undefined,
      expectedClientVerify: undefined,
      cipher: undefined,
      sendChain: Promise.resolve(),
      recvChain: Promise.resolve(),
      inflightHttp: 0,
      localSockets: new Map(),
    }
    const timer = setTimeout(() => {
      if (gen === this.generation && this.peers.get(cid) === peer && peer.handshake !== 'ready') {
        this.failPeer(cid, 'handshake_timeout', 'E2EE handshake timed out.')
      }
    }, this.handshakeTimeoutMs)
    timer.unref?.()
    peer.handshakeTimer = timer
    return peer
  }

  private clearHandshakeTimer(peer: PeerState): void {
    if (peer.handshakeTimer !== undefined) {
      clearTimeout(peer.handshakeTimer)
      peer.handshakeTimer = undefined
    }
  }

  private dropPeer(cid: string, notifyRelay: boolean): void {
    const peer = this.peers.get(cid)
    if (peer === undefined) return
    this.peers.delete(cid)
    this.clearHandshakeTimer(peer)
    for (const entry of peer.localSockets.values()) {
      entry.closed = true
      try { entry.socket.close(1000, 'peer disconnected') } catch { /* ignore */ }
    }
    peer.localSockets.clear()
    if (notifyRelay && this.socket !== undefined) {
      try { this.socket.sendText(JSON.stringify({ v: RELAY_PROTOCOL_VERSION, t: 'peer_close', cid })) } catch { /* ignore */ }
    }
  }

  private sendPeerHandshake(cid: string, msg: RelayHandshakeMessage): void {
    if (this.socket === undefined) return
    try {
      this.socket.sendText(JSON.stringify({ v: RELAY_PROTOCOL_VERSION, t: 'peer_msg', cid, msg }))
    } catch { /* ignore */ }
  }

  private failPeer(cid: string, code: string, message: string): void {
    this.sendPeerHandshake(cid, { v: RELAY_PROTOCOL_VERSION, t: 'error', code, message })
    this.dropPeer(cid, true)
  }

  private onControlText(gen: number, raw: string): void {
    const frame = parseHostControlFrame(raw)
    if (frame === undefined) {
      this.options.onError?.(new Error('Malformed host control frame from relay'), 'relay control')
      return
    }
    switch (frame.t) {
      case 'host_ready': {
        this.readyFlag = true
        for (const waiter of [...this.readyWaiters]) waiter.resolve()
        this.readyWaiters.clear()
        this.options.onReady?.(frame.room_id)
        return
      }
      case 'peer_open': {
        if (this.peers.size >= MAX_PEERS && !this.peers.has(frame.cid)) {
          this.failPeer(frame.cid, 'too_many_peers', 'Too many connected phones.')
          return
        }
        this.dropPeer(frame.cid, false)
        this.peers.set(frame.cid, this.createPeer(gen, frame.cid))
        return
      }
      case 'peer_close': {
        this.dropPeer(frame.cid, false)
        return
      }
      case 'peer_msg': {
        void this.handlePeerHandshake(gen, frame.cid, frame.msg)
        return
      }
      case 'error': {
        this.options.onError?.(new Error(`${frame.code}: ${frame.message}`), 'relay error')
        return
      }
    }
  }

  private async handlePeerHandshake(gen: number, cid: string, msg: RelayHandshakeMessage): Promise<void> {
    let peer = this.peers.get(cid)
    if (peer === undefined && msg.t === 'hello') {
      if (this.peers.size >= MAX_PEERS) {
        this.failPeer(cid, 'too_many_peers', 'Too many connected phones.')
        return
      }
      peer = this.createPeer(gen, cid)
      this.peers.set(cid, peer)
    }
    if (peer === undefined) return

    if (msg.t === 'hello') {
      if (peer.handshake !== 'awaiting_hello') {
        this.failPeer(cid, 'invalid_state', 'Duplicate handshake hello.')
        return
      }
      // Transition synchronously before any await so concurrent hellos cannot race.
      peer.handshake = 'processing_hello'
      const peerPublicKeyRaw = decodeEcdhPublicKey(msg.pk)
      if (peerPublicKeyRaw === undefined || decodeNonce(msg.n) === undefined) {
        this.failPeer(cid, 'invalid_handshake', 'Invalid client handshake key or nonce.')
        return
      }
      const macOk = await verifyHelloMac(this.roomKey, this.roomId, msg.pk, msg.n, msg.mac)
      if (gen !== this.generation || this.peers.get(cid) !== peer) return
      if (!macOk) {
        this.failPeer(cid, 'unauthorized', 'Invalid room key.')
        return
      }
      try {
        const pair = await generateEphemeralKeyPair()
        const serverNonceB64 = randomBase64url(RELAY_NONCE_BYTES)
        const derived = await deriveRelaySession({
          roomKey: this.roomKey,
          roomId: this.roomId,
          role: 'host',
          localPrivateKey: pair.privateKey,
          peerPublicKeyRaw,
          clientPkB64: msg.pk,
          clientNonceB64: msg.n,
          serverPkB64: pair.publicKeyB64,
          serverNonceB64,
        })
        if (gen !== this.generation || this.peers.get(cid) !== peer) return
        peer.cipher = derived.cipher
        peer.expectedClientVerify = derived.clientVerifyB64
        peer.handshake = 'awaiting_finish'
        this.sendPeerHandshake(cid, {
          v: RELAY_PROTOCOL_VERSION,
          t: 'hello_ack',
          pk: pair.publicKeyB64,
          n: serverNonceB64,
          verify: derived.serverVerifyB64,
        })
      } catch (error) {
        if (gen !== this.generation || this.peers.get(cid) !== peer) return
        this.options.onError?.(error, 'peer handshake')
        this.failPeer(cid, 'handshake_failed', 'E2EE handshake failed.')
      }
      return
    }

    if (msg.t === 'finish') {
      if (peer.handshake !== 'awaiting_finish' || peer.expectedClientVerify === undefined) {
        this.failPeer(cid, 'invalid_state', 'Unexpected handshake finish.')
        return
      }
      if (!verifyTagB64(peer.expectedClientVerify, msg.verify)) {
        this.failPeer(cid, 'unauthorized', 'Client verification tag mismatch.')
        return
      }
      peer.expectedClientVerify = undefined
      peer.handshake = 'ready'
      this.clearHandshakeTimer(peer)
      return
    }

    if (msg.t === 'error') {
      this.dropPeer(cid, false)
    }
  }

  private onBinary(gen: number, raw: Uint8Array): void {
    if (raw.byteLength > RELAY_MAX_FRAME_BYTES + 65) return
    const muxed = decodeHostMuxBinary(raw)
    if (muxed === undefined) return
    const peer = this.peers.get(muxed.clientId)
    if (peer === undefined) {
      this.failPeer(muxed.clientId, 'invalid_state', 'Encrypted data before handshake completed.')
      return
    }
    if (peer.handshake === 'awaiting_hello') {
      // Stale in-flight frames from a superseded host may arrive before the phone
      // processes `host_status(online: true)`. Drop them silently; handshakeTimer
      // still evicts peers that never complete a valid E2EE handshake.
      return
    }
    if (peer.handshake !== 'ready' || peer.cipher === undefined) {
      this.failPeer(muxed.clientId, 'invalid_state', 'Encrypted data before handshake completed.')
      return
    }
    const cipher = peer.cipher
    peer.recvChain = peer.recvChain.then(async () => {
      if (gen !== this.generation || this.peers.get(peer.cid) !== peer) return
      let plaintext: string
      try {
        plaintext = await cipher.decryptFrame(muxed.payload)
      } catch (error) {
        if (gen === this.generation && this.peers.get(peer.cid) === peer) {
          this.options.onError?.(error, 'peer decrypt')
          this.failPeer(peer.cid, 'decrypt_failed', 'Frame authentication failed.')
        }
        return
      }
      const message = parseClientTunnelMessage(plaintext)
      if (message === undefined) {
        if (gen === this.generation && this.peers.get(peer.cid) === peer) {
          this.failPeer(peer.cid, 'invalid_frame', 'Malformed tunneled message.')
        }
        return
      }
      try {
        this.handleTunnelMessage(gen, peer, message)
      } catch (error) {
        if (gen === this.generation && this.peers.get(peer.cid) === peer) {
          this.options.onError?.(error, 'peer tunnel dispatch')
          this.failPeer(peer.cid, 'internal', 'Relay tunnel dispatch failed.')
        }
      }
    })
  }

  private sendTunnel(gen: number, peer: PeerState, message: RelayHostTunnelMessage): void {
    const cipher = peer.cipher
    const socket = this.socket
    if (cipher === undefined || socket === undefined || peer.handshake !== 'ready') return
    const serialized = JSON.stringify(message)
    peer.sendChain = peer.sendChain.then(async () => {
      if (gen !== this.generation || this.peers.get(peer.cid) !== peer || this.socket !== socket) return
      try {
        const encrypted = await cipher.encryptText(serialized)
        if (gen !== this.generation || this.peers.get(peer.cid) !== peer || this.socket !== socket) return
        socket.sendBinary(encodeHostMuxBinary(peer.cid, encrypted))
      } catch (error) {
        if (gen === this.generation && this.peers.get(peer.cid) === peer) {
          this.options.onError?.(error, 'peer encrypt')
          this.dropPeer(peer.cid, true)
        }
      }
    })
  }

  private handleTunnelMessage(gen: number, peer: PeerState, message: RelayClientTunnelMessage): void {
    switch (message.ch) {
      case 'ping': {
        this.sendTunnel(gen, peer, { ch: 'pong', id: message.id })
        return
      }
      case 'http_req': {
        // Detached from peer.recvChain so slow HTTP calls never head-of-line block ws_msg frames.
        void this.forwardLocalHttp(gen, peer, message)
        return
      }
      case 'ws_open': {
        this.openLocalWs(gen, peer, message.sid, message.cookie)
        return
      }
      case 'ws_msg': {
        const entry = peer.localSockets.get(message.sid)
        if (entry === undefined || entry.closed || !entry.opened) return
        try { entry.socket.sendText(message.data) } catch { /* ignore */ }
        return
      }
      case 'ws_close': {
        const entry = peer.localSockets.get(message.sid)
        if (entry === undefined || entry.closed) return
        entry.closed = true
        peer.localSockets.delete(message.sid)
        try { entry.socket.close(message.code ?? 1000, message.reason ?? '') } catch { /* ignore */ }
        return
      }
    }
  }

  private async forwardLocalHttp(
    gen: number,
    peer: PeerState,
    req: Extract<RelayClientTunnelMessage, { readonly ch: 'http_req' }>,
  ): Promise<void> {
    if (!isRelayHttpPathAllowed(req.path)) {
      this.sendTunnel(gen, peer, { ch: 'http_res', id: req.id, status: 404, body: { error: { code: 'not_found', message: 'Path is not allowlisted over relay.' } } })
      return
    }
    if (peer.inflightHttp >= MAX_INFLIGHT_HTTP_PER_PEER) {
      this.sendTunnel(gen, peer, { ch: 'http_res', id: req.id, status: 429, body: { error: { code: 'rate_limited', message: 'Too many HTTP requests in flight.' } } })
      return
    }
    const headers: Record<string, string> = {
      accept: 'application/json',
      origin: this.forwardedOrigin,
    }
    if (req.body !== undefined) headers['content-type'] = 'application/json'
    if (req.csrf !== undefined && CSRF_RE.test(req.csrf)) headers['x-xerxes-csrf'] = req.csrf
    const safeCookie = filterAllowedCookies(req.cookie)
    if (safeCookie !== undefined) headers.cookie = safeCookie

    peer.inflightHttp += 1
    try {
      const response = await this.localFetch(`${this.localHubOrigin}${req.path}`, {
        method: req.method,
        headers,
        redirect: 'error',
        signal: AbortSignal.timeout(LOCAL_HTTP_TIMEOUT_MS),
        ...(req.body === undefined ? {} : { body: JSON.stringify(req.body) }),
      })
      if (gen !== this.generation || this.peers.get(peer.cid) !== peer) return
      const text = await response.text()
      let body: Record<string, unknown> = {}
      if (text.length > 0) {
        try {
          const parsed: unknown = JSON.parse(text)
          if (typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed)) {
            body = parsed as Record<string, unknown>
          }
        } catch {
          body = {}
        }
      }
      const cookies = extractRelayCookiesFromResponse(response)
      this.sendTunnel(gen, peer, {
        ch: 'http_res',
        id: req.id,
        status: response.status,
        body,
        ...(cookies.length === 0 ? {} : { cookies }),
      })
    } catch (error) {
      if (gen !== this.generation || this.peers.get(peer.cid) !== peer) return
      this.options.onError?.(error, 'local Hub HTTP forward')
      this.sendTunnel(gen, peer, {
        ch: 'http_res',
        id: req.id,
        status: 503,
        body: { error: { code: 'unavailable', message: 'Local Hub is unavailable.' } },
      })
    } finally {
      peer.inflightHttp = Math.max(0, peer.inflightHttp - 1)
    }
  }

  private openLocalWs(gen: number, peer: PeerState, sid: string, rawCookie: string | undefined): void {
    if (peer.localSockets.has(sid) || peer.localSockets.size >= MAX_VIRTUAL_SOCKETS_PER_PEER) {
      this.sendTunnel(gen, peer, { ch: 'ws_close', sid, code: 1008, reason: 'too many open sockets' })
      return
    }
    const headers: Record<string, string> = { origin: this.forwardedOrigin }
    const safeCookie = filterAllowedCookies(rawCookie)
    if (safeCookie !== undefined) headers.cookie = safeCookie

    const entry = {
      socket: undefined as unknown as RelayConnectorSocket,
      opened: false,
      closed: false,
    }
    peer.localSockets.set(sid, entry)

    try {
      entry.socket = this.createSocket(this.localWsUrl, headers, {
        open: () => {
          if (entry.closed || gen !== this.generation || this.peers.get(peer.cid) !== peer) return
          entry.opened = true
          this.sendTunnel(gen, peer, { ch: 'ws_opened', sid })
        },
        text: data => {
          if (entry.closed || gen !== this.generation || this.peers.get(peer.cid) !== peer) return
          this.sendTunnel(gen, peer, { ch: 'ws_msg', sid, data })
        },
        binary: () => {
          // Hub v1 WebSocket frames are text-only JSON; ignore unexpected binary.
        },
        close: (code, reason) => {
          if (entry.closed) return
          entry.closed = true
          peer.localSockets.delete(sid)
          if (gen !== this.generation || this.peers.get(peer.cid) !== peer) return
          this.sendTunnel(gen, peer, { ch: 'ws_close', sid, code: code || 1006, reason: reason || '' })
        },
        error: () => {
          // Close callback will follow and propagate ws_close to the phone.
        },
      })
    } catch (error) {
      entry.closed = true
      peer.localSockets.delete(sid)
      this.options.onError?.(error, 'local Hub WS open')
      this.sendTunnel(gen, peer, { ch: 'ws_close', sid, code: 1011, reason: 'local Hub WebSocket unavailable' })
    }
  }
}
