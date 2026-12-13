// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import {
  RelayCipher, decodeEcdhPublicKey, decodeNonce, decodeRoomKey, deriveRelaySession,
  generateEphemeralKeyPair, randomBase64url, verifyHelloMac, verifyTagB64,
} from '../client/relayCrypto.js'
import {
  RELAY_MAX_FRAME_BYTES, RELAY_NONCE_BYTES, RELAY_PROTOCOL_VERSION, RELAY_WS_PATH,
  decodeHostMuxBinary, encodeHostMuxBinary, isRelayCookieName, isRelayHttpPathAllowed,
  isRelayRoomId, normalizeRelayOrigin, parseClientTunnelMessage, parseHostControlFrame,
  relayHostWsUrl, type RelayClientTunnelMessage, type RelayCookieUpdate,
  type RelayHandshakeMessage, type RelayHostTunnelMessage,
} from '../client/relayProtocol.js'

const MAX_PEERS = 16, MAX_VIRTUAL_SOCKETS = 4, MAX_INFLIGHT_HTTP = 8
const HANDSHAKE_TIMEOUT_MS = 15_000, LOCAL_HTTP_TIMEOUT_MS = 15_000, RECONNECT_BASE_MS = 1_000, RECONNECT_MAX_MS = 30_000
const COOKIE_VALUE_RE = /^[A-Za-z0-9._~-]{1,512}$/, CSRF_RE = /^[A-Za-z0-9._~-]{1,256}$/, UTF8 = new TextEncoder()

export interface RelayConnectorSocketHandlers { open(): void; text(data: string): void; binary(data: Uint8Array): void; close(code: number, reason: string): void; error(message: string): void }
export interface RelayConnectorSocket { sendText(data: string): void; sendBinary(data: Uint8Array<ArrayBuffer>): void; close(code?: number, reason?: string): void }
export type RelayConnectorSocketFactory = (url: string, headers: Readonly<Record<string, string>>, handlers: RelayConnectorSocketHandlers) => RelayConnectorSocket
export type LocalHubFetch = (url: string, init: RequestInit) => Promise<Response>
export interface HubRelayConnectorOptions {
  readonly relayOrigin: string; readonly roomId: string; readonly hostSecret: string; readonly roomKey: string; readonly localHubOrigin: string
  readonly createSocket?: RelayConnectorSocketFactory; readonly localFetch?: LocalHubFetch; readonly handshakeTimeoutMs?: number
  readonly onReady?: (roomId: string) => void; readonly onDisconnect?: (code: number, reason: string) => void
  readonly onError?: (error: unknown, context: string) => void; readonly random?: () => number
}
interface PeerState {
  readonly cid: string; handshake: 'awaiting_hello' | 'processing_hello' | 'awaiting_finish' | 'ready'
  handshakeTimer: ReturnType<typeof setTimeout> | undefined; expectedClientVerify: string | undefined; cipher: RelayCipher | undefined
  sendChain: Promise<void>; recvChain: Promise<void>; inflightHttp: number
  readonly localSockets: Map<string, { socket: RelayConnectorSocket; opened: boolean; closed: boolean }>
}

const BunWebSocket = WebSocket as unknown as new (url: string, options: { headers: Record<string, string> }) => WebSocket
function sanitizeCloseArgs(code?: number, reason?: string): { readonly code: number; readonly reason: string } {
  const safeCode = code === 1000 || (typeof code === 'number' && Number.isInteger(code) && code >= 3000 && code <= 4999) ? code : 1000
  let safeReason = reason ?? ''
  while (UTF8.encode(safeReason).byteLength > 123) safeReason = safeReason.slice(0, -1)
  return { code: safeCode, reason: safeReason }
}

export const bunRelayConnectorSocketFactory: RelayConnectorSocketFactory = (url, headers, handlers) => {
  const socket = new BunWebSocket(url, { headers: { ...headers } })
  socket.binaryType = 'arraybuffer'
  socket.addEventListener('open', () => handlers.open())
  socket.addEventListener('message', ev => {
    if (typeof ev.data === 'string') handlers.text(ev.data)
    else if (ev.data instanceof ArrayBuffer) handlers.binary(new Uint8Array(ev.data))
    else if (ev.data instanceof Uint8Array) handlers.binary(ev.data)
  })
  socket.addEventListener('close', ev => handlers.close(ev.code, ev.reason))
  socket.addEventListener('error', () => handlers.error('WebSocket transport error'))
  return {
    sendText: d => socket.send(d), sendBinary: d => socket.send(d),
    close: (code, reason) => { const s = sanitizeCloseArgs(code, reason); try { socket.close(s.code, s.reason) } catch { try { socket.close(1000) } catch { /* closed */ } } },
  }
}

export function filterAllowedCookies(raw: string | undefined): string | undefined {
  if (!raw?.trim()) return undefined
  const kept: string[] = [], seen = new Set<string>()
  for (const part of raw.split(';')) {
    const idx = part.indexOf('='); if (idx <= 0) continue
    const name = part.slice(0, idx).trim(), val = part.slice(idx + 1).trim()
    if (isRelayCookieName(name) && !seen.has(name) && COOKIE_VALUE_RE.test(val)) { seen.add(name); kept.push(`${name}=${val}`) }
  }
  return kept.length > 0 ? kept.join('; ') : undefined
}

export function extractRelayCookiesFromResponse(response: Response): RelayCookieUpdate[] {
  const h = response.headers as Headers & { getSetCookie?: () => string[] }, out: RelayCookieUpdate[] = []
  for (const line of typeof h.getSetCookie === 'function' ? h.getSetCookie() : []) {
    const [pair, ...attrs] = line.split(';').map(p => p.trim()), eq = pair?.indexOf('=') ?? -1
    if (pair === undefined || eq <= 0) continue
    const name = pair.slice(0, eq).trim(), value = pair.slice(eq + 1).trim()
    if (!isRelayCookieName(name)) continue
    let maxAge: number | undefined
    for (const a of attrs) { const m = /^max-age\s*=\s*(-?\d+)$/i.exec(a); if (m?.[1] !== undefined) maxAge = Math.max(0, Number.parseInt(m[1], 10)) }
    out.push({ name, value, ...(maxAge === undefined ? {} : { maxAge }) })
  }
  return out
}

function resolveConnectorConfig(options: HubRelayConnectorOptions) {
  const relayOrigin = normalizeRelayOrigin(options.relayOrigin)
  if (!isRelayRoomId(options.roomId)) throw new Error('Invalid relay room id')
  const roomKey = decodeRoomKey(options.roomKey)
  if (!roomKey) throw new Error('Invalid relay room key')
  const localHubOrigin = options.localHubOrigin.replace(/\/+$/, '')
  return {
    relayOrigin, roomId: options.roomId, hostSecret: options.hostSecret, roomKey, localHubOrigin,
    localWsUrl: `${localHubOrigin.replace(/^http/, 'ws')}${RELAY_WS_PATH}`,
    forwardedOrigin: relayOrigin.startsWith('https://') ? relayOrigin : localHubOrigin,
    relayWsUrl: relayHostWsUrl(relayOrigin, options.roomId),
    createSocket: options.createSocket ?? bunRelayConnectorSocketFactory,
    localFetch: options.localFetch ?? ((u, i) => fetch(u, i)),
    handshakeTimeoutMs: options.handshakeTimeoutMs ?? HANDSHAKE_TIMEOUT_MS,
    random: options.random ?? Math.random,
  }
}

export class HubRelayConnector {
  private readonly cfg: ReturnType<typeof resolveConnectorConfig>
  private socket: RelayConnectorSocket | undefined; private generation = 0; private attempt = 0
  private reconnectTimer: ReturnType<typeof setTimeout> | undefined; private stopped = false; private readyFlag = false
  private readonly peers = new Map<string, PeerState>(); private readonly readyWaiters = new Set<{ resolve: () => void; reject: (error: Error) => void }>()

  constructor(private readonly options: HubRelayConnectorOptions) { this.cfg = resolveConnectorConfig(options) }
  get connected(): boolean { return this.readyFlag }
  get peerCount(): number { return this.peers.size }
  get readyPeerCount(): number { let n = 0; for (const p of this.peers.values()) if (p.handshake === 'ready') n++; return n }
  start(): void { if (!this.stopped && !this.socket) this.connect() }

  waitReady(timeoutMs = 15_000): Promise<void> {
    if (this.stopped) return Promise.reject(new Error('Relay connector stopped'))
    if (this.readyFlag) return Promise.resolve()
    return new Promise<void>((resolve, reject) => {
      let settled = false
      const settle = (fn: () => void) => { if (!settled) { settled = true; clearTimeout(timer); this.readyWaiters.delete(w); fn() } }
      const w = { resolve: () => settle(resolve), reject: (err: Error) => settle(() => reject(err)) }
      const timer = setTimeout(() => w.reject(new Error(`Timed out connecting to relay ${this.cfg.relayOrigin}`)), timeoutMs)
      timer.unref?.(); this.readyWaiters.add(w)
    })
  }

  close(): void {
    if (this.stopped) return
    this.stopped = true
    if (this.reconnectTimer !== undefined) { clearTimeout(this.reconnectTimer); this.reconnectTimer = undefined }
    const cur = this.socket; this.teardownConnection()
    try { cur?.close(1000, 'host shutting down') } catch { /* ignore */ }
    for (const w of [...this.readyWaiters]) w.reject(new Error('Relay connector stopped'))
    this.readyWaiters.clear()
  }

  private isLive(gen: number, peer: PeerState): boolean { return gen === this.generation && this.peers.get(peer.cid) === peer }
  private sendCtrl(payload: Record<string, unknown>): void { if (this.socket) try { this.socket.sendText(JSON.stringify({ v: RELAY_PROTOCOL_VERSION, ...payload })) } catch { /* ignore */ } }
  private failPeer(cid: string, code: string, message: string): void { this.sendCtrl({ t: 'peer_msg', cid, msg: { v: RELAY_PROTOCOL_VERSION, t: 'error', code, message } }); this.dropPeer(cid, true) }
  private errPeer(gen: number, peer: PeerState, err: unknown, ctx: string, code: string, msg: string): void {
    if (this.isLive(gen, peer)) { this.options.onError?.(err, ctx); this.failPeer(peer.cid, code, msg) }
  }
  private connect(): void {
    if (this.stopped || this.socket) return
    const gen = ++this.generation; this.readyFlag = false
    try {
      this.socket = this.cfg.createSocket(this.cfg.relayWsUrl, { authorization: `Bearer ${this.cfg.hostSecret}` }, {
        open: () => { if (gen === this.generation && !this.stopped) this.attempt = 0 },
        text: d => { if (gen === this.generation && !this.stopped) this.onControlText(gen, d) },
        binary: d => { if (gen === this.generation && !this.stopped) this.onBinary(gen, d) },
        close: (code, reason) => { if (gen === this.generation) { this.teardownConnection(); this.options.onDisconnect?.(code, reason); if (!this.stopped) this.scheduleReconnect() } },
        error: msg => { if (gen === this.generation) this.options.onError?.(new Error(msg), 'relay socket') },
      })
    } catch (error) { this.options.onError?.(error, 'relay connect'); this.scheduleReconnect() }
  }
  private scheduleReconnect(): void {
    if (this.stopped) return
    if (this.reconnectTimer !== undefined) clearTimeout(this.reconnectTimer)
    const step = Math.min(RECONNECT_MAX_MS, RECONNECT_BASE_MS * 2 ** Math.max(0, ++this.attempt - 1))
    this.reconnectTimer = setTimeout(() => { this.reconnectTimer = undefined; if (!this.stopped) this.connect() }, Math.round(step / 2 + this.cfg.random() * (step / 2)))
    this.reconnectTimer.unref?.()
  }
  private teardownConnection(): void { this.generation += 1; this.socket = undefined; this.readyFlag = false; for (const cid of [...this.peers.keys()]) this.dropPeer(cid, false) }
  private createPeer(gen: number, cid: string): PeerState {
    const peer: PeerState = {
      cid, handshake: 'awaiting_hello', handshakeTimer: undefined, expectedClientVerify: undefined, cipher: undefined,
      sendChain: Promise.resolve(), recvChain: Promise.resolve(), inflightHttp: 0, localSockets: new Map(),
    }
    peer.handshakeTimer = setTimeout(() => { if (this.isLive(gen, peer) && peer.handshake !== 'ready') this.failPeer(cid, 'handshake_timeout', 'E2EE handshake timed out.') }, this.cfg.handshakeTimeoutMs)
    peer.handshakeTimer.unref?.(); return peer
  }
  private dropPeer(cid: string, notifyRelay: boolean): void {
    const peer = this.peers.get(cid); if (!peer) return
    this.peers.delete(cid); if (peer.handshakeTimer !== undefined) { clearTimeout(peer.handshakeTimer); peer.handshakeTimer = undefined }
    for (const e of peer.localSockets.values()) { e.closed = true; try { e.socket.close(1000, 'peer disconnected') } catch { /* ignore */ } }
    peer.localSockets.clear(); if (notifyRelay) this.sendCtrl({ t: 'peer_close', cid })
  }

  private onControlText(gen: number, raw: string): void {
    const frame = parseHostControlFrame(raw)
    if (!frame) return void this.options.onError?.(new Error('Malformed host control frame from relay'), 'relay control')
    if (frame.t === 'host_ready') {
      this.readyFlag = true; for (const w of [...this.readyWaiters]) w.resolve(); this.readyWaiters.clear(); this.options.onReady?.(frame.room_id)
    } else if (frame.t === 'peer_open') {
      if (this.peers.size >= MAX_PEERS && !this.peers.has(frame.cid)) return this.failPeer(frame.cid, 'too_many_peers', 'Too many connected phones.')
      this.dropPeer(frame.cid, false); this.peers.set(frame.cid, this.createPeer(gen, frame.cid))
    } else if (frame.t === 'peer_close') this.dropPeer(frame.cid, false)
    else if (frame.t === 'peer_msg') void this.handlePeerHandshake(gen, frame.cid, frame.msg)
    else if (frame.t === 'error') this.options.onError?.(new Error(`${frame.code}: ${frame.message}`), 'relay error')
  }

  private async handlePeerHandshake(gen: number, cid: string, msg: RelayHandshakeMessage): Promise<void> {
    let peer = this.peers.get(cid)
    if (!peer && msg.t === 'hello') {
      if (this.peers.size >= MAX_PEERS) return this.failPeer(cid, 'too_many_peers', 'Too many connected phones.')
      this.peers.set(cid, (peer = this.createPeer(gen, cid)))
    }
    if (!peer) return
    if (msg.t === 'hello') {
      if (peer.handshake !== 'awaiting_hello') return this.failPeer(cid, 'invalid_state', 'Duplicate handshake hello.')
      peer.handshake = 'processing_hello'
      const peerPublicKeyRaw = decodeEcdhPublicKey(msg.pk)
      if (!peerPublicKeyRaw || !decodeNonce(msg.n)) return this.failPeer(cid, 'invalid_handshake', 'Invalid client handshake key or nonce.')
      const macOk = await verifyHelloMac(this.cfg.roomKey, this.cfg.roomId, msg.pk, msg.n, msg.mac)
      if (!this.isLive(gen, peer)) return
      if (!macOk) return this.failPeer(cid, 'unauthorized', 'Invalid room key.')
      try {
        const pair = await generateEphemeralKeyPair(), serverNonceB64 = randomBase64url(RELAY_NONCE_BYTES)
        const derived = await deriveRelaySession({
          roomKey: this.cfg.roomKey, roomId: this.cfg.roomId, role: 'host', localPrivateKey: pair.privateKey, peerPublicKeyRaw,
          clientPkB64: msg.pk, clientNonceB64: msg.n, serverPkB64: pair.publicKeyB64, serverNonceB64,
        })
        if (!this.isLive(gen, peer)) return
        peer.cipher = derived.cipher; peer.expectedClientVerify = derived.clientVerifyB64; peer.handshake = 'awaiting_finish'
        this.sendCtrl({ t: 'peer_msg', cid, msg: { v: RELAY_PROTOCOL_VERSION, t: 'hello_ack', pk: pair.publicKeyB64, n: serverNonceB64, verify: derived.serverVerifyB64 } })
      } catch (err) { this.errPeer(gen, peer, err, 'peer handshake', 'handshake_failed', 'E2EE handshake failed.') }
      return
    }
    if (msg.t === 'finish') {
      if (peer.handshake !== 'awaiting_finish' || peer.expectedClientVerify === undefined) return this.failPeer(cid, 'invalid_state', 'Unexpected handshake finish.')
      if (!verifyTagB64(peer.expectedClientVerify, msg.verify)) return this.failPeer(cid, 'unauthorized', 'Client verification tag mismatch.')
      peer.expectedClientVerify = undefined; peer.handshake = 'ready'
      if (peer.handshakeTimer !== undefined) { clearTimeout(peer.handshakeTimer); peer.handshakeTimer = undefined }
    } else if (msg.t === 'error') this.dropPeer(cid, false)
  }

  private onBinary(gen: number, raw: Uint8Array): void {
    if (raw.byteLength > RELAY_MAX_FRAME_BYTES + 65) return
    const muxed = decodeHostMuxBinary(raw); if (!muxed) return
    const peer = this.peers.get(muxed.clientId)
    if (peer?.handshake === 'awaiting_hello') return
    if (!peer || peer.handshake !== 'ready' || !peer.cipher) return this.failPeer(muxed.clientId, 'invalid_state', 'Encrypted data before handshake completed.')
    const cipher = peer.cipher
    peer.recvChain = peer.recvChain.then(async () => {
      if (!this.isLive(gen, peer)) return
      let plaintext: string
      try { plaintext = await cipher.decryptFrame(muxed.payload) } catch (err) { return this.errPeer(gen, peer, err, 'peer decrypt', 'decrypt_failed', 'Frame authentication failed.') }
      const message = parseClientTunnelMessage(plaintext)
      if (!message) { if (this.isLive(gen, peer)) this.failPeer(peer.cid, 'invalid_frame', 'Malformed tunneled message.'); return }
      try { this.handleTunnelMessage(gen, peer, message) } catch (err) { this.errPeer(gen, peer, err, 'peer tunnel dispatch', 'internal', 'Relay tunnel dispatch failed.') }
    })
  }

  private sendTunnel(gen: number, peer: PeerState, msg: RelayHostTunnelMessage): void {
    const cipher = peer.cipher, socket = this.socket
    if (!cipher || !socket || peer.handshake !== 'ready') return
    const serialized = JSON.stringify(msg)
    peer.sendChain = peer.sendChain.then(async () => {
      if (!this.isLive(gen, peer) || this.socket !== socket) return
      try { const enc = await cipher.encryptText(serialized); if (this.isLive(gen, peer) && this.socket === socket) socket.sendBinary(encodeHostMuxBinary(peer.cid, enc)) }
      catch (err) { if (this.isLive(gen, peer)) { this.options.onError?.(err, 'peer encrypt'); this.dropPeer(peer.cid, true) } }
    })
  }

  private sendHttpErr(gen: number, peer: PeerState, id: string, status: number, code: string, message: string): void {
    this.sendTunnel(gen, peer, { ch: 'http_res', id, status, body: { error: { code, message } } })
  }

  private handleTunnelMessage(gen: number, peer: PeerState, msg: RelayClientTunnelMessage): void {
    if (msg.ch === 'ping') return this.sendTunnel(gen, peer, { ch: 'pong', id: msg.id })
    if (msg.ch === 'http_req') return void this.forwardLocalHttp(gen, peer, msg)
    if (msg.ch === 'ws_open') return this.openLocalWs(gen, peer, msg.sid, msg.cookie)
    const entry = peer.localSockets.get(msg.sid); if (!entry || entry.closed) return
    if (msg.ch === 'ws_msg') { if (entry.opened) try { entry.socket.sendText(msg.data) } catch { /* ignore */ } }
    else { entry.closed = true; peer.localSockets.delete(msg.sid); try { entry.socket.close(msg.code ?? 1000, msg.reason ?? '') } catch { /* ignore */ } }
  }

  private async forwardLocalHttp(gen: number, peer: PeerState, req: Extract<RelayClientTunnelMessage, { readonly ch: 'http_req' }>): Promise<void> {
    if (!isRelayHttpPathAllowed(req.path)) return this.sendHttpErr(gen, peer, req.id, 404, 'not_found', 'Path is not allowlisted over relay.')
    if (peer.inflightHttp >= MAX_INFLIGHT_HTTP) return this.sendHttpErr(gen, peer, req.id, 429, 'rate_limited', 'Too many HTTP requests in flight.')
    const headers: Record<string, string> = { accept: 'application/json', origin: this.cfg.forwardedOrigin }
    if (req.body !== undefined) headers['content-type'] = 'application/json'
    if (req.csrf !== undefined && CSRF_RE.test(req.csrf)) headers['x-xerxes-csrf'] = req.csrf
    const safeCookie = filterAllowedCookies(req.cookie); if (safeCookie) headers.cookie = safeCookie
    peer.inflightHttp += 1
    try {
      const res = await this.cfg.localFetch(`${this.cfg.localHubOrigin}${req.path}`, {
        method: req.method, headers, redirect: 'error', signal: AbortSignal.timeout(LOCAL_HTTP_TIMEOUT_MS),
        ...(req.body === undefined ? {} : { body: JSON.stringify(req.body) }),
      })
      if (!this.isLive(gen, peer)) return
      const text = await res.text(); let body: Record<string, unknown> = {}
      if (text) try { const p: unknown = JSON.parse(text); if (typeof p === 'object' && p !== null && !Array.isArray(p)) body = p as Record<string, unknown> } catch { /* non-JSON */ }
      const cookies = extractRelayCookiesFromResponse(res)
      this.sendTunnel(gen, peer, { ch: 'http_res', id: req.id, status: res.status, body, ...(cookies.length === 0 ? {} : { cookies }) })
    } catch (err) {
      if (!this.isLive(gen, peer)) return
      this.options.onError?.(err, 'local Hub HTTP forward'); this.sendHttpErr(gen, peer, req.id, 503, 'unavailable', 'Local Hub is unavailable.')
    } finally { peer.inflightHttp = Math.max(0, peer.inflightHttp - 1) }
  }

  private openLocalWs(gen: number, peer: PeerState, sid: string, rawCookie: string | undefined): void {
    if (peer.localSockets.has(sid) || peer.localSockets.size >= MAX_VIRTUAL_SOCKETS) return this.sendTunnel(gen, peer, { ch: 'ws_close', sid, code: 1008, reason: 'too many open sockets' })
    const headers: Record<string, string> = { origin: this.cfg.forwardedOrigin }, safeCookie = filterAllowedCookies(rawCookie)
    if (safeCookie) headers.cookie = safeCookie
    const entry = { socket: undefined as unknown as RelayConnectorSocket, opened: false, closed: false }
    peer.localSockets.set(sid, entry)
    try {
      entry.socket = this.cfg.createSocket(this.cfg.localWsUrl, headers, {
        open: () => { if (!entry.closed && this.isLive(gen, peer)) { entry.opened = true; this.sendTunnel(gen, peer, { ch: 'ws_opened', sid }) } },
        text: data => { if (!entry.closed && this.isLive(gen, peer)) this.sendTunnel(gen, peer, { ch: 'ws_msg', sid, data }) },
        binary: () => {}, error: () => {},
        close: (code, reason) => { if (!entry.closed) { entry.closed = true; peer.localSockets.delete(sid); if (this.isLive(gen, peer)) this.sendTunnel(gen, peer, { ch: 'ws_close', sid, code: code || 1006, reason: reason || '' }) } },
      })
    } catch (err) {
      entry.closed = true; peer.localSockets.delete(sid); this.options.onError?.(err, 'local Hub WS open')
      this.sendTunnel(gen, peer, { ch: 'ws_close', sid, code: 1011, reason: 'local Hub WebSocket unavailable' })
    }
  }
}
