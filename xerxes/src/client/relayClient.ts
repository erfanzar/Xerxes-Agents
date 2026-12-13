// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Browser-side E2EE relay client multiplexing Hub HTTP & WS strictly inside AES-256-GCM ciphertext. Browser-pure. */

import { backoffDelay, type SocketFactory, type SocketHandlers, type SocketLike, type Timers } from './hubConnection.js'
import {
  RelayCipher, base64urlEncode, computeHelloMac, decodeEcdhPublicKey, decodeNonce, decodeRoomKey, deriveRelaySession,
  generateEphemeralKeyPair, randomBase64url, verifyTagB64,
} from './relayCrypto.js'
import {
  RELAY_MAX_FRAME_BYTES, RELAY_NONCE_BYTES, RELAY_PROTOCOL_VERSION, isRelayCookieName, isRelayRoomId, isRelayRoomKeyB64,
  normalizeRelayOrigin, parseClientControlFrame, parseHostTunnelMessage, relayClientWsUrl,
  type RelayClientTunnelMessage, type RelayCookieName, type RelayCookieUpdate, type RelayHostTunnelMessage,
} from './relayProtocol.js'
import { compactObj, isPlainObject } from './wireSchema.js'

export interface RelayConfig { readonly origin: string; readonly roomId: string; readonly roomKey: string }
export interface RelayKeyValueStorage { getItem(key: string): string | null; setItem(key: string, value: string): void; removeItem(key: string): void }
export interface RelayRawSocketHandlers { open(): void; text(data: string): void; binary(data: Uint8Array): void; close(code: number, reason: string): void; error(): void }
export interface RelayRawSocket { sendText(data: string): void; sendBinary(data: Uint8Array<ArrayBuffer>): void; close(code?: number, reason?: string): void }
export type RelayRawSocketFactory = (url: string, handlers: RelayRawSocketHandlers) => RelayRawSocket
export type RelayLinkState = 'idle' | 'connecting' | 'waiting_host' | 'handshaking' | 'ready' | 'reconnecting' | 'closed'

export interface RelayClientOptions {
  readonly config: RelayConfig
  readonly storage?: RelayKeyValueStorage | undefined
  readonly socketFactory?: RelayRawSocketFactory
  readonly timers?: Timers
  readonly random?: () => number
  readonly readyWaitMs?: number
  readonly onStateChange?: (state: RelayLinkState) => void
}

export const RELAY_CONFIG_STORAGE_KEY = 'xerxes.relay.config.v1'
export const RELAY_TOKENS_STORAGE_KEY = 'xerxes.relay.tokens.v1'

const NULL_BODY_STATUSES: ReadonlySet<number> = new Set([204, 205, 304])
const UTF8_ENCODER = new TextEncoder()
const DEFAULT_READY_WAIT_MS = 10_000
const DEFAULT_PROBE_TIMEOUT_MS = 4_000
const RECONNECT_BACKOFF = { baseMs: 500, maxMs: 10_000 } as const

function sanitizeCloseArgs(code?: number, reason?: string): { readonly code: number; readonly reason: string } {
  const safeCode = code === 1000 || (typeof code === 'number' && Number.isInteger(code) && code >= 3000 && code <= 4999) ? code : 1000
  let safeReason = reason ?? ''
  while (UTF8_ENCODER.encode(safeReason).byteLength > 123) safeReason = safeReason.slice(0, -1)
  return { code: safeCode, reason: safeReason }
}

export function browserRelayStorage(): RelayKeyValueStorage | undefined {
  try { return typeof localStorage === 'undefined' ? undefined : localStorage } catch { return undefined }
}

export function loadRelayConfig(storage: RelayKeyValueStorage | undefined, expectedOrigin: string): RelayConfig | undefined {
  if (!storage) return undefined
  let raw: string | null = null
  try { raw = storage.getItem(RELAY_CONFIG_STORAGE_KEY) } catch { return undefined }
  if (!raw || raw.length > 1024) return undefined
  try {
    const parsed: unknown = JSON.parse(raw)
    if (!isPlainObject(parsed) || typeof parsed.origin !== 'string' || !isRelayRoomId(parsed.roomId) || !isRelayRoomKeyB64(parsed.roomKey)) return undefined
    const origin = normalizeRelayOrigin(parsed.origin)
    return origin === normalizeRelayOrigin(expectedOrigin) ? { origin, roomId: parsed.roomId, roomKey: parsed.roomKey } : undefined
  } catch { return undefined }
}

export function saveRelayConfig(storage: RelayKeyValueStorage | undefined, config: RelayConfig): void {
  if (!storage) return
  const normalized: RelayConfig = { origin: normalizeRelayOrigin(config.origin), roomId: config.roomId, roomKey: config.roomKey }
  try {
    const existing = loadRelayConfig(storage, normalized.origin)
    if (existing && (existing.roomId !== normalized.roomId || existing.roomKey !== normalized.roomKey)) storage.removeItem(RELAY_TOKENS_STORAGE_KEY)
    storage.setItem(RELAY_CONFIG_STORAGE_KEY, JSON.stringify(normalized))
  } catch { /* storage disabled */ }
}

export function clearRelayConfig(storage: RelayKeyValueStorage | undefined): void {
  if (!storage) return
  try { storage.removeItem(RELAY_CONFIG_STORAGE_KEY); storage.removeItem(RELAY_TOKENS_STORAGE_KEY) } catch { /* ignore */ }
}

export class RelayTokenJar {
  private readonly values = new Map<RelayCookieName, string>()
  constructor(private readonly storage: RelayKeyValueStorage | undefined, private readonly roomId: string) { this.syncFromStorage() }

  private syncFromStorage(): void {
    if (!this.storage) return
    let raw: string | null = null
    try { raw = this.storage.getItem(RELAY_TOKENS_STORAGE_KEY) } catch { return }
    if (raw === null) { this.values.clear(); return }
    if (raw.length > 4096) return
    try {
      const parsed: unknown = JSON.parse(raw)
      if (!isPlainObject(parsed)) return
      this.values.clear()
      if (parsed.roomId !== this.roomId) return
      if (typeof parsed.session === 'string' && parsed.session.length > 0 && parsed.session.length <= 512) this.values.set('__Host-xerxes_session', parsed.session)
      if (typeof parsed.refresh === 'string' && parsed.refresh.length > 0 && parsed.refresh.length <= 512) this.values.set('__Host-xerxes_refresh', parsed.refresh)
    } catch { /* ignore corrupt storage */ }
  }

  private persist(): void {
    if (!this.storage) return
    const session = this.values.get('__Host-xerxes_session'), refresh = this.values.get('__Host-xerxes_refresh')
    try {
      if (session === undefined && refresh === undefined) this.storage.removeItem(RELAY_TOKENS_STORAGE_KEY)
      else this.storage.setItem(RELAY_TOKENS_STORAGE_KEY, JSON.stringify({ roomId: this.roomId, ...compactObj({ session, refresh }) }))
    } catch { /* ignore */ }
  }

  apply(updates: readonly RelayCookieUpdate[] | undefined): void {
    if (!updates?.length) return
    this.syncFromStorage()
    let changed = false
    for (const item of updates) {
      if (!isRelayCookieName(item.name)) continue
      if (item.value === '' || item.maxAge === 0) { if (this.values.delete(item.name)) changed = true }
      else { this.values.set(item.name, item.value); changed = true }
    }
    if (changed) this.persist()
  }

  header(names: readonly RelayCookieName[] = ['__Host-xerxes_session', '__Host-xerxes_refresh']): string | undefined {
    this.syncFromStorage()
    const parts: string[] = []
    for (const name of names) { const v = this.values.get(name); if (v) parts.push(`${name}=${v}`) }
    return parts.length > 0 ? parts.join('; ') : undefined
  }

  clear(): void { this.values.clear(); this.persist() }
}

export const browserRelayRawSocketFactory: RelayRawSocketFactory = (url, handlers) => {
  const socket = new WebSocket(url)
  socket.binaryType = 'arraybuffer'
  socket.addEventListener('open', () => handlers.open())
  socket.addEventListener('message', event => {
    if (typeof event.data === 'string') handlers.text(event.data)
    else if (event.data instanceof ArrayBuffer) handlers.binary(new Uint8Array(event.data))
    else if (typeof Blob !== 'undefined' && event.data instanceof Blob) {
      void event.data.arrayBuffer().then(
        buf => handlers.binary(new Uint8Array(buf)),
        () => { try { socket.close(4002, 'unreadable binary frame') } catch { socket.close(1000) } },
      )
    }
  })
  socket.addEventListener('close', event => handlers.close(event.code, event.reason))
  socket.addEventListener('error', () => handlers.error())
  return {
    sendText: data => socket.send(data),
    sendBinary: data => socket.send(data),
    close: (code, reason) => {
      const safe = sanitizeCloseArgs(code, reason)
      try { socket.close(safe.code, safe.reason) } catch { try { socket.close(1000) } catch { /* closed */ } }
    },
  }
}

const defaultTimers: Timers = {
  setTimeout: (cb, ms) => globalThis.setTimeout(cb, ms),
  clearTimeout: h => globalThis.clearTimeout(h as ReturnType<typeof setTimeout>),
}

interface PendingHttp { readonly resolve: (res: Response) => void; readonly reject: (err: Error) => void; readonly cleanup: () => void }
interface VirtualSocketEntry { readonly handlers: SocketHandlers; opened: boolean; closed: boolean }
type HandshakeState =
  | { readonly phase: 'starting' }
  | { readonly phase: 'awaiting_ack'; readonly clientPrivateKey: CryptoKey; readonly clientPkB64: string; readonly clientNonceB64: string }
  | { readonly phase: 'completing' }

export class RelayClient {
  private readonly roomKey: Uint8Array<ArrayBuffer>
  private readonly roomId: string
  private readonly wsUrl: string
  private readonly rawFactory: RelayRawSocketFactory
  private readonly timers: Timers
  private readonly random: () => number
  private readonly readyWaitMs: number
  private readonly onStateChange: ((state: RelayLinkState) => void) | undefined
  readonly tokenJar: RelayTokenJar

  private stateValue: RelayLinkState = 'idle'
  private visible = true
  private disposed = false
  private hostOnline = false
  private socket: RelayRawSocket | undefined
  private generation = 0
  private sessionGen = 0
  private attempt = 0
  private reconnectTimer: unknown
  private handshake: HandshakeState | undefined
  private cipher: RelayCipher | undefined
  private sendChain: Promise<void> = Promise.resolve()
  private recvChain: Promise<void> = Promise.resolve()
  private reqSeq = 0
  private sidSeq = 0
  private pingSeq = 0
  private readonly readyWaiters = new Set<{ resolve: () => void; reject: (error: Error) => void }>()
  private readonly pendingHttp = new Map<string, PendingHttp>()
  private readonly pendingPings = new Map<string, (outcome: 'ok' | 'reconnecting') => void>()
  private readonly virtualSockets = new Map<string, VirtualSocketEntry>()

  constructor(options: RelayClientOptions) {
    const decodedKey = decodeRoomKey(options.config.roomKey)
    if (!decodedKey) throw new Error('Invalid E2EE relay room key')
    if (!isRelayRoomId(options.config.roomId)) throw new Error('Invalid E2EE relay room id')
    this.roomKey = decodedKey
    this.roomId = options.config.roomId
    this.wsUrl = relayClientWsUrl(options.config.origin, options.config.roomId)
    this.rawFactory = options.socketFactory ?? browserRelayRawSocketFactory
    this.timers = options.timers ?? defaultTimers
    this.random = options.random ?? Math.random
    this.readyWaitMs = options.readyWaitMs ?? DEFAULT_READY_WAIT_MS
    this.onStateChange = options.onStateChange
    this.tokenJar = new RelayTokenJar(options.storage, this.roomId)
  }

  state(): RelayLinkState { return this.stateValue }
  private setState(next: RelayLinkState): void { if (this.stateValue !== next) { this.stateValue = next; this.onStateChange?.(next) } }

  setVisible(visible: boolean): void {
    this.visible = visible
    if (visible && !this.disposed && !this.socket && this.stateValue !== 'idle') this.reconnectNow()
  }

  start(): void { if (!this.disposed && !this.socket) this.connect() }

  reconnectNow(): void {
    if (this.disposed) return
    this.clearReconnectTimer(); this.attempt = 0
    if (this.socket) { const cur = this.socket; this.teardownLink(1000, 'reconnecting'); try { cur.close(1000, 'reconnecting') } catch { /* ignore */ } }
    this.connect()
  }

  verifyLink(timeoutMs = DEFAULT_PROBE_TIMEOUT_MS): Promise<'ok' | 'reconnecting' | 'skipped'> {
    if (this.disposed) return Promise.resolve('skipped')
    if (!this.socket) { if (this.stateValue !== 'idle') { this.reconnectNow(); return Promise.resolve('reconnecting') } return Promise.resolve('skipped') }
    if (!this.cipher) return Promise.resolve('skipped')
    const id = `p${++this.pingSeq}`, sgen = this.sessionGen
    return new Promise(resolve => {
      let settled = false
      const done = (outcome: 'ok' | 'reconnecting'): void => {
        if (settled) return
        settled = true; this.timers.clearTimeout(timer); this.pendingPings.delete(id); resolve(outcome)
      }
      const timer = this.timers.setTimeout(() => {
        if (!this.disposed && this.sessionGen === sgen && this.cipher) this.reconnectNow()
        done('reconnecting')
      }, timeoutMs)
      this.pendingPings.set(id, done)
      this.sendTunnel({ ch: 'ping', id })
    })
  }

  close(): void {
    if (this.disposed) return
    this.disposed = true; this.clearReconnectTimer()
    const cur = this.socket
    this.teardownLink(1000, 'client closed')
    try { cur?.close(1000, 'client closed') } catch { /* ignore */ }
    for (const w of [...this.readyWaiters]) { this.readyWaiters.delete(w); w.reject(new Error('Relay client closed')) }
    this.setState('closed')
  }

  private clearReconnectTimer(): void {
    if (this.reconnectTimer !== undefined) { this.timers.clearTimeout(this.reconnectTimer); this.reconnectTimer = undefined }
  }

  private connect(): void {
    if (this.disposed || this.socket) return
    this.clearReconnectTimer()
    const gen = ++this.generation
    this.sessionGen += 1; this.hostOnline = false; this.handshake = undefined; this.cipher = undefined
    this.sendChain = Promise.resolve(); this.recvChain = Promise.resolve()
    this.setState('connecting')
    try {
      this.socket = this.rawFactory(this.wsUrl, {
        open: () => { if (gen === this.generation && !this.disposed) { this.attempt = 0; this.setState('waiting_host') } },
        text: data => { if (gen === this.generation && !this.disposed) this.onControlText(gen, data) },
        binary: data => { if (gen === this.generation && !this.disposed) this.onEncryptedBinary(gen, this.sessionGen, data) },
        close: (code, reason) => { if (gen === this.generation) { this.teardownLink(code || 1006, reason || 'relay link closed'); if (!this.disposed) this.scheduleReconnect() } },
        error: () => { /* close drives backoff */ },
      })
    } catch { this.scheduleReconnect() }
  }

  private scheduleReconnect(): void {
    if (this.disposed) return
    this.setState('reconnecting')
    if (!this.visible) return
    this.clearReconnectTimer(); this.attempt += 1
    const delay = backoffDelay(this.attempt, RECONNECT_BACKOFF, this.random)
    this.reconnectTimer = this.timers.setTimeout(() => { this.reconnectTimer = undefined; if (!this.disposed && this.visible) this.connect() }, delay)
  }

  private teardownSession(code: number, reason: string): void {
    this.sessionGen += 1; this.handshake = undefined; this.cipher = undefined
    this.sendChain = Promise.resolve(); this.recvChain = Promise.resolve()
    for (const [id, settle] of [...this.pendingPings]) { this.pendingPings.delete(id); settle('reconnecting') }
    for (const [id, p] of [...this.pendingHttp]) { this.pendingHttp.delete(id); p.cleanup(); p.reject(new Error(reason)) }
    for (const [sid, e] of [...this.virtualSockets]) {
      this.virtualSockets.delete(sid)
      if (!e.closed) { e.closed = true; e.handlers.close(code, reason) }
    }
  }

  private teardownLink(code: number, reason: string): void {
    this.generation += 1; this.socket = undefined; this.hostOnline = false
    this.teardownSession(code, reason)
  }

  private failHandshake(reason: string): void {
    const cur = this.socket
    this.teardownLink(4008, reason)
    for (const w of [...this.readyWaiters]) { this.readyWaiters.delete(w); w.reject(new Error(reason)) }
    try { cur?.close(4008, reason) } catch { /* ignore */ }
    if (!this.disposed) this.scheduleReconnect()
  }

  private onControlText(gen: number, raw: string): void {
    const frame = parseClientControlFrame(raw)
    if (!frame) { this.failHandshake('Malformed relay control frame'); return }
    if (frame.t === 'host_status') {
      this.hostOnline = frame.online
      if (frame.online) {
        if (this.cipher || this.handshake) this.teardownSession(1001, 'Your machine reconnected')
        void this.beginHandshake(gen)
      } else { this.teardownSession(1001, 'Your machine went offline'); this.setState('waiting_host') }
      return
    }
    if (frame.t === 'error') { this.failHandshake(frame.message); return }
    if (frame.t === 'hello_ack') { void this.completeHandshake(gen, frame.pk, frame.n, frame.verify); return }
    this.failHandshake('Unexpected relay handshake frame')
  }

  private async beginHandshake(gen: number): Promise<void> {
    if (gen !== this.generation || this.disposed || !this.socket) return
    const sgen = ++this.sessionGen
    this.handshake = { phase: 'starting' }; this.setState('handshaking')
    try {
      const pair = await generateEphemeralKeyPair()
      const clientNonceB64 = randomBase64url(RELAY_NONCE_BYTES)
      const mac = await computeHelloMac(this.roomKey, this.roomId, pair.publicKeyB64, clientNonceB64)
      if (gen !== this.generation || sgen !== this.sessionGen || this.disposed || !this.socket) return
      this.handshake = { phase: 'awaiting_ack', clientPrivateKey: pair.privateKey, clientPkB64: pair.publicKeyB64, clientNonceB64 }
      this.socket.sendText(JSON.stringify({ v: RELAY_PROTOCOL_VERSION, t: 'hello', pk: pair.publicKeyB64, n: clientNonceB64, mac: base64urlEncode(mac) }))
    } catch (error) {
      if (gen === this.generation && sgen === this.sessionGen) this.failHandshake(error instanceof Error ? error.message : 'E2EE handshake failed')
    }
  }

  private async completeHandshake(gen: number, serverPkB64: string, serverNonceB64: string, serverVerifyB64: string): Promise<void> {
    const pending = this.handshake
    if (gen !== this.generation || this.disposed || !this.socket || pending?.phase !== 'awaiting_ack') { this.failHandshake('Unexpected hello_ack'); return }
    const sgen = this.sessionGen
    this.handshake = { phase: 'completing' }
    const peerPublicKeyRaw = decodeEcdhPublicKey(serverPkB64)
    if (!peerPublicKeyRaw || !decodeNonce(serverNonceB64)) { this.failHandshake('Invalid server handshake key or nonce'); return }
    try {
      const derived = await deriveRelaySession({
        roomKey: this.roomKey, roomId: this.roomId, role: 'client', localPrivateKey: pending.clientPrivateKey, peerPublicKeyRaw,
        clientPkB64: pending.clientPkB64, clientNonceB64: pending.clientNonceB64, serverPkB64, serverNonceB64,
      })
      if (gen !== this.generation || sgen !== this.sessionGen || this.disposed || !this.socket) return
      if (!verifyTagB64(derived.serverVerifyB64, serverVerifyB64)) { this.failHandshake('E2EE key verification failed; check your pairing link'); return }
      this.handshake = undefined; this.cipher = derived.cipher
      this.socket.sendText(JSON.stringify({ v: RELAY_PROTOCOL_VERSION, t: 'finish', verify: derived.clientVerifyB64 }))
      this.setState('ready')
      for (const w of [...this.readyWaiters]) { this.readyWaiters.delete(w); w.resolve() }
    } catch (error) {
      if (gen === this.generation && sgen === this.sessionGen) this.failHandshake(error instanceof Error ? error.message : 'E2EE handshake failed')
    }
  }

  private onEncryptedBinary(gen: number, sgen: number, bytes: Uint8Array): void {
    const cipher = this.cipher
    if (!cipher || bytes.byteLength > RELAY_MAX_FRAME_BYTES) { this.failHandshake('Unexpected encrypted frame before handshake completed'); return }
    this.recvChain = this.recvChain.then(async () => {
      if (gen !== this.generation || sgen !== this.sessionGen || this.cipher !== cipher) return
      let plaintext: string
      try { plaintext = await cipher.decryptFrame(bytes) }
      catch (error) { if (gen === this.generation && sgen === this.sessionGen) this.failHandshake(error instanceof Error ? error.message : 'Relay decryption failed'); return }
      const message = parseHostTunnelMessage(plaintext)
      if (!message) { if (gen === this.generation && sgen === this.sessionGen) this.failHandshake('Malformed decrypted relay message'); return }
      try { this.dispatchTunnelMessage(message) }
      catch (error) { if (gen === this.generation && sgen === this.sessionGen) this.failHandshake(error instanceof Error ? error.message : 'Relay message dispatch failed') }
    })
  }

  private sendTunnel(message: RelayClientTunnelMessage): void {
    const gen = this.generation, sgen = this.sessionGen, cipher = this.cipher, socket = this.socket
    if (!cipher || !socket) return
    const serialized = JSON.stringify(message)
    this.sendChain = this.sendChain.then(async () => {
      if (gen !== this.generation || sgen !== this.sessionGen || this.cipher !== cipher || this.socket !== socket) return
      try {
        const encrypted = await cipher.encryptText(serialized)
        if (gen === this.generation && sgen === this.sessionGen && this.cipher === cipher && this.socket === socket) socket.sendBinary(encrypted)
      } catch (error) {
        if (gen === this.generation && sgen === this.sessionGen) this.failHandshake(error instanceof Error ? error.message : 'Relay encryption failed')
      }
    })
  }

  private dispatchTunnelMessage(message: RelayHostTunnelMessage): void {
    switch (message.ch) {
      case 'http_res': {
        this.tokenJar.apply(message.cookies)
        const pending = this.pendingHttp.get(message.id)
        if (!pending) return
        this.pendingHttp.delete(message.id); pending.cleanup()
        pending.resolve(NULL_BODY_STATUSES.has(message.status)
          ? new Response(null, { status: message.status })
          : new Response(JSON.stringify(message.body), { status: message.status, headers: { 'content-type': 'application/json; charset=utf-8' } }))
        return
      }
      case 'ws_opened': { const e = this.virtualSockets.get(message.sid); if (e && !e.closed && !e.opened) { e.opened = true; e.handlers.open() } return }
      case 'ws_msg': { const e = this.virtualSockets.get(message.sid); if (e && !e.closed) e.handlers.message(message.data); return }
      case 'ws_close': {
        const e = this.virtualSockets.get(message.sid)
        if (e && !e.closed) { e.closed = true; this.virtualSockets.delete(message.sid); e.handlers.close(message.code, message.reason) }
        return
      }
      case 'pong': { const settle = this.pendingPings.get(message.id); if (settle) { this.pendingPings.delete(message.id); settle('ok') } return }
    }
  }

  ensureReady(signal?: AbortSignal | null): Promise<void> {
    if (this.disposed) return Promise.reject(new Error('Relay client closed'))
    if (this.cipher) return Promise.resolve()
    if (!this.socket) this.connect()
    return new Promise<void>((resolve, reject) => {
      if (signal?.aborted) { reject(new Error('Request aborted')); return }
      let settled = false
      const cleanup = (): void => { this.readyWaiters.delete(waiter); this.timers.clearTimeout(timer); signal?.removeEventListener('abort', onAbort) }
      const waiter = {
        resolve: () => { if (!settled) { settled = true; cleanup(); resolve() } },
        reject: (err: Error) => { if (!settled) { settled = true; cleanup(); reject(err) } },
      }
      const onAbort = (): void => waiter.reject(new Error('Request aborted'))
      const timer = this.timers.setTimeout(() => waiter.reject(new Error(
        this.hostOnline ? 'Timed out completing end-to-end encrypted handshake with your machine.' : 'Your machine is offline or not connected to the relay yet.',
      )), this.readyWaitMs)
      signal?.addEventListener('abort', onAbort, { once: true })
      this.readyWaiters.add(waiter)
    })
  }

  readonly fetch = async (input: string, init: RequestInit = {}): Promise<Response> => {
    const methodRaw = (init.method ?? 'GET').toUpperCase()
    if (methodRaw !== 'GET' && methodRaw !== 'POST' && methodRaw !== 'DELETE') {
      return new Response(JSON.stringify({ error: { code: 'method_not_allowed', message: 'Unsupported method' } }), { status: 405 })
    }
    const path = input.startsWith('/') ? input : new URL(input, 'https://relay.invalid').pathname
    const csrf = new Headers(init.headers).get('x-xerxes-csrf') ?? undefined
    let body: Record<string, unknown> | undefined
    if (typeof init.body === 'string' && init.body.length > 0) {
      const parsed: unknown = JSON.parse(init.body)
      if (isPlainObject(parsed)) body = parsed
    }
    await this.ensureReady(init.signal)
    if (!this.cipher) throw new Error('Relay tunnel is not ready')
    const id = `h${++this.reqSeq}`, cookie = this.tokenJar.header()
    return new Promise<Response>((resolve, reject) => {
      if (init.signal?.aborted) { reject(new Error('Request aborted')); return }
      const onAbort = (): void => { this.pendingHttp.delete(id); reject(new Error('Request aborted')) }
      init.signal?.addEventListener('abort', onAbort, { once: true })
      this.pendingHttp.set(id, { resolve, reject, cleanup: () => init.signal?.removeEventListener('abort', onAbort) })
      this.sendTunnel({ ch: 'http_req', id, method: methodRaw, path, ...compactObj({ csrf, cookie, body }) })
    })
  }

  readonly socketFactory: SocketFactory = (_url: string, handlers: SocketHandlers): SocketLike => {
    const sid = `s${++this.sidSeq}`
    const entry: VirtualSocketEntry = { handlers, opened: false, closed: false }
    this.virtualSockets.set(sid, entry)
    void this.ensureReady().then(
      () => { if (!entry.closed && this.cipher) this.sendTunnel({ ch: 'ws_open', sid, ...compactObj({ cookie: this.tokenJar.header(['__Host-xerxes_session']) }) }) },
      error => {
        if (entry.closed) return
        entry.closed = true; this.virtualSockets.delete(sid)
        handlers.error()
        handlers.close(1006, error instanceof Error ? error.message : 'Relay unavailable')
      },
    )
    return {
      send: data => { if (!entry.closed && entry.opened && this.cipher) this.sendTunnel({ ch: 'ws_msg', sid, data }) },
      close: (code = 1000, reason = '') => {
        if (entry.closed) return
        entry.closed = true; this.virtualSockets.delete(sid)
        if (this.cipher) this.sendTunnel({ ch: 'ws_close', sid, code, reason: reason.slice(0, 120) })
        handlers.close(code, reason)
      },
    }
  }
}
