// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Browser-side end-to-end encrypted (E2EE) relay client.
 *
 * Connects one resilient WebSocket to the Cloudflare Worker Durable Object
 * (`/relay/v1/client/<roomId>`), performs an authenticated ephemeral ECDH P-256
 * + PSK (`roomKey`) handshake with the user's machine, and multiplexes both
 * Hub HTTP identity calls (`fetch`) and Hub v1 WebSocket frames
 * (`socketFactory`) strictly inside AES-256-GCM ciphertext.
 *
 * Strictly browser-pure (`tsconfig.mobile.json`, `types: []`): zero Node or
 * Bun globals.
 */

import type { SocketFactory, SocketHandlers, SocketLike, Timers } from './hubConnection.js'
import {
  RelayCipher,
  base64urlEncode,
  computeHelloMac,
  decodeEcdhPublicKey,
  decodeNonce,
  decodeRoomKey,
  deriveRelaySession,
  generateEphemeralKeyPair,
  randomBase64url,
  verifyTagB64,
} from './relayCrypto.js'
import {
  RELAY_MAX_FRAME_BYTES,
  RELAY_NONCE_BYTES,
  RELAY_PROTOCOL_VERSION,
  isRelayCookieName,
  isRelayRoomId,
  isRelayRoomKeyB64,
  normalizeRelayOrigin,
  parseClientControlFrame,
  parseHostTunnelMessage,
  relayClientWsUrl,
  type RelayClientTunnelMessage,
  type RelayCookieName,
  type RelayCookieUpdate,
  type RelayHostTunnelMessage,
} from './relayProtocol.js'

export interface RelayConfig {
  readonly origin: string
  readonly roomId: string
  readonly roomKey: string
}

export interface RelayKeyValueStorage {
  getItem(key: string): string | null
  setItem(key: string, value: string): void
  removeItem(key: string): void
}

export const RELAY_CONFIG_STORAGE_KEY = 'xerxes.relay.config.v1'
export const RELAY_TOKENS_STORAGE_KEY = 'xerxes.relay.tokens.v1'

const NULL_BODY_STATUSES: ReadonlySet<number> = new Set([204, 205, 304])
const UTF8_ENCODER = new TextEncoder()

/** WHATWG WebSocket.close only accepts 1000 or 3000..4999 and reasons <= 123 UTF-8 bytes. */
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

export function browserRelayStorage(): RelayKeyValueStorage | undefined {
  try {
    return typeof localStorage === 'undefined' ? undefined : localStorage
  } catch {
    return undefined
  }
}

export function loadRelayConfig(storage: RelayKeyValueStorage | undefined, expectedOrigin: string): RelayConfig | undefined {
  if (storage === undefined) return undefined
  let raw: string | null = null
  try { raw = storage.getItem(RELAY_CONFIG_STORAGE_KEY) } catch { return undefined }
  if (raw === null || raw.length > 1024) return undefined
  try {
    const parsed: unknown = JSON.parse(raw)
    if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) return undefined
    const row = parsed as Record<string, unknown>
    if (typeof row.origin !== 'string' || !isRelayRoomId(row.roomId) || !isRelayRoomKeyB64(row.roomKey)) return undefined
    const origin = normalizeRelayOrigin(row.origin)
    if (origin !== normalizeRelayOrigin(expectedOrigin)) return undefined
    return { origin, roomId: row.roomId, roomKey: row.roomKey }
  } catch {
    return undefined
  }
}

export function saveRelayConfig(storage: RelayKeyValueStorage | undefined, config: RelayConfig): void {
  if (storage === undefined) return
  const normalized: RelayConfig = {
    origin: normalizeRelayOrigin(config.origin),
    roomId: config.roomId,
    roomKey: config.roomKey,
  }
  try {
    const existing = loadRelayConfig(storage, normalized.origin)
    if (existing !== undefined && (existing.roomId !== normalized.roomId || existing.roomKey !== normalized.roomKey)) {
      storage.removeItem(RELAY_TOKENS_STORAGE_KEY)
    }
    storage.setItem(RELAY_CONFIG_STORAGE_KEY, JSON.stringify(normalized))
  } catch {
    // Storage disabled (e.g. Safari private mode): keep working in memory for this session.
  }
}

export function clearRelayConfig(storage: RelayKeyValueStorage | undefined): void {
  if (storage === undefined) return
  try {
    storage.removeItem(RELAY_CONFIG_STORAGE_KEY)
    storage.removeItem(RELAY_TOKENS_STORAGE_KEY)
  } catch { /* ignore */ }
}

/**
 * Virtual cookie jar carried strictly inside the E2EE tunnel so Hub session
 * and refresh tokens are never sent in cleartext HTTP headers to the relay.
 * Syncs with `storage` on reads so multi-tab token rotations stay consistent.
 */
export class RelayTokenJar {
  private readonly values = new Map<RelayCookieName, string>()

  constructor(
    private readonly storage: RelayKeyValueStorage | undefined,
    private readonly roomId: string,
  ) {
    this.syncFromStorage()
  }

  private syncFromStorage(): void {
    if (this.storage === undefined) return
    let raw: string | null = null
    try { raw = this.storage.getItem(RELAY_TOKENS_STORAGE_KEY) } catch { return }
    if (raw === null) {
      this.values.clear()
      return
    }
    if (raw.length > 4096) return
    try {
      const parsed: unknown = JSON.parse(raw)
      if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) return
      const row = parsed as Record<string, unknown>
      if (row.roomId !== this.roomId) {
        this.values.clear()
        return
      }
      this.values.clear()
      if (typeof row.session === 'string' && row.session.length > 0 && row.session.length <= 512) {
        this.values.set('__Host-xerxes_session', row.session)
      }
      if (typeof row.refresh === 'string' && row.refresh.length > 0 && row.refresh.length <= 512) {
        this.values.set('__Host-xerxes_refresh', row.refresh)
      }
    } catch { /* ignore corrupt storage */ }
  }

  private persist(): void {
    if (this.storage === undefined) return
    const session = this.values.get('__Host-xerxes_session')
    const refresh = this.values.get('__Host-xerxes_refresh')
    try {
      if (session === undefined && refresh === undefined) {
        this.storage.removeItem(RELAY_TOKENS_STORAGE_KEY)
      } else {
        this.storage.setItem(
          RELAY_TOKENS_STORAGE_KEY,
          JSON.stringify({
            roomId: this.roomId,
            ...(session === undefined ? {} : { session }),
            ...(refresh === undefined ? {} : { refresh }),
          }),
        )
      }
    } catch { /* ignore */ }
  }

  apply(updates: readonly RelayCookieUpdate[] | undefined): void {
    if (updates === undefined || updates.length === 0) return
    this.syncFromStorage()
    let changed = false
    for (const item of updates) {
      if (!isRelayCookieName(item.name)) continue
      if (item.value === '' || item.maxAge === 0) {
        if (this.values.delete(item.name)) changed = true
      } else {
        this.values.set(item.name, item.value)
        changed = true
      }
    }
    if (changed) this.persist()
  }

  header(names: readonly RelayCookieName[] = ['__Host-xerxes_session', '__Host-xerxes_refresh']): string | undefined {
    this.syncFromStorage()
    const parts: string[] = []
    for (const name of names) {
      const value = this.values.get(name)
      if (value !== undefined && value.length > 0) parts.push(`${name}=${value}`)
    }
    return parts.length > 0 ? parts.join('; ') : undefined
  }

  clear(): void {
    this.values.clear()
    this.persist()
  }
}

export interface RelayRawSocketHandlers {
  open(): void
  text(data: string): void
  binary(data: Uint8Array): void
  close(code: number, reason: string): void
  error(): void
}

export interface RelayRawSocket {
  sendText(data: string): void
  sendBinary(data: Uint8Array<ArrayBuffer>): void
  close(code?: number, reason?: string): void
}

export type RelayRawSocketFactory = (url: string, handlers: RelayRawSocketHandlers) => RelayRawSocket

export const browserRelayRawSocketFactory: RelayRawSocketFactory = (url, handlers) => {
  const socket = new WebSocket(url)
  socket.binaryType = 'arraybuffer'
  socket.addEventListener('open', () => handlers.open())
  socket.addEventListener('message', event => {
    if (typeof event.data === 'string') {
      handlers.text(event.data)
    } else if (event.data instanceof ArrayBuffer) {
      handlers.binary(new Uint8Array(event.data))
    } else if (typeof Blob !== 'undefined' && event.data instanceof Blob) {
      void event.data.arrayBuffer().then(
        buf => handlers.binary(new Uint8Array(buf)),
        () => {
          try { socket.close(4002, 'unreadable binary frame') } catch { socket.close(1000) }
        },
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
      try {
        socket.close(safe.code, safe.reason)
      } catch {
        try { socket.close(1000) } catch { /* already closed */ }
      }
    },
  }
}

const defaultTimers: Timers = {
  setTimeout: (callback, ms) => globalThis.setTimeout(callback, ms),
  clearTimeout: handle => globalThis.clearTimeout(handle as ReturnType<typeof setTimeout>),
}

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

interface PendingHttp {
  readonly resolve: (response: Response) => void
  readonly reject: (error: Error) => void
  readonly cleanup: () => void
}

interface VirtualSocketEntry {
  readonly handlers: SocketHandlers
  opened: boolean
  closed: boolean
}

type HandshakeState =
  | { readonly phase: 'starting' }
  | {
      readonly phase: 'awaiting_ack'
      readonly clientPrivateKey: CryptoKey
      readonly clientPkB64: string
      readonly clientNonceB64: string
    }
  | { readonly phase: 'completing' }

const DEFAULT_READY_WAIT_MS = 10_000
const DEFAULT_PROBE_TIMEOUT_MS = 4_000
const RECONNECT_BASE_MS = 500
const RECONNECT_MAX_MS = 10_000

/**
 * Manages the single E2EE WebSocket link to the Cloudflare Worker relay and
 * exposes drop-in `fetch` (for `createHubHttp`) and `socketFactory` (for
 * `HubConnection`).
 */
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
    if (decodedKey === undefined) throw new Error('Invalid E2EE relay room key')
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

  state(): RelayLinkState {
    return this.stateValue
  }

  private setState(next: RelayLinkState): void {
    if (this.stateValue === next) return
    this.stateValue = next
    this.onStateChange?.(next)
  }

  setVisible(visible: boolean): void {
    this.visible = visible
    if (visible && !this.disposed && this.socket === undefined && this.stateValue !== 'idle') {
      this.reconnectNow()
    }
  }

  start(): void {
    if (this.disposed || this.socket !== undefined) return
    this.connect()
  }

  reconnectNow(): void {
    if (this.disposed) return
    this.clearReconnectTimer()
    this.attempt = 0
    if (this.socket !== undefined) {
      const current = this.socket
      this.teardownLink(1000, 'reconnecting')
      try { current.close(1000, 'reconnecting') } catch { /* ignore */ }
    }
    this.connect()
  }

  /**
   * Probe an apparently ready E2EE tunnel after phone sleep / network switch.
   * If the host does not answer `ping` within `timeoutMs`, tears down and
   * reconnects the outer relay WebSocket immediately.
   */
  verifyLink(timeoutMs = DEFAULT_PROBE_TIMEOUT_MS): Promise<'ok' | 'reconnecting' | 'skipped'> {
    if (this.disposed) return Promise.resolve('skipped')
    if (this.socket === undefined) {
      if (this.stateValue !== 'idle') {
        this.reconnectNow()
        return Promise.resolve('reconnecting')
      }
      return Promise.resolve('skipped')
    }
    if (this.cipher === undefined) return Promise.resolve('skipped')
    const id = `p${++this.pingSeq}`
    const sgen = this.sessionGen
    return new Promise(resolve => {
      let settled = false
      const done = (outcome: 'ok' | 'reconnecting'): void => {
        if (settled) return
        settled = true
        this.timers.clearTimeout(timer)
        this.pendingPings.delete(id)
        resolve(outcome)
      }
      const timer = this.timers.setTimeout(() => {
        if (!this.disposed && this.sessionGen === sgen && this.cipher !== undefined) {
          this.reconnectNow()
        }
        done('reconnecting')
      }, timeoutMs)
      this.pendingPings.set(id, done)
      this.sendTunnel({ ch: 'ping', id })
    })
  }

  close(): void {
    if (this.disposed) return
    this.disposed = true
    this.clearReconnectTimer()
    const current = this.socket
    this.teardownLink(1000, 'client closed')
    try { current?.close(1000, 'client closed') } catch { /* ignore */ }
    this.rejectReadyWaiters(new Error('Relay client closed'))
    this.setState('closed')
  }

  private clearReconnectTimer(): void {
    if (this.reconnectTimer !== undefined) {
      this.timers.clearTimeout(this.reconnectTimer)
      this.reconnectTimer = undefined
    }
  }

  private connect(): void {
    if (this.disposed || this.socket !== undefined) return
    this.clearReconnectTimer()
    const gen = ++this.generation
    this.sessionGen += 1
    this.hostOnline = false
    this.handshake = undefined
    this.cipher = undefined
    this.sendChain = Promise.resolve()
    this.recvChain = Promise.resolve()
    this.setState('connecting')

    let raw: RelayRawSocket
    try {
      raw = this.rawFactory(this.wsUrl, {
        open: () => {
          if (gen !== this.generation || this.disposed) return
          this.attempt = 0
          // Wait for host_status from the Durable Object; if host is already online it arrives immediately.
          this.setState('waiting_host')
        },
        text: data => {
          if (gen !== this.generation || this.disposed) return
          this.onControlText(gen, data)
        },
        binary: data => {
          if (gen !== this.generation || this.disposed) return
          this.onEncryptedBinary(gen, this.sessionGen, data)
        },
        close: (code, reason) => {
          if (gen !== this.generation) return
          this.onRawClose(code, reason)
        },
        error: () => {
          // Wait for close event to drive backoff.
        },
      })
    } catch {
      this.scheduleReconnect()
      return
    }
    this.socket = raw
  }

  private onRawClose(code: number, reason: string): void {
    this.teardownLink(code || 1006, reason || 'relay link closed')
    if (this.disposed) return
    this.scheduleReconnect()
  }

  private scheduleReconnect(): void {
    if (this.disposed) return
    this.setState('reconnecting')
    if (!this.visible) return
    this.clearReconnectTimer()
    this.attempt += 1
    const step = Math.min(RECONNECT_MAX_MS, RECONNECT_BASE_MS * 2 ** Math.max(0, this.attempt - 1))
    const delay = Math.round(step / 2 + this.random() * (step / 2))
    this.reconnectTimer = this.timers.setTimeout(() => {
      this.reconnectTimer = undefined
      if (!this.disposed && this.visible) this.connect()
    }, delay)
  }

  private teardownSession(code: number, reason: string): void {
    this.sessionGen += 1
    this.handshake = undefined
    this.cipher = undefined
    this.sendChain = Promise.resolve()
    this.recvChain = Promise.resolve()
    for (const [id, settlePing] of [...this.pendingPings]) {
      this.pendingPings.delete(id)
      settlePing('reconnecting')
    }
    for (const [id, pending] of [...this.pendingHttp]) {
      this.pendingHttp.delete(id)
      pending.cleanup()
      pending.reject(new Error(reason))
    }
    for (const [sid, entry] of [...this.virtualSockets]) {
      this.virtualSockets.delete(sid)
      if (!entry.closed) {
        entry.closed = true
        entry.handlers.close(code, reason)
      }
    }
  }

  private teardownLink(code: number, reason: string): void {
    this.generation += 1
    this.socket = undefined
    this.hostOnline = false
    this.teardownSession(code, reason)
  }

  private failHandshake(reason: string): void {
    const current = this.socket
    this.teardownLink(4008, reason)
    this.rejectReadyWaiters(new Error(reason))
    try { current?.close(4008, reason) } catch { /* ignore */ }
    if (!this.disposed) this.scheduleReconnect()
  }

  private onControlText(gen: number, raw: string): void {
    const frame = parseClientControlFrame(raw)
    if (frame === undefined) {
      this.failHandshake('Malformed relay control frame')
      return
    }
    if (frame.t === 'host_status') {
      this.hostOnline = frame.online
      if (frame.online) {
        // Every `host_status(online: true)` begins a fresh host epoch (including host
        // superseding without an intervening offline notice): tear down stale session
        // state before starting a clean ephemeral E2EE handshake.
        if (this.cipher !== undefined || this.handshake !== undefined) {
          this.teardownSession(1001, 'Your machine reconnected')
        }
        void this.beginHandshake(gen)
      } else {
        this.teardownSession(1001, 'Your machine went offline')
        this.setState('waiting_host')
      }
      return
    }
    if (frame.t === 'error') {
      this.failHandshake(frame.message)
      return
    }
    if (frame.t === 'hello_ack') {
      void this.completeHandshake(gen, frame.pk, frame.n, frame.verify)
      return
    }
    this.failHandshake('Unexpected relay handshake frame')
  }

  private async beginHandshake(gen: number): Promise<void> {
    if (gen !== this.generation || this.disposed || this.socket === undefined) return
    const sgen = ++this.sessionGen
    this.handshake = { phase: 'starting' }
    this.setState('handshaking')
    try {
      const pair = await generateEphemeralKeyPair()
      const clientNonceB64 = randomBase64url(RELAY_NONCE_BYTES)
      const mac = await computeHelloMac(this.roomKey, this.roomId, pair.publicKeyB64, clientNonceB64)
      if (gen !== this.generation || sgen !== this.sessionGen || this.disposed || this.socket === undefined) return
      this.handshake = {
        phase: 'awaiting_ack',
        clientPrivateKey: pair.privateKey,
        clientPkB64: pair.publicKeyB64,
        clientNonceB64,
      }
      this.socket.sendText(JSON.stringify({
        v: RELAY_PROTOCOL_VERSION,
        t: 'hello',
        pk: pair.publicKeyB64,
        n: clientNonceB64,
        mac: base64urlEncode(mac),
      }))
    } catch (error) {
      if (gen !== this.generation || sgen !== this.sessionGen) return
      this.failHandshake(error instanceof Error ? error.message : 'E2EE handshake failed')
    }
  }

  private async completeHandshake(gen: number, serverPkB64: string, serverNonceB64: string, serverVerifyB64: string): Promise<void> {
    const pending = this.handshake
    if (gen !== this.generation || this.disposed || this.socket === undefined || pending?.phase !== 'awaiting_ack') {
      this.failHandshake('Unexpected hello_ack')
      return
    }
    const sgen = this.sessionGen
    // Transition synchronously before any await so duplicate hello_ack frames fail closed.
    this.handshake = { phase: 'completing' }
    const peerPublicKeyRaw = decodeEcdhPublicKey(serverPkB64)
    if (peerPublicKeyRaw === undefined || decodeNonce(serverNonceB64) === undefined) {
      this.failHandshake('Invalid server handshake key or nonce')
      return
    }
    try {
      const derived = await deriveRelaySession({
        roomKey: this.roomKey,
        roomId: this.roomId,
        role: 'client',
        localPrivateKey: pending.clientPrivateKey,
        peerPublicKeyRaw,
        clientPkB64: pending.clientPkB64,
        clientNonceB64: pending.clientNonceB64,
        serverPkB64,
        serverNonceB64,
      })
      if (gen !== this.generation || sgen !== this.sessionGen || this.disposed || this.socket === undefined) return
      if (!verifyTagB64(derived.serverVerifyB64, serverVerifyB64)) {
        this.failHandshake('E2EE key verification failed; check your pairing link')
        return
      }
      this.handshake = undefined
      this.cipher = derived.cipher
      this.socket.sendText(JSON.stringify({
        v: RELAY_PROTOCOL_VERSION,
        t: 'finish',
        verify: derived.clientVerifyB64,
      }))
      this.setState('ready')
      this.resolveReadyWaiters()
    } catch (error) {
      if (gen !== this.generation || sgen !== this.sessionGen) return
      this.failHandshake(error instanceof Error ? error.message : 'E2EE handshake failed')
    }
  }

  private onEncryptedBinary(gen: number, sgen: number, bytes: Uint8Array): void {
    const cipher = this.cipher
    if (cipher === undefined || bytes.byteLength > RELAY_MAX_FRAME_BYTES) {
      this.failHandshake('Unexpected encrypted frame before handshake completed')
      return
    }
    this.recvChain = this.recvChain.then(async () => {
      if (gen !== this.generation || sgen !== this.sessionGen || this.cipher !== cipher) return
      let plaintext: string
      try {
        plaintext = await cipher.decryptFrame(bytes)
      } catch (error) {
        if (gen === this.generation && sgen === this.sessionGen) {
          this.failHandshake(error instanceof Error ? error.message : 'Relay decryption failed')
        }
        return
      }
      const message = parseHostTunnelMessage(plaintext)
      if (message === undefined) {
        if (gen === this.generation && sgen === this.sessionGen) this.failHandshake('Malformed decrypted relay message')
        return
      }
      try {
        this.dispatchTunnelMessage(message)
      } catch (error) {
        if (gen === this.generation && sgen === this.sessionGen) {
          this.failHandshake(error instanceof Error ? error.message : 'Relay message dispatch failed')
        }
      }
    })
  }

  private sendTunnel(message: RelayClientTunnelMessage): void {
    const gen = this.generation
    const sgen = this.sessionGen
    const cipher = this.cipher
    const socket = this.socket
    if (cipher === undefined || socket === undefined) return
    const serialized = JSON.stringify(message)
    this.sendChain = this.sendChain.then(async () => {
      if (gen !== this.generation || sgen !== this.sessionGen || this.cipher !== cipher || this.socket !== socket) return
      try {
        const encrypted = await cipher.encryptText(serialized)
        if (gen !== this.generation || sgen !== this.sessionGen || this.cipher !== cipher || this.socket !== socket) return
        socket.sendBinary(encrypted)
      } catch (error) {
        if (gen === this.generation && sgen === this.sessionGen) {
          this.failHandshake(error instanceof Error ? error.message : 'Relay encryption failed')
        }
      }
    })
  }

  private dispatchTunnelMessage(message: RelayHostTunnelMessage): void {
    switch (message.ch) {
      case 'http_res': {
        this.tokenJar.apply(message.cookies)
        const pending = this.pendingHttp.get(message.id)
        if (pending === undefined) return
        this.pendingHttp.delete(message.id)
        pending.cleanup()
        const response = NULL_BODY_STATUSES.has(message.status)
          ? new Response(null, { status: message.status })
          : new Response(JSON.stringify(message.body), {
              status: message.status,
              headers: { 'content-type': 'application/json; charset=utf-8' },
            })
        pending.resolve(response)
        return
      }
      case 'ws_opened': {
        const entry = this.virtualSockets.get(message.sid)
        if (entry === undefined || entry.closed || entry.opened) return
        entry.opened = true
        entry.handlers.open()
        return
      }
      case 'ws_msg': {
        const entry = this.virtualSockets.get(message.sid)
        if (entry === undefined || entry.closed) return
        entry.handlers.message(message.data)
        return
      }
      case 'ws_close': {
        const entry = this.virtualSockets.get(message.sid)
        if (entry === undefined || entry.closed) return
        entry.closed = true
        this.virtualSockets.delete(message.sid)
        entry.handlers.close(message.code, message.reason)
        return
      }
      case 'pong': {
        const settlePing = this.pendingPings.get(message.id)
        if (settlePing !== undefined) {
          this.pendingPings.delete(message.id)
          settlePing('ok')
        }
        return
      }
    }
  }

  private resolveReadyWaiters(): void {
    for (const waiter of [...this.readyWaiters]) {
      this.readyWaiters.delete(waiter)
      waiter.resolve()
    }
  }

  private rejectReadyWaiters(error: Error): void {
    for (const waiter of [...this.readyWaiters]) {
      this.readyWaiters.delete(waiter)
      waiter.reject(error)
    }
  }

  ensureReady(signal?: AbortSignal | null): Promise<void> {
    if (this.disposed) return Promise.reject(new Error('Relay client closed'))
    if (this.cipher !== undefined) return Promise.resolve()
    if (this.socket === undefined) this.connect()
    return new Promise<void>((resolve, reject) => {
      if (signal?.aborted) {
        reject(new Error('Request aborted'))
        return
      }
      let settled = false
      const waiter = {
        resolve: () => {
          if (settled) return
          settled = true
          cleanup()
          resolve()
        },
        reject: (error: Error) => {
          if (settled) return
          settled = true
          cleanup()
          reject(error)
        },
      }
      const onAbort = (): void => {
        waiter.reject(new Error('Request aborted'))
      }
      const timer = this.timers.setTimeout(() => {
        waiter.reject(
          new Error(
            this.hostOnline
              ? 'Timed out completing end-to-end encrypted handshake with your machine.'
              : 'Your machine is offline or not connected to the relay yet.',
          ),
        )
      }, this.readyWaitMs)
      const cleanup = (): void => {
        this.readyWaiters.delete(waiter)
        this.timers.clearTimeout(timer)
        signal?.removeEventListener('abort', onAbort)
      }
      signal?.addEventListener('abort', onAbort, { once: true })
      this.readyWaiters.add(waiter)
    })
  }

  /**
   * Drop-in `FetchLike` for `createHubHttp(...)`. Sends Hub identity/push HTTP
   * calls strictly inside the E2EE tunnel and stores returned cookies locally.
   */
  readonly fetch = async (input: string, init: RequestInit = {}): Promise<Response> => {
    const methodRaw = (init.method ?? 'GET').toUpperCase()
    if (methodRaw !== 'GET' && methodRaw !== 'POST' && methodRaw !== 'DELETE') {
      return new Response(JSON.stringify({ error: { code: 'method_not_allowed', message: 'Unsupported method' } }), { status: 405 })
    }
    const path = input.startsWith('/') ? input : new URL(input, 'https://relay.invalid').pathname
    const headers = new Headers(init.headers)
    const csrf = headers.get('x-xerxes-csrf') ?? undefined
    let body: Record<string, unknown> | undefined
    if (typeof init.body === 'string' && init.body.length > 0) {
      const parsed: unknown = JSON.parse(init.body)
      if (typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed)) {
        body = parsed as Record<string, unknown>
      }
    }
    await this.ensureReady(init.signal)
    if (this.cipher === undefined) throw new Error('Relay tunnel is not ready')
    const id = `h${++this.reqSeq}`
    const cookie = this.tokenJar.header()
    return new Promise<Response>((resolve, reject) => {
      if (init.signal?.aborted) {
        reject(new Error('Request aborted'))
        return
      }
      const onAbort = (): void => {
        this.pendingHttp.delete(id)
        reject(new Error('Request aborted'))
      }
      const cleanup = (): void => {
        init.signal?.removeEventListener('abort', onAbort)
      }
      init.signal?.addEventListener('abort', onAbort, { once: true })
      this.pendingHttp.set(id, { resolve, reject, cleanup })
      this.sendTunnel({
        ch: 'http_req',
        id,
        method: methodRaw,
        path,
        ...(csrf === undefined ? {} : { csrf }),
        ...(cookie === undefined ? {} : { cookie }),
        ...(body === undefined ? {} : { body }),
      })
    })
  }

  /**
   * Drop-in `SocketFactory` for `HubConnection`. Bridges Hub v1 frames over the
   * authenticated E2EE tunnel to the local Hub's `/api/hub/v1/ws`.
   */
  readonly socketFactory: SocketFactory = (_url: string, handlers: SocketHandlers): SocketLike => {
    const sid = `s${++this.sidSeq}`
    const entry: VirtualSocketEntry = { handlers, opened: false, closed: false }
    this.virtualSockets.set(sid, entry)

    void this.ensureReady().then(
      () => {
        if (entry.closed || this.cipher === undefined) return
        const cookie = this.tokenJar.header(['__Host-xerxes_session'])
        this.sendTunnel({ ch: 'ws_open', sid, ...(cookie === undefined ? {} : { cookie }) })
      },
      error => {
        if (entry.closed) return
        entry.closed = true
        this.virtualSockets.delete(sid)
        handlers.error()
        handlers.close(1006, error instanceof Error ? error.message : 'Relay unavailable')
      },
    )

    return {
      send: data => {
        if (entry.closed || !entry.opened || this.cipher === undefined) return
        this.sendTunnel({ ch: 'ws_msg', sid, data })
      },
      close: (code = 1000, reason = '') => {
        if (entry.closed) return
        entry.closed = true
        this.virtualSockets.delete(sid)
        if (this.cipher !== undefined) {
          this.sendTunnel({ ch: 'ws_close', sid, code, reason: reason.slice(0, 120) })
        }
        handlers.close(code, reason)
      },
    }
  }
}
