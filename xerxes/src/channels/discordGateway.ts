// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ChannelHttpError, providerUrl, type ChannelFetch } from './http.js'
import { recordValue } from './relay.js'
import { errMsg, nonNegativeInteger } from './webhookRelay.js'

const FATAL_CLOSE_CODES = new Set([4004, 4010, 4011, 4012, 4013, 4014])
export const DISCORD_GATEWAY_BASE_INTENTS = (1 << 0) | (1 << 9) | (1 << 12)
export const DISCORD_GATEWAY_MESSAGE_CONTENT_INTENT = 1 << 15

export interface DiscordGatewayBot { readonly url: string }
export interface DiscordGatewayRestPort { gatewayBot(botToken: string): Promise<DiscordGatewayBot> }
export interface DiscordGatewaySocket { close(code?: number, reason?: string): void | Promise<void>; send(payload: string): void | Promise<void> }
export interface DiscordGatewayCloseEvent { readonly code: number; readonly reason: string }
export interface DiscordGatewayConnectionHandlers {
  onClose(socket: DiscordGatewaySocket, event: DiscordGatewayCloseEvent): void
  onError(socket: DiscordGatewaySocket, error: unknown): void
  onMessage(socket: DiscordGatewaySocket, payload: string): void
  onOpen(socket: DiscordGatewaySocket): void
}
export interface DiscordGatewayWebSocketPort { connect(url: string, handlers: DiscordGatewayConnectionHandlers): Promise<DiscordGatewaySocket> }
export interface DiscordGatewayClock { clearTimeout(timer: unknown): void; setTimeout(callback: () => void, milliseconds: number): unknown }
export interface DiscordGatewayPorts {
  readonly clock?: DiscordGatewayClock; readonly random?: () => number; readonly rest: DiscordGatewayRestPort; readonly webSocket: DiscordGatewayWebSocketPort
}
export interface DiscordGatewayDispatch { readonly data: Readonly<Record<string, unknown>>; readonly sequence: number | undefined; readonly type: string }
export interface DiscordGatewayState { readonly connected: boolean; readonly lastError: string; readonly sequence: number | undefined; readonly sessionId: string | undefined }
export interface DiscordGatewayTransportOptions {
  readonly botToken: string; readonly messageContentIntent?: boolean
  readonly onDispatch: (dispatch: DiscordGatewayDispatch) => void | Promise<void>
  readonly onError?: (error: unknown) => void; readonly ports: DiscordGatewayPorts; readonly reconnectDelay?: number
}

/** Direct Discord Gateway v10 state machine over explicit REST and WebSocket ports. */
export class DiscordGatewayTransport {
  private active = false
  private awaitingAck = false
  private readonly botToken: string
  private readonly clock: DiscordGatewayClock
  private connecting = false
  private gen = 0
  private gatewayUrl = ''
  private hbInterval = 0
  private hbTimer: unknown
  private lastErrorText = ''
  private readonly messageContentIntent: boolean
  private readonly onDispatch: (dispatch: DiscordGatewayDispatch) => void | Promise<void>
  private readonly onError: ((error: unknown) => void) | undefined
  private readonly ports: DiscordGatewayPorts
  private readonly random: () => number
  private readonly reconnectDelay: number
  private reconnectAttempts = 0
  private reconnectTimer: unknown
  private resumeUrl = ''
  private sequence: number | undefined
  private sessionId: string | undefined
  private socket: DiscordGatewaySocket | undefined

  constructor(options: DiscordGatewayTransportOptions) {
    this.botToken = reqText(options.botToken, 'Discord bot token')
    this.clock = options.ports.clock ?? systemClock
    this.messageContentIntent = options.messageContentIntent ?? true
    this.onDispatch = options.onDispatch
    this.onError = options.onError
    this.ports = options.ports
    this.random = options.ports.random ?? Math.random
    this.reconnectDelay = nonNegativeInteger(options.reconnectDelay ?? 1_000, 'reconnectDelay')
  }

  get state(): DiscordGatewayState {
    return { connected: this.socket !== undefined, lastError: this.lastErrorText, sequence: this.sequence, sessionId: this.sessionId }
  }

  async start(): Promise<void> {
    if (this.active) return
    this.active = true; this.lastErrorText = ''
    try { await this.open(true) } catch (error) { this.active = false; this.clearTimers(true); this.socket = undefined; throw error }
  }

  async stop(): Promise<void> {
    this.active = false; this.gen += 1; this.clearTimers(true)
    const socket = this.socket; this.socket = undefined
    if (socket) await socket.close(1000, 'Xerxes Discord gateway stopped')
  }

  private async open(initial: boolean): Promise<void> {
    if (!this.active || this.connecting) return
    this.connecting = true
    const gen = ++this.gen
    try {
      const url = this.resumeUrl
        ? discordGatewayUrl(this.resumeUrl)
        : discordGatewayUrl(this.gatewayUrl ||= reqText((await this.ports.rest.gatewayBot(this.botToken)).url, 'Discord Gateway URL'))
      const socket = await this.ports.webSocket.connect(url, {
        onOpen: s => this.acceptSocket(gen, s),
        onMessage: (s, payload) => { void this.handleMessage(gen, s, payload) },
        onClose: (s, ev) => this.handleClose(gen, s, ev),
        onError: (s, err) => {
          if (gen !== this.gen || !this.active) return
          this.report(err)
          if (s === this.socket) this.socket = undefined
          this.clearTimers(false)
          this.scheduleReconnect(this.canResume())
          void s.close(4000, 'Discord Gateway reconnecting after socket error')
        },
      })
      this.acceptSocket(gen, socket)
    } catch (error) {
      this.report(error)
      if (initial) throw error
      this.scheduleReconnect(this.canResume())
    } finally { this.connecting = false }
  }

  private acceptSocket(gen: number, socket: DiscordGatewaySocket): boolean {
    if (!this.active || gen !== this.gen) { void socket.close(1000, 'stale Discord gateway connection'); return false }
    this.socket = socket
    return true
  }

  private async handleMessage(gen: number, socket: DiscordGatewaySocket, payload: string): Promise<void> {
    if (!this.acceptSocket(gen, socket)) return
    let frame: Readonly<Record<string, unknown>>
    try { frame = recordValue(JSON.parse(payload)) } catch { this.report(new TypeError('Discord Gateway sent an invalid JSON frame')); return }
    const seq = nonNegInt(frame.s), op = nonNegInt(frame.op)
    if (seq !== undefined) this.sequence = seq
    if (op === undefined) { this.report(new TypeError('Discord Gateway frame omitted a valid opcode')); return }
    if (op === 0) {
      const type = typeof frame.t === 'string' ? frame.t : ''
      if (!type) return
      const data = recordValue(frame.d)
      if (type === 'READY') {
        if (typeof data.session_id === 'string' && data.session_id) this.sessionId = data.session_id
        if (typeof data.resume_gateway_url === 'string' && data.resume_gateway_url) this.resumeUrl = data.resume_gateway_url
        this.reconnectAttempts = 0
      }
      try { await this.onDispatch({ data, sequence: seq, type }) } catch (error) { this.report(error) }
    } else if (op === 1 && this.active && socket === this.socket) {
      this.awaitingAck = true; await this.send(socket, { op: 1, d: this.sequence ?? null })
    } else if (op === 7) this.scheduleReconnect(this.canResume())
    else if (op === 9) {
      const resumable = frame.d === true
      if (!resumable) this.clearSession()
      this.scheduleReconnect(resumable && this.canResume(), 1_000 + Math.floor(Math.min(1, Math.max(0, this.random())) * 4_000))
    } else if (op === 10) await this.handleHello(socket, frame.d)
    else if (op === 11) this.awaitingAck = false
  }

  private async handleHello(socket: DiscordGatewaySocket, value: unknown): Promise<void> {
    const raw = recordValue(value).heartbeat_interval
    if (typeof raw !== 'number' || !Number.isSafeInteger(raw) || raw < 1) {
      this.report(new TypeError('Discord Gateway HELLO omitted heartbeat_interval')); this.scheduleReconnect(false); return
    }
    this.hbInterval = raw; this.awaitingAck = false; this.clearTimers(false)
    await this.heartbeat(socket)
    if (!this.active || socket !== this.socket) return
    await this.send(socket, this.canResume()
      ? { op: 6, d: { seq: this.sequence, session_id: this.sessionId, token: this.botToken } }
      : { op: 2, d: { intents: discordGatewayIntents(this.messageContentIntent), properties: { $browser: 'xerxes', $device: 'xerxes', $os: 'bun' }, token: this.botToken } })
  }

  private async heartbeat(socket: DiscordGatewaySocket): Promise<void> {
    if (!this.active || socket !== this.socket) return
    if (this.awaitingAck) { this.scheduleReconnect(this.canResume()); return }
    this.awaitingAck = true
    await this.send(socket, { op: 1, d: this.sequence ?? null })
    if (!this.active || socket !== this.socket || !this.hbInterval) return
    this.hbTimer = this.clock.setTimeout(() => { this.hbTimer = undefined; void this.heartbeat(socket) }, this.hbInterval)
  }

  private async send(socket: DiscordGatewaySocket, frame: object): Promise<void> {
    try { await socket.send(JSON.stringify(frame)) } catch (error) { this.report(error); this.scheduleReconnect(this.canResume()) }
  }

  private handleClose(gen: number, socket: DiscordGatewaySocket, ev: DiscordGatewayCloseEvent): void {
    if (gen !== this.gen || !this.active) return
    if (socket === this.socket) this.socket = undefined
    this.clearTimers(false)
    if (FATAL_CLOSE_CODES.has(ev.code)) {
      this.report(new Error(`Discord Gateway closed permanently (${ev.code})`))
      this.active = false; this.clearTimers(true); return
    }
    this.scheduleReconnect(this.canResume())
  }

  private scheduleReconnect(resumable: boolean, explicitDelay?: number): void {
    if (!this.active || this.reconnectTimer !== undefined) return
    this.clearTimers(false)
    if (!resumable) this.clearSession()
    const socket = this.socket; this.socket = undefined; this.gen += 1
    if (socket) void socket.close(4000, 'Discord Gateway reconnecting')
    const delay = explicitDelay ?? Math.min(30_000, this.reconnectDelay * (2 ** Math.min(this.reconnectAttempts++, 5)))
    this.reconnectTimer = this.clock.setTimeout(() => { this.reconnectTimer = undefined; void this.open(false) }, delay)
  }

  private canResume(): boolean { return this.sessionId !== undefined && this.sequence !== undefined }
  private clearSession(): void { this.sessionId = undefined; this.sequence = undefined; this.resumeUrl = '' }

  private clearTimers(includeReconnect: boolean): void {
    if (this.hbTimer !== undefined) { this.clock.clearTimeout(this.hbTimer); this.hbTimer = undefined; this.awaitingAck = false }
    if (includeReconnect && this.reconnectTimer !== undefined) { this.clock.clearTimeout(this.reconnectTimer); this.reconnectTimer = undefined }
  }

  private report(error: unknown): void {
    this.lastErrorText = errMsg(error)
    try { this.onError?.(error) } catch { /* isolate hook */ }
  }
}

export class FetchDiscordGatewayRestPort implements DiscordGatewayRestPort {
  private readonly apiBaseUrl: string
  private readonly fetchImplementation: ChannelFetch
  constructor(options: { readonly apiBaseUrl?: string; readonly fetchImplementation?: ChannelFetch } = {}) {
    this.apiBaseUrl = options.apiBaseUrl ?? 'https://discord.com/api/v10/'
    this.fetchImplementation = options.fetchImplementation ?? fetch
  }
  async gatewayBot(botToken: string): Promise<DiscordGatewayBot> {
    const res = await this.fetchImplementation(providerUrl(this.apiBaseUrl, 'gateway/bot'), {
      headers: { Authorization: `Bot ${reqText(botToken, 'Discord bot token')}`, Accept: 'application/json' }, method: 'GET',
    })
    if (!res.ok) throw new ChannelHttpError(res.status)
    const p = recordValue(await res.json().catch(() => undefined))
    return { url: discordGatewayUrl(reqText(typeof p.url === 'string' ? p.url : '', 'Discord Gateway URL')) }
  }
}

export class BunDiscordGatewayWebSocketPort implements DiscordGatewayWebSocketPort {
  connect(url: string, handlers: DiscordGatewayConnectionHandlers): Promise<DiscordGatewaySocket> {
    const endpoint = discordGatewayUrl(url)
    return new Promise((resolve, reject) => {
      let settled = false, raw: WebSocket
      try { raw = new WebSocket(endpoint) } catch (error) { reject(error); return }
      const socket: DiscordGatewaySocket = { close: (c, r) => raw.close(c, r), send: p => raw.send(p) }
      const settle = (fn: () => void): void => { if (!settled) { settled = true; fn() } }
      raw.addEventListener('open', () => { handlers.onOpen(socket); settle(() => resolve(socket)) })
      raw.addEventListener('message', ev => {
        void decodeWs(ev.data).then(p => { if (p !== undefined) handlers.onMessage(socket, p) }, e => handlers.onError(socket, e))
      })
      raw.addEventListener('error', ev => {
        const err = new Error('Discord Gateway WebSocket error', { cause: ev })
        handlers.onError(socket, err); settle(() => reject(err))
      })
      raw.addEventListener('close', ev => {
        handlers.onClose(socket, { code: ev.code, reason: ev.reason })
        settle(() => reject(new Error(`Discord Gateway closed before opening (${ev.code})`)))
      })
    })
  }
}

export function discordGatewayUrl(value: string): string {
  let url: URL
  try { url = new URL(value) } catch (error) { throw new TypeError('Discord Gateway URL must be absolute', { cause: error }) }
  if (url.protocol !== 'ws:' && url.protocol !== 'wss:') throw new TypeError('Discord Gateway URL must use WS or WSS')
  url.searchParams.set('v', '10'); url.searchParams.set('encoding', 'json')
  return url.toString()
}

export const discordGatewayIntents = (messageContentIntent = true): number =>
  DISCORD_GATEWAY_BASE_INTENTS | (messageContentIntent ? DISCORD_GATEWAY_MESSAGE_CONTENT_INTENT : 0)

const systemClock: DiscordGatewayClock = {
  clearTimeout: t => globalThis.clearTimeout(t as number),
  setTimeout: (cb, ms) => globalThis.setTimeout(cb, ms),
}
const nonNegInt = (v: unknown): number | undefined => (typeof v === 'number' && Number.isSafeInteger(v) && v >= 0 ? v : undefined)
function reqText(value: string, name: string): string {
  const n = value.trim()
  if (!n) throw new TypeError(`${name} is required`)
  return n
}
async function decodeWs(value: unknown): Promise<string | undefined> {
  if (typeof value === 'string') return value
  if (value instanceof ArrayBuffer || ArrayBuffer.isView(value)) return new TextDecoder().decode(value)
  return value instanceof Blob ? value.text() : undefined
}
