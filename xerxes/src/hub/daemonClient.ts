// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { HubOperatorError, isPrivateProviderType } from './ports.js'
import { isRecord } from './protocol.js'

export const DAEMON_MAX_FRAME_BYTES = 16 * 1024 * 1024
const UTF8_ENC = new TextEncoder()
const UTF8_DEC = new TextDecoder()
const looksLikeSessionId = (v: string): boolean => /^[0-9a-fA-F]{8,32}$/.test(v)

export type DaemonConnectionState = 'connecting' | 'online' | 'disconnected' | 'needs_operator' | 'closed'
export interface DaemonHandshake { readonly initialized: Readonly<Record<string, unknown>>; readonly status: Readonly<Record<string, unknown>> }
export interface DaemonCallOptions { readonly signal?: AbortSignal; readonly timeoutMs?: number }
export interface HubDaemonClientOptions {
  readonly socketPath?: string
  readonly resolveSocketPath?: (signal: AbortSignal) => Promise<string>
  readonly projectDir: string
  readonly sessionKey?: string
  readonly requestTimeoutMs?: number
  readonly connectTimeoutMs?: number
  readonly retryBaseMs?: number
  readonly retryMaxMs?: number
  /** Try again this long after an error that needs a person. Without it the client waits for `reconnect()`. */
  readonly operatorRetryMs?: number
  readonly random?: () => number
  readonly maxFrameBytes?: number
  readonly deferBackoffReset?: boolean
}
export class DaemonTransportError extends Error {
  constructor(message: string, readonly written: boolean, readonly reason: 'closed' | 'timeout' | 'aborted' | 'protocol' | 'unavailable') {
    super(message); this.name = 'DaemonTransportError'
  }
}
export class DaemonRpcError extends Error {
  constructor(message: string, readonly code: number) { super(message); this.name = 'DaemonRpcError' }
}
interface Pending {
  readonly resolve: (result: Record<string, unknown>) => void
  readonly reject: (error: Error) => void
  readonly cleanup: () => void
  written: boolean
}
interface Write { readonly id: number; readonly bytes: Uint8Array; offset: number }

export class HubDaemonClient {
  private socket: Bun.Socket<undefined> | undefined
  private opening: Promise<DaemonHandshake> | undefined
  private readonly lifetime = new AbortController()
  private readonly events = new Set<(type: string, payload: Record<string, unknown>) => void>()
  private readonly states = new Set<(state: DaemonConnectionState, error?: Error) => void>()
  private readonly handshakes = new Set<(handshake: DaemonHandshake) => void>()
  private readonly pending = new Map<number, Pending>()
  private readonly writes: Write[] = []
  private writeHead = 0
  private queuedBytes = 0
  private buffer = new Uint8Array(0)
  private sequence = 1
  private retry: ReturnType<typeof setTimeout> | undefined
  private retries = 0
  private stopped = false
  private operatorError: HubOperatorError | undefined
  private leaseToken: string | undefined
  private readonly sessionKey: string
  private currentState: DaemonConnectionState = 'disconnected'
  private handshake: DaemonHandshake | undefined

  constructor(private readonly options: HubDaemonClientOptions) {
    this.sessionKey = options.sessionKey ?? `hub:${crypto.randomUUID()}`
    if (!options.socketPath && !options.resolveSocketPath) throw new Error('A daemon socket or socket resolver is required')
  }
  get online(): boolean { return this.currentState === 'online' }
  get state(): DaemonConnectionState { return this.currentState }
  onEvent(l: (type: string, payload: Record<string, unknown>) => void): () => void { this.events.add(l); return () => this.events.delete(l) }
  onState(l: (state: DaemonConnectionState, error?: Error) => void): () => void { this.states.add(l); return () => this.states.delete(l) }
  onHandshake(l: (handshake: DaemonHandshake) => void): () => void { this.handshakes.add(l); return () => this.handshakes.delete(l) }

  connect(): Promise<DaemonHandshake> {
    if (this.stopped) return Promise.reject(new DaemonTransportError('Daemon client is closed', false, 'closed'))
    if (this.operatorError) return Promise.reject(this.operatorError)
    if (this.opening) return this.opening
    if (this.online && this.handshake) return Promise.resolve(this.handshake)
    clearTimeout(this.retry); this.retry = undefined
    const attempt = this.open().catch((error: unknown) => {
      const failure = this.operatorError ?? (error instanceof Error ? error : new Error(String(error)))
      if (failure instanceof HubOperatorError) this.operatorError = failure
      this.disconnect(failure)
      if (!this.stopped) this.announce(this.operatorError ? 'needs_operator' : 'disconnected', failure)
      throw failure
    }).finally(() => { if (this.opening === attempt) this.opening = undefined; this.scheduleRetry() })
    this.opening = attempt
    return attempt
  }

  call(method: string, params: Readonly<Record<string, unknown>> = {}, options: DaemonCallOptions = {}): Promise<Record<string, unknown>> {
    if (!this.online) return Promise.reject(new DaemonTransportError('Daemon is not online', false, 'unavailable'))
    if (isPrivateProviderType(method)) return Promise.reject(new DaemonRpcError('Provider relay is not available through the Hub', -32601))
    return this.send(method, params, options)
  }

  markOperational(): void { this.retries = 0 }
  interrupt(error: Error = new Error('Daemon transport interrupted')): void {
    if (this.stopped) return
    if (error instanceof HubOperatorError) this.operatorError = error
    this.disconnect(error)
    this.announce(this.operatorError ? 'needs_operator' : 'disconnected', this.operatorError ?? error)
    this.scheduleRetry()
  }
  reconnect(): Promise<DaemonHandshake> { this.operatorError = undefined; return this.connect() }
  close(): void {
    if (this.stopped) return
    this.stopped = true; this.lifetime.abort(); clearTimeout(this.retry); this.retry = undefined
    this.disconnect(new Error('Daemon client closed')); this.announce('closed')
  }

  private announce(state: DaemonConnectionState, error?: Error): void {
    this.currentState = state
    for (const listener of this.states) listener(state, error)
  }

  private async open(): Promise<DaemonHandshake> {
    this.announce('connecting')
    const socketPath = this.options.resolveSocketPath ? await this.options.resolveSocketPath(this.lifetime.signal) : this.options.socketPath!
    this.lifetime.signal.throwIfAborted()
    const signal = AbortSignal.any([this.lifetime.signal, AbortSignal.timeout(this.options.connectTimeoutMs ?? 2000)])
    await new Promise<void>((resolve, reject) => {
      const abort = (): void => { this.disconnect(new Error('Daemon connection cancelled')); reject(new DaemonTransportError('Daemon socket connect timed out or was cancelled', false, 'timeout')) }
      signal.addEventListener('abort', abort, { once: true })
      void Bun.connect<undefined>({ unix: socketPath, socket: {
        open: socket => { if (signal.aborted || this.stopped) { socket.terminate(); return } this.socket = socket; this.buffer = new Uint8Array(0); resolve() },
        data: (socket, bytes) => { if (this.socket === socket) this.receive(bytes) },
        drain: socket => { if (this.socket === socket) this.flush() },
        close: socket => { if (this.socket !== socket) return; this.disconnect(new Error('Daemon socket closed')); if (!this.stopped) { this.announce('disconnected'); this.scheduleRetry() } },
        error: (socket, error) => { if (this.socket === socket) this.interrupt(error) },
        connectError: (_socket, error) => reject(error),
      } }).catch(reject).finally(() => signal.removeEventListener('abort', abort))
      if (signal.aborted) abort()
    })
    if (this.leaseToken) {
      try { if ((await this.send('connection.lease', { token: this.leaseToken, project_dir: this.options.projectDir })).ok !== true) this.leaseToken = undefined }
      catch (error) { if (error instanceof DaemonRpcError) this.leaseToken = undefined; else throw error }
    }
    const initialized = await this.send('initialize', {
      session_key: this.sessionKey, ...(looksLikeSessionId(this.sessionKey) ? { resume_session_id: this.sessionKey } : {}),
      project_dir: this.options.projectDir, session_owned_turns: true, history_limit: 0,
    })
    if (initialized.ok !== true || initialized.daemon_protocol !== 35) throw new HubOperatorError('The remote socket is not a compatible Xerxes daemon (protocol v35 required). Inspect or update the runtime on its host.')
    if (initialized.connection_lease_supported === true && !this.leaseToken) {
      const lease = await this.send('connection.lease', {})
      if (lease.ok !== true || typeof lease.token !== 'string' || !lease.token) throw new Error('Could not establish daemon reconnect lease')
      this.leaseToken = lease.token
    }
    const status = await this.send('runtime.status', {})
    if (status.ok !== true || status.daemon_protocol !== 35) throw new HubOperatorError('The daemon did not return a valid runtime.status handshake. Inspect the runtime on its host.')
    this.lifetime.signal.throwIfAborted()
    if (!this.socket) throw new DaemonTransportError('Daemon disconnected during handshake', false, 'closed')
    const handshake = { initialized, status }
    this.handshake = handshake
    if (this.options.deferBackoffReset !== true) this.retries = 0
    this.announce('online')
    for (const listener of this.handshakes) listener(handshake)
    return handshake
  }

  private scheduleRetry(): void {
    if (this.stopped || this.online || this.retry || this.opening) return
    if (this.operatorError) {
      if (this.options.operatorRetryMs === undefined) return
      this.retry = setTimeout(() => { this.retry = undefined; void this.reconnect().catch(() => undefined) }, this.options.operatorRetryMs)
      this.retry.unref?.()
      return
    }
    const base = Math.min((this.options.retryBaseMs ?? 250) * 2 ** Math.min(this.retries++, 16), this.options.retryMaxMs ?? 5000)
    const jitter = 0.75 + Math.max(0, Math.min(1, (this.options.random ?? Math.random)())) * 0.25
    this.retry = setTimeout(() => { this.retry = undefined; void this.connect().catch(() => this.scheduleRetry()) }, base * jitter)
    this.retry.unref?.()
  }

  private send(method: string, params: Readonly<Record<string, unknown>>, options: DaemonCallOptions = {}): Promise<Record<string, unknown>> {
    if (options.signal?.aborted) return Promise.reject(new DaemonTransportError('Daemon request cancelled', false, 'aborted'))
    if (!this.socket) return Promise.reject(new DaemonTransportError('Daemon socket unavailable', false, 'unavailable'))
    const id = this.sequence++, bytes = UTF8_ENC.encode(`${JSON.stringify({ jsonrpc: '2.0', id, method, params })}\n`)
    if (bytes.length > DAEMON_MAX_FRAME_BYTES || this.queuedBytes + bytes.length > 2 * DAEMON_MAX_FRAME_BYTES || this.pending.size >= 256) {
      return Promise.reject(new DaemonTransportError('Daemon request queue or frame limit exceeded', false, 'unavailable'))
    }
    return new Promise((resolve, reject) => {
      const fail = (reason: 'timeout' | 'aborted'): void => {
        const p = this.pending.get(id); if (!p) return
        this.pending.delete(id); p.cleanup()
        reject(new DaemonTransportError(reason === 'timeout' ? `Daemon request timed out: ${method}` : 'Daemon request cancelled', p.written, reason))
        for (let i = this.writeHead; i < this.writes.length; i += 1) {
          if (this.writes[i]!.id === id && this.writes[i]!.offset === 0) { this.queuedBytes -= this.writes[i]!.bytes.length; this.writes.splice(i, 1); break }
        }
      }
      const abort = (): void => fail('aborted')
      const limit = options.timeoutMs ?? this.options.requestTimeoutMs ?? 30_000
      const timer = Number.isFinite(limit) ? setTimeout(() => fail('timeout'), limit) : undefined
      this.pending.set(id, { resolve, reject, written: false, cleanup: () => { clearTimeout(timer); options.signal?.removeEventListener('abort', abort) } })
      options.signal?.addEventListener('abort', abort, { once: true })
      this.writes.push({ id, bytes, offset: 0 }); this.queuedBytes += bytes.length; this.flush()
    })
  }

  private flush(): void {
    const socket = this.socket; if (!socket) return
    while (this.writeHead < this.writes.length) {
      const write = this.writes[this.writeHead]!
      let written: number
      try { written = socket.write(write.bytes.subarray(write.offset)) } catch (e) { this.interrupt(e instanceof Error ? e : new Error(String(e))); return }
      if (written < 0) { this.interrupt(new Error('Daemon socket write failed')); return }
      if (written === 0) return
      const pending = this.pending.get(write.id); if (pending) pending.written = true
      write.offset += written; this.queuedBytes -= written
      if (write.offset < write.bytes.length) return
      this.writeHead += 1
    }
    if (this.writeHead > 0) { this.writes.length = 0; this.writeHead = 0 }
  }

  private receive(bytes: Uint8Array): void {
    const cap = Math.min(this.options.maxFrameBytes ?? DAEMON_MAX_FRAME_BYTES, DAEMON_MAX_FRAME_BYTES)
    let start = 0
    for (let i = 0; i <= bytes.length; i += 1) {
      if (i !== bytes.length && bytes[i] !== 10) continue
      const part = bytes.subarray(start, i)
      if (this.buffer.length + part.length > cap) { this.interrupt(new DaemonTransportError('Daemon frame exceeds inbound frame limit (at most 16 MiB)', true, 'protocol')); return }
      if (i < bytes.length) {
        let line: string
        if (this.buffer.length === 0) line = UTF8_DEC.decode(part)
        else {
          const joined = new Uint8Array(this.buffer.length + part.length)
          joined.set(this.buffer); joined.set(part, this.buffer.length); this.buffer = new Uint8Array(0)
          line = UTF8_DEC.decode(joined)
        }
        if (line.trim()) this.frame(line)
        if (!this.socket) return
      } else if (part.length > 0) {
        const joined = new Uint8Array(this.buffer.length + part.length)
        joined.set(this.buffer); joined.set(part, this.buffer.length); this.buffer = joined
      }
      start = i + 1
    }
  }

  private frame(line: string): void {
    let frame: unknown
    try { frame = JSON.parse(line) as unknown } catch { this.interrupt(new DaemonTransportError('Malformed daemon JSON', true, 'protocol')); return }
    if (!isRecord(frame) || frame.jsonrpc !== '2.0') { this.interrupt(new DaemonTransportError('Invalid daemon JSON-RPC frame', true, 'protocol')); return }
    if (typeof frame.method === 'string' && isPrivateProviderType(frame.method)) return
    if (frame.method === 'event' && isRecord(frame.params)) {
      const type = frame.params.type
      if (typeof type !== 'string' || isPrivateProviderType(type)) return
      const payload = isRecord(frame.params.payload) ? frame.params.payload : {}
      for (const listener of this.events) listener(type, payload)
      return
    }
    const id = typeof frame.id === 'number' ? frame.id : typeof frame.id === 'string' && /^\d+$/.test(frame.id) ? Number(frame.id) : undefined
    if (id === undefined) return
    const pending = this.pending.get(id); if (!pending) return
    this.pending.delete(id); pending.cleanup()
    if (isRecord(frame.error)) pending.reject(new DaemonRpcError(typeof frame.error.message === 'string' ? frame.error.message : 'Daemon RPC rejected', typeof frame.error.code === 'number' ? frame.error.code : -32000))
    else if (isRecord(frame.result)) pending.resolve(frame.result)
    else pending.reject(new DaemonTransportError('Daemon response result is not an object', pending.written, 'protocol'))
  }

  private disconnect(error: Error): void {
    const socket = this.socket; this.socket = undefined; socket?.terminate()
    this.buffer = new Uint8Array(0); this.writes.length = 0; this.writeHead = 0; this.queuedBytes = 0
    for (const p of this.pending.values()) { p.cleanup(); p.reject(new DaemonTransportError(error.message, p.written, 'closed')) }
    this.pending.clear()
  }
}
