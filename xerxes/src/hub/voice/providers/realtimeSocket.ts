// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError } from '../../../core/errors.js'
import type { RealtimeEvent, RealtimeVoiceSession } from '../ports.js'
import { VoiceError } from '../protocol.js'

export interface RealtimeSocketHandlers { open(): void; message(data: string): void; close(code: number, reason: string): void; error(error: unknown): void }
export interface RealtimeSocket { send(data: string): boolean; bufferedAmount(): number; close(code?: number, reason?: string): void }
export interface RealtimeSocketRequest { readonly url: string; readonly headers: Readonly<Record<string, string>> }
export type RealtimeSocketFactory = (request: RealtimeSocketRequest, handlers: RealtimeSocketHandlers) => RealtimeSocket

const BunWebSocket = WebSocket as unknown as new (url: string, options: { readonly headers: Record<string, string> }) => WebSocket
const DECODER = new TextDecoder()

export const bunRealtimeSocketFactory: RealtimeSocketFactory = (request, handlers) => {
  const s = new BunWebSocket(request.url, { headers: { ...request.headers } })
  s.addEventListener('open', () => handlers.open())
  s.addEventListener('message', e => {
    const d: unknown = e.data
    if (typeof d === 'string') handlers.message(d)
    else if (d instanceof ArrayBuffer) handlers.message(DECODER.decode(d))
    else if (d instanceof Blob) void d.text().then(handlers.message, () => undefined)
  })
  s.addEventListener('close', e => handlers.close(e.code, e.reason))
  s.addEventListener('error', e => handlers.error(e))
  return { send: d => s.readyState === WebSocket.OPEN && (s.send(d), true), bufferedAmount: () => s.bufferedAmount, close: (c, r) => s.close(c, r) }
}

export class RealtimeEmitter {
  private readonly listeners = new Set<(event: RealtimeEvent) => void>()
  private backlog: RealtimeEvent[] | undefined = []
  on(listener: (event: RealtimeEvent) => void): () => void {
    this.listeners.add(listener)
    const pending = this.backlog; this.backlog = undefined
    if (pending !== undefined) for (const ev of pending) listener(ev)
    return () => { this.listeners.delete(listener) }
  }
  emit(event: RealtimeEvent): void {
    if (this.backlog !== undefined) { if (this.backlog.length < 64) this.backlog.push(event); return }
    for (const listener of [...this.listeners]) listener(event)
  }
}

export interface ConnectedSocket { readonly socket: RealtimeSocket; readonly emitter: RealtimeEmitter; readonly opened: Promise<void> }

function raceTimeoutAbort(done: Promise<void>, signal: AbortSignal, timeoutMs: number, timeoutMsg: string, onFail: () => void): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    let settled = false
    const finish = (err?: VoiceError): void => {
      if (settled) return; settled = true
      clearTimeout(timer); signal.removeEventListener('abort', onAbort)
      if (err) { onFail(); reject(err) } else resolve()
    }
    const timer = setTimeout(() => finish(new VoiceError('VOICE_PROVIDER', timeoutMsg)), timeoutMs); timer.unref?.()
    const onAbort = (): void => finish(new VoiceError('VOICE_CANCELLED', 'the realtime connection was cancelled'))
    if (signal.aborted) { onAbort(); return }
    signal.addEventListener('abort', onAbort, { once: true })
    done.then(() => finish(), e => { if (!settled) { settled = true; clearTimeout(timer); signal.removeEventListener('abort', onAbort); reject(e) } })
  })
}

export function openRealtimeSocket(
  factory: RealtimeSocketFactory, request: RealtimeSocketRequest, signal: AbortSignal,
  connectTimeoutMs: number, onMessage: (data: string, emitter: RealtimeEmitter) => void,
): ConnectedSocket {
  const emitter = new RealtimeEmitter()
  let settle: { resolve: () => void; reject: (e: VoiceError) => void } | undefined, isOpen = false
  const rawOpen = new Promise<void>((resolve, reject) => { settle = { resolve, reject } })
  const closeQuiet = (): void => { try { socket.close(1000, 'connect failed') } catch { /* closed */ } }
  const socket = factory(request, {
    open: () => { isOpen = true; settle?.resolve() },
    message: data => onMessage(data, emitter),
    close: (_code, reason) => {
      if (!isOpen) settle?.reject(new VoiceError('VOICE_PROVIDER', 'the realtime provider refused the connection'))
      else emitter.emit({ type: 'closed', reason: reason === '' ? 'provider closed' : 'provider closed the session' })
    },
    error: () => {
      if (!isOpen) { closeQuiet(); settle?.reject(new VoiceError('VOICE_PROVIDER', 'the realtime provider could not be reached')) }
      else emitter.emit({ type: 'error', error: new VoiceError('VOICE_PROVIDER', 'the realtime provider connection failed') })
    },
  })
  return { socket, emitter, opened: raceTimeoutAbort(rawOpen, signal, connectTimeoutMs, 'the realtime provider did not answer in time', closeQuiet) }
}

export interface RealtimeBaseOptions {
  readonly apiKey: string; readonly model?: string; readonly baseUrl?: string; readonly voice?: string
  readonly vadSilenceMs?: number; readonly socketFactory?: RealtimeSocketFactory; readonly connectTimeoutMs?: number; readonly maxBufferedBytes?: number
}
export interface RealtimeBaseConfig {
  readonly apiKey: string; readonly model: string; readonly baseUrl: URL; readonly voice: string | undefined
  readonly vadSilenceMs: number; readonly factory: RealtimeSocketFactory; readonly connectTimeoutMs: number; readonly maxBufferedBytes: number
}

export function parseRealtimeConfig(options: RealtimeBaseOptions, d: { readonly label: string; readonly url: string; readonly model: string; readonly forbidQuery?: boolean }): RealtimeBaseConfig {
  const apiKey = options.apiKey.trim()
  if (!apiKey) throw new ConfigurationError('hub.voice.realtime', `the ${d.label} provider requires an API key`)
  let baseUrl: URL
  try { baseUrl = new URL(options.baseUrl ?? d.url) } catch (e) { throw new ConfigurationError('hub.voice.realtime.base_url', 'must be an absolute ws(s) URL', {}, { cause: e }) }
  if (baseUrl.protocol !== 'wss:' && baseUrl.protocol !== 'ws:') throw new ConfigurationError('hub.voice.realtime.base_url', 'must use ws or wss')
  if (d.forbidQuery === true && baseUrl.search !== '') throw new ConfigurationError('hub.voice.realtime.base_url', 'must not carry a query string; credentials go in headers')
  const vadSilenceMs = options.vadSilenceMs ?? 500
  if (!Number.isInteger(vadSilenceMs) || vadSilenceMs < 100 || vadSilenceMs > 3000) throw new ConfigurationError('hub.voice.realtime.vad_silence_ms', 'must be an integer from 100 to 3000')
  return { apiKey, model: options.model?.trim() || d.model, baseUrl, voice: options.voice?.trim() || undefined, vadSilenceMs, factory: options.socketFactory ?? bunRealtimeSocketFactory, connectTimeoutMs: options.connectTimeoutMs ?? 10_000, maxBufferedBytes: options.maxBufferedBytes ?? 512 * 1024 }
}

export function createRealtimeSession(
  socket: RealtimeSocket, emitter: RealtimeEmitter, maxBuffered: number, supportsTruncate: boolean,
  ops: { audio(b64: string): Readonly<Record<string, unknown>>; cancel(): void; truncate(itemId: string, ms: number): void; toolResult(callId: string, output: string): void; say(text: string): void },
): RealtimeVoiceSession {
  return {
    supportsTruncate, onEvent: l => emitter.on(l),
    sendAudio: pcm => socket.bufferedAmount() <= maxBuffered && socket.send(JSON.stringify(ops.audio(encodeBase64Audio(pcm)))),
    cancelResponse: ops.cancel, truncate: ops.truncate, sendToolResult: ops.toolResult, say: ops.say,
    close: () => { try { socket.close(1000, 'session ended') } catch { /* closed */ } },
  }
}

export const waitForReady = (ready: Promise<void>, signal: AbortSignal, timeoutMs: number, abort: () => void): Promise<void> =>
  raceTimeoutAbort(ready, signal, timeoutMs, 'the realtime provider did not finish setup in time', abort)
export const SAY_PROMPT = (text: string): string => `Read the following message to the user aloud, word for word, and add nothing:\n${text}`
export const asRecord = (v: unknown): Record<string, unknown> | undefined => (typeof v === 'object' && v !== null && !Array.isArray(v) ? (v as Record<string, unknown>) : undefined)
export const nonEmptyStr = (v: unknown): string | undefined => (typeof v === 'string' && v !== '' ? v : undefined)
export const sendJson = (socket: RealtimeSocket, msg: Readonly<Record<string, unknown>>): boolean => socket.send(JSON.stringify(msg))
export const emitProviderError = (emitter: RealtimeEmitter): void => emitter.emit({ type: 'error', error: new VoiceError('VOICE_PROVIDER', 'the realtime provider reported an error') })
export const emitUsage = (emitter: RealtimeEmitter, input: unknown, output: unknown): void =>
  emitter.emit({ type: 'usage', ...(typeof input === 'number' ? { inputTokens: input } : {}), ...(typeof output === 'number' ? { outputTokens: output } : {}) })
export function decodeBase64Audio(value: unknown, maxBytes = 1024 * 1024): Uint8Array | undefined {
  if (typeof value !== 'string' || !value || value.length > Math.ceil((maxBytes * 4) / 3) + 4) return undefined
  try { return new Uint8Array(Buffer.from(value, 'base64')) } catch { return undefined }
}
export const encodeBase64Audio = (bytes: Uint8Array): string => Buffer.from(bytes).toString('base64')
export const parseJsonObject = (data: string): Record<string, unknown> | undefined => { try { return asRecord(JSON.parse(data)) } catch { return undefined } }
