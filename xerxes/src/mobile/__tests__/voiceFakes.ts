// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

// JSX-free (see helpers.ts): runtime tsconfig type-checks every .ts file under src/.
import { VoiceLink, type VoiceSocketFactory, type VoiceSocketHandlers, type VoiceSocketLike } from '../../client/voiceLink.js'
import { createVoiceStateStore } from '../../client/voiceState.js'
import { decodeVoiceFrame, encodeVoiceFrame, type VoiceCapabilities, type VoiceFrame, type VoiceFrameHeader } from '../../hub/voice/protocol.js'
import { MicrophoneError, type BlobLike, type MicrophoneDeps, type RecorderLike, type StreamLike, type TrackLike } from '../voice/capture.js'
import { VoiceClientCore } from '../voice/core.js'
import type { LiveCapture, LiveCaptureDeps } from '../voice/liveCapture.js'
import type { AudioOutput, PlaybackClip } from '../voice/playback.js'

export type Json = Record<string, unknown>
export const tick = (): Promise<void> => Promise.resolve()
export async function flush(times = 12): Promise<void> { for (let i = 0; i < times; i += 1) await Promise.resolve() }

export function deferred<T = void>(): { promise: Promise<T>; resolve: (v: T) => void; reject: (e: unknown) => void } {
  let resolve!: (v: T) => void, reject!: (e: unknown) => void
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej })
  return { promise, resolve, reject }
}

export const caps = (over: Partial<VoiceCapabilities> = {}): VoiceCapabilities => ({
  enabled: true, modes: ['push_to_talk', 'live'],
  stt: { available: true, provider: 'fake-stt' },
  tts: { available: true, provider: 'fake-tts', delivery: 'buffered', format: 'mp3' },
  realtime: { available: true, provider: 'fake-realtime', sample_rate: 24_000 },
  limits: { max_utterance_seconds: 60, max_utterance_bytes: 8 * 1024 * 1024, slice_ms_min: 250, slice_ms_max: 1000, max_session_seconds: 300, idle_seconds: 30 },
  confirm_transcript: true, browser_fallback: false, audio_retention: 'none', ...over,
})

export const ttsFrameBytes = (generation: number, sequence: number, payload: readonly number[] | Uint8Array, over: Partial<VoiceFrameHeader> = {}): Uint8Array =>
  encodeVoiceFrame({ stream: 'tts', codec: 'mp3', generation, sequence, timestampMs: 0, final: false, clipEnd: false, ...over }, payload instanceof Uint8Array ? payload : new Uint8Array(payload))

export const ttsFrame = (generation: number, sequence: number, payload: readonly number[] | Uint8Array, over: Partial<VoiceFrameHeader> = {}): VoiceFrame =>
  decodeVoiceFrame(ttsFrameBytes(generation, sequence, payload, over))

export class FakeVoiceSocket implements VoiceSocketLike {
  readonly controls: Json[] = []
  readonly frames: VoiceFrame[] = []
  closedWith: number | undefined
  constructor(readonly handlers: VoiceSocketHandlers, private readonly hub: FakeVoiceHub) {}
  send(data: string | Uint8Array): void {
    if (typeof data === 'string') { const m = JSON.parse(data) as Json; this.controls.push(m); this.hub.onControl(this, m) }
    else this.frames.push(decodeVoiceFrame(data))
  }
  close(code?: number): void { this.closedWith = code ?? 1000 }
  bufferedAmount(): number { return this.hub.buffered }
  server(message: Json): void { this.handlers.text(JSON.stringify({ v: 1, ...message })) }
  serverFrame(bytes: Uint8Array): void { this.handlers.binary(bytes) }
  drop(code = 1006): void { this.handlers.close(code, '') }
  ofType(type: string): Json[] { return this.controls.filter(m => m.type === type) }
}

export class FakeVoiceHub {
  readonly sockets: FakeVoiceSocket[] = []
  buffered = 0; capabilities: VoiceCapabilities = caps(); generation = 7; transcript = 'hello there'
  holdStart = false; refuse = false; silent = false
  startError: { code: string; message: string } | undefined
  commitError: { code: string; message: string } | undefined
  private held: { socket: FakeVoiceSocket; message: Json }[] = []
  readonly factory: VoiceSocketFactory = (_url, handlers) => {
    const s = new FakeVoiceSocket(handlers, this); this.sockets.push(s)
    queueMicrotask(() => { if (this.refuse) handlers.close(1006, ''); else handlers.open() })
    return s
  }
  get socket(): FakeVoiceSocket { const f = this.sockets.at(-1); if (!f) throw new Error('no voice socket was opened'); return f }
  onControl(socket: FakeVoiceSocket, m: Json): void {
    if (m.type === 'capabilities') { if (!this.silent) socket.server({ type: 'capabilities', capabilities: this.capabilities }); return }
    if (m.type === 'start') {
      if (this.startError) { socket.server({ type: 'error', ...this.startError, utterance_id: m.utterance_id }); return }
      if (this.holdStart) { this.held.push({ socket, message: m }); return }
      this.acceptStart(socket, m); return
    }
    if (m.type === 'commit') {
      if (this.commitError) { socket.server({ type: 'error', ...this.commitError, utterance_id: m.utterance_id }); return }
      socket.server({ type: 'transcript', utterance_id: m.utterance_id, revision: 1, text: this.transcript, final: true })
    }
  }
  acceptStart(s: FakeVoiceSocket, m: Json): void { s.server({ type: 'state', state: 'listening', generation: this.generation, utterance_id: m.utterance_id }) }
  releaseStart(): void { for (const e of this.held.splice(0)) this.acceptStart(e.socket, e.message) }
}

export class FakeTrack implements TrackLike { stopped = 0; stop(): void { this.stopped += 1 } }
export class FakeStream implements StreamLike { readonly track = new FakeTrack(); getTracks(): readonly TrackLike[] { return [this.track] } }
export class FakeBlob implements BlobLike {
  constructor(readonly bytes: Uint8Array) {}
  get size(): number { return this.bytes.byteLength }
  async arrayBuffer(): Promise<ArrayBuffer> { return this.bytes.slice().buffer as ArrayBuffer }
}
export class FakeRecorder implements RecorderLike {
  state: 'inactive' | 'recording' | 'paused' = 'inactive'
  ondataavailable: RecorderLike['ondataavailable'] = null; onstop: RecorderLike['onstop'] = null; onerror: RecorderLike['onerror'] = null
  startedWith: number | undefined
  constructor(readonly mimeType: string) {}
  start(ms: number): void { this.state = 'recording'; this.startedWith = ms }
  stop(): void { this.state = 'inactive'; this.onstop?.() }
  emit(b: readonly number[] | Uint8Array): void { this.ondataavailable?.({ data: new FakeBlob(b instanceof Uint8Array ? b : new Uint8Array(b)) }) }
}
export class FakeMic implements MicrophoneDeps {
  supported = new Set<string>(['audio/webm;codecs=opus'])
  gate: Promise<void> | undefined; denied: { name: string } | undefined; opened = 0
  readonly streams: FakeStream[] = []; readonly recorders: FakeRecorder[] = []
  onCreate: ((r: FakeRecorder) => void) | undefined
  async getUserMedia(): Promise<StreamLike> {
    this.opened += 1; if (this.gate) await this.gate; if (this.denied) throw this.denied
    const s = new FakeStream(); this.streams.push(s); return s
  }
  createRecorder(_s: StreamLike, mime: string): RecorderLike { const r = new FakeRecorder(mime); this.recorders.push(r); this.onCreate?.(r); return r }
  isTypeSupported(mime: string): boolean { return this.supported.has(mime) }
}

export class FakeLiveCapture implements LiveCapture {
  closed = 0; private listener: ((s: Float32Array) => void) | undefined
  constructor(readonly sampleRate = 48_000) {}
  onFrame(l: (s: Float32Array) => void): void { this.listener = l }
  close(): void { this.closed += 1; this.listener = undefined }
  emit(s: Float32Array): void { this.listener?.(s) }
  frames(count: number, level: number): void {
    const size = Math.round(this.sampleRate * 0.02)
    for (let i = 0; i < count; i += 1) this.emit(new Float32Array(size).fill(level))
  }
}

export class FakeLiveDeps implements LiveCaptureDeps {
  gate: Promise<void> | undefined; denied = false; opens = 0; readonly capture = new FakeLiveCapture()
  async open(signal: AbortSignal): Promise<LiveCapture> {
    this.opens += 1; if (this.gate) await this.gate
    if (this.denied) throw new MicrophoneError('denied', 'Microphone access was denied.')
    if (signal.aborted) { this.capture.close(); throw new MicrophoneError('cancelled', 'The live session was cancelled.') }
    return this.capture
  }
}

export interface Scheduled { readonly clip: PlaybackClip; readonly signal: AbortSignal; start(): void; finish(): void; fail(e: Error): void }
export class FakeOutput implements AudioOutput {
  readonly scheduled: Scheduled[] = []; flushes = 0; unlocked = 0
  schedule(clip: PlaybackClip, signal: AbortSignal, onStart: () => void): Promise<void> {
    return new Promise<void>((finish, fail) => { this.scheduled.push({ clip, signal, start: onStart, finish, fail }) })
  }
  flush(): void { this.flushes += 1 }
  async unlock(): Promise<void> { this.unlocked += 1 }
}

export function voiceRig(options: { readonly caps?: VoiceCapabilities; readonly output?: FakeOutput } = {}) {
  const hub = new FakeVoiceHub()
  if (options.caps !== undefined) hub.capabilities = options.caps
  const mic = new FakeMic(), live = new FakeLiveDeps(), state = createVoiceStateStore()
  const createLink = (): VoiceLink => new VoiceLink({ url: 'wss://hub.test/api/hub/v1/voice', socketFactory: hub.factory })
  const core = new VoiceClientCore({ createLink, output: options.output, state })
  return { hub, mic, live, state, core, createLink }
}
export type VoiceRig = ReturnType<typeof voiceRig>
