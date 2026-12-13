// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Timers } from '../../client/hubConnection.js'
import { VOICE_LIMITS } from '../../hub/voice/protocol.js'
import { chooseRecorderFormat, type RecorderFormat } from './mime.js'

export interface TrackLike { stop(): void }
export interface StreamLike { getTracks(): readonly TrackLike[] }
export interface BlobLike { readonly size: number; arrayBuffer(): Promise<ArrayBuffer> }
export interface RecorderLike {
  readonly state: 'inactive' | 'recording' | 'paused'
  ondataavailable: ((event: { readonly data: BlobLike }) => void) | null
  onstop: (() => void) | null; onerror: (() => void) | null; start(timesliceMs: number): void; stop(): void
}
export interface LevelMeter { read(): number; close(): void }
export interface MicrophoneDeps {
  getUserMedia(): Promise<StreamLike>; createRecorder(stream: StreamLike, mimeType: string): RecorderLike
  isTypeSupported(mimeType: string): boolean; level?(stream: StreamLike): LevelMeter | undefined
}
export type MicrophoneErrorKind = 'unsupported' | 'denied' | 'unavailable' | 'format' | 'cancelled'

export class MicrophoneError extends Error {
  constructor(readonly kind: MicrophoneErrorKind, message: string, cause?: unknown) {
    super(message, cause === undefined ? undefined : { cause }); this.name = 'MicrophoneError'
  }
}

export function classifyMediaError(error: unknown): MicrophoneError {
  const name = typeof error === 'object' && error !== null && 'name' in error ? String((error as { name: unknown }).name) : ''
  if (name === 'NotAllowedError' || name === 'SecurityError' || name === 'PermissionDeniedError')
    return new MicrophoneError('denied', 'Microphone access was denied. Allow it for this site in your browser settings, or type instead.', error)
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') return new MicrophoneError('unavailable', 'No microphone was found on this device.', error)
  if (name === 'NotReadableError' || name === 'AbortError') return new MicrophoneError('unavailable', 'The microphone is busy or could not be started.', error)
  return new MicrophoneError('unavailable', 'The microphone is not available.', error)
}

export interface CaptureOptions {
  readonly sliceMs?: number; readonly maxSeconds: number; readonly maxBytes: number; readonly signal: AbortSignal
  readonly onChunk: (bytes: Uint8Array) => void; readonly onLimit: (reason: 'time' | 'size') => void
  readonly onError: (error: Error) => void; readonly timers?: Timers
}
export interface CaptureSession { readonly format: RecorderFormat; stop(): Promise<void>; cancel(): void; level(): number }

const REAL_TIMERS: Timers = { setTimeout: (cb, ms) => setTimeout(cb, ms), clearTimeout: h => clearTimeout(h as ReturnType<typeof setTimeout>) }

export async function startCapture(mic: MicrophoneDeps, options: CaptureOptions): Promise<CaptureSession> {
  const timers = options.timers ?? REAL_TIMERS, format = chooseRecorderFormat(m => mic.isTypeSupported(m))
  if (format === undefined) throw new MicrophoneError('format', 'This browser cannot record in a format the Hub accepts. Type instead.')
  const sliceMs = Math.min(VOICE_LIMITS.maxSliceMs, Math.max(VOICE_LIMITS.minSliceMs, options.sliceMs ?? 500))

  let stream: StreamLike, meter: LevelMeter | undefined, released = false, recorder: RecorderLike
  try { stream = await mic.getUserMedia() } catch (e) { throw classifyMediaError(e) }
  const release = (): void => {
    if (released) return; released = true
    try { meter?.close() } catch { /* closed */ }
    for (const track of stream.getTracks()) { try { track.stop() } catch { /* stopped */ } }
  }
  if (options.signal.aborted) { release(); throw new MicrophoneError('cancelled', 'The recording was cancelled.') }
  try { meter = mic.level?.(stream) } catch { meter = undefined }
  try { recorder = mic.createRecorder(stream, format.mimeType) } catch (e) { release(); throw new MicrophoneError('unsupported', 'The recorder could not be created.', e) }

  let total = 0, dropped = false, limited = false, chain: Promise<void> = Promise.resolve()
  const stopRecorder = (): void => { if (recorder.state !== 'inactive') { try { recorder.stop() } catch { /* stopped */ } } }
  const limit = (reason: 'time' | 'size'): void => { if (!limited) { limited = true; options.onLimit(reason); stopRecorder() } }
  const finished = new Promise<void>(r => { recorder.onstop = () => r() })
  recorder.ondataavailable = ({ data }) => {
    if (data.size === 0) return
    chain = chain.then(async () => {
      if (dropped) return
      const bytes = new Uint8Array(await data.arrayBuffer())
      if (dropped) return
      if (total + bytes.byteLength > options.maxBytes) { limit('size'); return }
      total += bytes.byteLength; options.onChunk(bytes)
    }).catch(() => options.onError(new MicrophoneError('unavailable', 'A recording chunk could not be read.')))
  }
  recorder.onerror = () => options.onError(new MicrophoneError('unavailable', 'The recording failed.'))
  try { recorder.start(sliceMs) } catch (e) { release(); throw new MicrophoneError('unsupported', 'Recording could not start.', e) }
  const timer = timers.setTimeout(() => limit('time'), options.maxSeconds * 1000)

  return {
    format,
    level: () => { try { return meter?.read() ?? 0 } catch { return 0 } },
    async stop() {
      timers.clearTimeout(timer)
      let settleTimer: unknown
      const settle = new Promise<void>(r => { settleTimer = timers.setTimeout(r, 2000) })
      stopRecorder(); await Promise.race([finished, settle]); timers.clearTimeout(settleTimer)
      await chain; dropped = true; release()
    },
    cancel() { dropped = true; timers.clearTimeout(timer); stopRecorder(); release() },
  }
}

export function browserMicrophone(): MicrophoneDeps | undefined {
  if (typeof navigator === 'undefined' || typeof MediaRecorder === 'undefined') return undefined
  const devices = (navigator as Navigator & { mediaDevices?: MediaDevices }).mediaDevices
  if (devices === undefined || typeof devices.getUserMedia !== 'function') return undefined
  return {
    getUserMedia: () => devices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } }),
    createRecorder: (stream, mimeType) => new MediaRecorder(stream as MediaStream, { mimeType }) as unknown as RecorderLike,
    isTypeSupported: mimeType => MediaRecorder.isTypeSupported(mimeType),
    level: stream => {
      if (typeof AudioContext === 'undefined') return undefined
      const context = new AudioContext(), analyser = context.createAnalyser(); analyser.fftSize = 512
      context.createMediaStreamSource(stream as MediaStream).connect(analyser)
      const data = new Uint8Array(analyser.fftSize)
      return {
        read() { analyser.getByteTimeDomainData(data); let peak = 0; for (const v of data) peak = Math.max(peak, Math.abs(v - 128)); return Math.min(1, peak / 64) },
        close() { void context.close().catch(() => undefined) },
      }
    },
  }
}
