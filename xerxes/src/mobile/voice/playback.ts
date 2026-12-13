// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { bytesToPcm16 } from '../../hub/voice/pcm.js'
import type { VoiceCodec, VoiceFrame } from '../../hub/voice/protocol.js'

export interface PlaybackClip { readonly codec: VoiceCodec; readonly bytes: Uint8Array; readonly sampleRate?: number }
export type PlaybackErrorKind = 'blocked' | 'decode' | 'unsupported'
export class PlaybackError extends Error {
  constructor(readonly kind: PlaybackErrorKind, message: string, cause?: unknown) {
    super(message, cause === undefined ? undefined : { cause }); this.name = 'PlaybackError'
  }
}
export interface AudioOutput { schedule(clip: PlaybackClip, signal: AbortSignal, onStart: () => void): Promise<void>; flush(): void; unlock?(): Promise<void> }
export interface PlaybackEvents {
  started(responseId: string, generation: number): void; ended(responseId: string, generation: number): void
  empty?(responseId: string, generation: number): void; failed(responseId: string, generation: number, error: PlaybackError): void
}
export interface PlaybackStart { readonly responseId: string; readonly generation: number; readonly codec: VoiceCodec; readonly sampleRate?: number }

interface Current {
  readonly responseId: string; readonly generation: number; readonly codec: VoiceCodec; readonly sampleRate: number | undefined; readonly abort: AbortController
  nextSequence: number; parts: Uint8Array[]; pending: number; scheduled: number; streamEnded: boolean; started: boolean; failed: boolean
}

export class ResponsePlayback {
  private current: Current | undefined
  constructor(private readonly output: AudioOutput, private readonly events: PlaybackEvents) {}
  get activeResponse(): { readonly responseId: string; readonly generation: number } | undefined {
    return this.current === undefined ? undefined : { responseId: this.current.responseId, generation: this.current.generation }
  }
  get playing(): boolean { return this.current?.started === true }

  start(info: PlaybackStart): void {
    this.interrupt()
    this.current = { ...info, sampleRate: info.sampleRate, abort: new AbortController(), nextSequence: 0, parts: [], pending: 0, scheduled: 0, streamEnded: false, started: false, failed: false }
  }

  frame(frame: VoiceFrame): boolean {
    const cur = this.current, { header, payload } = frame
    if (cur === undefined || cur.failed || header.stream !== 'tts' || header.generation !== cur.generation || header.sequence < cur.nextSequence) return false
    if (header.sequence > cur.nextSequence) { this.fail(cur, new PlaybackError('decode', 'Audio arrived out of order.')); return false }
    cur.nextSequence += 1
    if (cur.codec === 'pcm16') {
      if (payload.byteLength > 0) this.schedule(cur, { codec: 'pcm16', bytes: payload.slice(), ...(cur.sampleRate === undefined ? {} : { sampleRate: cur.sampleRate }) })
      return true
    }
    if (payload.byteLength > 0) cur.parts.push(payload.slice())
    if (header.clipEnd && cur.parts.length > 0) {
      const bytes = new Uint8Array(cur.parts.reduce((s, p) => s + p.byteLength, 0))
      for (let offset = 0, i = 0; i < cur.parts.length; i++) { bytes.set(cur.parts[i]!, offset); offset += cur.parts[i]!.byteLength }
      cur.parts = []; this.schedule(cur, { codec: cur.codec, bytes })
    }
    return true
  }

  end(info: { readonly responseId: string; readonly generation: number; readonly interrupted: boolean }): void {
    const cur = this.current
    if (cur === undefined || cur.responseId !== info.responseId || cur.generation !== info.generation) return
    if (info.interrupted) { this.interrupt(); return }
    cur.streamEnded = true; this.maybeFinish(cur)
  }

  interrupt(): void {
    const cur = this.current; this.current = undefined
    if (cur !== undefined) { cur.abort.abort(); this.output.flush() }
  }

  private schedule(cur: Current, clip: PlaybackClip): void {
    cur.pending += 1; cur.scheduled += 1
    this.output.schedule(clip, cur.abort.signal, () => {
      if (this.current === cur && !cur.started) { cur.started = true; this.events.started(cur.responseId, cur.generation) }
    }).then(
      () => { cur.pending -= 1; this.maybeFinish(cur) },
      (error: unknown) => { cur.pending -= 1; this.fail(cur, error instanceof PlaybackError ? error : new PlaybackError('decode', 'The audio could not be played.', error)) },
    )
  }

  private maybeFinish(cur: Current): void {
    if (this.current !== cur || cur.failed || !cur.streamEnded || cur.pending > 0) return
    this.current = undefined
    if (cur.started) this.events.ended(cur.responseId, cur.generation)
    else this.events.empty?.(cur.responseId, cur.generation)
  }

  private fail(cur: Current, error: PlaybackError): void {
    if (this.current !== cur || cur.failed) return
    cur.failed = true; this.current = undefined; cur.abort.abort(); this.output.flush()
    this.events.failed(cur.responseId, cur.generation, error)
  }
}

export interface AudioContextLike {
  readonly state: string; readonly currentTime: number; readonly destination: AudioNode
  resume(): Promise<void>; decodeAudioData(data: ArrayBuffer): Promise<AudioBuffer>
  createBuffer(channels: number, length: number, sampleRate: number): AudioBuffer; createBufferSource(): AudioBufferSourceNode
}

export function createWebAudioOutput(context: AudioContextLike): AudioOutput {
  const live = new Map<AudioBufferSourceNode, () => void>()
  let nextStart = 0, tail: Promise<void> = Promise.resolve()

  async function ensureRunning(): Promise<void> {
    if (context.state === 'running') return
    try { await context.resume() } catch (e) { throw new PlaybackError('blocked', 'The browser blocked sound. Tap the button once to allow playback.', e) }
    if (context.state !== 'running') throw new PlaybackError('blocked', 'The browser blocked sound. Tap the button once to allow playback.')
  }

  async function toBuffer(clip: PlaybackClip): Promise<AudioBuffer> {
    if (clip.codec === 'pcm16') {
      const samples = bytesToPcm16(clip.bytes), buffer = context.createBuffer(1, Math.max(1, samples.length), clip.sampleRate ?? 24_000), ch = buffer.getChannelData(0)
      for (let i = 0; i < samples.length; i += 1) ch[i] = (samples[i] ?? 0) / 0x8000
      return buffer
    }
    try { return await context.decodeAudioData(clip.bytes.slice().buffer) }
    catch (e) { throw new PlaybackError('decode', 'This audio format could not be decoded.', e) }
  }

  return {
    unlock: ensureRunning,
    schedule(clip, signal, onStart) {
      const previous = tail
      let release: () => void = () => undefined
      tail = new Promise<void>(r => { release = r })
      return (async () => {
        try {
          await previous
          if (signal.aborted) return
          await ensureRunning()
          const buffer = await toBuffer(clip)
          if (signal.aborted) return
          const source = context.createBufferSource(); source.buffer = buffer; source.connect(context.destination)
          const startAt = Math.max(context.currentTime + 0.02, nextStart); nextStart = startAt + buffer.duration
          const ended = new Promise<void>(r => { live.set(source, r); source.onended = () => { live.delete(source); r() } })
          source.start(startAt)
          setTimeout(() => { if (!signal.aborted) onStart() }, Math.max(0, (startAt - context.currentTime) * 1000))
          release(); await ended
        } finally { release() }
      })()
    },
    flush() {
      for (const [source, resolve] of live) { source.onended = null; try { source.stop() } catch { /* not started */ } resolve() }
      live.clear(); nextStart = 0
    },
  }
}

export const browserAudioOutput = (): AudioOutput | undefined => (typeof AudioContext === 'undefined' ? undefined : createWebAudioOutput(new AudioContext()))
