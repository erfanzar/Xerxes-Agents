// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { VoiceLink, VoiceLinkEvent } from '../../client/voiceLink.js'
import type { VoiceStateController } from '../../client/voiceState.js'
import type { VoiceServerMessage } from '../../hub/voice/protocol.js'
import { MicrophoneError } from './capture.js'
import { PlaybackError, ResponsePlayback, type AudioOutput } from './playback.js'

export class VoiceRemoteError extends Error {
  constructor(readonly code: string, message: string) { super(message); this.name = 'VoiceRemoteError' }
}

export function randomVoiceId(): string {
  const c = globalThis.crypto
  if (c && typeof c.randomUUID === 'function') return c.randomUUID()
  const bytes = new Uint8Array(12); c.getRandomValues(bytes)
  return Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('')
}

export function voiceErrorCode(error: unknown, includeFormat = false): string {
  if (error instanceof MicrophoneError) return error.kind === 'denied' ? 'VOICE_DENIED' : includeFormat && error.kind === 'format' ? 'VOICE_FORMAT' : 'VOICE_PERMISSION'
  return error instanceof VoiceRemoteError ? error.code : 'VOICE_DISCONNECTED'
}

export interface VoiceClientDeps { readonly createLink: () => VoiceLink; readonly output: AudioOutput | undefined; readonly state: VoiceStateController }
interface Waiter<T> { readonly resolve: (v: T) => void; readonly reject: (e: Error) => void; readonly timer: ReturnType<typeof setTimeout> }
const NULL_OUTPUT: AudioOutput = { schedule: () => Promise.reject(new PlaybackError('unsupported', 'This browser cannot play audio.')), flush: () => undefined }

export class VoiceClientCore {
  readonly playback: ResponsePlayback
  private link: VoiceLink | undefined; private connecting: Promise<VoiceLink> | undefined; private offLink: (() => void) | undefined
  private readonly ready = new Map<string, Waiter<number>>(); private readonly transcripts = new Map<string, Waiter<string>>()
  private readonly closeListeners = new Set<(code: number, reason: string) => void>()
  private liveMode = false; private audioUnlocked = false

  constructor(private readonly deps: VoiceClientDeps) {
    const { state } = deps
    this.playback = new ResponsePlayback(deps.output ?? NULL_OUTPUT, {
      started: (responseId, generation) => state.dispatch({ type: 'playback_started', responseId, generation }),
      ended: (responseId, generation) => state.dispatch({ type: 'playback_ended', responseId, generation }),
      empty: (responseId, generation) => state.dispatch({ type: 'playback_empty', responseId, generation }),
      failed: (responseId, _g, error) => {
        this.link?.sendControl({ type: 'interrupt', response_id: responseId })
        state.dispatch({ type: 'failed', code: error.kind === 'blocked' ? 'VOICE_BLOCKED' : 'VOICE_FORMAT', message: error.message })
      },
    })
  }

  get stateStore(): VoiceStateController { return this.deps.state }
  get activeLink(): VoiceLink | undefined { return this.link?.open === true ? this.link : undefined }
  get audioReady(): boolean { return this.audioUnlocked }
  setLive(active: boolean): void { this.liveMode = active }

  async ensureLink(): Promise<VoiceLink> {
    if (this.link?.open === true) return this.link
    if (this.connecting !== undefined) return this.connecting
    this.dropLink()
    const link = this.deps.createLink(); this.link = link
    this.offLink = link.onEvent(event => this.onEvent(link, event))
    let attempt: Promise<VoiceLink> | undefined
    attempt = (async (): Promise<VoiceLink> => {
      try {
        await link.connect()
        if (this.link !== link) throw new VoiceRemoteError('VOICE_DISCONNECTED', 'The voice connection dropped.')
        return link
      } catch (error) { if (this.link === link) this.dropLink(); throw error }
      finally { if (this.connecting === attempt) this.connecting = undefined }
    })()
    return (this.connecting = attempt)
  }

  dropLink(): void {
    this.connecting = undefined
    const link = this.link; this.link = undefined; this.offLink?.(); this.offLink = undefined
    this.rejectAll(new VoiceRemoteError('VOICE_DISCONNECTED', 'The voice connection closed.'))
    link?.close(1000, 'done')
  }

  onClosed(listener: (code: number, reason: string) => void): () => void { this.closeListeners.add(listener); return () => { this.closeListeners.delete(listener) } }
  waitReady(id: string, ms: number): Promise<number> { return this.wait(this.ready, id, ms, 'The Hub did not start the voice session in time.') }
  waitTranscript(id: string, ms: number): Promise<string> { return this.wait(this.transcripts, id, ms, 'The transcription took too long.') }

  interruptPlayback(): void {
    const active = this.playback.activeResponse; this.playback.interrupt()
    this.link?.sendControl({ type: 'interrupt', ...(active === undefined ? {} : { response_id: active.responseId }) })
    this.deps.state.dispatch({ type: 'interrupt' })
  }

  unlockAudio(): void {
    if (!this.audioUnlocked && this.deps.output?.unlock !== undefined) void this.deps.output.unlock().then(() => { this.audioUnlocked = true }, () => undefined)
  }

  private wait<T>(map: Map<string, Waiter<T>>, id: string, timeoutMs: number, msg: string): Promise<T> {
    const prev = map.get(id)
    if (prev !== undefined) { map.delete(id); clearTimeout(prev.timer); prev.reject(new VoiceRemoteError('VOICE_STALE', 'Superseded by a newer voice request.')) }
    return new Promise<T>((resolve, reject) => {
      const timer = setTimeout(() => { map.delete(id); reject(new VoiceRemoteError('VOICE_PROVIDER', msg)) }, timeoutMs)
      map.set(id, { resolve, reject, timer })
    })
  }
  private settle<T>(map: Map<string, Waiter<T>>, id: string, value: T): void {
    const w = map.get(id); if (w !== undefined) { map.delete(id); clearTimeout(w.timer); w.resolve(value) }
  }
  private rejectAll(error: Error, utteranceId?: string): void {
    for (const map of [this.ready, this.transcripts] as const)
      for (const [id, w] of [...map]) if (utteranceId === undefined || id === utteranceId) { map.delete(id); clearTimeout(w.timer); w.reject(error) }
  }

  private onEvent(link: VoiceLink, event: VoiceLinkEvent): void {
    if (this.link !== link) return
    if (event.kind === 'frame') { this.playback.frame(event.frame); return }
    if (event.kind === 'control') { this.onControl(event.message); return }
    this.link = undefined; this.offLink?.(); this.offLink = undefined; this.playback.interrupt()
    this.rejectAll(new VoiceRemoteError('VOICE_DISCONNECTED', 'The voice connection dropped.'))
    for (const l of [...this.closeListeners]) l(event.code, event.reason)
  }

  private onControl(msg: VoiceServerMessage): void {
    const { state } = this.deps
    switch (msg.type) {
      case 'state':
        state.dispatch({ type: 'server_state', state: msg.state })
        if (msg.state === 'listening' && msg.utterance_id !== undefined) this.settle(this.ready, msg.utterance_id, msg.generation)
        return
      case 'transcript':
        state.dispatch({ type: 'transcript', text: msg.text, final: msg.final, live: this.liveMode })
        if (msg.final) this.settle(this.transcripts, msg.utterance_id, msg.text)
        return
      case 'submitted': state.dispatch({ type: 'submitted' }); return
      case 'reply': state.dispatch({ type: 'reply', spoken: msg.spoken }); return
      case 'audio_start':
        state.dispatch({ type: 'audio_start', responseId: msg.response_id, generation: msg.generation })
        if (this.deps.output !== undefined) this.playback.start({ responseId: msg.response_id, generation: msg.generation, codec: msg.codec, ...(msg.sample_rate === undefined ? {} : { sampleRate: msg.sample_rate }) })
        return
      case 'audio_end':
        state.dispatch({ type: 'audio_end', responseId: msg.response_id, generation: msg.generation, interrupted: msg.interrupted })
        this.playback.end({ responseId: msg.response_id, generation: msg.generation, interrupted: msg.interrupted })
        if (this.deps.output === undefined && !msg.interrupted) state.dispatch({ type: 'playback_empty', responseId: msg.response_id, generation: msg.generation })
        return
      case 'error':
        this.rejectAll(new VoiceRemoteError(msg.code, msg.message), msg.utterance_id)
        if (msg.code !== 'VOICE_STALE') state.dispatch({ type: 'failed', code: msg.code, message: msg.message })
        return
      case 'capabilities': case 'usage': case 'lease': return
    }
  }
}
