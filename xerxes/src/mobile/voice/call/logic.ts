// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { resolveVoiceModelFile, voiceModelFileUrlPath, type VoiceModelTier } from '../../../client/voiceModelManifest.js'
import { bool, num, rec } from '../../../client/wireSchema.js'
import { CallStepError } from './protocol.js'

export const CALL_SAMPLE_RATE = 16_000, VAD_FRAME_SAMPLES = 512, REPLY_TIMEOUT_MS = 120_000, REPLY_SEND_TIMEOUT_MS = 30_000
export const BARGE_IN_PROBABILITY = 0.85, BARGE_IN_SECONDS = 0.5, VAD_MIN_SPEECH_SECONDS = 0.15, VAD_MIN_SPEECH_WHILE_SPEAKING_SECONDS = 0.25
export const VAD_START_HANGOVER_FRAMES = 3, REPLY_IDLE_GRACE_MS = 3000, STT_FRAME_SAMPLES = 80
export const CALL_TURN_STOPPED_PREFIX = 'XERXES stopped'
export const CALL_SEND_REFUSED = 'The message was not accepted. Check the XERXES thread before trying again.'
export const CALL_SEND_FAILED = 'The message could not be sent. Check the thread before trying again.'
export const CALL_SEND_UNCONFIRMED = 'The Hub did not confirm your message in time. Check the XERXES thread before saying it again.'
export const CALL_FINISHED_WITHOUT_REPLY = 'XERXES finished without a reply to that. Check the thread for details.'

export function linkAbort(parent: AbortSignal, child: AbortController): () => void {
  const abort = (): void => child.abort()
  parent.addEventListener('abort', abort, { once: true })
  if (parent.aborted) child.abort()
  return () => parent.removeEventListener('abort', abort)
}

export function rmsLevel(samples: Float32Array): number {
  let energy = 0
  for (const s of samples) energy += s * s
  return Math.min(1, Math.sqrt(energy / Math.max(1, samples.length)) * 4)
}

export function padToSttFrames(samples: Float32Array, frame = STT_FRAME_SAMPLES): Float32Array {
  const length = Math.ceil(samples.length / frame) * frame
  if (length === samples.length) return samples
  const padded = new Float32Array(length); padded.set(samples); return padded
}

export const chooseCallTier = (memory: number | undefined, requested?: VoiceModelTier): VoiceModelTier =>
  requested ?? (memory !== undefined && memory < 4 ? 'light' : 'standard')

export function callFetchUrl(input: string, origin: string): string {
  const url = new URL(input, origin)
  if (!['http:', 'https:'].includes(url.protocol)) throw new Error('Call mode refused a cross-origin request.')
  if (url.origin !== origin) {
    if (url.protocol !== 'https:' || url.hostname !== 'huggingface.co' || url.port !== '' || url.username !== '' || url.password !== '')
      throw new Error('Call mode refused a cross-origin request.')
    url.pathname = `/voice-models${url.pathname}`
  }
  if (url.pathname.startsWith('/voice-models/')) {
    const resolved = resolveVoiceModelFile(decodeURIComponent(url.pathname.slice('/voice-models/'.length)))
    if (resolved) url.pathname = voiceModelFileUrlPath(resolved.model, resolved.file.path)
  }
  const local = new URL(origin)
  local.pathname = url.pathname; local.search = url.search
  return local.href
}

export type CallFetch = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>
export const createCallFetch = (origin: string, nativeFetch: CallFetch): CallFetch => async (input, init) =>
  nativeFetch(callFetchUrl(input instanceof Request ? input.url : String(input), origin), {
    ...(input instanceof Request ? { method: input.method, headers: input.headers, signal: input.signal } : {}),
    ...init, credentials: 'same-origin', redirect: 'error',
  })

export class CallResampler {
  private sum = 0; private weight = 0; private readonly ratio: number
  constructor(inputRate: number, outputRate = CALL_SAMPLE_RATE) {
    if (!Number.isFinite(inputRate) || inputRate <= 0 || !Number.isFinite(outputRate) || outputRate <= 0) throw new Error('Invalid audio sample rate.')
    this.ratio = inputRate / outputRate
  }
  push(input: Float32Array): Float32Array {
    const out: number[] = []
    for (const sample of input) {
      let rem = 1
      while (rem > 1e-9) {
        const take = Math.min(rem, this.ratio - this.weight)
        this.sum += sample * take; this.weight += take; rem -= take
        if (this.weight >= this.ratio - 1e-9) { out.push(this.sum / this.ratio); this.sum = this.weight = 0 }
      }
    }
    return Float32Array.from(out)
  }
}

export class VadFrames {
  private pending = new Float32Array(VAD_FRAME_SAMPLES); private count = 0
  push(input: Float32Array): Float32Array[] {
    const out: Float32Array[] = []
    for (let offset = 0; offset < input.length;) {
      const take = Math.min(input.length - offset, VAD_FRAME_SAMPLES - this.count)
      this.pending.set(input.subarray(offset, offset + take), this.count)
      offset += take; this.count += take
      if (this.count === VAD_FRAME_SAMPLES) { out.push(this.pending); this.pending = new Float32Array(VAD_FRAME_SAMPLES); this.count = 0 }
    }
    return out
  }
}

export interface VadUtteranceOffsets { readonly startSample: number; readonly endSample: number; readonly preRollSamples: number }
export type VadStep = { readonly hearing: boolean; readonly bargeIn: boolean } & (
  | { readonly utterance: Float32Array; readonly offsets: VadUtteranceOffsets; readonly truncated?: true; readonly overlapsNext?: boolean }
  | { readonly utterance?: undefined; readonly offsets?: undefined }
)

export class VadSegmenter {
  constructor(private readonly bargeSeconds = BARGE_IN_SECONDS, private readonly endSilence = 0.7, private readonly continuous = false) {}
  get hasSpeech(): boolean { return this.starting || this.active }
  get quietFrames(): number { return this.silence / VAD_FRAME_SAMPLES }
  private afterGap = false; private voicedFrames = 0
  private pre = new Float32Array(0); private chunks: Float32Array[] = []
  private length = 0; private preRollSamples = 0; private candidate = 0; private lowRun = 0; private silence = 0; private speakingRun = 0
  private starting = false; private active = false
  reset(): void {
    this.pre = new Float32Array(0); this.chunks = []
    this.length = this.preRollSamples = this.candidate = this.lowRun = this.silence = this.speakingRun = 0
    this.active = this.starting = false
    this.afterGap = false; this.voicedFrames = 0
  }
  push(frame: Float32Array, probability: number, speaking: boolean, completePhrase = false): VadStep {
    if (frame.length !== VAD_FRAME_SAMPLES || !Number.isFinite(probability)) throw new Error('Invalid VAD frame.')
    this.speakingRun = speaking && probability >= BARGE_IN_PROBABILITY ? this.speakingRun + frame.length : 0
    const bargeIn = this.speakingRun >= this.bargeSeconds * CALL_SAMPLE_RATE
    if (bargeIn) this.speakingRun = 0
    if (!this.active) {
      if (probability >= 0.5 || this.starting) {
        if (probability >= 0.5) {
          if (!this.starting) { this.starting = true; this.chunks = [this.pre]; this.length = this.preRollSamples = this.pre.length }
          this.lowRun = 0; this.candidate += frame.length
        } else this.lowRun += 1
        if (this.lowRun >= VAD_START_HANGOVER_FRAMES) { this.starting = false; this.candidate = this.lowRun = this.length = 0; this.chunks = [] }
        else {
          this.chunks.push(frame); this.length += frame.length
          if (bargeIn || this.candidate >= (speaking ? VAD_MIN_SPEECH_WHILE_SPEAKING_SECONDS : VAD_MIN_SPEECH_SECONDS) * CALL_SAMPLE_RATE) this.active = true
        }
      }
      const pre = new Float32Array(this.pre.length + frame.length)
      pre.set(this.pre); pre.set(frame, this.pre.length)
      this.pre = pre.slice(-0.2 * CALL_SAMPLE_RATE)
      return { hearing: this.active, bargeIn }
    }
    if (this.afterGap && probability >= 0.35) this.voicedFrames++
    this.chunks.push(frame); this.length += frame.length
    this.silence = probability < 0.35 ? this.silence + frame.length : 0
    // Start desktop recognition at 416 ms of quiet while the endpoint timer
    // continues. For long speech prefer a gap after 6 s, forcing a cut at
    // 12 s with 480 ms of shared context. A clip boundary never ends a turn.
    // Only shorten the *same* gap that produced a recognized clip. A new
    // syllable invalidates that decision, even before its ASR result exists.
    const earlyEnd = completePhrase && this.afterGap && !this.voicedFrames && this.silence >= 22 * VAD_FRAME_SAMPLES
    const truncated = !earlyEnd && this.silence < this.endSilence * CALL_SAMPLE_RATE
    const gap = this.silence >= 0.16 * CALL_SAMPLE_RATE
    const cut = this.continuous
      ? this.length >= 12 * CALL_SAMPLE_RATE || (this.length >= 6 * CALL_SAMPLE_RATE && gap)
        || (this.silence === 13 * VAD_FRAME_SAMPLES && this.length - this.silence > this.preRollSamples)
      : this.length >= 30 * CALL_SAMPLE_RATE
    if (truncated && !cut) return { hearing: true, bargeIn }
    // A cut at a pause leaves the detector active. Count only new voiced
    // frames, never the trailing silence, pre-roll or forced-cut overlap.
    // This does not apply to a new utterance (including a 96 ms barge-in).
    if (this.afterGap && this.voicedFrames <= 3 && truncated) return { hearing: true, bargeIn }
    const utterance = new Float32Array(Math.min(this.length, 30 * CALL_SAMPLE_RATE))
    for (let offset = 0, i = 0; i < this.chunks.length && offset < utterance.length; i++) {
      const chunk = this.chunks[i]!, take = Math.min(chunk.length, utterance.length - offset)
      utterance.set(chunk.subarray(0, take), offset); offset += take
    }
    const endSample = this.afterGap && this.voicedFrames <= 3 ? 0 : Math.max(0, Math.min(utterance.length, this.length - this.silence))
    const offsets: VadUtteranceOffsets = { startSample: this.preRollSamples, endSample, preRollSamples: this.preRollSamples }
    if (this.continuous && truncated) {
      const overlap = gap ? 0 : 15 * VAD_FRAME_SAMPLES
      this.afterGap = gap; this.voicedFrames = 0
      this.chunks = overlap ? [utterance.slice(-overlap)] : []
      this.length = this.preRollSamples = overlap
      // Stay active even for a short final syllable. Silence already counted
      // towards the endpoint carries across the boundary too.
      return { hearing: true, bargeIn, utterance, offsets, truncated: true, overlapsNext: overlap > 0 }
    }
    this.reset()
    return { hearing: false, bargeIn, utterance, offsets, ...(truncated ? { truncated: true as const } : {}) }
  }
}

export interface CallReply { readonly id: string; readonly role: string; readonly text: string; readonly causalMessageId?: string; readonly threadId?: string; readonly origin?: string }

export const matchCallReply = (messages: readonly CallReply[], baseline: ReadonlySet<string>, messageId: string, threadId?: string): CallReply | undefined =>
  messages.find(m =>
    ((m.role === 'xerxes' && m.origin !== 'wake') || (m.role === 'system' && m.text.startsWith(CALL_TURN_STOPPED_PREFIX)))
    && !baseline.has(m.id)
    && (threadId === undefined || m.threadId === undefined || m.threadId === threadId)
    && (m.causalMessageId === undefined || m.causalMessageId === messageId))

export class CallSendError extends CallStepError {
  constructor(message: string, readonly kind: 'refused' | 'failed' | 'unconfirmed') { super(message); this.name = 'CallSendError' }
}

export function waitForCallReply(input: {
  readonly messageId: string; readonly threadId?: string; readonly messages: () => readonly CallReply[]
  readonly subscribe: (listener: () => void) => () => void; readonly send: () => Promise<boolean>; readonly signal: AbortSignal
  readonly timeoutMs?: number; readonly onTimeout?: () => void; readonly working?: () => boolean | undefined
  readonly idleGraceMs?: number; readonly sendTimeoutMs?: number
}): Promise<CallReply> {
  const baseline = new Set(input.messages().map(m => m.id))
  return new Promise((resolve, reject) => {
    let settled = false, accepted = false, idleTimer: ReturnType<typeof setTimeout> | undefined, unsubscribe = (): void => undefined
    const stopIdle = (): void => { if (idleTimer !== undefined) clearTimeout(idleTimer); idleTimer = undefined }
    const finish = (error?: Error, reply?: CallReply): void => {
      if (settled) return
      settled = true; clearTimeout(timer); clearTimeout(sendTimer); stopIdle(); unsubscribe(); input.signal.removeEventListener('abort', abort)
      if (error) reject(error); else if (reply) resolve(reply)
    }
    const abort = (): void => finish(new Error('Call cancelled.'))
    const check = (): void => {
      if (!accepted || settled) return
      const reply = matchCallReply(input.messages(), baseline, input.messageId, input.threadId)
      if (reply) { finish(undefined, reply); return }
      if (input.working?.() !== false) { stopIdle(); return }
      idleTimer ??= setTimeout(() => {
        idleTimer = undefined
        const late = matchCallReply(input.messages(), baseline, input.messageId, input.threadId)
        if (late) finish(undefined, late)
        else if (input.working?.() === false) finish(new CallStepError(CALL_FINISHED_WITHOUT_REPLY))
      }, input.idleGraceMs ?? REPLY_IDLE_GRACE_MS)
    }
    const timer = setTimeout(() => { if (input.onTimeout) input.onTimeout(); else finish(new Error('XERXES did not reply within 120 seconds. The message remains in your thread.')) }, input.timeoutMs ?? REPLY_TIMEOUT_MS)
    const sendTimer = setTimeout(() => { if (!accepted) finish(new CallSendError(CALL_SEND_UNCONFIRMED, 'unconfirmed')) }, input.sendTimeoutMs ?? REPLY_SEND_TIMEOUT_MS)
    input.signal.addEventListener('abort', abort, { once: true })
    if (input.signal.aborted) { abort(); return }
    unsubscribe = input.subscribe(check)
    void input.send().then(
      ok => { if (!ok) finish(new CallSendError(CALL_SEND_REFUSED, 'refused')); else { accepted = true; clearTimeout(sendTimer); check() } },
      () => finish(new CallSendError(CALL_SEND_FAILED, 'failed')),
    )
  })
}

export interface CallModelsStatus { readonly standard: { readonly bytes: number; readonly ready: boolean }; readonly light: { readonly bytes: number; readonly ready: boolean } }

export async function fetchCallModelsStatus(fetcher: typeof fetch = fetch, signal?: AbortSignal): Promise<CallModelsStatus> {
  const res = await fetcher('/api/hub/v1/voice/models', { credentials: 'same-origin', ...(signal ? { signal } : {}) })
  if (res.status === 404) throw new Error('This Hub does not support on-phone call models yet. Update the Hub to use Call.')
  if (!res.ok) throw new Error('Call models are unavailable on this Hub. Try again later.')
  const raw = rec(await res.json())
  if (raw.enabled !== true) throw new Error('On-phone call models are disabled on this Hub.')
  const tiers = rec(raw.tiers)
  const tier = (key: 'standard' | 'light'): { bytes: number; ready: boolean } => {
    const t = rec(tiers[key]), bytes = num(t.bytes), ready = bool(t.ready)
    if (bytes === undefined || bytes <= 0 || ready === undefined) throw new Error('This Hub returned an invalid call model status.')
    return { bytes, ready }
  }
  return { standard: tier('standard'), light: tier('light') }
}
