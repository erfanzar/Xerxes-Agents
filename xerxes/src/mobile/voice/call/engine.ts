// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { prepareCallSpeech } from '../../../client/callSpeech.js'
import { tierDownloadBytes, type VoiceModelTier } from '../../../client/voiceModelManifest.js'
import type { CaptureInterruption, LiveCapture, LiveCaptureDeps } from '../liveCapture.js'
import { createDebugCapture, type CallDebugCapture } from './debugCapture.js'
import { CallResampler, CallSendError, VadFrames, VadSegmenter, linkAbort, rmsLevel, type CallReply, type VadUtteranceOffsets } from './logic.js'
import { CallStepError, type CallAudio, type CallModels, type CallProgress } from './protocol.js'

export const VAD_RESPONSE_TIMEOUT_MS = 10_000, SPEECH_RESTART_LOADING_DELAY_MS = 750, FIRST_SPEECH_CHARS = 120
export const AUDIO_PAUSE_LIMIT_MS = 8000, AUDIO_REOPEN_LIMIT = 2, PLAYBACK_GRACE_MS = 4000, SPEAK_MIN_MS = 8000, SPEAK_MS_PER_CHAR = 120
export const TRANSCRIBE_DEADLINE_MS = 75_000, SYNTH_DEADLINE_MS = 60_000, RESEND_DELAY_MS = 3000
export const CALL_STILL_WORKING = "XERXES is still working; I'll read the reply when it arrives."
export const CALL_DIDNT_CATCH = "Didn't catch that — say it again."
export const CALL_RECONNECTING = 'Reconnecting to the Hub… the call stays open.'
export const CALL_WAITING_FOR_HUB = "Not connected to the Hub. I'll send that as soon as it is back."
export const CALL_RESENDING = 'Could not reach the Hub. Trying that again…'
export const CALL_AUDIO_PAUSED = 'Audio paused by the phone — waiting to resume…'
export const CALL_AUDIO_RESTORING = 'Restoring the microphone…'
export const CALL_AUDIO_LOST = 'The microphone stopped (a phone call, Siri or another app took it). Tap Restart voice to call again.'
export const CALL_AUDIO_STALLED = 'Call audio stalled, so the rest of that reply was not spoken. It is in the thread.'
export const CALL_TRANSCRIBE_STALLED = 'Speech recognition took too long. Say that again.'
export const CALL_SYNTH_STALLED = 'XERXES’s voice took too long, so that reply was not spoken. It is in the thread.'
export const CALL_ENDED_HIDDEN = 'Call ended after the app was hidden for 60 seconds.'

export type CallPhase = 'idle' | 'loading' | 'listening' | 'hearing' | 'transcribing' | 'thinking' | 'speaking' | 'error'
export interface CallSnapshot {
  readonly phase: CallPhase; readonly tier: VoiceModelTier; readonly muted: boolean; readonly heard: string; readonly reply: string
  readonly notice?: string; readonly error?: string; readonly endReason?: string | undefined; readonly textOnly?: boolean
  readonly progress?: CallProgress; readonly restoring?: boolean; readonly inputLevel?: number; readonly outputLevel?: number
  readonly spokenSentence?: string; readonly debugCapture?: CallDebugCapture | undefined
}
export interface CallOutput {
  unlock(): Promise<void>; play(audio: CallAudio, signal: AbortSignal): Promise<void>; speak(text: string, signal: AbortSignal): Promise<void>
  flush(): void; close(): void; onLevel?(listener: (level: number) => void): void; prepare?(tier: VoiceModelTier): Promise<string | undefined>; resume?(): Promise<boolean>
}
export interface CallEngineDeps {
  readonly capture: LiveCaptureDeps; readonly models: () => CallModels; readonly output: () => CallOutput
  readonly reply: (text: string, signal: AbortSignal, onTimeout: () => void, messageId: string) => Promise<CallReply>
  readonly messageId?: () => string
}

async function withDeadline<T>(parent: AbortSignal, ms: number, makeError: () => Error, work: (signal: AbortSignal) => Promise<T>, onExpire?: () => void): Promise<T> {
  const child = new AbortController(), unlink = linkAbort(parent, child)
  let timer: ReturnType<typeof setTimeout> | undefined, cancelled = (): void => undefined
  const deadline = new Promise<never>((_r, reject) => {
    timer = setTimeout(() => { onExpire?.(); child.abort(); reject(makeError()) }, ms)
    cancelled = () => { if (timer !== undefined) clearTimeout(timer); timer = undefined; reject(new Error('Call cancelled.')) }
    parent.addEventListener('abort', cancelled, { once: true })
    if (parent.aborted) cancelled()
  })
  try { return await Promise.race([work(child.signal), deadline]) }
  finally { if (timer !== undefined) clearTimeout(timer); unlink(); parent.removeEventListener('abort', cancelled) }
}

export class CallEngine {
  private snapshot: CallSnapshot = { phase: 'idle', tier: 'standard', muted: false, heard: '', reply: '' }
  private readonly observers = new Set<() => void>()
  private lifetime: AbortController | undefined; private transcription: AbortController | undefined; private turn: AbortController | undefined
  private awaiting: AbortController | undefined; private lateTurn: AbortController | undefined; private speech: AbortController | undefined
  private held: { readonly turn: AbortController; readonly reply: CallReply } | undefined
  private pendingSend: { readonly text: string; readonly messageId: string } | undefined
  private resend: { readonly text: string; readonly messageId: string; readonly timer: ReturnType<typeof setTimeout> } | undefined
  private models: CallModels | undefined; private output: CallOutput | undefined; private capture: LiveCapture | undefined
  private vad = new VadSegmenter(); private frames: Float32Array[] = []; private reopens: number[] = []
  private processing = false; private keepDebugUtterance = false; private connected = true; private hidden = false; private reopening = false
  private inputEpoch = 0; private debugEpoch = 0
  private hiddenTimer: ReturnType<typeof setTimeout> | undefined; private pauseTimer: ReturnType<typeof setTimeout> | undefined

  constructor(private readonly deps: CallEngineDeps) {}
  readonly getSnapshot = (): CallSnapshot => this.snapshot
  readonly subscribe = (listener: () => void): (() => void) => { this.observers.add(listener); return () => { this.observers.delete(listener) } }
  private update(patch: Partial<CallSnapshot>): void { this.snapshot = { ...this.snapshot, ...patch }; for (const obs of this.observers) obs() }
  private clearPause(): void { if (this.pauseTimer !== undefined) clearTimeout(this.pauseTimer); this.pauseTimer = undefined }
  private clearHidden(): void { if (this.hiddenTimer !== undefined) clearTimeout(this.hiddenTimer); this.hiddenTimer = undefined }
  private clearTurnRefs(turn: AbortController): void { if (this.awaiting === turn) this.awaiting = undefined; if (this.lateTurn === turn) this.lateTurn = undefined }

  async start(tier: VoiceModelTier): Promise<void> {
    this.hangup()
    const lifetime = new AbortController()
    this.lifetime = lifetime; this.reopens = []
    this.snapshot = { phase: 'loading', tier, muted: false, heard: '', reply: '' }; this.update({})
    try {
      const output = this.deps.output(); this.output = output
      output.onLevel?.(outputLevel => { if (!lifetime.signal.aborted) this.update({ outputLevel }) })
      const opening = this.deps.capture.open(lifetime.signal).then(c => (lifetime.signal.aborted ? (c.close(), undefined) : (this.capture = c)))
      opening.catch((error: unknown) => { if (!lifetime.signal.aborted) this.fail(error) })
      await output.unlock()
      if (lifetime.signal.aborted) return
      const models = this.deps.models(); this.models = models
      const loaded = await models.load(tier, progress => { if (!lifetime.signal.aborted) this.update({ progress }) }, lifetime.signal)
      if (lifetime.signal.aborted) return
      this.update({ tier: loaded.tier, ...(loaded.notice ? { notice: loaded.notice } : {}) })
      const cannotSpeak = await output.prepare?.(loaded.tier)
      if (lifetime.signal.aborted) return
      if (cannotSpeak !== undefined) {
        if (tier === 'light') throw new Error(cannotSpeak)
        this.update({ textOnly: true, notice: `${cannotSpeak} Replies will show on screen instead.` })
      }
      const capture = await opening
      if (!capture || lifetime.signal.aborted) return
      this.attach(capture, lifetime); this.update({ phase: 'listening' })
    } catch (error) { if (!lifetime.signal.aborted) this.fail(error) }
  }

  private attach(capture: LiveCapture, lifetime: AbortController): void {
    this.capture = capture
    const resampler = new CallResampler(capture.sampleRate), splitter = new VadFrames()
    capture.onFrame(samples => {
      if (lifetime.signal.aborted || this.capture !== capture) return
      const inputLevel = this.snapshot.muted ? 0 : rmsLevel(samples)
      if (Math.abs(inputLevel - (this.snapshot.inputLevel ?? 0)) > 0.01) this.update({ inputLevel })
      if (this.snapshot.muted || !this.acceptsAudio()) return
      this.frames.push(...splitter.push(resampler.push(samples)))
      if (this.frames.length > 64) this.frames.splice(0, this.frames.length - 64)
      void this.drain(lifetime)
    })
    capture.onInterruption?.(event => this.captureInterrupted(event, capture, lifetime))
  }

  private acceptsAudio(): boolean { const p = this.snapshot.phase; return p === 'listening' || p === 'hearing' || p === 'speaking' || p === 'thinking' }
  private busyHearing(): boolean { return this.snapshot.phase === 'hearing' || this.transcription !== undefined }
  private restingPhase(): CallPhase { return this.awaiting && !this.awaiting.signal.aborted ? 'thinking' : 'listening' }
  private resetInput(): void { this.inputEpoch += 1; this.frames = []; this.vad.reset(); this.models?.resetVad() }

  private settle(notice?: string): void {
    if (this.busyHearing()) { if (notice !== undefined) this.update({ notice }); return }
    this.resetInput()
    if (this.connected && this.pendingSend && this.lifetime && !this.lifetime.signal.aborted) {
      const pending = this.pendingSend; this.pendingSend = undefined; void this.ask(pending.text, pending.messageId, 0); return
    }
    const held = this.held
    if (held && !held.turn.signal.aborted && !this.busyHearing()) {
      this.held = undefined; if (notice !== undefined) this.update({ notice }); void this.speakReply(held.reply, held.turn); return
    }
    this.update({ phase: this.restingPhase(), ...(notice !== undefined ? { notice } : {}) })
  }

  private recover(error: unknown): void {
    if (error instanceof CallStepError) { this.update({ spokenSentence: '', outputLevel: 0 }); this.settle(error.message) }
    else this.fail(error)
  }

  private async drain(lifetime: AbortController): Promise<void> {
    if (this.processing) return
    this.processing = true
    try {
      while (this.frames.length > 0 && !lifetime.signal.aborted) {
        const frame = this.frames.shift()!, models = this.models
        if (!models || !this.acceptsAudio() || this.snapshot.muted) continue
        const epoch = this.inputEpoch
        const probability = await withDeadline(lifetime.signal, VAD_RESPONSE_TIMEOUT_MS,
          () => new Error('On-phone VAD stopped responding for 10 seconds. Restart the call.'), signal => models.vad(frame, signal))
        if (epoch !== this.inputEpoch || lifetime.signal.aborted || !this.acceptsAudio() || this.snapshot.muted) continue
        const step = this.vad.push(frame, probability, this.snapshot.phase === 'speaking')
        if (step.bargeIn && this.snapshot.phase === 'speaking') { this.speech?.abort(); this.output?.flush(); this.update({ phase: 'hearing', outputLevel: 0 }) }
        else if (step.hearing && (this.snapshot.phase === 'listening' || this.snapshot.phase === 'thinking')) this.update({ phase: 'hearing' })
        if (step.utterance) { this.resetInput(); if (this.snapshot.phase !== 'speaking') void this.respond(step.utterance, step.offsets, lifetime) }
      }
    } catch (error) { if (!lifetime.signal.aborted) this.fail(error) }
    finally { this.processing = false; if (this.frames.length > 0 && this.lifetime && this.lifetime !== lifetime) void this.drain(this.lifetime) }
  }

  private async say(text: string, turn: AbortController): Promise<void> {
    const { models, output } = this
    if (!models || !output || turn.signal.aborted) return
    if (this.snapshot.textOnly === true) { this.resetInput(); this.update({ spokenSentence: text, phase: this.restingPhase() }); return }
    const sentences = prepareCallSpeech(text, 4000, 240, FIRST_SPEECH_CHARS)
    if (sentences.length === 0) { this.resetInput(); this.update({ phase: this.restingPhase() }); return }
    this.speech?.abort()
    const speech = new AbortController(), unlink = linkAbort(turn.signal, speech)
    this.speech = speech; this.resetInput(); this.update({ phase: 'speaking' })
    try {
      if (this.snapshot.tier === 'light') {
        for (const s of sentences) {
          if (speech.signal.aborted) break
          this.update({ spokenSentence: s })
          await withDeadline(speech.signal, Math.max(SPEAK_MIN_MS, s.length * SPEAK_MS_PER_CHAR), () => new CallStepError(CALL_AUDIO_STALLED), sig => output.speak(s, sig), () => output.flush())
        }
      } else {
        const synth = (s: string): Promise<CallAudio> => {
          const p = withDeadline(speech.signal, SYNTH_DEADLINE_MS, () => new CallStepError(CALL_SYNTH_STALLED), sig => models.synthesize(s, sig))
          p.catch(() => undefined); return p
        }
        let next: Promise<CallAudio> | undefined = synth(sentences[0]!)
        for (let i = 0; i < sentences.length && next; i++) {
          const audio = await next
          if (speech.signal.aborted) break
          next = i + 1 < sentences.length ? synth(sentences[i + 1]!) : undefined
          this.update({ spokenSentence: sentences[i]! })
          const ms = (audio.sampleRate > 0 ? audio.samples.length / audio.sampleRate : 0) * 1000 + PLAYBACK_GRACE_MS
          await withDeadline(speech.signal, ms, () => new CallStepError(CALL_AUDIO_STALLED), sig => output.play(audio, sig), () => output.flush())
        }
      }
    } catch (error) { if (!speech.signal.aborted) throw error }
    finally {
      unlink()
      if (this.speech === speech) {
        this.speech = undefined
        if (!turn.signal.aborted && !speech.signal.aborted) { this.resetInput(); this.update({ phase: this.restingPhase() }) }
      }
    }
  }

  private async speakReply(reply: CallReply, turn: AbortController): Promise<void> {
    this.speech?.abort(); this.output?.flush()
    this.update({ reply: reply.text, notice: reply.role === 'system' ? reply.text : '' })
    try { await this.say(reply.text, turn) } catch (error) { if (!turn.signal.aborted) this.recover(error) }
  }

  private supersede(): void {
    for (const t of [this.turn, this.lateTurn, this.awaiting, this.held?.turn]) t?.abort()
    this.turn = this.lateTurn = this.awaiting = this.held = this.pendingSend = undefined
    if (this.resend) clearTimeout(this.resend.timer)
    this.resend = undefined; this.speech?.abort(); this.output?.flush()
  }

  private async respond(samples: Float32Array, offsets: VadUtteranceOffsets, lifetime: AbortController): Promise<void> {
    const models = this.models
    if (!models) return
    this.transcription?.abort()
    const job = new AbortController(), unlink = linkAbort(lifetime.signal, job)
    this.transcription = job
    let reloadTimer: ReturnType<typeof setTimeout> | undefined
    let reloadProgress: CallProgress = { loaded: 0, total: tierDownloadBytes(this.snapshot.tier) }
    const stopReload = (): void => { if (reloadTimer !== undefined) clearTimeout(reloadTimer); reloadTimer = undefined }
    job.signal.addEventListener('abort', stopReload, { once: true })
    try {
      const debugEpoch = ++this.debugEpoch
      this.update({ phase: 'transcribing', debugCapture: this.keepDebugUtterance ? createDebugCapture(samples, offsets) : undefined })
      const transcript = await withDeadline(job.signal, TRANSCRIBE_DEADLINE_MS, () => new CallStepError(CALL_TRANSCRIBE_STALLED), signal => models.transcribe(samples, signal, {
        restarting: () => {
          if (job.signal.aborted || this.transcription !== job) return
          this.resetInput(); this.update({ notice: "Didn't catch that — restoring speech…", spokenSentence: '' }); stopReload()
          reloadTimer = setTimeout(() => { if (!job.signal.aborted && this.transcription === job) this.update({ phase: 'loading', progress: reloadProgress, restoring: true }) }, SPEECH_RESTART_LOADING_DELAY_MS)
        },
        progress: progress => {
          if (job.signal.aborted || this.transcription !== job) return
          reloadProgress = progress
          if (this.snapshot.phase === 'loading') this.update({ progress })
        },
      }))
      stopReload()
      if (this.snapshot.restoring) this.update({ restoring: false })
      if (job.signal.aborted) return
      if (this.transcription === job) this.transcription = undefined
      if (debugEpoch === this.debugEpoch && this.snapshot.debugCapture) this.update({ debugCapture: { ...this.snapshot.debugCapture, transcript: transcript ?? '' } })
      if (transcript === null) { this.settle(CALL_DIDNT_CATCH); return }
      const text = transcript.trim()
      if (!text) { this.settle(); return }
      this.supersede()
      await this.ask(text, this.deps.messageId?.() ?? crypto.randomUUID(), 0)
    } catch (error) {
      if (!job.signal.aborted) {
        if (this.transcription === job) this.transcription = undefined
        if (this.snapshot.restoring) this.update({ restoring: false })
        this.recover(error)
      }
    } finally {
      stopReload(); job.signal.removeEventListener('abort', stopReload); unlink()
      if (this.transcription === job) this.transcription = undefined
    }
  }

  private async ask(text: string, messageId: string, attempt: number): Promise<void> {
    const lifetime = this.lifetime
    if (!lifetime || lifetime.signal.aborted) return
    if (!this.connected) {
      this.pendingSend = { text, messageId }; this.resetInput()
      this.update({ heard: text, reply: '', spokenSentence: '', phase: this.restingPhase(), notice: CALL_WAITING_FOR_HUB }); return
    }
    const turn = new AbortController(), unlink = linkAbort(lifetime.signal, turn)
    this.turn = this.awaiting = turn
    this.update({ heard: text, reply: '', spokenSentence: '', phase: 'thinking', notice: '' })
    try {
      const reply = await this.deps.reply(text, turn.signal, () => {
        if (turn.signal.aborted || this.awaiting !== turn) return
        this.awaiting = undefined; this.lateTurn = turn
        if (this.busyHearing()) { this.update({ notice: CALL_STILL_WORKING }); return }
        this.resetInput(); this.update({ phase: 'listening', notice: CALL_STILL_WORKING })
        void this.say(CALL_STILL_WORKING, turn).catch((error: unknown) => { if (!turn.signal.aborted) this.recover(error) })
      }, messageId)
      if (turn.signal.aborted) return
      this.clearTurnRefs(turn)
      if (this.busyHearing()) { this.held = { turn, reply }; this.update({ reply: reply.text }); return }
      await this.speakReply(reply, turn)
    } catch (error) {
      if (turn.signal.aborted) return
      this.clearTurnRefs(turn)
      if (error instanceof CallSendError && error.kind !== 'refused' && (!this.connected || attempt === 0)) this.queueSend(text, messageId, attempt)
      else this.recover(error)
    } finally { unlink(); if (this.turn === turn && !this.speech) this.turn = undefined }
  }

  private queueSend(text: string, messageId: string, attempt: number): void {
    const lifetime = this.lifetime
    if (!lifetime) return
    this.resetInput()
    if (!this.connected) { this.pendingSend = { text, messageId }; this.update({ phase: this.restingPhase(), notice: CALL_WAITING_FOR_HUB }); return }
    const timer = setTimeout(() => { this.resend = undefined; if (this.lifetime === lifetime) void this.ask(text, messageId, attempt + 1) }, RESEND_DELAY_MS)
    this.resend = { text, messageId, timer }; this.update({ phase: this.restingPhase(), notice: CALL_RESENDING })
  }

  setConnected(connected: boolean): void {
    if (connected === this.connected) return
    this.connected = connected
    if (!this.lifetime) return
    if (!connected) {
      if (this.resend) { clearTimeout(this.resend.timer); this.pendingSend = { text: this.resend.text, messageId: this.resend.messageId }; this.resend = undefined }
      this.update({ notice: this.pendingSend ? CALL_WAITING_FOR_HUB : CALL_RECONNECTING }); return
    }
    if (this.snapshot.notice === CALL_RECONNECTING || this.snapshot.notice === CALL_WAITING_FOR_HUB) this.update({ notice: '' })
    const pending = this.pendingSend; this.pendingSend = undefined
    if (pending && !this.busyHearing() && this.snapshot.phase !== 'loading') void this.ask(pending.text, pending.messageId, 0)
    else if (pending) this.pendingSend = pending
  }

  private captureInterrupted(event: CaptureInterruption, capture: LiveCapture, lifetime: AbortController): void {
    if (lifetime.signal.aborted || this.capture !== capture) return
    if (event === 'lost') { void this.audioLost(lifetime); return }
    if (event === 'paused') {
      this.update({ notice: CALL_AUDIO_PAUSED })
      if (this.pauseTimer === undefined && !this.hidden) this.pauseTimer = setTimeout(() => { this.pauseTimer = undefined; void this.audioLost(lifetime) }, AUDIO_PAUSE_LIMIT_MS)
      return
    }
    this.clearPause(); this.resetInput()
    if (this.snapshot.notice === CALL_AUDIO_PAUSED) this.update({ notice: '' })
  }

  private async audioLost(lifetime: AbortController): Promise<void> {
    if (this.reopening || lifetime.signal.aborted) return
    this.clearPause()
    const now = Date.now()
    this.reopens = this.reopens.filter(at => at > now - 60_000)
    if (this.reopens.length >= AUDIO_REOPEN_LIMIT) { this.hangup(CALL_AUDIO_LOST); return }
    this.reopens.push(now); this.reopening = true
    const prev = this.capture; this.capture = undefined; prev?.close()
    this.resetInput(); this.update({ notice: CALL_AUDIO_RESTORING })
    try {
      const capture = await this.deps.capture.open(lifetime.signal)
      if (lifetime.signal.aborted) { capture.close(); return }
      this.attach(capture, lifetime); this.update({ notice: '' })
    } catch { if (!lifetime.signal.aborted) this.hangup(CALL_AUDIO_LOST) }
    finally { this.reopening = false }
  }

  private async recheckAudio(lifetime: AbortController): Promise<void> {
    const capture = this.capture
    const [input] = await Promise.all([capture?.resume?.() ?? Promise.resolve(true), this.output?.resume?.() ?? Promise.resolve(true)])
    if (lifetime.signal.aborted || this.capture !== capture || this.reopening) return
    if (!input) { void this.audioLost(lifetime); return }
    this.clearPause()
    if (this.snapshot.notice === CALL_AUDIO_PAUSED) this.update({ notice: '' })
  }

  setDebugCaptureEnabled(enabled: boolean): void {
    if (enabled === this.keepDebugUtterance) return
    this.keepDebugUtterance = enabled; this.debugEpoch += 1
    if (!enabled) this.update({ debugCapture: undefined })
  }
  interrupt(): void {
    if (this.snapshot.phase !== 'speaking') return
    this.speech?.abort(); this.output?.flush(); this.resetInput()
    this.update({ phase: this.restingPhase(), outputLevel: 0, spokenSentence: '' })
  }
  mute(muted: boolean): void {
    const hearing = this.snapshot.phase === 'hearing'
    this.resetInput(); this.update({ muted, inputLevel: 0, ...(hearing ? { phase: this.restingPhase() } : {}) })
    if (hearing) this.settle()
  }
  visibility(hidden: boolean): void {
    this.hidden = hidden; this.clearHidden()
    if (!this.lifetime) return
    if (hidden) this.hiddenTimer = setTimeout(() => { this.hangup(CALL_ENDED_HIDDEN) }, 60_000)
    else if (this.capture) void this.recheckAudio(this.lifetime)
  }
  hangup(reason?: string): void {
    this.lifetime?.abort(); this.lifetime = undefined; this.supersede()
    this.transcription?.abort(); this.transcription = this.speech = undefined; this.clearHidden(); this.clearPause()
    this.capture?.close(); this.capture = undefined
    this.output?.flush(); this.output?.close(); this.output = undefined
    this.models?.dispose(); this.models = undefined
    this.inputEpoch += 1; this.frames = []; this.vad.reset(); this.debugEpoch += 1
    this.update({ phase: 'idle', muted: false, inputLevel: 0, outputLevel: 0, spokenSentence: '', debugCapture: undefined, endReason: reason, ...(reason ? { notice: '' } : {}) })
  }
  private fail(error: unknown): void {
    this.hangup(); this.update({ phase: 'error', error: error instanceof Error ? error.message : 'The call could not continue.' })
  }
}
