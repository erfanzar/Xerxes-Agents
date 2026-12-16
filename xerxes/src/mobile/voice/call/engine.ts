// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { prepareCallSpeech } from '../../../client/callSpeech.js'
import { conversationalOnly, voiceIntent } from '../../../client/voiceIntent.js'
import { tierDownloadBytes, type VoiceModelTier } from '../../../client/voiceModelManifest.js'
import type { CaptureInterruption, LiveCapture, LiveCaptureDeps } from '../liveCapture.js'
import { createDebugCapture, type CallDebugCapture } from './debugCapture.js'
import { PlaybackGuard } from './echo.js'
import { CALL_SAMPLE_RATE, VAD_FRAME_SAMPLES, CallResampler, CallSendError, VadFrames, VadSegmenter, linkAbort, rmsLevel, type CallReply, type VadStep, type VadUtteranceOffsets } from './logic.js'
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
  playStream?(audio: AsyncIterable<CallAudio>, signal: AbortSignal, scheduled: (chunk: CallAudio, delayMs: number) => void): Promise<void>
  flush(): void; close(): void; onLevel?(listener: (level: number) => void): void; prepare?(tier: VoiceModelTier): Promise<string | undefined>; resume?(): Promise<boolean>
}
export interface CallStream {
  transcript(text: string): void
  interrupted(): void
  failed(reason: 'input' | 'output'): void
}

export type CallEngineDeps = {
  readonly capture: LiveCaptureDeps; readonly models: () => CallModels; readonly output: () => CallOutput
  readonly messageId?: () => string
} & ({ readonly stream: CallStream; readonly reply?: never; readonly conversational?: boolean } | {
  readonly stream?: never
  readonly reply: (text: string, signal: AbortSignal, onTimeout: () => void, messageId: string) => Promise<CallReply>
})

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

interface Announcement {
  readonly text: string
  readonly pending?: () => boolean
  readonly retry?: boolean
}

// 30 frames includes a 928 ms pause. Only a dangling clause needs extra time.
const STREAM_PAUSE_FRAMES = 30, REPEAT_WAIT_MS = 12_000
export const STREAM_PAUSE_SECONDS = STREAM_PAUSE_FRAMES * VAD_FRAME_SAMPLES / CALL_SAMPLE_RATE, CONTINUATION_MS = 750
export const STREAM_NOTICES = {
  slow: "Recognition is slow. I'm still recording.",
  restarting: 'Speech recognition is restarting. Keep talking.',
  stopped: 'Speech recognition stopped. Close the orb and press Live voice to restart.',
  repeat: 'I missed that. Pause a second and repeat it.',
  resume: 'I kept the start. Pause a second and repeat the missed part.',
  discarded: 'I discarded the unfinished message. Nothing was sent.',
  microphone: 'The microphone changed. Please repeat your message.',
} as const
export class RecognitionStopped extends Error {
  constructor() { super(STREAM_NOTICES.stopped) }
}
const unfinished = (text: string) => /(?:[,–—…]|\.{3}|\b(?:and|or|but|because|if|when|like|that|the|a|an|to|is|are|was|with|for|of|into|um|uh)[.?!]*)$/iu.test(text)

type Clip = Extract<VadStep, { utterance: Float32Array }>
interface StreamTurn {
  readonly queue: Clip[]
  text: string
  overlap: boolean
  repeat?: { quiet: number; buffered: number }
  waited: boolean
  shortEndpoint?: boolean
  endpointAt?: number
  timer?: ReturnType<typeof setTimeout>
}

function joinTranscript(previous: string, text: string, overlap: boolean): string {
  if (!previous) return text
  if (overlap) {
    // At most a few words can repeat in the 480 ms of shared PCM. Never
    // deduplicate ordinary pauses, where repetition can be intentional.
    const words = text.split(/\s+/u), tail = previous.split(/\s+/u).slice(-3)
    const key = (part: string[]) => part.join(' ').toLowerCase().replace(/[.,!?]/gu, '')
    for (let n = Math.min(tail.length, words.length); n > 0; n--) {
      if (key(tail.slice(-n)) === key(words.slice(0, n))) return [previous, ...words.slice(n)].join(' ')
    }
  }
  return (unfinished(previous) ? previous.replace(/\.$/u, '') : previous) + ' ' + text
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

  private readonly playback?: PlaybackGuard
  private readonly announcements: Announcement[] = []
  private playing: Announcement | undefined
  private prefetch: (() => void) | undefined
  private streamTurn: StreamTurn | undefined

  constructor(private readonly deps: CallEngineDeps) {
    if (deps.stream) {
      this.playback = new PlaybackGuard()
      this.vad = new VadSegmenter(0.096, STREAM_PAUSE_SECONDS, true)
    }
  }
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
      if (this.deps.stream && loaded.tier !== 'standard') throw new Error('Kokoro could not start. Check the local voice models and try again.')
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
      for (const frame of splitter.push(resampler.push(samples))) {
        if (this.playback?.matches(frame)) frame.fill(0)
        this.frames.push(frame)
      }
      if (!this.deps.stream && this.frames.length > 64) this.frames.splice(0, this.frames.length - 64)
      void this.drain(lifetime)
    })
    capture.onInterruption?.(event => this.captureInterrupted(event, capture, lifetime))
  }

  private acceptsAudio(): boolean {
    const p = this.snapshot.phase
    return p === 'listening' || p === 'hearing' || p === 'speaking' || p === 'thinking' || (!!this.deps.stream && p === 'transcribing')
  }
  private busyHearing(): boolean { return this.snapshot.phase === 'hearing' || this.transcription !== undefined }
  private restingPhase(): CallPhase { return this.awaiting && !this.awaiting.signal.aborted ? 'thinking' : 'listening' }
  private resetInput(): void {
    this.inputEpoch += 1; this.frames = []; this.vad.reset(); this.models?.resetVad()
    // A microphone reset invalidates the whole pending command, including
    // any recognized prefix that was waiting for the rest of the sentence.
    clearTimeout(this.streamTurn?.timer); this.streamTurn = undefined
    if (this.deps.stream && (this.snapshot.phase === 'hearing' || this.snapshot.phase === 'transcribing')) this.update({ phase: 'listening' })
  }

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
    this.drainAnnouncements()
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
        const score = await withDeadline(lifetime.signal, VAD_RESPONSE_TIMEOUT_MS,
          () => new Error('On-phone VAD stopped responding for 10 seconds. Restart the call.'), signal => models.vad(frame, signal))
        if (epoch !== this.inputEpoch || lifetime.signal.aborted || !this.acceptsAudio() || this.snapshot.muted) continue
        // Keep feeding silence so Silero's recurrent state advances, but
        // never let its hangover turn rejected playback into a barge-in.
        const probability = this.playback && !frame.some(sample => sample !== 0) ? 0 : score
        const turn = this.streamTurn, repeat = turn?.repeat
        if (repeat && (repeat.buffered > 0 || repeat.quiet < STREAM_PAUSE_FRAMES)) {
          // A normal mid-sentence pause does not turn the tail of a broken
          // command into a fresh repeat. Count quiet even in buffered input.
          if (repeat.buffered > 0) repeat.buffered--
          repeat.quiet = probability < 0.35 ? repeat.quiet + 1 : 0
          if (!repeat.buffered && repeat.quiet >= STREAM_PAUSE_FRAMES && !turn?.timer) {
            this.streamTurn = undefined
            this.drainAnnouncements()
          }
          continue
        }
        const step = this.vad.push(frame, probability, this.snapshot.phase === 'speaking',
          turn?.shortEndpoint === true && !turn.queue.length && !turn.repeat)
        if (step.hearing && turn?.repeat) {
          clearTimeout(turn.timer); delete turn.timer; delete turn.repeat
        }
        // A softer utterance can pass VAD without meeting the fast barge-in
        // threshold. Its first completed clip still belongs to the owner.
        if ((step.bargeIn || (this.deps.stream && step.utterance)) && this.snapshot.phase === 'speaking') {
          this.stopPlayback(true); this.deps.stream?.interrupted()
          this.update({ phase: 'hearing', outputLevel: 0, spokenSentence: '' })
        }
        else if (step.hearing && (this.snapshot.phase === 'listening' || this.snapshot.phase === 'thinking' || this.snapshot.phase === 'transcribing')) this.update({ phase: 'hearing' })
        if (step.utterance) {
          if (this.deps.stream) {
            this.enqueueClip(step, models, lifetime)
          } else {
            this.resetInput()
            if (this.snapshot.phase !== 'speaking') void this.respond(step.utterance, step.offsets, lifetime)
          }
        }
      }
    } catch (error) { if (!lifetime.signal.aborted) this.fail(error) }
    finally {
      this.processing = false
      if (this.frames.length > 0 && this.lifetime && this.lifetime !== lifetime) void this.drain(this.lifetime)
      else this.finishStreamTurn()
    }
  }

  private enqueueClip(clip: Clip, models: CallModels, lifetime: AbortController): void {
    const turn = this.streamTurn ??= { queue: [], text: '', overlap: false, waited: false }
    clearTimeout(turn.timer); delete turn.timer
    turn.waited = false
    if (!clip.truncated) {
      turn.endpointAt = performance.now()
      this.update({ phase: 'transcribing' })
    }
    // A cut in the final pause can leave nothing but silence and shared PCM.
    if (clip.offsets.endSample <= clip.offsets.preRollSamples) return
    turn.queue.push(clip)
    if (turn.queue.length === 1) void this.recognizeStream(turn, models, lifetime)
  }

  // The VAD worker keeps running independently. Leave the in-flight clip at
  // the head so a second endpoint can neither supersede nor overtake it.
  private async recognizeStream(turn: StreamTurn, models: CallModels, lifetime: AbortController): Promise<void> {
    while (turn.queue.length) {
      const clip = turn.queue[0]!
      let text = ''
      for (let attempt = 0; attempt < 2 && !text; attempt++) {
        const slow = setTimeout(() => {
          if (this.streamTurn === turn) this.inputNotice(STREAM_NOTICES.slow)
        }, 5000)
        try {
          // The worker can transfer its input buffer on a WASM restart.
          // Retain the original until the retry has succeeded.
          text = (await withDeadline(lifetime.signal, TRANSCRIBE_DEADLINE_MS, () => new CallStepError(CALL_TRANSCRIBE_STALLED),
            signal => models.transcribe(clip.utterance.slice(), signal, {
              restarting: () => {
                clearTimeout(slow)
                if (!signal.aborted && this.streamTurn === turn) this.inputNotice(STREAM_NOTICES.restarting)
              },
              progress: progress => { if (!signal.aborted && this.streamTurn === turn) this.update({ progress }) },
            })))?.trim() ?? ''
        } catch (error) {
          if (this.streamTurn !== turn) return
          // A missed word or recoverable step can be repeated. A broken
          // worker that also failed its retry cannot hear that repeat.
          if (error instanceof RecognitionStopped || (attempt > 0 && !(error instanceof CallStepError))) {
            clearTimeout(slow)
            await this.stopRecognition(lifetime)
            return
          }
        } finally { clearTimeout(slow) }
        if (this.streamTurn !== turn) return
      }
      if (!text) { this.requestRepeat(turn); return }
      turn.text = joinTranscript(turn.text, text, turn.overlap)
      if (this.deps.stream && this.deps.conversational) {
        // A question mark alone is not enough: “Can you run the tests?”
        // is a request that may have more constraints after a pause.
        turn.shortEndpoint = conversationalOnly(turn.text) || /^(stop|cancel)[.!]?$/iu.test(turn.text) ||
          (/^(?:what|when|where|why|who|how)\b[^.!?]+\?$/iu.test(turn.text) && !unfinished(turn.text) && voiceIntent(turn.text) === 'question')
      }
      turn.overlap = !!clip.overlapsNext
      turn.queue.shift()
    }
    this.finishStreamTurn()
  }

  private async stopRecognition(lifetime: AbortController): Promise<void> {
    // Drop unfinished input and release the microphone before playing the
    // last cached notice. Keep output alive only until playback completes.
    const capture = this.capture
    this.capture = undefined; capture?.close(); this.clearPause()
    this.stopPlayback(); this.resetInput()
    this.update({ muted: true, inputLevel: 0 })
    try { await this.say(STREAM_NOTICES.stopped, lifetime, true) }
    catch {
      if (!lifetime.signal.aborted) this.fail(new RecognitionStopped())
      return
    }
    if (!lifetime.signal.aborted) this.hangup(STREAM_NOTICES.stopped)
  }

  private requestRepeat(turn: StreamTurn): void {
    // Nothing captured before the warning may fill the gap, including the
    // frame awaiting VAD. Keep the mic and detector running for the repeat.
    const quiet = this.vad.hasSpeech ? this.vad.quietFrames : STREAM_PAUSE_FRAMES
    const repeat = turn.repeat = { quiet, buffered: this.frames.length + Number(this.processing) }
    turn.queue.length = 0; turn.overlap = false
    this.vad.reset()
    this.update({ phase: 'listening' })
    turn.timer = setTimeout(() => {
      if (this.streamTurn !== turn) return
      delete turn.timer
      const hadPrefix = !!turn.text
      turn.text = ''
      if (!repeat.buffered && repeat.quiet >= STREAM_PAUSE_FRAMES) this.streamTurn = undefined
      if (hadPrefix) this.inputNotice(STREAM_NOTICES.discarded)
      else this.drainAnnouncements()
    }, REPEAT_WAIT_MS)
    this.deps.stream?.failed('input')
    this.inputNotice(turn.text ? STREAM_NOTICES.resume : STREAM_NOTICES.repeat)
  }

  private finishStreamTurn(): void {
    const turn = this.streamTurn, stream = this.deps.stream
    if (!stream || !turn || turn.queue.length || this.processing || this.vad.hasSpeech || turn.timer !== undefined || turn.repeat) return
    if (!turn.waited && unfinished(turn.text)) {
      turn.waited = true
      // Recognition and the continuation grace period overlap. A slow
      // recognizer must not start a second silence clock after it returns.
      const elapsed = this.deps.conversational && turn.endpointAt !== undefined ? performance.now() - turn.endpointAt : 0
      if (elapsed < CONTINUATION_MS) {
        turn.timer = setTimeout(() => { delete turn.timer; this.finishStreamTurn() }, CONTINUATION_MS - elapsed)
        return
      }
    }
    this.streamTurn = undefined
    this.update({ phase: 'listening' })
    if (turn.text) stream.transcript(turn.text)
    this.drainAnnouncements()
  }

  /** Append to current playback or wait for the person to finish speaking. */
  announce(text: string, pending?: () => boolean): void {
    if (!this.deps.stream || !this.lifetime || !text.trim()) return
    // A repeated notice uses the same validity callback. Check both queued
    // (including synthesis) and playing audio, never a wall-clock cooldown.
    const sameNotice = (item: Announcement) => item.pending && item.text === text && (!pending || item.pending === pending)
    if ((this.playing && sameNotice(this.playing)) || this.announcements.some(sameNotice)) return
    // Keep an approval as one utterance so interruption can retry it once.
    if (pending) this.announcements.push({ text, pending, retry: true })
    else for (const sentence of prepareCallSpeech(text, text.length, 240, FIRST_SPEECH_CHARS)) this.announcements.push({ text: sentence })
    this.prefetch?.()
    this.drainAnnouncements()
  }

  private drainAnnouncements(): void {
    const lifetime = this.lifetime
    if (!lifetime || (this.speech && !this.speech.signal.aborted) || this.streamTurn || this.snapshot.phase !== 'listening' || !this.announcements.length) return
    void this.say('', lifetime).catch(() => {
      if (!lifetime.signal.aborted) this.deps.stream?.failed('output')
    })
  }

  // An input warning has its own single sentence, but uses the normal
  // scheduled PCM and echo guard. Leave VAD in its current listening phase.
  private inputNotice(text: string): void {
    const lifetime = this.lifetime
    if (!lifetime || !this.deps.stream) return
    if (this.speech) this.stopPlayback(true)
    if (this.snapshot.phase === 'speaking') this.update({ phase: 'listening' })
    void this.say(text, lifetime, true).catch(() => {
      if (!lifetime.signal.aborted) this.deps.stream?.failed('output')
    })
  }

  private stopPlayback(interrupted = false): void {
    if (!interrupted) this.announcements.length = 0
    else if (this.playing?.retry && this.playing.pending?.()) {
      this.announcements.unshift({ ...this.playing, retry: false })
    }
    this.playing = undefined; this.prefetch = undefined; this.playback?.stop()
    this.speech?.abort(); this.output?.flush()
  }

  private async say(text: string, turn: AbortController, notice = false): Promise<void> {
    const { models, output } = this
    if (!models || !output || turn.signal.aborted) return
    if (this.snapshot.textOnly === true) { this.resetInput(); this.update({ spokenSentence: text, phase: this.restingPhase() }); return }
    const sentences: Announcement[] = notice ? [{ text }] : this.deps.stream ? this.announcements
      : prepareCallSpeech(text, 4000, 240, FIRST_SPEECH_CHARS).map(text => ({ text }))
    if (sentences.length === 0) { this.resetInput(); this.update({ phase: this.restingPhase() }); return }
    this.speech?.abort()
    const speech = new AbortController(), unlink = linkAbort(turn.signal, speech)
    this.speech = speech
    if (!this.deps.stream) this.resetInput()
    if (!notice) this.update({ phase: 'speaking', spokenSentence: '' })
    try {
      if (this.snapshot.tier === 'light') {
        for (const { text: s } of sentences) {
          if (speech.signal.aborted) break
          this.update({ spokenSentence: s })
          await withDeadline(speech.signal, Math.max(SPEAK_MIN_MS, s.length * SPEAK_MS_PER_CHAR), () => new CallStepError(CALL_AUDIO_STALLED), sig => output.speak(s, sig), () => output.flush())
        }
      } else if (models.streamSpeech && output.playStream) {
        while (sentences.length && !speech.signal.aborted) {
          const item = sentences[0]!
          if (item.pending && !item.pending()) { sentences.shift(); continue }
          let started = false
          await withDeadline(speech.signal, SYNTH_DEADLINE_MS, () => new CallStepError(CALL_SYNTH_STALLED), async signal => {
            const audio = models.streamSpeech!(item.text, signal)
            async function* validFrames() {
              for await (const frame of audio) {
                if (signal.aborted || (!started && item.pending && !item.pending())) break
                yield frame
              }
            }
            await output.playStream!(validFrames(), signal, (frame, delay) => {
              if (signal.aborted) return
              if (started) { this.playback?.append(frame, delay); return }
              started = true
              sentences.shift()
              this.playing = item
              this.playback?.start(frame, delay)
              this.update({ spokenSentence: item.text })
            })
          })
          if (speech.signal.aborted) break
          if (!started) sentences.shift()
          this.playing = undefined
          this.update({ spokenSentence: '', outputLevel: 0 })
        }
      } else {
        const synth = (s: string): Promise<CallAudio> => {
          const p = withDeadline(speech.signal, SYNTH_DEADLINE_MS, () => new CallStepError(CALL_SYNTH_STALLED), sig => models.synthesize(s, sig))
          p.catch(() => undefined); return p
        }
        let next: Promise<CallAudio> | undefined
        const prefetch = () => {
          if (!next && !speech.signal.aborted && sentences[0]) next = synth(sentences[0].text)
        }
        if (this.deps.stream && !notice) this.prefetch = prefetch
        while (sentences.length && !speech.signal.aborted) {
          const item = sentences[0]!
          if (item.pending && !item.pending()) { sentences.shift(); next = undefined; continue }
          const audio: CallAudio = await (next ??= synth(item.text))
          if (speech.signal.aborted) break
          sentences.shift(); next = undefined
          if (item.pending && !item.pending()) continue
          this.playing = item
          prefetch()
          this.playback?.start(audio)
          this.update({ spokenSentence: item.text })
          const ms = (audio.sampleRate > 0 ? audio.samples.length / audio.sampleRate : 0) * 1000 + PLAYBACK_GRACE_MS
          await withDeadline(speech.signal, ms, () => new CallStepError(CALL_AUDIO_STALLED), sig => output.play(audio, sig), () => output.flush())
          this.playing = undefined
        }
      }
    } catch (error) {
      if (!speech.signal.aborted) { this.announcements.length = 0; throw error }
    }
    finally {
      unlink()
      if (this.speech === speech) {
        this.speech = undefined; this.prefetch = undefined; this.playing = undefined
        if (!turn.signal.aborted && !speech.signal.aborted) {
          if (!this.deps.stream) this.resetInput()
          this.update(notice ? { spokenSentence: '', outputLevel: 0 } : { phase: this.restingPhase(), outputLevel: 0 })
          this.drainAnnouncements()
        }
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
    this.resend = undefined; this.stopPlayback()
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
    if (!lifetime || lifetime.signal.aborted || !this.deps.reply) return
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
      if (this.deps.stream) this.resetMicrophone()
      this.update({ notice: CALL_AUDIO_PAUSED })
      if (this.pauseTimer === undefined && !this.hidden) this.pauseTimer = setTimeout(() => { this.pauseTimer = undefined; void this.audioLost(lifetime) }, AUDIO_PAUSE_LIMIT_MS)
      return
    }
    this.clearPause(); this.resetMicrophone()
    if (this.snapshot.notice === CALL_AUDIO_PAUSED) this.update({ notice: '' })
  }

  private resetMicrophone(): void {
    const lost = this.deps.stream && (this.vad.hasSpeech || this.streamTurn?.text || this.streamTurn?.queue.length ||
      this.frames.some(frame => frame.some(sample => sample !== 0)))
    this.resetInput()
    if (lost) {
      this.deps.stream?.failed('input')
      this.inputNotice(STREAM_NOTICES.microphone)
    }
  }

  private async audioLost(lifetime: AbortController): Promise<void> {
    if (this.reopening || lifetime.signal.aborted) return
    this.clearPause()
    const now = Date.now()
    this.reopens = this.reopens.filter(at => at > now - 60_000)
    if (this.reopens.length >= AUDIO_REOPEN_LIMIT) { this.hangup(CALL_AUDIO_LOST); return }
    this.reopens.push(now); this.reopening = true
    const prev = this.capture; this.capture = undefined; prev?.close()
    this.resetMicrophone(); this.update({ notice: CALL_AUDIO_RESTORING })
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
    if (this.snapshot.phase !== 'speaking') {
      // Barge-in keeps later sentences. An explicit stop can arrive after
      // recognition has returned to listening and must discard those too.
      if (this.deps.stream) this.stopPlayback()
      return
    }
    this.stopPlayback(); this.resetInput()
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
    clearTimeout(this.streamTurn?.timer); this.streamTurn = undefined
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
