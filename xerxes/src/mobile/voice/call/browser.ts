// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { HubController } from '../../../client/hubController.js'
import type { HubStore } from '../../../client/hubStore.js'
import type { VoiceControl } from '../../../client/voiceControl.js'
import { tierDownloadBytes } from '../../../client/voiceModelManifest.js'
import type { HubTranscriber } from '../hubTranscriber.js'
import { browserLiveCaptureDeps } from '../liveCapture.js'
import { CALL_SYNTH_STALLED, CallEngine, type CallOutput } from './engine.js'
import { fetchCallModelsStatus, linkAbort, rmsLevel, waitForCallReply } from './logic.js'
import { cachedTierBytes } from './phoneCache.js'
import { CallStepError, type CallAudio, type CallModels, type CallProgress, type CallWorkerRequest, type CallWorkerResponse } from './protocol.js'
import { VoiceCallService } from './service.js'

export const CALL_WORKER_URL = '/voice-call-worker.js', CALL_VAD_WORKER_URL = '/voice-vad-worker.js'
export const VOICE_STALL_LIMIT = 3, VOICE_RESTART_TIMEOUT_MS = 30_000
export const SYNTHESIZE_JOB_TIMEOUT_MS = 45_000, AUDIO_RESUME_WAIT_MS = 1500
export const VOICE_RESTART_FAILED = 'Xerxes’s voice stopped and could not restart. Start a new call to try again.'
export const LIGHT_NO_SYNTH = 'Light mode needs an installed English voice. This browser has no speech synthesis.'
export const LIGHT_NO_VOICE = 'Light mode needs a local English voice installed in your phone’s speech settings. Network voices are not used.'
export const CALL_AUDIO_BLOCKED = 'The phone paused call audio, so that reply was not spoken. It is in the thread.'

type WithoutId<T> = T extends { readonly id: number } ? Omit<T, 'id'> : never
type WorkerJob = WithoutId<Exclude<CallWorkerRequest, { readonly type: 'cancel' }>>

export class CallWorkerTimeout extends Error {
  constructor(readonly job: string) { super(`The on-phone ${job} job did not finish in time.`); this.name = 'CallWorkerTimeout' }
}

function callWorkerClient(url: string) {
  const worker = new Worker(url, { type: 'module', name: url === CALL_VAD_WORKER_URL ? 'xerxes-call-vad' : 'xerxes-call-speech' })
  let id = 0, disposed = false, terminated = false, disposeId: number | undefined, failure: Error | undefined, terminateTimer: ReturnType<typeof setTimeout> | undefined
  const pending = new Map<number, { resolve: (r: CallWorkerResponse) => void; reject: (e: Error) => void; progress?: (v: CallProgress) => void }>()
  const rejectPending = (err: Error): void => { for (const c of pending.values()) c.reject(err); pending.clear() }
  const terminate = (): void => {
    if (terminated) return
    terminated = disposed = true
    if (terminateTimer !== undefined) clearTimeout(terminateTimer)
    rejectPending(new Error('Call ended.')); worker.onmessage = worker.onerror = null; worker.terminate()
  }
  worker.onmessage = (event: MessageEvent<CallWorkerResponse>) => {
    const res = event.data
    if (disposed) { if (res.id === disposeId && res.type === 'done') terminate(); return }
    const call = pending.get(res.id)
    if (!call) return
    if (res.type === 'progress') { call.progress?.(res.progress); return }
    pending.delete(res.id)
    if (res.type === 'error') call.reject(new Error(res.message)); else call.resolve(res)
  }
  worker.onerror = event => {
    event.preventDefault()
    const detail = [event.message, event.filename].filter(p => typeof p === 'string' && p !== '').join(' · ')
    failure = new Error(`The on-phone voice worker stopped${detail ? ` (${detail})` : ''}. Reload the app; if it keeps happening, update the Hub.`)
    rejectPending(failure)
  }
  function request(job: WorkerJob, signal?: AbortSignal, progress?: (v: CallProgress) => void, timeoutMs?: number): Promise<CallWorkerResponse> {
    const msg: CallWorkerRequest = { ...job, id: ++id }
    return new Promise((resolve, reject) => {
      if (disposed || signal?.aborted || failure) { reject(failure ?? new Error('Call cancelled.')); return }
      let timer: ReturnType<typeof setTimeout> | undefined
      const cancel = (): void => { pending.delete(msg.id); try { worker.postMessage({ type: 'cancel', id: msg.id } satisfies CallWorkerRequest) } catch { /* gone */ } }
      const clean = (): void => { signal?.removeEventListener('abort', abort); if (timer !== undefined) clearTimeout(timer); timer = undefined }
      const abort = (): void => { cancel(); clean(); reject(new Error('Call cancelled.')) }
      pending.set(msg.id, { resolve: r => { clean(); resolve(r) }, reject: e => { clean(); reject(e) }, ...(progress ? { progress } : {}) })
      signal?.addEventListener('abort', abort, { once: true })
      if (timeoutMs !== undefined) timer = setTimeout(() => { cancel(); clean(); reject(new CallWorkerTimeout(job.type)) }, timeoutMs)
      try { worker.postMessage(msg, 'samples' in msg ? [msg.samples.buffer] : []) }
      catch { pending.delete(msg.id); clean(); reject(new Error('Could not send audio to the on-phone worker.')) }
    })
  }
  return {
    request, terminate,
    dispose() {
      if (disposed) return
      disposed = true; rejectPending(new Error('Call ended.')); disposeId = ++id
      worker.postMessage({ id: disposeId, type: 'dispose' } satisfies CallWorkerRequest)
      terminateTimer = setTimeout(terminate, 2000)
    },
  }
}

/** Turns one recording into text outside this page: on the Hub's Mac for the phone, in the app itself for Desktop. */
export type CallRecognizer = Pick<HubTranscriber, 'transcribe'> & Partial<Pick<HubTranscriber, 'check'>>

/**
 * The pause detector and, unless the host speaks replies itself, Kokoro. Recognition always goes to `recognizer`;
 * nothing here can stand in for it, so its failures reach the person.
 */
export function browserCallModels(recognizer: CallRecognizer, base?: string, hostVoice = false): CallModels {
  const url = (path: string) => base ? new URL(path.slice(1), base).href : path
  const vad = callWorkerClient(url(CALL_VAD_WORKER_URL)), lifetime = new AbortController()
  let voice: ReturnType<typeof callWorkerClient> | undefined, disposed = false, restarting = false, stalls = 0
  const checkActive = (signal: AbortSignal): void => { if (disposed || signal.aborted) throw new Error('Call cancelled.') }
  const loadVoice = async (signal: AbortSignal, progress?: (value: CallProgress) => void) => {
    checkActive(signal)
    voice = callWorkerClient(url(CALL_WORKER_URL))
    const loaded = await voice.request({ type: 'load', tier: 'standard' }, signal, progress)
    if (loaded.type !== 'loaded') throw new Error('Invalid model load response.')
    return loaded
  }

  const stopVoice = (): void => { voice?.terminate(); voice = undefined }

  // A stuck voice is replaced, so the next reply can still be spoken.
  const restartVoice = async (): Promise<void> => {
    checkActive(lifetime.signal)
    stopVoice()
    if (++stalls >= VOICE_STALL_LIMIT) throw new Error(VOICE_RESTART_FAILED)
    restarting = true
    const restart = new AbortController(), unlink = linkAbort(lifetime.signal, restart)
    const timer = setTimeout(() => restart.abort(), VOICE_RESTART_TIMEOUT_MS)
    let ready = false
    try { ready = (await loadVoice(restart.signal)).tier === 'standard' }
    catch { /* Reported below. */ }
    finally { clearTimeout(timer); unlink(); restarting = false }
    if (ready && !disposed) return
    stopVoice()
    throw new Error(disposed ? 'Call ended.' : VOICE_RESTART_FAILED)
  }

  return {
    async load(tier, progress, signal) {
      await recognizer.check?.(signal)
      const initialized = await vad.request({ type: 'load', tier }, signal, v => progress({ loaded: v.loaded, total: tierDownloadBytes(tier) }))
      if (initialized.type !== 'loaded') throw new Error('Invalid VAD load response.')
      if (hostVoice || tier === 'light') return { tier }
      const loaded = await loadVoice(signal, progress)
      if (loaded.tier === 'light') { voice?.dispose(); voice = undefined }
      return { tier: loaded.tier, ...(loaded.notice ? { notice: loaded.notice } : {}) }
    },
    async vad(samples, signal) {
      const res = await vad.request({ type: 'vad', samples: samples.slice() }, signal)
      if (res.type !== 'probability') throw new Error('Invalid VAD response.')
      return res.probability
    },
    resetVad() { void vad.request({ type: 'reset-vad' }).catch(() => undefined) },
    async transcribe(samples, signal) {
      checkActive(signal)
      const text = await recognizer.transcribe(samples, signal)
      checkActive(signal)
      return text
    },
    async synthesize(text, signal) {
      checkActive(signal)
      if (!voice || restarting) throw new CallStepError(CALL_SYNTH_STALLED)
      let res: CallWorkerResponse
      try { res = await voice.request({ type: 'synthesize', text }, signal, undefined, SYNTHESIZE_JOB_TIMEOUT_MS) } catch (error) {
        if (!(error instanceof CallWorkerTimeout)) throw error
        if (!restarting) await restartVoice()
        throw new CallStepError(CALL_SYNTH_STALLED)
      }
      if (res.type !== 'audio') throw new Error('Invalid speech response.')
      stalls = 0
      return res.audio
    },
    dispose() { if (disposed) return; disposed = true; lifetime.abort(); vad.dispose(); if (restarting) voice?.terminate(); else voice?.dispose() },
  }
}

export function browserCallOutput(context = new AudioContext()): CallOutput {
  const sources = new Map<AudioBufferSourceNode, () => void>(), analyser = context.createAnalyser?.(), levels = new Float32Array(256)
  if (analyser) { analyser.fftSize = 256; analyser.connect(context.destination) }
  let reportLevel: ((level: number) => void) | undefined, meterFrame: number | undefined, endSpeech: (() => void) | undefined
  const synth = typeof speechSynthesis === 'undefined' ? undefined : speechSynthesis
  const stopMeter = (): void => { if (meterFrame !== undefined) cancelAnimationFrame(meterFrame); meterFrame = undefined; reportLevel?.(0) }
  const startMeter = (): void => {
    if (!analyser || !reportLevel || meterFrame !== undefined || typeof requestAnimationFrame === 'undefined') return
    const tick = (): void => { if (sources.size === 0) { stopMeter(); return } analyser.getFloatTimeDomainData(levels); reportLevel?.(rmsLevel(levels)); meterFrame = requestAnimationFrame(tick) }
    meterFrame = requestAnimationFrame(tick)
  }
  const flush = (): void => { for (const [s, finish] of sources) { try { s.stop() } catch { /* ended */ } finish() } sources.clear(); stopMeter(); synth?.cancel(); endSpeech?.() }
  const localVoice = (): SpeechSynthesisVoice | undefined => synth?.getVoices().find(v => v.localService && /^en(?:-|$)/iu.test(v.lang))
  const voicesReady = async (signal?: AbortSignal): Promise<void> => {
    if (!synth || synth.getVoices().length > 0) return
    await new Promise<void>(resolve => {
      const done = (): void => { clearTimeout(timer); synth.removeEventListener('voiceschanged', done); signal?.removeEventListener('abort', done); resolve() }
      const timer = setTimeout(done, 1500)
      synth.addEventListener('voiceschanged', done, { once: true }); signal?.addEventListener('abort', done, { once: true })
    })
  }
  const resumeBounded = async (): Promise<boolean> => {
    if (context.state === 'running') return true
    let timer: ReturnType<typeof setTimeout> | undefined
    await Promise.race([context.resume().catch(() => undefined), new Promise<void>(r => { timer = setTimeout(r, AUDIO_RESUME_WAIT_MS) })])
    if (timer !== undefined) clearTimeout(timer)
    return (context.state as string) === 'running'
  }
  const schedule = (audio: CallAudio, when: number) => {
    const buffer = context.createBuffer(1, audio.samples.length, audio.sampleRate)
    buffer.getChannelData(0).set(audio.samples)
    const source = context.createBufferSource()
    source.buffer = buffer; source.connect(analyser ?? context.destination)
    const ended = new Promise<void>(resolve => {
      const finish = (): void => {
        source.onended = null; source.disconnect(); sources.delete(source)
        if (sources.size === 0) stopMeter()
        resolve()
      }
      source.onended = finish; sources.set(source, finish)
    })
    source.start(when); startMeter()
    return ended
  }
  return {
    async unlock() {
      const resumed = context.resume(), voice = localVoice()
      if (synth && voice) { const s = new SpeechSynthesisUtterance(' '); s.voice = voice; s.volume = 0; synth.speak(s) }
      await resumed
      if (context.state !== 'running') throw new Error('Tap Start again to allow call audio.')
    },
    async prepare(tier) {
      if (tier !== 'light') return undefined
      if (!synth) return LIGHT_NO_SYNTH
      await voicesReady()
      return localVoice() ? undefined : LIGHT_NO_VOICE
    },
    resume: resumeBounded,
    async play(audio, signal) {
      if (signal.aborted) return
      if (!(await resumeBounded())) throw new CallStepError(CALL_AUDIO_BLOCKED)
      if (signal.aborted) return
      signal.addEventListener('abort', flush, { once: true })
      try { await schedule(audio, 0) } finally { signal.removeEventListener('abort', flush) }
    },
    async playStream(audio, signal, scheduled) {
      if (!(await resumeBounded())) throw new CallStepError(CALL_AUDIO_BLOCKED)
      if (signal.aborted) return
      const playing: Promise<void>[] = []
      let next = 0
      signal.addEventListener('abort', flush, { once: true })
      try {
        for await (const frame of audio) {
          if (signal.aborted) return
          const now = context.currentTime, when = Math.max(now, next)
          playing.push(schedule(frame, when))
          scheduled(frame, (when - now) * 1000)
          next = when + frame.samples.length / frame.sampleRate
          // Bound queued audio to half a second and let pipe backpressure
          // pause the helper. Never wait for completion of the first frame.
          if (playing.length >= 6) await playing.shift()
        }
        await Promise.all(playing)
      } catch (error) {
        if (!signal.aborted) flush()
        throw error
      } finally { signal.removeEventListener('abort', flush) }
    },
    async speak(text, signal) {
      if (!synth) throw new CallStepError(LIGHT_NO_SYNTH)
      if (signal.aborted) return
      if (synth.getVoices().length === 0) await voicesReady(signal)
      if (signal.aborted) return
      const voice = localVoice()
      if (!voice) throw new CallStepError(LIGHT_NO_VOICE)
      await new Promise<void>((resolve, reject) => {
        const u = new SpeechSynthesisUtterance(text); u.voice = voice; u.lang = voice.lang
        let ended = false
        const clean = (): boolean => {
          if (ended) return false; ended = true
          signal.removeEventListener('abort', abort); u.onend = u.onerror = null
          if (endSpeech === finish) endSpeech = undefined
          return true
        }
        const finish = (): void => { if (clean()) resolve() }
        const abort = (): void => { synth.cancel(); finish() }
        endSpeech = finish; u.onend = finish
        u.onerror = () => { if (clean()) { if (signal.aborted) resolve(); else reject(new CallStepError('The phone’s built-in voice could not speak. The reply is in the thread.')) } }
        signal.addEventListener('abort', abort, { once: true }); synth.speak(u)
      })
    },
    onLevel(listener) { reportLevel = listener },
    flush,
    close() { flush(); analyser?.disconnect(); reportLevel = undefined; void context.close().catch(() => undefined) },
  }
}

export function browserCallEngine(controller: HubController, store: HubStore, speech: HubTranscriber): CallEngine {
  const capture = browserLiveCaptureDeps()
  if (!capture || typeof Worker === 'undefined') throw new Error('Call mode needs a secure HTTPS page, microphone access, AudioWorklet and Web Workers. This browser does not offer them.')
  return new CallEngine({
    capture, models: () => browserCallModels(speech), output: browserCallOutput,
    reply(text, signal, onTimeout, messageId) {
      const threadId = store.getSnapshot().supervisor.threadId
      return waitForCallReply({
        messageId, ...(threadId ? { threadId } : {}), signal, onTimeout, subscribe: store.subscribe,
        messages: () => store.getSnapshot().supervisor.messages, working: () => store.getSnapshot().supervisor.working,
        send: async () => { const ok = await controller.supervisorSend(text, 'voice', messageId); if (!ok && store.getSnapshot().connection.state !== 'live') throw new Error('The Hub is not connected.'); return ok },
      })
    },
  })
}

const readPref = (key: string, expected: string): boolean => { try { return localStorage.getItem(key) === expected } catch { return false } }
const writePref = (key: string, value: string): void => { try { localStorage.setItem(key, value) } catch { /* optional */ } }

export function browserVoiceCallService(controller: HubController, store: HubStore, speech: HubTranscriber, voice?: VoiceControl): VoiceCallService {
  const memory = typeof navigator === 'undefined' ? undefined : (navigator as Navigator & { deviceMemory?: number }).deviceMemory
  return new VoiceCallService({
    engine: () => browserCallEngine(controller, store, speech),
    modelsStatus: async signal => { await speech.check(signal); return fetchCallModelsStatus(fetch, signal) },
    canStart: () => { const s = store.getSnapshot(); return s.connection.state === 'live' && s.supervisor.phase === 'ready' && s.supervisorConfig.status !== 'unconfigured' },
    beforeStart: () => { voice?.cancel(); voice?.release?.(); voice?.live?.stop(); voice?.interrupt?.(); void voice?.armReply?.(false) },
    ...(memory === undefined ? {} : { deviceMemory: memory }),
    noticeSeen: () => readPref('xerxes-call-download-notice', 'seen'), rememberNotice: () => writePref('xerxes-call-download-notice', 'seen'),
    debugEnabled: () => readPref('xerxes-call-debug-utterance', 'true'), rememberDebugEnabled: enabled => writePref('xerxes-call-debug-utterance', String(enabled)),
    phoneCache: tier => cachedTierBytes(tier, typeof location === 'undefined' ? '' : location.origin, typeof caches === 'undefined' ? undefined : caches),
    ...(typeof navigator !== 'undefined' && typeof navigator.storage?.persist === 'function' ? { persistStorage: () => navigator.storage.persist() } : {}),
  })
}
