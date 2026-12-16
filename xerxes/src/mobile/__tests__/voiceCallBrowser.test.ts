// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, it, vi } from 'vitest'

import { createHubStore } from '../../client/hubStore.js'
import { browserCallModels, browserCallOutput, browserVoiceCallService, SPEECH_RESTART_TIMEOUT_MS } from '../voice/call/browser.js'
import { STREAM_NOTICES } from '../voice/call/engine.js'
import { browserLiveCaptureDeps } from '../voice/liveCapture.js'
import { liveState, stubController } from './helpers.js'
import { drainMicrotasks, FakeCallWorker, loadFakeCallModels } from './support/mobileHarness.js'

const flushJobs = () => drainMicrotasks(8), sig = () => new AbortController().signal
afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); FakeCallWorker.instances = [] })
const initModel = () => { vi.useFakeTimers(); vi.stubGlobal('Worker', FakeCallWorker); return browserCallModels() }
const disposeAll = async (model: ReturnType<typeof browserCallModels>) => { model.dispose(); await vi.advanceTimersByTimeAsync(2000) }
const allTerminated = () => { for (const w of FakeCallWorker.instances) expect(w.terminate).toHaveBeenCalledOnce() }

async function loadedSpeechFixture() {
  vi.useFakeTimers(); vi.setSystemTime(0)
  const { model, vad, speech } = await loadFakeCallModels('standard')
  return { model, original: speech, vad }
}

async function restartSpeech(
  model: ReturnType<typeof browserCallModels>, w: FakeCallWorker, signal = sig(),
  opts?: Parameters<ReturnType<typeof browserCallModels>['transcribe']>[2],
) {
  const pending = model.transcribe(new Float32Array(64_000), signal, opts)
  w.reply({ id: w.lastId(), type: 'restart-speech' }); await flushJobs()
  return { pending, fresh: FakeCallWorker.current }
}

async function recoverDroppedClip(model: ReturnType<typeof browserCallModels>): Promise<FakeCallWorker> {
  const { pending, fresh } = await restartSpeech(model, FakeCallWorker.current)
  fresh.reply({ id: fresh.lastId(), type: 'loaded', tier: 'standard' })
  await expect(pending).resolves.toBeNull(); return fresh
}

const stubCapture = (getUserMedia: unknown, AudioCtx: unknown) => {
  vi.stubGlobal('navigator', { mediaDevices: { getUserMedia } })
  vi.stubGlobal('AudioContext', AudioCtx); vi.stubGlobal('AudioWorkletNode', class {})
}

describe('call worker browser adapter', () => {
  it('loads only on demand, transfers audio, aborts pending synthesis and disposes before terminating', async () => {
    const model = initModel(), worker = FakeCallWorker.current, vadWorker = FakeCallWorker.instances[0]!
    expect([vadWorker.url, worker.url, worker.options?.type, worker.messages.length]).toEqual(['/voice-vad-worker.js', '/voice-call-worker.js', 'module', 0])
    const abort = new AbortController(), progress = vi.fn(), loading = model.load('standard', progress, abort.signal)
    vadWorker.reply({ id: vadWorker.lastId(), type: 'loaded', tier: 'standard' }); await drainMicrotasks(2)
    const loadId = worker.lastId()
    worker.reply({ id: loadId, type: 'progress', progress: { loaded: 100, total: 200 } }); worker.reply({ id: loadId, type: 'loaded', tier: 'standard' })
    await expect(loading).resolves.toEqual({ tier: 'standard' }); expect(progress).toHaveBeenCalledWith({ loaded: 100, total: 200 })
    const frame = new Float32Array(512), prob = model.vad(frame, abort.signal), vad = vadWorker.messages.at(-1)!
    expect(vadWorker.transfers.at(-1)).toHaveLength(1); expect('samples' in vad && vad.samples).not.toBe(frame)
    vadWorker.reply({ id: vad.id, type: 'probability', probability: 0.8 }); await expect(prob).resolves.toBe(0.8)
    const synthP = model.synthesize('Hi.', abort.signal), synth = worker.messages.at(-1)!
    abort.abort(); await expect(synthP).rejects.toThrow('cancelled')
    expect(worker.messages.at(-1)).toEqual({ type: 'cancel', id: synth.id })
    worker.reply({ id: synth.id, type: 'audio', audio: { samples: frame, sampleRate: 24_000 } })
    model.resetVad(); const reset = vadWorker.messages.at(-1)!
    model.dispose(); const vadDispose = vadWorker.messages.at(-1)!, dispose = worker.messages.at(-1)!
    expect(dispose.type).toBe('dispose'); expect(worker.terminate).not.toHaveBeenCalled()
    vadWorker.reply({ id: reset.id, type: 'done' }); expect(worker.terminate).not.toHaveBeenCalled(); expect(vadWorker.terminate).not.toHaveBeenCalled()
    worker.reply({ id: dispose.id, type: 'done' }); vadWorker.reply({ id: vadDispose.id, type: 'done' })
    expect(worker.terminate).toHaveBeenCalledOnce(); expect(vadWorker.terminate).toHaveBeenCalledOnce(); expect(vi.getTimerCount()).toBe(0)
  })
  it('forcibly frees a worker whose model initialization never acknowledges disposal', async () => {
    const model = initModel(), assertion = expect(model.load('light', () => undefined, sig())).rejects.toThrow('ended')
    await disposeAll(model); await assertion; expect(FakeCallWorker.current.terminate).toHaveBeenCalledOnce()
  })
  it('recovers failed GPU model loading in a fresh WASM worker without reloading VAD', async () => {
    const model = initModel(), vad = FakeCallWorker.instances[0]!, first = FakeCallWorker.current, loading = model.load('light', () => undefined, sig())
    vad.reply({ id: vad.lastId(), type: 'loaded', tier: 'light' }); await drainMicrotasks(2)
    first.reply({ id: first.lastId(), type: 'retry-wasm' }); await drainMicrotasks(2)
    const fb = FakeCallWorker.current
    expect(fb.messages.at(-1)).toMatchObject({ type: 'load', forceWasm: true })
    fb.reply({ id: fb.lastId(), type: 'loaded', tier: 'light' })
    await expect(loading).resolves.toMatchObject({ tier: 'light' }); expect(vad.messages.filter(m => m.type === 'load')).toHaveLength(1); await disposeAll(model)
  })
  it.each([false, true])('retries GPU transcription in a fresh WASM worker exactly once (retry failure: %s)', async retryFailure => {
    const model = initModel(), first = FakeCallWorker.current, samples = new Float32Array(512), tx = model.transcribe(samples, sig())
    const assertion = retryFailure ? expect(tx).rejects.toThrow('WASM retry') : expect(tx).resolves.toBe('Recovered.')
    const req = first.messages.at(-1)!; expect('samples' in req && req.samples).not.toBe(samples)
    first.reply({ id: req.id, type: 'retry-wasm' }); await drainMicrotasks(2)
    const fb = FakeCallWorker.current; expect(fb).not.toBe(first); expect(fb.messages.at(-1)).toMatchObject({ type: 'load', forceWasm: true })
    fb.reply({ id: fb.lastId(), type: 'loaded', tier: 'standard' }); await drainMicrotasks(2)
    const retry = fb.messages.at(-1)!; expect(retry.type).toBe('transcribe'); expect('samples' in retry && retry.samples).toBe(samples)
    fb.reply(retryFailure ? { id: retry.id, type: 'retry-wasm' } : { id: retry.id, type: 'transcript', text: 'Recovered.' })
    await assertion; expect(FakeCallWorker.instances).toHaveLength(3); await disposeAll(model); allTerminated()
  })
  it('makes worker startup failures observable to the caller', async () => {
    const model = initModel(), loading = model.load('light', () => undefined, sig())
    FakeCallWorker.instances[0]!.onerror?.({ preventDefault() {} } as ErrorEvent)
    await expect(loading).rejects.toThrow('worker stopped'); await disposeAll(model)
  })
})

describe('poisoned WASM speech-runtime recovery', () => {
  async function desktopRecognizer() {
    vi.useFakeTimers(); vi.stubGlobal('Worker', FakeCallWorker)
    const model = browserCallModels('file:///desktop/index.html', true)
    const loading = model.load('standard', () => undefined, sig())
    for (const w of FakeCallWorker.instances) {
      w.reply({ id: w.lastId(), type: 'loaded', tier: 'standard' }); await flushJobs()
    }
    await loading
    return model
  }

  it('desktop recreates a terminated recognizer after a failed reload and transcribes the retry', async () => {
    const model = await desktopRecognizer()
    const { pending, fresh } = await restartSpeech(model, FakeCallWorker.current)
    fresh.reply({ id: fresh.lastId(), type: 'error', message: 'Load failed' })
    await expect(pending).rejects.toThrow()
    const retry = model.transcribe(new Float32Array(512), sig())
    retry.catch(() => undefined)
    await flushJobs()
    const replacement = FakeCallWorker.current
    expect(replacement).not.toBe(fresh)
    expect(replacement.messages[0]).toMatchObject({ type: 'load', recognitionOnly: true, forceWasm: true })
    replacement.reply({ id: replacement.lastId(), type: 'loaded', tier: 'standard' }); await flushJobs()
    expect(replacement.messages.at(-1)?.type).toBe('transcribe')
    replacement.reply({ id: replacement.lastId(), type: 'transcript', text: 'Recovered.' })
    await expect(retry).resolves.toBe('Recovered.')
    await disposeAll(model); allTerminated()
  })

  it.each([0, 31_000])('desktop gives the third restart a fresh worker and stops on persistent faults (%i ms apart)', async delay => {
    const model = await desktopRecognizer()
    for (let i = 0; i < 3; i++) {
      await recoverDroppedClip(model)
      await vi.advanceTimersByTimeAsync(delay)
    }
    const { pending } = await restartSpeech(model, FakeCallWorker.current)
    await expect(pending).rejects.toThrow(/recognition stopped/i)
    expect(FakeCallWorker.instances).toHaveLength(5)
    await disposeAll(model); allTerminated()
  })

  it('desktop replaces a worker that rejects transcription and clears the consecutive fault count on success', async () => {
    const model = await desktopRecognizer()
    const broken = await recoverDroppedClip(model)
    const pending = model.transcribe(new Float32Array(512), sig())
    broken.reply({ id: broken.lastId(), type: 'error', message: 'Unexpected failure' })
    await expect(pending).rejects.toThrow('Unexpected failure')
    const retry = model.transcribe(new Float32Array(512), sig())
    const next = FakeCallWorker.current
    expect(next).not.toBe(broken)
    next.reply({ id: next.lastId(), type: 'loaded', tier: 'standard' }); await flushJobs()
    next.reply({ id: next.lastId(), type: 'transcript', text: 'Back.' })
    await expect(retry).resolves.toBe('Back.')
    await vi.advanceTimersByTimeAsync(60_001)
    await recoverDroppedClip(model); await recoverDroppedClip(model)
    await disposeAll(model); allTerminated()
  })

  it('desktop can speak the restart warning even while its shared speech worker is offline', async () => {
    vi.useFakeTimers(); vi.stubGlobal('Worker', FakeCallWorker)
    const model = browserCallModels('file:///desktop/index.html'), first = FakeCallWorker.current
    const vad = FakeCallWorker.instances[0]!, loading = model.load('standard', () => undefined, sig())
    vad.reply({ id: vad.lastId(), type: 'loaded', tier: 'standard' }); await flushJobs()
    first.reply({ id: first.lastId(), type: 'loaded', tier: 'standard' }); await flushJobs()
    const audio = { samples: new Float32Array(240), sampleRate: 24000 }
    for (const text of Object.values(STREAM_NOTICES)) {
      expect(first.messages.at(-1)).toMatchObject({ type: 'synthesize', text })
      first.reply({ id: first.lastId(), type: 'audio', audio }); await flushJobs()
    }
    await loading
    let spoken = false
    const restarting = () => {
      void model.synthesize(STREAM_NOTICES.restarting, sig()).then(() => { spoken = true })
    }
    const { pending, fresh } = await restartSpeech(model, first, sig(), { restarting, progress: vi.fn() })
    expect(fresh.messages.map(m => m.type)).toEqual(['load'])
    expect(spoken).toBe(true)
    fresh.reply({ id: fresh.lastId(), type: 'loaded', tier: 'standard' })
    await expect(pending).resolves.toBeNull()
    await disposeAll(model)
  })

  it('drops a failed mid-call utterance, terminates the poisoned worker immediately and reloads both STT/Kokoro, preserving VAD and speech output', async () => {
    const f = await loadedSpeechFixture(), restarting = vi.fn(), progress = vi.fn()
    const { pending, fresh } = await restartSpeech(f.model, f.original, sig(), { restarting, progress })
    expect(fresh).not.toBe(f.original); expect(f.original.terminate).toHaveBeenCalledOnce(); expect(f.vad.terminate).not.toHaveBeenCalled(); expect(restarting).toHaveBeenCalledOnce()
    expect(fresh.messages).toEqual([{ id: 1, type: 'load', tier: 'standard', forceWasm: true }])
    fresh.reply({ id: 1, type: 'progress', progress: { loaded: 12, total: 20 } }); expect(progress).toHaveBeenCalledWith({ loaded: 12, total: 20 })
    fresh.reply({ id: 1, type: 'loaded', tier: 'standard' }); await expect(pending).resolves.toBeNull()
    expect(fresh.messages.some(m => m.type === 'transcribe')).toBe(false)
    const audio = { samples: new Float32Array(240), sampleRate: 24000 }, spoken = f.model.synthesize('Speech still works.', sig())
    fresh.reply({ id: fresh.lastId(), type: 'audio', audio }); await expect(spoken).resolves.toEqual(audio)
    const next = f.model.transcribe(new Float32Array(16_000), sig())
    fresh.reply({ id: fresh.lastId(), type: 'transcript', text: 'The next utterance works.' }); await expect(next).resolves.toBe('The next utterance works.')
    expect(f.vad.messages.filter(m => m.type === 'load')).toHaveLength(1); await disposeAll(f.model); allTerminated(); expect(vi.getTimerCount()).toBe(0)
  })
  it('stops on the third restart request within 60 seconds instead of allocating more workers', async () => {
    const f = await loadedSpeechFixture(); await recoverDroppedClip(f.model); await recoverDroppedClip(f.model)
    const cur = FakeCallWorker.current, assertion = expect(f.model.transcribe(new Float32Array(64_000), sig())).rejects.toThrow('3 restarts within 60 seconds')
    cur.reply({ id: cur.lastId(), type: 'restart-speech' }); await assertion
    expect(FakeCallWorker.instances).toHaveLength(4); expect(cur.terminate).toHaveBeenCalledOnce(); await disposeAll(f.model); allTerminated()
  })
  it('expires old restarts in a rolling 60-second window', async () => {
    const f = await loadedSpeechFixture(); await recoverDroppedClip(f.model); await recoverDroppedClip(f.model)
    await vi.advanceTimersByTimeAsync(60_000); await recoverDroppedClip(f.model); expect(FakeCallWorker.instances).toHaveLength(5); await disposeAll(f.model)
  })
  it.each([false, true])('hang-up/cancellation during a restart kills the replacement and ignores late load/transcript responses (dispose: %s)', async dispose => {
    const f = await loadedSpeechFixture(), abort = new AbortController(), progress = vi.fn()
    const { pending, fresh } = await restartSpeech(f.model, f.original, abort.signal, { restarting: vi.fn(), progress })
    const assertion = expect(pending).rejects.toThrow(/Call (?:ended|cancelled)/u), late = fresh.onmessage, loadId = fresh.lastId()
    if (dispose) f.model.dispose(); else abort.abort()
    await assertion; expect(fresh.terminate).toHaveBeenCalledOnce()
    for (const data of [{ id: loadId, type: 'progress', progress: { loaded: 20, total: 20 } }, { id: loadId, type: 'loaded', tier: 'standard' }, { id: loadId, type: 'transcript', text: 'Stale' }] as const) late?.(new MessageEvent('message', { data }))
    expect(progress).not.toHaveBeenCalled(); expect(FakeCallWorker.instances).toHaveLength(3); await disposeAll(f.model); allTerminated(); expect(vi.getTimerCount()).toBe(0)
  })
  it('ignores stale transcripts from the old worker even when request IDs collide with the replacement', async () => {
    const f = await loadedSpeechFixture(), oldHandler = f.original.onmessage, fresh = await recoverDroppedClip(f.model)
    const pending = f.model.transcribe(new Float32Array(16_000), sig()), id = fresh.lastId(); let settled = false; void pending.then(() => { settled = true })
    oldHandler?.(new MessageEvent('message', { data: { id, type: 'transcript', text: 'Wrong worker, same ID.' } }))
    await flushJobs(); expect(settled).toBe(false)
    fresh.reply({ id, type: 'transcript', text: 'Fresh worker transcript.' }); await expect(pending).resolves.toBe('Fresh worker transcript.'); await disposeAll(f.model)
  })
  it('fails clearly and kills a replacement whose reload never finishes', async () => {
    const f = await loadedSpeechFixture(), { pending, fresh } = await restartSpeech(f.model, f.original)
    const assertion = expect(pending).rejects.toThrow('too long to restart. Choose Light mode')
    await vi.advanceTimersByTimeAsync(SPEECH_RESTART_TIMEOUT_MS); await assertion
    expect(fresh.terminate).toHaveBeenCalledOnce(); await disposeAll(f.model); expect(vi.getTimerCount()).toBe(0)
  })
  it('does not silently switch to Light if Kokoro fails to reload mid-call', async () => {
    const f = await loadedSpeechFixture(), { pending, fresh } = await restartSpeech(f.model, f.original)
    const assertion = expect(pending).rejects.toThrow('Speech output could not reload. Choose Light mode')
    fresh.reply({ id: fresh.lastId(), type: 'loaded', tier: 'light' }); await assertion; expect(fresh.terminate).toHaveBeenCalledOnce(); await disposeAll(f.model)
  })
})

describe('debug capture browser preference', () => {
  it('defaults off, restores the opt-in and persists only a boolean, never samples or transcript', () => {
    const values = new Map<string, string>(), setItem = vi.fn((k: string, v: string) => { values.set(k, v) })
    vi.stubGlobal('localStorage', { getItem: (k: string) => values.get(k) ?? null, setItem })
    const controller = stubController(), store = createHubStore(liveState()), first = browserVoiceCallService(controller, store)
    expect(first.getSnapshot().debugCaptureEnabled).toBe(false); first.setDebugCaptureEnabled(true)
    expect(setItem).toHaveBeenCalledExactlyOnceWith('xerxes-call-debug-utterance', 'true')
    const restored = browserVoiceCallService(controller, store)
    expect(restored.getSnapshot().debugCaptureEnabled).toBe(true); restored.setDebugCaptureEnabled(false)
    expect(setItem).toHaveBeenLastCalledWith('xerxes-call-debug-utterance', 'false')
    expect(restored.getSnapshot().call.debugCapture).toBeUndefined(); first.dispose(); restored.dispose()
  })
  it('defaults off when localStorage is unavailable and still allows a memory-only opt-in', () => {
    vi.stubGlobal('localStorage', { getItem() { throw new Error('Storage blocked') }, setItem() { throw new Error('Storage blocked') } })
    const service = browserVoiceCallService(stubController(), createHubStore(liveState()))
    expect(service.getSnapshot().debugCaptureEnabled).toBe(false); service.setDebugCaptureEnabled(true)
    expect(service.getSnapshot().debugCaptureEnabled).toBe(true); service.dispose()
  })
})

describe('shared worklet microphone cancellation', () => {
  it('releases granted microphone tracks immediately when hang-up happens during worklet loading', async () => {
    const stop = vi.fn(), close = vi.fn(async () => undefined); let loaded = (): void => undefined
    const mod = new Promise<void>(r => { loaded = r })
    stubCapture(vi.fn(async () => ({ getTracks: () => [{ stop }] })), class { audioWorklet = { addModule: () => mod }; close = close })
    const abort = new AbortController(), opening = browserLiveCaptureDeps()!.open(abort.signal)
    await drainMicrotasks(6); abort.abort(); expect(stop).toHaveBeenCalledOnce(); expect(close).toHaveBeenCalledOnce()
    loaded(); await expect(opening).rejects.toMatchObject({ kind: 'cancelled' }); expect(stop).toHaveBeenCalledOnce()
  })
  it('releases a microphone grant that arrives after hang-up during the permission prompt', async () => {
    const stop = vi.fn(), close = vi.fn(async () => undefined); let grant = (): void => undefined
    stubCapture(() => new Promise(r => { grant = () => r({ getTracks: () => [{ stop }] }) }), class { resume = async () => undefined; close = close })
    const abort = new AbortController(), opening = browserLiveCaptureDeps()!.open(abort.signal)
    abort.abort(); expect(close).toHaveBeenCalledOnce(); grant(); await expect(opening).rejects.toMatchObject({ kind: 'cancelled' }); expect(stop).toHaveBeenCalledOnce()
  })
  it('creates and resumes the capture AudioContext synchronously inside the tap, before the permission prompt', () => {
    const order: string[] = []
    stubCapture(() => { order.push('getUserMedia'); return new Promise(() => undefined) }, class { constructor() { order.push('context') } resume = () => { order.push('resume'); return Promise.resolve() }; close = async () => undefined })
    void browserLiveCaptureDeps()!.open(sig()); expect(order).toEqual(['context', 'resume', 'getUserMedia'])
  })
  it('never asks for the microphone when the audio context cannot be created', async () => {
    const getUserMedia = vi.fn(async () => ({ getTracks: () => [] }))
    stubCapture(getUserMedia, class { constructor() { throw new Error('No audio device') } })
    await expect(browserLiveCaptureDeps()!.open(sig())).rejects.toThrow('could not initialize'); expect(getUserMedia).not.toHaveBeenCalled()
  })
})

class FakeUtterance { onend: (() => void) | null = null; onerror: (() => void) | null = null; constructor(readonly text: string) {} }

describe('real playback-level metering', () => {
  it('reads Web Audio output for the orb and stops the meter when playback is flushed', async () => {
    let nextFrame: FrameRequestCallback | undefined; const cancel = vi.fn()
    vi.stubGlobal('requestAnimationFrame', vi.fn((cb: FrameRequestCallback) => { nextFrame = cb; return 1 })); vi.stubGlobal('cancelAnimationFrame', cancel)
    const analyser = { fftSize: 256, connect: vi.fn(), disconnect: vi.fn(), getFloatTimeDomainData: (s: Float32Array) => s.fill(0.125) }
    const source = { buffer: undefined as unknown, connect: vi.fn(), disconnect: vi.fn(), start: vi.fn(), stop: vi.fn(), onended: null as (() => void) | null }
    vi.stubGlobal('AudioContext', class { state = 'running'; destination = {}; resume = async () => undefined; close = async () => undefined; createAnalyser = () => analyser; createBuffer = () => ({ getChannelData: () => new Float32Array(512) }); createBufferSource = () => source })
    const output = browserCallOutput(), level = vi.fn(); output.onLevel?.(level)
    const playing = output.play({ samples: new Float32Array(512), sampleRate: 16000 }, sig())
    await drainMicrotasks(2); nextFrame?.(0); expect(source.connect).toHaveBeenCalledWith(analyser); expect(level).toHaveBeenCalledWith(0.5)
    output.flush(); await playing; expect(level).toHaveBeenLastCalledWith(0); expect(cancel).toHaveBeenCalled(); output.close(); expect(analyser.disconnect).toHaveBeenCalledOnce()
  })
})

describe('local phone voice output', () => {
  const outputFixture = (local: boolean) => {
    const close = vi.fn(async () => undefined), spoken: FakeUtterance[] = []
    vi.stubGlobal('AudioContext', class { state = 'running'; resume = async () => undefined; close = close }); vi.stubGlobal('SpeechSynthesisUtterance', FakeUtterance)
    const synth = { getVoices: () => [{ localService: local, lang: 'en-US' }], speak: vi.fn((u: FakeUtterance) => spoken.push(u)), cancel: vi.fn() }
    vi.stubGlobal('speechSynthesis', synth); return { output: browserCallOutput(), synth, spoken, close }
  }
  it('refuses network English voices instead of sending reply text off the phone', async () => {
    const f = outputFixture(false); await f.output.unlock()
    await expect(f.output.speak('Private reply', sig())).rejects.toThrow('local English voice')
    expect(f.synth.speak).not.toHaveBeenCalled(); f.output.close(); expect(f.close).toHaveBeenCalledOnce()
  })
  it('reports synthesis errors and resolves cancelled utterances without late completion callbacks', async () => {
    const f = outputFixture(true), err = f.output.speak('Hello', sig())
    f.spoken.at(-1)?.onerror?.(); await expect(err).rejects.toThrow('could not speak')
    const abort = new AbortController(), cancelled = f.output.speak('Another reply', abort.signal), utt = f.spoken.at(-1)!
    abort.abort(); await expect(cancelled).resolves.toBeUndefined()
    expect(f.synth.cancel).toHaveBeenCalledOnce(); expect([utt.onend, utt.onerror]).toEqual([null, null]); f.output.close()
  })
})
