// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, it, vi } from 'vitest'

import { createHubStore } from '../../client/hubStore.js'
import { browserCallModels, browserCallOutput, browserVoiceCallService, SYNTHESIZE_JOB_TIMEOUT_MS, VOICE_RESTART_FAILED, VOICE_RESTART_TIMEOUT_MS, type CallRecognizer } from '../voice/call/browser.js'
import { CALL_SYNTH_STALLED } from '../voice/call/engine.js'
import { refusingTranscriber } from '../voice/hubTranscriber.js'
import { browserLiveCaptureDeps } from '../voice/liveCapture.js'
import { liveState, stubController } from './helpers.js'
import { drainMicrotasks, FakeCallWorker, fakeRecognizer, loadFakeCallModels } from './support/mobileHarness.js'

const flushJobs = () => drainMicrotasks(8), sig = () => new AbortController().signal
afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); FakeCallWorker.instances = [] })
const initModel = (recognizer: CallRecognizer = fakeRecognizer(), base?: string, hostVoice = false) => {
  FakeCallWorker.instances = []; vi.useFakeTimers(); vi.stubGlobal('Worker', FakeCallWorker); return browserCallModels(recognizer, base, hostVoice)
}
const disposeAll = async (model: ReturnType<typeof browserCallModels>) => { model.dispose(); await vi.advanceTimersByTimeAsync(2000) }
const allTerminated = () => { for (const w of FakeCallWorker.instances) expect(w.terminate).toHaveBeenCalledOnce() }
const audio = { samples: new Float32Array(240), sampleRate: 24_000 }

const stubCapture = (getUserMedia: unknown, AudioCtx: unknown) => {
  vi.stubGlobal('navigator', { mediaDevices: { getUserMedia } })
  vi.stubGlobal('AudioContext', AudioCtx); vi.stubGlobal('AudioWorkletNode', class {})
}

describe('call worker browser adapter', () => {
  it('loads only on demand, transfers audio, aborts pending synthesis and disposes before terminating', async () => {
    const model = initModel(), vadWorker = FakeCallWorker.current
    expect([vadWorker.url, vadWorker.options?.type, vadWorker.messages.length, FakeCallWorker.instances.length]).toEqual(['/voice-vad-worker.js', 'module', 0, 1])
    const abort = new AbortController(), progress = vi.fn(), loading = model.load('standard', progress, abort.signal)
    await flushJobs(); vadWorker.reply({ id: vadWorker.lastId(), type: 'loaded', tier: 'standard' }); await flushJobs()
    const worker = FakeCallWorker.current, loadId = worker.lastId()
    expect([worker.url, worker.options?.type]).toEqual(['/voice-call-worker.js', 'module'])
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
    await flushJobs(); await disposeAll(model); await assertion; expect(FakeCallWorker.current.terminate).toHaveBeenCalledOnce()
  })
  it('makes worker startup failures observable to the caller', async () => {
    const model = initModel(), loading = model.load('light', () => undefined, sig())
    FakeCallWorker.instances[0]!.onerror?.({ preventDefault() {} } as ErrorEvent)
    await expect(loading).rejects.toThrow('worker stopped'); await disposeAll(model)
  })
  it.each([['light', false], ['standard', true]] as const)('downloads no voice for %s when the host speaks replies: %s', async (tier, hostVoice) => {
    const model = initModel(fakeRecognizer(), 'file:///desktop/index.html', hostVoice), vad = FakeCallWorker.current
    expect(vad.url).toBe('file:///desktop/voice-vad-worker.js')
    const loading = model.load(tier, () => undefined, sig())
    await flushJobs(); vad.reply({ id: vad.lastId(), type: 'loaded', tier })
    await expect(loading).resolves.toEqual({ tier }); expect(FakeCallWorker.instances).toHaveLength(1)
    await expect(model.synthesize('Hi.', sig())).rejects.toThrow(CALL_SYNTH_STALLED)
    await disposeAll(model); allTerminated()
  })
  it('uses the phone’s own voice, with a notice, when Kokoro cannot load', async () => {
    const model = initModel(), vad = FakeCallWorker.current, loading = model.load('standard', () => undefined, sig())
    await flushJobs(); vad.reply({ id: vad.lastId(), type: 'loaded', tier: 'standard' }); await flushJobs()
    const voice = FakeCallWorker.current
    voice.reply({ id: voice.lastId(), type: 'loaded', tier: 'light', notice: 'Kokoro could not load.' })
    await expect(loading).resolves.toEqual({ tier: 'light', notice: 'Kokoro could not load.' }); expect(voice.messages.at(-1)?.type).toBe('dispose')
    await disposeAll(model); allTerminated()
  })
})

describe('speech recognition outside the page', () => {
  it('sends the recording to the given recognizer and never to a worker', async () => {
    vi.useFakeTimers(); const { model, vad, voice, recognizer } = await loadFakeCallModels(), samples = new Float32Array(1600), signal = sig()
    await expect(model.transcribe(samples, signal)).resolves.toBe('Hello Xerxes.')
    expect(recognizer.transcribe).toHaveBeenCalledExactlyOnceWith(samples, signal)
    for (const w of [vad, voice]) expect(w.messages.map(m => m.type)).toEqual(['load'])
    await disposeAll(model)
  })
  it('reports a recognizer failure as it is and tries nothing else', async () => {
    vi.useFakeTimers(); const { model, recognizer } = await loadFakeCallModels(), failure = new Error('Could not reach your Mac.')
    recognizer.transcribe.mockRejectedValueOnce(failure)
    await expect(model.transcribe(new Float32Array(1600), sig())).rejects.toBe(failure)
    expect(recognizer.transcribe).toHaveBeenCalledOnce(); expect(FakeCallWorker.instances).toHaveLength(2)
    await expect(model.transcribe(new Float32Array(1600), sig())).resolves.toBe('Hello Xerxes.'); await disposeAll(model)
  })
  it('downloads nothing when speech cannot be recognized at all', async () => {
    const model = initModel(refusingTranscriber('Needs a direct connection.'))
    await expect(model.load('standard', () => undefined, sig())).rejects.toThrow('Needs a direct connection.')
    expect(FakeCallWorker.instances.map(w => w.messages.length)).toEqual([0]); await disposeAll(model)
  })
  it('drops text that arrives after the call ended', async () => {
    vi.useFakeTimers(); const { model, recognizer } = await loadFakeCallModels(); let finish = (_text: string): void => undefined
    recognizer.transcribe.mockImplementationOnce(() => new Promise(r => { finish = r }))
    const assertion = expect(model.transcribe(new Float32Array(1600), sig())).rejects.toThrow('cancelled')
    await disposeAll(model); finish('Stale speech'); await assertion
  })
})

describe('a reply voice that stops answering', () => {
  async function stall(model: ReturnType<typeof browserCallModels>) {
    const pending = model.synthesize('Hello.', sig()); pending.catch(() => undefined)
    await vi.advanceTimersByTimeAsync(SYNTHESIZE_JOB_TIMEOUT_MS); await flushJobs()
    return { pending, fresh: FakeCallWorker.current }
  }
  async function recover(model: ReturnType<typeof browserCallModels>): Promise<FakeCallWorker> {
    const { pending, fresh } = await stall(model)
    fresh.reply({ id: fresh.lastId(), type: 'loaded', tier: 'standard' })
    await expect(pending).rejects.toThrow(CALL_SYNTH_STALLED); return fresh
  }
  const loaded = async () => { vi.useFakeTimers(); return loadFakeCallModels() }

  it('is replaced, so the next reply is spoken, without touching the pause detector or recognition', async () => {
    const { model, vad, voice } = await loaded(), fresh = await recover(model)
    expect(fresh).not.toBe(voice); expect(voice.terminate).toHaveBeenCalledOnce(); expect(vad.terminate).not.toHaveBeenCalled()
    const spoken = model.synthesize('Speech still works.', sig())
    fresh.reply({ id: fresh.lastId(), type: 'audio', audio }); await expect(spoken).resolves.toEqual(audio)
    await expect(model.transcribe(new Float32Array(1600), sig())).resolves.toBe('Hello Xerxes.')
    await disposeAll(model); allTerminated(); expect(vi.getTimerCount()).toBe(0)
  })
  it('gives up after three failures in a row, and a spoken reply starts the count again', async () => {
    const { model } = await loaded(); await recover(model)
    const fresh = await recover(model), spoken = model.synthesize('Hi.', sig())
    fresh.reply({ id: fresh.lastId(), type: 'audio', audio }); await spoken
    await recover(model); await recover(model)
    const count = FakeCallWorker.instances.length, { pending } = await stall(model)
    await expect(pending).rejects.toThrow(VOICE_RESTART_FAILED); expect(FakeCallWorker.instances).toHaveLength(count)
    await disposeAll(model); allTerminated()
  })
  it('says so when the replacement never loads or has no voice', async () => {
    const first = await loaded(), slow = await stall(first.model), timedOut = expect(slow.pending).rejects.toThrow(VOICE_RESTART_FAILED)
    await vi.advanceTimersByTimeAsync(VOICE_RESTART_TIMEOUT_MS); await timedOut; expect(slow.fresh.terminate).toHaveBeenCalledOnce(); await disposeAll(first.model)
    const second = await loadFakeCallModels(), silent = await stall(second.model), failed = expect(silent.pending).rejects.toThrow(VOICE_RESTART_FAILED)
    silent.fresh.reply({ id: silent.fresh.lastId(), type: 'loaded', tier: 'light' }); await failed
    expect(silent.fresh.terminate).toHaveBeenCalledOnce(); await disposeAll(second.model); expect(vi.getTimerCount()).toBe(0)
  })
  it('ends the replacement when the call ends during the restart', async () => {
    const { model } = await loaded(), { pending, fresh } = await stall(model), assertion = expect(pending).rejects.toThrow('Call ended.')
    model.dispose(); await assertion; expect(fresh.terminate).toHaveBeenCalledOnce()
    await vi.advanceTimersByTimeAsync(2000); allTerminated(); expect(vi.getTimerCount()).toBe(0)
  })
})

describe('debug capture browser preference', () => {
  const speech = refusingTranscriber('unused')
  it('defaults off, restores the opt-in and persists only a boolean, never samples or transcript', () => {
    const values = new Map<string, string>(), setItem = vi.fn((k: string, v: string) => { values.set(k, v) })
    vi.stubGlobal('localStorage', { getItem: (k: string) => values.get(k) ?? null, setItem })
    const controller = stubController(), store = createHubStore(liveState()), first = browserVoiceCallService(controller, store, speech)
    expect(first.getSnapshot().debugCaptureEnabled).toBe(false); first.setDebugCaptureEnabled(true)
    expect(setItem).toHaveBeenCalledExactlyOnceWith('xerxes-call-debug-utterance', 'true')
    const restored = browserVoiceCallService(controller, store, speech)
    expect(restored.getSnapshot().debugCaptureEnabled).toBe(true); restored.setDebugCaptureEnabled(false)
    expect(setItem).toHaveBeenLastCalledWith('xerxes-call-debug-utterance', 'false')
    expect(restored.getSnapshot().call.debugCapture).toBeUndefined(); first.dispose(); restored.dispose()
  })
  it('defaults off when localStorage is unavailable and still allows a memory-only opt-in', () => {
    vi.stubGlobal('localStorage', { getItem() { throw new Error('Storage blocked') }, setItem() { throw new Error('Storage blocked') } })
    const service = browserVoiceCallService(stubController(), createHubStore(liveState()), speech)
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
