// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, it, vi } from 'vitest'

import type { VoiceModelTier } from '../../client/voiceModelManifest.js'
import { TalkButton } from '../components/TalkButton.js'
import { MobileApp } from '../MobileApp.js'
import { AUDIO_PAUSE_LIMIT_MS, CALL_AUDIO_LOST, CALL_AUDIO_PAUSED, CALL_AUDIO_STALLED, CALL_ENDED_HIDDEN, CALL_RECONNECTING, CALL_RESENDING, CALL_SYNTH_STALLED, CALL_TRANSCRIBE_STALLED, CALL_WAITING_FOR_HUB, PLAYBACK_GRACE_MS, RESEND_DELAY_MS, TRANSCRIBE_DEADLINE_MS } from '../voice/call/engine.js'
import { browserCallModels, browserCallOutput, CALL_AUDIO_BLOCKED, LIGHT_NO_VOICE, SYNTHESIZE_JOB_TIMEOUT_MS, TRANSCRIBE_JOB_TIMEOUT_MS } from '../voice/call/browser.js'
import { CALL_FINISHED_WITHOUT_REPLY, CALL_SEND_FAILED, CALL_SEND_REFUSED, CallSendError, REPLY_IDLE_GRACE_MS, waitForCallReply, type CallReply } from '../voice/call/logic.js'
import { voiceStateLine } from '../voice/call/presentation.js'
import { CallStepError, workerFailureMessage } from '../voice/call/protocol.js'
import { browserLiveCaptureDeps, type CaptureInterruption } from '../voice/liveCapture.js'
import { createPushToTalk } from '../voice/pushToTalk.js'
import { liveState, withSupervisorConfig } from './helpers.js'
import { makeServices, renderEl } from './renderHelpers.js'
import { drainMicrotasks, FakeCallWorker, loadFakeCallModels, makeCallRig } from './support/mobileHarness.js'
import { voiceServiceFixture } from './voiceCallServiceFakes.js'
import { FakeOutput, flush, voiceRig } from './voiceFakes.js'

const settle = () => drainMicrotasks(16), rig = () => makeCallRig({ sequencedIds: true, settleSteps: 12 })
const startRig = async (tier: VoiceModelTier = 'standard') => { const f = rig(); await f.engine.start(tier); return f }
afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); FakeCallWorker.instances = [] })

describe('V2: a Hub drop or failed send never ends the call', () => {
  it('resends an unconfirmed message once with the same id and keeps the models loaded', async () => {
    vi.useFakeTimers(); const f = await startRig(); f.reply.mockRejectedValueOnce(new CallSendError(CALL_SEND_FAILED, 'failed'))
    await f.utterance(); expect(f.engine.getSnapshot()).toMatchObject({ phase: 'listening', notice: CALL_RESENDING }); expect(f.model.dispose).not.toHaveBeenCalled()
    await vi.advanceTimersByTimeAsync(RESEND_DELAY_MS); await settle()
    expect(f.reply).toHaveBeenCalledTimes(2); expect([f.reply.mock.calls[1]![3], f.engine.getSnapshot().phase]).toEqual([f.reply.mock.calls[0]![3], 'speaking'])
    f.engine.hangup(); expect(vi.getTimerCount()).toBe(0)
  })
  it('holds what was said while offline and sends it with the same id when the Hub is back', async () => {
    const f = await startRig(); f.engine.setConnected(false); expect(f.engine.getSnapshot().notice).toBe(CALL_RECONNECTING)
    await f.utterance(); expect(f.reply).not.toHaveBeenCalled(); expect(f.engine.getSnapshot()).toMatchObject({ phase: 'listening', heard: 'What needs me?', notice: CALL_WAITING_FOR_HUB })
    f.engine.setConnected(true); await settle(); expect(f.reply).toHaveBeenCalledOnce(); expect(f.engine.getSnapshot().phase).toBe('speaking'); expect(f.closes[0]).not.toHaveBeenCalled(); f.engine.hangup()
  })
  it('a send that fails while the link is down waits for the reconnect, then reuses its id', async () => {
    const f = await startRig(); let fail = (_e: Error) => {}; f.reply.mockImplementationOnce(() => new Promise<CallReply>((_r, rej) => { fail = rej }))
    await f.utterance(); expect(f.engine.getSnapshot().phase).toBe('thinking')
    f.engine.setConnected(false); fail(new CallSendError(CALL_SEND_FAILED, 'failed')); await settle()
    expect(f.engine.getSnapshot()).toMatchObject({ phase: 'listening', notice: CALL_WAITING_FOR_HUB })
    f.engine.setConnected(true); await settle(); expect(f.reply).toHaveBeenCalledTimes(2); expect(f.reply.mock.calls[1]![3]).toBe(f.reply.mock.calls[0]![3]); f.engine.hangup()
  })
  it('a refused message is shown, not resent, and the call keeps listening', async () => {
    vi.useFakeTimers(); const f = await startRig(); f.reply.mockRejectedValueOnce(new CallSendError(CALL_SEND_REFUSED, 'refused'))
    await f.utterance(); await vi.advanceTimersByTimeAsync(RESEND_DELAY_MS * 2)
    expect(f.engine.getSnapshot()).toMatchObject({ phase: 'listening', notice: CALL_SEND_REFUSED }); expect(f.reply).toHaveBeenCalledOnce(); expect(f.model.dispose).not.toHaveBeenCalled(); f.engine.hangup()
  })
})

describe('V3: a failed XERXES turn ends the wait at once', () => {
  it('matches the Hub’s "XERXES stopped" notice for this message as the outcome', async () => {
    const msgs: CallReply[] = []; let l = () => {}
    const res = waitForCallReply({ messageId: 'submit', messages: () => msgs, subscribe: n => { l = n; return () => undefined }, send: async () => true, signal: new AbortController().signal })
    await settle(); msgs.push({ id: 'other', role: 'system', text: 'XERXES stopped: someone else', causalMessageId: 'elsewhere' }, { id: 'stop', role: 'system', text: 'XERXES stopped: the provider failed.', causalMessageId: 'submit' })
    l(); await expect(res).resolves.toMatchObject({ id: 'stop', role: 'system' })
  })
  it('ends with a visible step error when the turn goes idle without any reply', async () => {
    vi.useFakeTimers(); let working: boolean | undefined = true, l = () => {}
    const res = waitForCallReply({ messageId: 'submit', messages: () => [], subscribe: n => { l = n; return () => undefined }, send: async () => true, signal: new AbortController().signal, working: () => working })
    const a = expect(res).rejects.toBeInstanceOf(CallStepError); await vi.advanceTimersByTimeAsync(REPLY_IDLE_GRACE_MS * 2)
    working = false; l(); await vi.advanceTimersByTimeAsync(REPLY_IDLE_GRACE_MS - 1); working = true; l(); await vi.advanceTimersByTimeAsync(REPLY_IDLE_GRACE_MS)
    working = false; l(); await vi.advanceTimersByTimeAsync(REPLY_IDLE_GRACE_MS); await a; await expect(res).rejects.toThrow(CALL_FINISHED_WITHOUT_REPLY); expect(vi.getTimerCount()).toBe(0)
  })
  it('the call speaks the failure and keeps it on screen', async () => {
    const f = await startRig(); f.reply.mockResolvedValueOnce({ id: 'stop', role: 'system', text: 'XERXES stopped: the provider failed.' })
    await f.utterance(); expect(f.engine.getSnapshot()).toMatchObject({ phase: 'speaking', notice: 'XERXES stopped: the provider failed.' })
    expect(f.model.synthesize).toHaveBeenCalledWith(expect.stringContaining('XERXES stopped'), expect.any(AbortSignal)); f.engine.hangup()
  })
  it('a finished-without-reply turn returns to listening without unloading the call', async () => {
    const f = await startRig(); f.reply.mockRejectedValueOnce(new CallStepError(CALL_FINISHED_WITHOUT_REPLY))
    await f.utterance(); expect(f.engine.getSnapshot()).toMatchObject({ phase: 'listening', notice: CALL_FINISHED_WITHOUT_REPLY }); expect(f.model.dispose).not.toHaveBeenCalled(); f.engine.hangup()
  })
})

describe('V4: microphone and audio start inside the tap', () => {
  it('opens the microphone synchronously in start(), before the model download; a denial ends the call at once', async () => {
    const f = rig(); let ready = () => {}; vi.mocked(f.model.load).mockImplementation(async tier => { await new Promise<void>(r => { ready = r }); return { tier } })
    f.open.mockRejectedValueOnce(new Error('Microphone permission was denied.'))
    const start = f.engine.start('standard'); expect(f.open).toHaveBeenCalledOnce(); expect(f.model.load).not.toHaveBeenCalled()
    await settle(); expect(f.engine.getSnapshot()).toMatchObject({ phase: 'error', error: 'Microphone permission was denied.' }); ready(); await start; expect(f.engine.getSnapshot().phase).toBe('error')
  })
})

describe('V5/V1: stuck speech, synthesis or playback never hangs the call', () => {
  it('a playback that never ends (suspended audio) is cut by its watchdog and the call listens again', async () => {
    vi.useFakeTimers(); const f = await startRig(); vi.mocked(f.output.play).mockImplementation(() => new Promise<void>(() => undefined))
    await f.utterance(); expect(f.engine.getSnapshot().phase).toBe('speaking'); await vi.advanceTimersByTimeAsync(PLAYBACK_GRACE_MS + 100)
    expect(f.engine.getSnapshot()).toMatchObject({ phase: 'listening', notice: CALL_AUDIO_STALLED }); expect(f.output.flush).toHaveBeenCalled(); expect(f.model.dispose).not.toHaveBeenCalled(); f.engine.hangup()
  })
  it('a transcription that never answers gives up, asks again and the next utterance works', async () => {
    vi.useFakeTimers(); const f = await startRig(); vi.mocked(f.model.transcribe).mockImplementationOnce(() => new Promise<string | null>(() => undefined))
    await f.utterance(); expect(f.engine.getSnapshot().phase).toBe('transcribing'); await vi.advanceTimersByTimeAsync(TRANSCRIBE_DEADLINE_MS)
    expect(f.engine.getSnapshot()).toMatchObject({ phase: 'listening', notice: CALL_TRANSCRIBE_STALLED }); await f.utterance(); expect(f.reply).toHaveBeenCalledOnce(); f.engine.hangup()
  })
})

describe('V1/V8: phone interruptions recover or end with a visible reason', () => {
  it('reopens a microphone whose track ended, and after repeated losses ends the call with the reason', async () => {
    const f = await startRig(); f.interrupt('lost'); await settle()
    expect(f.open).toHaveBeenCalledTimes(2); expect(f.closes[0]).toHaveBeenCalledOnce(); expect(f.engine.getSnapshot()).toMatchObject({ phase: 'listening', notice: '' })
    f.interrupt('lost'); await settle(); expect(f.open).toHaveBeenCalledTimes(3)
    f.interrupt('lost'); await settle(); expect(f.engine.getSnapshot()).toMatchObject({ phase: 'idle', endReason: CALL_AUDIO_LOST }); expect(f.model.dispose).toHaveBeenCalledOnce()
  })
  it('shows a paused notice, clears it on resume, and reopens the mic when the pause lasts too long', async () => {
    vi.useFakeTimers(); const f = await startRig()
    f.interrupt('paused'); expect(f.engine.getSnapshot().notice).toBe(CALL_AUDIO_PAUSED)
    f.interrupt('resumed'); expect(f.engine.getSnapshot().notice).toBe(''); await vi.advanceTimersByTimeAsync(AUDIO_PAUSE_LIMIT_MS); expect(f.open).toHaveBeenCalledOnce()
    f.interrupt('paused'); await vi.advanceTimersByTimeAsync(AUDIO_PAUSE_LIMIT_MS); await settle()
    expect(f.open).toHaveBeenCalledTimes(2); expect(f.engine.getSnapshot().phase).toBe('listening'); f.engine.hangup()
  })
  it('rechecks audio when the app is visible again and reopens a capture that cannot resume', async () => {
    const f = await startRig(); f.setResume(false); f.engine.visibility(true); f.engine.visibility(false); await settle(); expect(f.open).toHaveBeenCalledTimes(2); f.engine.hangup()
  })
  it('records why the call ended after 60 s hidden; the service keeps the voice screen open with it', async () => {
    vi.useFakeTimers(); const f = await startRig(); f.engine.visibility(true); await vi.advanceTimersByTimeAsync(60_000)
    expect(f.engine.getSnapshot()).toMatchObject({ phase: 'idle', endReason: CALL_ENDED_HIDDEN })
    const s = voiceServiceFixture(); await s.service.loadStatus(); await s.service.start(); s.service.minimize(); s.emit({ phase: 'idle', endReason: CALL_ENDED_HIDDEN })
    expect([s.service.getSnapshot().view, voiceStateLine(s.service.getSnapshot())]).toEqual(['voice', 'Voice ended'])
    const html = renderEl(<MobileApp services={makeServices(withSupervisorConfig(liveState(), { status: 'configured' }), '/xerxes', { call: s.service })} />)
    expect(html).toContain(CALL_ENDED_HIDDEN); expect(html).toContain('>Restart voice</button>'); s.service.dispose()
  })
  it('the service forwards the Hub link state to the engine', async () => {
    const s = voiceServiceFixture(), setConnected = vi.fn(); Object.assign(s.engine, { setConnected })
    await s.service.loadStatus(); await s.service.start(); s.service.setConnected(false)
    expect(setConnected).toHaveBeenLastCalledWith(false); expect(s.engine.hangup).not.toHaveBeenCalled(); s.service.dispose()
  })
})

describe('V10/V11: the microphone stays live while XERXES thinks', () => {
  it('a cough while thinking keeps the pending reply; real new words replace it', async () => {
    const f = await startRig(), sigs: AbortSignal[] = []
    f.reply.mockImplementation((_t, s) => { sigs.push(s); return new Promise<CallReply>(() => undefined) })
    await f.utterance(); expect(f.engine.getSnapshot().phase).toBe('thinking'); await f.feed(10, 0.8); expect(f.engine.getSnapshot().phase).toBe('hearing')
    vi.mocked(f.model.transcribe).mockResolvedValueOnce(''); await f.feed(22, 0); await settle(); expect([f.engine.getSnapshot().phase, sigs[0]?.aborted]).toEqual(['thinking', false])
    await f.utterance(); expect(sigs[0]?.aborted).toBe(true); expect(f.reply).toHaveBeenCalledTimes(2); f.engine.hangup()
  })
  it('a reply that lands while the person talks is held, then spoken when the noise turns out empty', async () => {
    const f = await startRig(); let answer = (_r: CallReply) => {}; f.reply.mockImplementationOnce(() => new Promise<CallReply>(r => { answer = r }))
    await f.utterance(); await f.feed(10, 0.8); answer({ id: 'r', role: 'xerxes', text: 'Here is the answer.' }); await settle()
    expect(f.engine.getSnapshot()).toMatchObject({ phase: 'hearing', reply: 'Here is the answer.' }); expect(f.model.synthesize).not.toHaveBeenCalled()
    vi.mocked(f.model.transcribe).mockResolvedValueOnce(''); await f.feed(22, 0); await settle()
    expect(f.engine.getSnapshot().phase).toBe('speaking'); expect(f.model.synthesize).toHaveBeenCalledWith('Here is the answer.', expect.any(AbortSignal)); f.engine.hangup()
  })
})

describe('V12: Light without a local voice is caught before the call', () => {
  it('refuses a chosen Light call up front with the reason', async () => {
    const f = rig(); f.output.prepare = vi.fn(async () => LIGHT_NO_VOICE); await f.engine.start('light')
    expect(f.engine.getSnapshot()).toMatchObject({ phase: 'error', error: LIGHT_NO_VOICE }); expect(f.closes[0]).toHaveBeenCalledOnce()
  })
  it('a fallback to Light without a voice keeps the call as text-only instead of ending it', async () => {
    const f = rig(); f.output.prepare = vi.fn(async (t: VoiceModelTier) => t === 'light' ? LIGHT_NO_VOICE : undefined)
    vi.mocked(f.model.load).mockResolvedValue({ tier: 'light', notice: 'Kokoro could not load.' }); await f.engine.start('standard')
    expect(f.engine.getSnapshot()).toMatchObject({ phase: 'listening', textOnly: true, notice: expect.stringContaining(LIGHT_NO_VOICE) })
    await f.utterance(); expect(f.output.speak).not.toHaveBeenCalled(); expect(f.engine.getSnapshot()).toMatchObject({ phase: 'listening', spokenSentence: 'First sentence. Second sentence.' }); f.engine.hangup()
  })
})

describe('V5/V13: worker deadlines and accurate advice', () => {
  it('only offers Light for a speech-output failure', () => {
    expect(workerFailureMessage('synthesize', 'x')).toContain('Light')
    for (const job of ['load', 'transcribe', 'vad']) { expect(workerFailureMessage(job, 'x')).not.toContain('Light'); expect(workerFailureMessage(job, 'x')).toContain('Reload the app') }
  })
  it('a worker that fails to load names the file and does not suggest Light', async () => {
    vi.useFakeTimers(); vi.stubGlobal('Worker', FakeCallWorker)
    const model = browserCallModels(), loading = model.load('light', () => undefined, new AbortController().signal)
    FakeCallWorker.instances[0]!.onerror?.({ preventDefault() {}, message: 'SyntaxError: bad token', filename: 'voice-vad-worker.js' } as ErrorEvent)
    const err = String(await loading.catch((r: unknown) => r)); expect(err).toContain('voice-vad-worker.js'); expect(err).toContain('Reload the app'); expect(err).not.toContain('Light')
    model.dispose(); await vi.advanceTimersByTimeAsync(2000)
  })
  it('a transcription past its deadline replaces the speech runtime and asks again', async () => {
    vi.useFakeTimers(); const { model } = await loadFakeCallModels(), restarting = vi.fn()
    const a = expect(model.transcribe(new Float32Array(1600), new AbortController().signal, { restarting, progress: () => undefined })).rejects.toThrow(CALL_TRANSCRIBE_STALLED)
    await vi.advanceTimersByTimeAsync(TRANSCRIBE_JOB_TIMEOUT_MS); await settle(); expect(FakeCallWorker.instances[1]!.terminate).toHaveBeenCalled(); expect(restarting).toHaveBeenCalledOnce()
    const rep = FakeCallWorker.instances[2]!; rep.reply({ id: rep.lastId(), type: 'loaded', tier: 'standard' }); await a; model.dispose(); await vi.advanceTimersByTimeAsync(2000)
  })
  it('a synthesis past its deadline replaces the speech runtime, even when that speech was interrupted', async () => {
    vi.useFakeTimers(); const { model } = await loadFakeCallModels(), speech = new AbortController(), a = expect(model.synthesize('Hello.', speech.signal)).rejects.toThrow(CALL_SYNTH_STALLED)
    await vi.advanceTimersByTimeAsync(SYNTHESIZE_JOB_TIMEOUT_MS); await settle(); speech.abort(); const rep = FakeCallWorker.instances[2]!
    expect(rep.messages.at(-1)).toMatchObject({ type: 'load', forceWasm: true }); expect(rep.terminate).not.toHaveBeenCalled()
    rep.reply({ id: rep.lastId(), type: 'loaded', tier: 'standard' }); await a; expect(rep.terminate).not.toHaveBeenCalled(); model.dispose(); await vi.advanceTimersByTimeAsync(2000)
  })
})

describe('browser call output', () => {
  it('reports whether Light can speak before the call starts', async () => {
    vi.stubGlobal('AudioContext', class { state = 'running'; resume = async () => undefined; close = async () => undefined })
    vi.stubGlobal('speechSynthesis', { getVoices: () => [{ localService: false, lang: 'en-US' }], speak: vi.fn(), cancel: vi.fn() })
    expect([await browserCallOutput().prepare?.('light'), await browserCallOutput().prepare?.('standard')]).toEqual([LIGHT_NO_VOICE, undefined])
    vi.stubGlobal('speechSynthesis', { getVoices: () => [{ localService: true, lang: 'en-GB' }], speak: vi.fn(), cancel: vi.fn() })
    expect(await browserCallOutput().prepare?.('light')).toBeUndefined()
  })
  it('a context the phone keeps paused drops that clip as a step error instead of waiting forever', async () => {
    vi.useFakeTimers(); vi.stubGlobal('AudioContext', class { state = 'interrupted'; resume = () => new Promise<void>(() => undefined); close = async () => undefined })
    const out = browserCallOutput(), a = expect(out.play({ samples: new Float32Array(512), sampleRate: 16_000 }, new AbortController().signal)).rejects.toThrow(CALL_AUDIO_BLOCKED)
    await vi.advanceTimersByTimeAsync(2000); await a; const resumed = out.resume?.(); await vi.advanceTimersByTimeAsync(2000); expect(await resumed).toBe(false)
  })
})

describe('V1: live capture reports phone interruptions', () => {
  it('maps track end/mute and context state changes, resumes, and goes quiet after close', async () => {
    const ctxL = new Map<string, () => void>(), trkL = new Map<string, () => void>(), resume = vi.fn(async () => undefined); let ctxState = 'running'
    vi.stubGlobal('AudioContext', class { get state() { return ctxState }; sampleRate = 48_000; destination = {}; audioWorklet = { addModule: async () => undefined }; resume = resume; close = async () => undefined; addEventListener(t: string, l: () => void) { ctxL.set(t, l) }; removeEventListener(t: string) { ctxL.delete(t) }; createMediaStreamSource() { return { connect() {}, disconnect() {} } }; createGain() { return { gain: { value: 1 }, connect() {} } } })
    vi.stubGlobal('AudioWorkletNode', class { port = { onmessage: null }; connect() {} })
    const track = { stop: vi.fn(), muted: false, readyState: 'live', addEventListener: (t: string, l: () => void) => { trkL.set(t, l) }, removeEventListener: (t: string) => { trkL.delete(t) } }
    vi.stubGlobal('navigator', { mediaDevices: { getUserMedia: async () => ({ getTracks: () => [track], getAudioTracks: () => [track] }) } })
    const capture = await browserLiveCaptureDeps()!.open(new AbortController().signal), events: CaptureInterruption[] = []; capture.onInterruption?.(e => events.push(e))
    trkL.get('mute')?.(); trkL.get('unmute')?.(); ctxState = 'interrupted'; ctxL.get('statechange')?.(); await settle(); ctxState = 'running'; ctxL.get('statechange')?.(); trkL.get('ended')?.()
    expect(events).toEqual(['paused', 'resumed', 'paused', 'resumed', 'lost']); expect(resume).toHaveBeenCalled()
    track.readyState = 'ended'; expect(await capture.resume?.()).toBe(false); capture.close(); expect([ctxL.size, trkL.size]).toEqual([0, 0]); expect(track.stop).toHaveBeenCalled()
  })
})

describe('V7/V15: hold-to-talk gestures', () => {
  it('the talk button disables browser panning so a small finger movement does not cancel it', () => {
    const html = renderEl(<TalkButton voice={{ start: async () => undefined, stop: async () => undefined, cancel: () => undefined }} onTranscript={() => undefined} />)
    expect(html).toContain('touch-action:none'); expect(html).toContain('Hold to talk')
  })
  it('repeats the audio unlock on the release gesture when the press did not count, and stops once it runs', async () => {
    class GestureOutput extends FakeOutput { attempts = 0; override async unlock(): Promise<void> { if (++this.attempts === 1) throw new Error('not a qualifying gesture') } }
    const listeners = new Map<string, () => void>(); vi.stubGlobal('addEventListener', (t: string, l: () => void) => { listeners.set(t, l) }); vi.stubGlobal('removeEventListener', (t: string) => { listeners.delete(t) })
    const output = new GestureOutput(), r = voiceRig({ output }), voice = createPushToTalk({ core: r.core, mic: r.mic, capabilities: r.hub.capabilities, conversationId: () => 'thread-1', levelIntervalMs: 0, newId: () => 'utt-1' })
    await voice.start(); await flush(); expect([output.attempts, r.core.audioReady, [...listeners.keys()].sort()]).toEqual([1, false, ['click', 'keyup', 'pointerup', 'touchend']])
    listeners.get('pointerup')?.(); await flush(); expect([output.attempts, r.core.audioReady, listeners.size]).toEqual([2, true, 0])
    r.core.unlockAudio(); expect(output.attempts).toBe(2); voice.cancel()
  })
})
