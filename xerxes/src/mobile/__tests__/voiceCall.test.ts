// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, it, vi } from 'vitest'

import { prepareCallSpeech } from '../../client/callSpeech.js'
import { parseSupervisorMessage } from '../../client/hubParsers.js'
import { VOICE_MODELS, tierDownloadBytes, voiceModelFileUrlPath, type VoiceModelTier } from '../../client/voiceModelManifest.js'
import { fetchDecision } from '../pwa/swCore.js'
import { CALL_DIDNT_CATCH, SPEECH_RESTART_LOADING_DELAY_MS } from '../voice/call/engine.js'
import { CALL_SAMPLE_RATE, CallResampler, VadFrames, VadSegmenter, callFetchUrl, chooseCallTier, createCallFetch, fetchCallModelsStatus, matchCallReply, waitForCallReply, type CallReply } from '../voice/call/logic.js'
import type { CallTranscriptionRecovery } from '../voice/call/protocol.js'
import { callFrame as frame, drainMicrotasks, makeCallRig } from './support/mobileHarness.js'

const settle = () => drainMicrotasks(12)
const pushVad = (vad: VadSegmenter, n: number, p: number, speaking = false, v = 0) => { let last: ReturnType<VadSegmenter['push']> | undefined; for (let i = 0; i < n; i++) last = vad.push(frame(v), p, speaking); return last! }
const startRig = async (tier: VoiceModelTier = 'standard', debug = false) => { const f = makeCallRig(); if (debug) f.engine.setDebugCaptureEnabled(true); await f.engine.start(tier); return f }
afterEach(() => vi.useRealTimers())

describe('on-phone audio logic', () => {
  it('starts after 150 ms above 0.5 (short words count), and ends after 700 ms strictly below 0.35', () => {
    const vad = new VadSegmenter()
    for (let i = 0; i < 4; i++) expect(vad.push(frame(), 0.5, false).hearing).toBe(false)
    expect(vad.push(frame(), 0.5, false).hearing).toBe(true)
    for (let i = 0; i < 40; i++) expect(vad.push(frame(), 0.35, false).utterance).toBeUndefined()
    for (let i = 0; i < 21; i++) expect(vad.push(frame(), 0.34, false).utterance).toBeUndefined()
    expect(vad.push(frame(), 0.34, false).utterance?.length).toBeGreaterThan(0)
  })
  it('retains exactly 200 ms of pre-roll plus the entire start-confirmation window', () => {
    const vad = new VadSegmenter(); pushVad(vad, 10, 0.1, false, 0.1); pushVad(vad, 8, 0.8, false, 0.8)
    let utt: Float32Array | undefined; for (let i = 0; i < 22; i++) utt = vad.push(frame(), 0, false).utterance ?? utt
    expect(utt?.length).toBe(3200 + 8 * 512 + 22 * 512); expect(utt?.[3199]).toBeCloseTo(0.1); expect(utt?.[3200]).toBeCloseTo(0.8)
  })
  it('reports exact start/end sample offsets relative to the clip, including pre-roll and excluding end silence', () => {
    const vad = new VadSegmenter(); pushVad(vad, 10, 0.1, false, 0.1); pushVad(vad, 8, 0.8, false, 0.8); pushVad(vad, 21, 0)
    const ended = vad.push(frame(), 0, false)
    expect(ended.offsets).toEqual({ startSample: 3200, endSample: 3200 + 8 * 512, preRollSamples: 3200 }); expect(ended.utterance?.length).toBe(3200 + 8 * 512 + 22 * 512)
    for (let i = 0; i < 938; i++) { const n = vad.push(frame(0.8), 0.8, false); if (n.utterance) expect(n.offsets).toEqual({ startSample: 0, endSample: 30 * CALL_SAMPLE_RATE, preRollSamples: 0 }) }
  })
  it('does not treat short noise bursts as a speech start, but one dip inside a word does not reset it', () => {
    const vad = new VadSegmenter()
    for (let i = 0; i < 100; i++) expect(vad.push(frame(), i % 7 < 4 ? 0.8 : 0.1, false).hearing).toBe(false)
    vad.reset(); for (const p of [0.8, 0.8, 0.8, 0.2, 0.2, 0.8]) expect(vad.push(frame(), p, false).hearing).toBe(false)
    expect(vad.push(frame(), 0.8, false).hearing).toBe(true)
  })
  it('a short word ("yes") becomes a whole utterance including its pre-roll', () => {
    const vad = new VadSegmenter(); pushVad(vad, 10, 0.1, false, 0.1); pushVad(vad, 5, 0.8, false, 0.8)
    let ended: ReturnType<VadSegmenter['push']> | undefined; for (let i = 0; i < 22; i++) { const s = vad.push(frame(), 0, false); if (s.utterance) ended = s }
    expect(ended?.offsets).toEqual({ startSample: 3200, endSample: 3200 + 5 * 512, preRollSamples: 3200 })
  })
  it('needs 250 ms to start an utterance while XERXES speaks, so its own echo blips do not', () => {
    const vad = new VadSegmenter(); for (let i = 0; i < 7; i++) expect(vad.push(frame(), 0.6, true).hearing).toBe(false); expect(vad.push(frame(), 0.6, true).hearing).toBe(true)
  })
  it('caps an utterance at exactly 30 seconds and resets', () => {
    const vad = new VadSegmenter(); let utt: Float32Array | undefined; for (let i = 0; i < 938; i++) utt = vad.push(frame(), 0.8, false).utterance ?? utt
    expect(utt?.length).toBe(30 * CALL_SAMPLE_RATE); expect(vad.push(frame(), 0, false).hearing).toBe(false)
  })
  it('barges in only after about 500 ms of clear, consecutive speech while speaking', () => {
    const vad = new VadSegmenter(); for (let i = 0; i < 40; i++) expect(vad.push(frame(), 0.8, true).bargeIn).toBe(false)
    vad.reset(); for (let i = 0; i < 15; i++) expect(vad.push(frame(), 0.9, true).bargeIn).toBe(false); expect(vad.push(frame(), 0.9, true).bargeIn).toBe(true)
    vad.reset(); for (let i = 0; i < 20; i++) expect(vad.push(frame(), 0.9, false).bargeIn).toBe(false)
  })
  it('rejects invalid VAD frames and rates', () => {
    expect(() => new VadSegmenter().push(new Float32Array(10), 1, false)).toThrow('Invalid VAD frame')
    expect(() => new VadSegmenter().push(frame(), NaN, false)).toThrow('Invalid VAD frame'); expect(() => new CallResampler(0)).toThrow('sample rate')
  })
  it.each([48_000, 44_100, 16_000, 8_000])('resamples %i Hz continuously without callback-boundary drift', rate => {
    const src = new Float32Array(rate).map((_, i) => Math.sin(i / 60)), whole = new CallResampler(rate).push(src), st = new CallResampler(rate), chunks: number[] = []
    for (let s = 0; s < src.length; s += 137) chunks.push(...st.push(src.subarray(s, s + 137)))
    expect(whole.length).toBe(16_000); expect(chunks).toEqual([...whole])
  })
  it('area-averages downsampled input and makes exact VAD frames across worklet chunks', () => {
    expect([...new CallResampler(48_000).push(Float32Array.from([0, 1, 2, 3, 4, 5]))]).toEqual([1, 4])
    const f = new VadFrames(); expect([f.push(new Float32Array(320)).length, f.push(new Float32Array(320)).length, f.push(new Float32Array(384)).length]).toEqual([0, 1, 1])
  })
  it('cleans code, markdown and URLs and bounds sentences without dropping long first sentences', () => {
    expect([prepareCallSpeech('# Hello.\n```ts\nsecret()\n```\nSee [the docs](https://example.com). https://example.com **Great!**'), prepareCallSpeech('```code```'), prepareCallSpeech('a'.repeat(600)).map(v => v.length), prepareCallSpeech('z'.repeat(9000)).join('').length])
      .toEqual([['Hello.', 'See the docs.', 'Great!'], [], [240, 240, 120], 4000])
  })
  it('chooses the low-memory tier, preserves explicit choice and uses manifest download sizes', () => {
    expect([chooseCallTier(undefined), chooseCallTier(4), chooseCallTier(2), chooseCallTier(8, 'light'), chooseCallTier(2, 'standard')]).toEqual(['standard', 'standard', 'light', 'light', 'standard'])
    expect(tierDownloadBytes('standard')).toBeGreaterThan(tierDownloadBytes('light'))
  })
})

describe('same-origin model policy', () => {
  const origin = 'https://hub.example'
  it('rewrites Kokoro’s hard-coded voice URL to the exact pinned same-origin file', () => {
    expect([callFetchUrl(`https://huggingface.co/${VOICE_MODELS.tts.repo}/resolve/main/voices/af_heart.bin`, origin), callFetchUrl('/voice-ort/ort-wasm-simd-threaded.wasm', origin)])
      .toEqual([`${origin}${voiceModelFileUrlPath(VOICE_MODELS.tts, 'voices/af_heart.bin')}`, `${origin}/voice-ort/ort-wasm-simd-threaded.wasm`])
  })
  it.each(['https://evil.example/file', 'http://huggingface.co/model', 'https://huggingface.co.evil/file', 'https://user:pass@huggingface.co/file', 'data:application/wasm,aaa', 'blob:https://hub.example/id', '//evil.example/file', 'https://huggingface.co:8443/file'])('refuses external URL %s', i => { expect(() => callFetchUrl(i, origin)).toThrow('cross-origin') })
  it('does not reinterpret a same-origin double-slash pathname as a protocol-relative external URL', () => { expect(callFetchUrl(`${origin}//evil.example/file`, origin)).toBe(`${origin}//evil.example/file`) })
  it('forces credentials and redirect refusal at the actual fetch boundary', async () => {
    const native = vi.fn(async (_i: RequestInfo | URL, _init?: RequestInit) => new Response('ok')), wrapped = createCallFetch(origin, native)
    await wrapped('/voice-ort/file.wasm', { credentials: 'include', redirect: 'follow' })
    expect(native).toHaveBeenCalledWith(`${origin}/voice-ort/file.wasm`, expect.objectContaining({ credentials: 'same-origin', redirect: 'error' }))
    await expect(wrapped('https://evil.example/file')).rejects.toThrow('cross-origin'); expect(native).toHaveBeenCalledTimes(1)
    await wrapped(new Request(`${origin}/voice-models/file`, { method: 'HEAD', signal: new AbortController().signal }))
    expect(native).toHaveBeenLastCalledWith(`${origin}/voice-models/file`, expect.objectContaining({ method: 'HEAD', signal: expect.any(AbortSignal) }))
  })
  it('keeps optional/unlisted metadata on the Hub to receive a real 404, never a third-party fallback', () => { expect(callFetchUrl(`https://huggingface.co/${VOICE_MODELS.vad.repo}/resolve/main/config.json`, origin)).toBe(`${origin}/voice-models/${VOICE_MODELS.vad.repo}/resolve/main/config.json`) })
  it('never lets the service worker precache/intercept model requests, even a navigation', () => { expect(fetchDecision({ method: 'GET', url: `${origin}/voice-models/x`, origin, mode: 'navigate', shell: new Set(['/voice-models/x']) })).toBe('network') })
  it.each([404, 503, 401])('gives an actionable model-status message on HTTP %i', async s => { await expect(fetchCallModelsStatus(vi.fn<typeof fetch>().mockResolvedValue(new Response('{}', { status: s })))).rejects.toThrow(s === 404 ? 'does not support' : 'unavailable') })
  it('validates enabled and tier data at the boundary', async () => {
    const f = vi.fn<typeof fetch>().mockResolvedValue(Response.json({ enabled: false }))
    await expect(fetchCallModelsStatus(f)).rejects.toThrow('disabled')
    f.mockResolvedValue(Response.json({ enabled: true, tiers: { standard: { bytes: -1, ready: true } } })); await expect(fetchCallModelsStatus(f)).rejects.toThrow('invalid')
    const tiers = { standard: { bytes: 160_000_000, ready: true }, light: { bytes: 32_000_000, ready: false } }
    f.mockResolvedValue(Response.json({ enabled: true, tiers })); await expect(fetchCallModelsStatus(f)).resolves.toEqual(tiers)
  })
})

describe('supervisor reply identity', () => {
  it('preserves causal and thread IDs from the wire', () => { expect(parseSupervisorMessage({ id: 'reply', text: 'Hi', role: 'xerxes', thread_id: 'shared', causal_message_id: 'submit', origin: 'wake' })).toMatchObject({ threadId: 'shared', causalMessageId: 'submit', origin: 'wake' }) })
  it('ignores history, other threads, other causal IDs and non-XERXES messages; falls back for older Hubs', () => {
    const baseline = new Set(['old']), msgs: CallReply[] = [{ id: 'old', role: 'xerxes', text: '' }, { id: 'user', role: 'user', text: '' }, { id: 'other', role: 'xerxes', text: '', causalMessageId: 'other' }, { id: 'private', role: 'xerxes', text: '', threadId: 'autopilot' }, { id: 'wake', role: 'xerxes', text: 'Autopilot woke', origin: 'wake' }, { id: 'causal-wake', role: 'xerxes', text: 'Watch woke', causalMessageId: 'submit', origin: 'wake' }, { id: 'right', role: 'xerxes', text: 'yes', causalMessageId: 'submit', threadId: 'shared' }]
    expect([matchCallReply(msgs, baseline, 'submit', 'shared')?.id, matchCallReply([{ id: 'new', role: 'xerxes', text: 'legacy' }], baseline, 'submit')?.text]).toEqual(['right', 'legacy'])
  })
  it('does not lose a reply that arrives before the submission ACK and cleans up its observer', async () => {
    const msgs: CallReply[] = [], unsub = vi.fn(); let l = () => {}
    await expect(waitForCallReply({ messageId: 'submit', messages: () => msgs, subscribe: n => { l = n; return unsub }, signal: new AbortController().signal, send: async () => { msgs.push({ id: 'new', role: 'xerxes', text: 'Done.', causalMessageId: 'submit' }); l(); return true } })).resolves.toMatchObject({ text: 'Done.' })
    expect(unsub).toHaveBeenCalledOnce()
  })
  it('times out in 120 seconds and does not replay the submitted message', async () => {
    vi.useFakeTimers(); const send = vi.fn(async () => true), a = expect(waitForCallReply({ messageId: 'submit', messages: () => [], subscribe: () => () => undefined, send, signal: new AbortController().signal })).rejects.toThrow('120 seconds')
    await vi.advanceTimersByTimeAsync(120_000); await a; expect(send).toHaveBeenCalledOnce()
  })
  it('rejects failed sends and aborts without a timeout leak', async () => {
    vi.useFakeTimers(); const sig = new AbortController(), input = { messageId: 'submit', messages: () => [], subscribe: () => () => undefined, send: async () => false, signal: sig.signal }
    await expect(waitForCallReply(input)).rejects.toThrow('not accepted')
    const r = waitForCallReply({ ...input, send: async () => true }); sig.abort(); await expect(r).rejects.toThrow('cancelled'); expect(vi.getTimerCount()).toBe(0)
  })
})

describe('call lifecycle with injected fake models (no downloads)', () => {
  it('transcribes, sends a normal message and plays sentence-by-sentence; hang-up releases all resources', async () => {
    const f = await startRig(); expect(f.engine.getSnapshot().phase).toBe('listening'); await f.utterance()
    expect(f.reply).toHaveBeenCalledWith('What needs me?', expect.any(AbortSignal), expect.any(Function), expect.any(String))
    expect(f.engine.getSnapshot()).toMatchObject({ phase: 'speaking', heard: 'What needs me?', reply: 'First sentence. Second sentence.' })
    expect(f.model.synthesize).toHaveBeenCalledTimes(2); expect(f.output.play).toHaveBeenCalledTimes(1)
    f.engine.hangup(); expect(f.close).toHaveBeenCalledOnce(); expect(f.model.dispose).toHaveBeenCalledOnce(); expect(f.output.close).toHaveBeenCalledOnce()
    expect([f.playbackSignal()?.aborted, f.engine.getSnapshot().phase]).toEqual([true, 'idle'])
  })
  it('drops an utterance after a fast speech-runtime recovery, stays loaded/listening, and transcribes/speaks the next one', async () => {
    vi.useFakeTimers(); const f = await startRig('standard', true), phases: string[] = []; f.engine.subscribe(() => phases.push(f.engine.getSnapshot().phase))
    vi.mocked(f.model.transcribe).mockImplementationOnce(async (_s, _a, r) => { r?.restarting(); return null }); await f.utterance()
    expect(f.engine.getSnapshot()).toMatchObject({ phase: 'listening', notice: CALL_DIDNT_CATCH }); expect(phases).not.toContain('loading')
    expect(f.engine.getSnapshot().debugCapture?.transcript).toBe(''); expect(f.reply).not.toHaveBeenCalled(); expect(f.close).not.toHaveBeenCalled(); expect(f.model.dispose).not.toHaveBeenCalled()
    await f.utterance(); expect(f.engine.getSnapshot()).toMatchObject({ phase: 'speaking', heard: 'What needs me?', notice: '' })
    expect(f.reply).toHaveBeenCalledOnce(); expect(f.model.synthesize).toHaveBeenCalledTimes(2); expect(f.output.play).toHaveBeenCalledOnce(); f.engine.hangup(); expect(vi.getTimerCount()).toBe(0)
  })
  it('shows restart loading/progress only after 750 ms, then resumes listening without reopening the mic', async () => {
    vi.useFakeTimers(); const f = await startRig(); let complete = (_t: string | null) => {}, cb: CallTranscriptionRecovery | undefined
    vi.mocked(f.model.transcribe).mockImplementationOnce((_s, _a, r) => { cb = r; r?.restarting(); return new Promise<string | null>(res => { complete = res }) })
    await f.utterance(); expect(f.engine.getSnapshot()).toMatchObject({ phase: 'transcribing', notice: "Didn't catch that — restoring speech…" })
    cb?.progress({ loaded: 100, total: 200 }); await vi.advanceTimersByTimeAsync(SPEECH_RESTART_LOADING_DELAY_MS - 1); expect(f.engine.getSnapshot().phase).toBe('transcribing')
    await vi.advanceTimersByTimeAsync(1); expect(f.engine.getSnapshot()).toMatchObject({ phase: 'loading', progress: { loaded: 100, total: 200 } })
    cb?.progress({ loaded: 180, total: 200 }); expect(f.engine.getSnapshot().progress?.loaded).toBe(180)
    complete(null); await settle(); expect(f.engine.getSnapshot()).toMatchObject({ phase: 'listening', notice: CALL_DIDNT_CATCH })
    cb?.restarting(); cb?.progress({ loaded: 0, total: 200 }); await vi.advanceTimersByTimeAsync(1000)
    expect(f.engine.getSnapshot().phase).toBe('listening'); expect(f.close).not.toHaveBeenCalled(); f.engine.hangup(); expect(vi.getTimerCount()).toBe(0)
  })
  it('hang-up during a speech restart cancels the delayed UI and ignores late progress/completion', async () => {
    vi.useFakeTimers(); const f = await startRig(); let complete = (_t: string | null) => {}, cb: CallTranscriptionRecovery | undefined, sig: AbortSignal | undefined
    vi.mocked(f.model.transcribe).mockImplementationOnce((_s, a, r) => { sig = a; cb = r; r?.restarting(); return new Promise<string | null>(res => { complete = res }) })
    await f.utterance(); f.engine.hangup(); expect([sig?.aborted, vi.getTimerCount()]).toEqual([true, 0])
    cb?.restarting(); cb?.progress({ loaded: 1, total: 1 }); complete('A late transcript must not be sent.'); await settle(); await vi.advanceTimersByTimeAsync(1000)
    expect(f.engine.getSnapshot().phase).toBe('idle'); expect(f.reply).not.toHaveBeenCalled(); expect(f.close).toHaveBeenCalledOnce(); expect(f.model.dispose).toHaveBeenCalledOnce()
  })
  it('ends the call and preserves a clear Light-mode error when the restart budget is exhausted', async () => {
    const f = await startRig(); vi.mocked(f.model.transcribe).mockRejectedValueOnce(new Error('Speech recognition needed 3 restarts within 60 seconds. End this call and choose Light mode.'))
    await f.utterance(); expect(f.engine.getSnapshot()).toMatchObject({ phase: 'error', error: expect.stringContaining('choose Light mode') })
    expect(f.close).toHaveBeenCalledOnce(); expect(f.model.dispose).toHaveBeenCalledOnce(); expect(f.output.close).toHaveBeenCalledOnce(); expect(f.reply).not.toHaveBeenCalled()
  })
  it('does not retain debug audio by default', async () => { const f = await startRig('light'); await f.utterance(); expect(f.engine.getSnapshot().debugCapture).toBeUndefined(); f.engine.hangup() })
  it('retains the exact input before buffer transfer, raw transcript, levels and VAD offsets, with only the last clip', async () => {
    const f = await startRig('light', true)
    vi.mocked(f.model.transcribe).mockImplementation(async s => { const cap = f.engine.getSnapshot().debugCapture; expect(cap?.samples).toEqual(s); expect(cap?.samples).not.toBe(s); structuredClone(s.buffer, { transfer: [s.buffer] }); return '  What needs me?  ' })
    await f.feed(10, 0.1); await f.utterance(); const first = f.engine.getSnapshot().debugCapture!
    expect(first).toMatchObject({ transcript: '  What needs me?  ', sampleRate: 16000, vad: { startSample: 3200, endSample: 3200 + 10 * 512, preRollSamples: 3200 } })
    expect([first.samples.length, first.durationSeconds]).toEqual([3200 + 32 * 512, (3200 + 32 * 512) / 16000])
    expect(first.peak).toBeCloseTo(0.8); expect(first.rms).toBeGreaterThan(0); expect(first.samples[3199]).toBeCloseTo(0.1); expect(first.samples[3200]).toBeCloseTo(0.8)
    expect(f.reply).toHaveBeenCalledWith('What needs me?', expect.any(AbortSignal), expect.any(Function), expect.any(String))
    await f.utterance(); expect(f.engine.getSnapshot().debugCapture?.samples).not.toBe(first.samples); expect(f.engine.getSnapshot().debugCapture?.vad.preRollSamples).toBe(0)
    f.engine.hangup(); expect(f.engine.getSnapshot().debugCapture).toBeUndefined()
  })
  it('clears a capture when disabled and never resurrects one after in-flight transcription completes', async () => {
    const f = await startRig('light', true); let done = (_t: string) => {}
    vi.mocked(f.model.transcribe).mockImplementation(() => new Promise<string>(r => { done = r }))
    await f.utterance(); expect(f.engine.getSnapshot().debugCapture?.transcript).toBeNull()
    f.engine.setDebugCaptureEnabled(false); expect(f.engine.getSnapshot().debugCapture).toBeUndefined()
    f.engine.setDebugCaptureEnabled(true); done('Late transcription'); await settle(); expect(f.engine.getSnapshot().debugCapture).toBeUndefined(); f.engine.hangup()
  })
  it('keeps an empty transcript as evidence but clears pending audio on hang-up or errors', async () => {
    const f = await startRig('light', true); vi.mocked(f.model.transcribe).mockResolvedValue(''); await f.utterance()
    expect(f.engine.getSnapshot().debugCapture?.transcript).toBe(''); expect(f.reply).not.toHaveBeenCalled()
    vi.mocked(f.model.transcribe).mockRejectedValue(new Error('STT failed')); await f.utterance()
    expect([f.engine.getSnapshot().phase, f.engine.getSnapshot().debugCapture]).toEqual(['error', undefined]); f.engine.hangup()
  })
  it('hang-up during transcription clears pending audio even if the model returns late', async () => {
    const f = await startRig('light', true); let done = (_t: string) => {}
    vi.mocked(f.model.transcribe).mockImplementation(() => new Promise<string>(r => { done = r }))
    await f.utterance(); expect(f.engine.getSnapshot().debugCapture).toBeDefined()
    f.engine.hangup(); done('Late transcription'); await settle(); expect(f.engine.getSnapshot().debugCapture).toBeUndefined(); expect(f.reply).not.toHaveBeenCalled()
  })
  it('publishes display-only mic levels and the current sentence; tapping interrupt keeps the call loaded', async () => {
    const f = await startRig(); await f.feed(1, 0.1); expect(f.engine.getSnapshot().inputLevel).toBeCloseTo(0.4)
    await f.utterance(); expect(f.engine.getSnapshot().spokenSentence).toBe('First sentence.')
    f.engine.interrupt(); await settle(); expect([f.engine.getSnapshot().phase, f.playbackSignal()?.aborted]).toEqual(['listening', true])
    expect(f.model.dispose).not.toHaveBeenCalled(); expect(f.close).not.toHaveBeenCalled(); f.engine.hangup()
  })
  it('barge-in aborts playback AND pending synthesis and never plays the remaining sentence', async () => {
    const f = await startRig(); await f.utterance(); const before = vi.mocked(f.output.flush).mock.calls.length
    await f.feed(15, 0.9); expect(f.playbackSignal()?.aborted).toBe(false)
    await f.feed(1, 0.9); expect(f.playbackSignal()?.aborted).toBe(true); expect(f.output.flush).toHaveBeenCalledTimes(before + 1)
    expect(f.model.synthesize).toHaveBeenCalledTimes(2); expect(f.output.play).toHaveBeenCalledTimes(1); expect(f.engine.getSnapshot().phase).toBe('hearing'); f.engine.hangup()
    const p = await startRig(); let synthSig: AbortSignal | undefined
    vi.mocked(p.model.synthesize).mockImplementation(async (_t, s) => { synthSig = s; return new Promise((_r, rej) => { s.addEventListener('abort', () => rej(new Error('cancelled')), { once: true }) }) })
    await p.utterance(); await p.feed(22, 0.9); expect([synthSig?.aborted, p.engine.getSnapshot().phase]).toEqual([true, 'hearing']); expect(p.output.play).not.toHaveBeenCalled(); p.engine.hangup()
  })
  it('mutes processing, resumes, and uses the phone voice in Light mode', async () => {
    const f = await startRig('light'); f.engine.mute(true); await f.utterance(); expect(f.model.transcribe).not.toHaveBeenCalled()
    f.engine.mute(false); await f.utterance(); expect(f.output.speak).toHaveBeenCalledTimes(2); expect(f.model.synthesize).not.toHaveBeenCalled(); expect(f.engine.getSnapshot().phase).toBe('listening'); f.engine.hangup()
  })
  it('displays the once-per-load Kokoro fallback notice and switches all call logic to Light', async () => {
    const f = makeCallRig(); vi.mocked(f.model.load).mockResolvedValue({ tier: 'light', notice: 'Kokoro could not load. Using Light.' })
    await f.engine.start('standard'); expect(f.engine.getSnapshot()).toMatchObject({ tier: 'light', notice: 'Kokoro could not load. Using Light.' })
    await f.utterance(); expect(f.output.speak).toHaveBeenCalled(); expect(f.model.synthesize).not.toHaveBeenCalled(); f.engine.hangup()
  })
  it('releases resources on real errors and preserves the error when the connection drops', async () => {
    const f = await startRig(); f.reply.mockRejectedValue(new Error('The message was refused.'))
    await f.utterance(); f.engine.setConnected(false); expect(f.engine.getSnapshot()).toMatchObject({ phase: 'error', error: 'The message was refused.' })
    expect(f.close).toHaveBeenCalledOnce(); expect(f.model.dispose).toHaveBeenCalledOnce()
  })
  it('survives seconds of slow TTS while independent VAD keeps answering and barges in', async () => {
    vi.useFakeTimers(); const f = await startRig(); let synthSig: AbortSignal | undefined
    vi.mocked(f.model.synthesize).mockImplementation(async (_t, s) => { synthSig = s; return new Promise((res, rej) => { const t = setTimeout(() => res({ samples: frame(), sampleRate: 24_000 }), 5000); s.addEventListener('abort', () => { clearTimeout(t); rej(new Error('cancelled')) }, { once: true }) }) })
    await f.utterance(); const before = vi.mocked(f.model.vad).mock.calls.length
    for (let i = 0; i < 100; i++) { await f.feed(1, 0); await vi.advanceTimersByTimeAsync(32) }
    expect(f.model.vad).toHaveBeenCalledTimes(before + 100); expect(f.engine.getSnapshot().phase).toBe('speaking'); expect(f.model.dispose).not.toHaveBeenCalled()
    await f.feed(22, 0.9); expect([synthSig?.aborted, f.engine.getSnapshot().phase]).toEqual([true, 'hearing']); expect(f.output.play).not.toHaveBeenCalled(); f.engine.hangup()
  })
  it('drops a full VAD backlog rather than hanging up, but fails if VAD itself never answers for 10 s', async () => {
    vi.useFakeTimers(); const f = await startRig(); vi.mocked(f.model.vad).mockImplementation(async () => new Promise<number>(() => undefined))
    await f.feed(100, 0); await vi.advanceTimersByTimeAsync(9999); expect(f.engine.getSnapshot().phase).toBe('listening'); expect(f.model.dispose).not.toHaveBeenCalled()
    await vi.advanceTimersByTimeAsync(1); expect(f.engine.getSnapshot()).toMatchObject({ phase: 'error', error: expect.stringContaining('VAD stopped responding') }); expect(f.model.dispose).toHaveBeenCalledOnce()
  })
  it.each([false, true])('keeps the call loaded at reply timeout; late reply is spoken only without new speech (new speech: %s)', async newSpeech => {
    vi.useFakeTimers(); const f = makeCallRig(), msgs: CallReply[] = [], unsub = vi.fn(); let l = () => {}
    f.reply.mockImplementation((_t, signal, onTimeout) => waitForCallReply({ messageId: 'submit', messages: () => msgs, subscribe: n => { l = n; return unsub }, send: async () => true, signal, onTimeout }))
    await f.engine.start('light'); await f.utterance(); await vi.advanceTimersByTimeAsync(120_000); await settle()
    expect(f.engine.getSnapshot()).toMatchObject({ phase: 'listening', notice: expect.stringContaining('still working') })
    expect(f.close).not.toHaveBeenCalled(); expect(f.model.dispose).not.toHaveBeenCalled(); expect(f.output.speak).toHaveBeenCalledWith(expect.stringContaining('still working'), expect.any(AbortSignal))
    if (newSpeech) await f.feed(8, 0.9); msgs.push({ id: 'late', role: 'xerxes', text: 'Late answer.', causalMessageId: 'submit' }); l(); await settle()
    expect(f.output.speak).toHaveBeenCalledTimes(newSpeech ? 1 : 2); if (!newSpeech) expect(f.engine.getSnapshot().reply).toBe('Late answer.')
    f.engine.hangup(); expect(unsub).toHaveBeenCalledOnce()
  })
  it('hangs up after 60 seconds hidden, cancels that timer on return', async () => {
    vi.useFakeTimers(); const f = await startRig()
    f.engine.visibility(true); await vi.advanceTimersByTimeAsync(59_999); expect(f.close).not.toHaveBeenCalled()
    f.engine.visibility(false); await vi.advanceTimersByTimeAsync(60_000); expect(f.close).not.toHaveBeenCalled()
    f.engine.visibility(true); await vi.advanceTimersByTimeAsync(60_000); expect(f.close).toHaveBeenCalledOnce(); expect(f.model.dispose).toHaveBeenCalledOnce()
  })
  it('opens the microphone inside the tap, before the download, and releases it when a loading call is hung up', async () => {
    const f = makeCallRig(); let ready: (() => void) | undefined
    vi.mocked(f.model.load).mockImplementation(async tier => { await new Promise<void>(r => { ready = r }); return { tier } })
    const start = f.engine.start('standard'); await settle(); expect(f.engine.getSnapshot().phase).toBe('loading')
    f.engine.hangup(); expect(f.close).toHaveBeenCalledOnce(); ready?.(); await start
    expect(f.engine.getSnapshot().phase).toBe('idle'); expect(f.model.dispose).toHaveBeenCalledOnce(); expect(f.close).toHaveBeenCalledOnce()
  })
})
