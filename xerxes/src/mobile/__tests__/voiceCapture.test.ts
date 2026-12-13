// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { MicrophoneError, classifyMediaError, startCapture, type CaptureOptions, type MicrophoneDeps } from '../voice/capture.js'
import { chooseRecorderFormat } from '../voice/mime.js'
import { FakeTimers } from './fakes.js'
import { FakeMic, deferred, flush } from './voiceFakes.js'

const setup = (over: Partial<CaptureOptions> = {}) => {
  const chunks: Uint8Array[] = [], limits: string[] = [], errors: Error[] = [], abort = new AbortController(), timers = new FakeTimers()
  const options: CaptureOptions = { maxSeconds: 60, maxBytes: 1000, signal: abort.signal, timers, onChunk: b => { chunks.push(b) }, onLimit: r => { limits.push(r) }, onError: e => { errors.push(e) }, ...over }
  return { options, chunks, limits, errors, abort, timers }
}

describe('recorder format negotiation', () => {
  const supports = (...types: string[]) => (t: string) => types.includes(t)
  it('prefers WebM/Opus, then MP4/AAC for Safari, then Ogg/Opus', () => {
    expect(chooseRecorderFormat(supports('audio/webm;codecs=opus', 'audio/mp4'))).toEqual({ mimeType: 'audio/webm;codecs=opus', codec: 'webm-opus' })
    expect(chooseRecorderFormat(supports('audio/mp4'))).toEqual({ mimeType: 'audio/mp4', codec: 'mp4-aac' })
    expect(chooseRecorderFormat(supports('audio/mp4;codecs=mp4a.40.2', 'audio/mp4'))?.mimeType).toBe('audio/mp4;codecs=mp4a.40.2')
    expect(chooseRecorderFormat(supports('audio/ogg;codecs=opus'))).toEqual({ mimeType: 'audio/ogg;codecs=opus', codec: 'ogg-opus' })
    expect(chooseRecorderFormat(supports('audio/webm'))).toEqual({ mimeType: 'audio/webm', codec: 'webm-opus' })
  })
  it('returns nothing when no accepted format is supported, and treats a throwing probe as unsupported', () => {
    expect([chooseRecorderFormat(supports()), chooseRecorderFormat(() => { throw new Error('boom') }), chooseRecorderFormat(supports('audio/webm;codecs=opus'), ['mp4-aac'])]).toEqual([undefined, undefined, undefined])
  })
})

describe('microphone errors', () => {
  it('classifies permission denial separately from a missing or busy device', () => {
    expect(classifyMediaError({ name: 'NotAllowedError' })).toMatchObject({ kind: 'denied' })
    expect(classifyMediaError({ name: 'SecurityError' })).toMatchObject({ kind: 'denied' })
    expect(classifyMediaError({ name: 'NotFoundError' })).toMatchObject({ kind: 'unavailable' })
    expect(classifyMediaError({ name: 'NotReadableError' }).message).toContain('busy')
    expect(classifyMediaError('weird')).toMatchObject({ kind: 'unavailable' })
    expect(classifyMediaError({ name: 'NotAllowedError' }).message).toContain('denied')
  })
})

describe('startCapture', () => {
  it('checks the format before touching the microphone', async () => {
    const mic = new FakeMic(); mic.supported.clear(); await expect(startCapture(mic, setup().options)).rejects.toMatchObject({ kind: 'format' }); expect(mic.opened).toBe(0)
  })
  it('surfaces permission denial and opens nothing else', async () => {
    const mic = new FakeMic(); mic.denied = { name: 'NotAllowedError' }; await expect(startCapture(mic, setup().options)).rejects.toMatchObject({ kind: 'denied' }); expect(mic.recorders).toHaveLength(0)
  })
  it('releases a permission grant that arrives after cancel and never records', async () => {
    const mic = new FakeMic(), gate = deferred(); mic.gate = gate.promise; const { options, abort } = setup()
    const outcome = startCapture(mic, options).then(() => 'started', (e: unknown) => e); await flush(); abort.abort(); gate.resolve()
    expect(await outcome).toMatchObject({ kind: 'cancelled' }); expect([mic.streams[0]?.track.stopped, mic.recorders.length]).toEqual([1, 0])
  })
  it('delivers chunks in order and clamps the slice length to 250-1000 ms', async () => {
    const mic = new FakeMic(), { options, chunks } = setup({ sliceMs: 50 }); await startCapture(mic, options); expect(mic.recorders[0]?.startedWith).toBe(250)
    for (const c of [[1], [2, 2], [], [3, 3, 3]]) mic.recorders[0]?.emit(c)
    await flush(); expect(chunks.map(c => c.byteLength)).toEqual([1, 2, 3])
    const other = new FakeMic(); await startCapture(other, setup({ sliceMs: 5000 }).options); expect(other.recorders[0]?.startedWith).toBe(1000)
    const def = new FakeMic(); await startCapture(def, setup().options); expect(def.recorders[0]?.startedWith).toBe(500)
  })
  it('stop delivers pending chunks, stops the recorder and releases every track', async () => {
    const mic = new FakeMic(), { options, chunks } = setup(), session = await startCapture(mic, options)
    expect(session.format.codec).toBe('webm-opus'); mic.recorders[0]?.emit([1, 2, 3]); await session.stop()
    expect([chunks.length, mic.recorders[0]?.state, mic.streams[0]?.track.stopped]).toEqual([1, 'inactive', 1])
  })
  it('cancel drops chunks that were still being read and releases the microphone', async () => {
    const mic = new FakeMic(), { options, chunks } = setup(), session = await startCapture(mic, options)
    mic.recorders[0]?.emit([1, 2, 3]); session.cancel(); await flush()
    expect([chunks.length, mic.streams[0]?.track.stopped, mic.recorders[0]?.state]).toEqual([0, 1, 'inactive'])
  })
  it('stops at the size limit without delivering the chunk that crossed it', async () => {
    const mic = new FakeMic(), { options, chunks, limits } = setup({ maxBytes: 5 }); await startCapture(mic, options)
    mic.recorders[0]?.emit([1, 2, 3, 4]); mic.recorders[0]?.emit([5, 6, 7, 8]); await flush()
    expect([chunks.length, limits, mic.recorders[0]?.state]).toEqual([1, ['size'], 'inactive'])
  })
  it('stops at the time limit', async () => {
    const mic = new FakeMic(), { options, limits, timers } = setup({ maxSeconds: 5 }); await startCapture(mic, options)
    timers.advance(4999); expect(limits).toEqual([]); timers.advance(2); expect([limits, mic.recorders[0]?.state]).toEqual([['time'], 'inactive'])
  })
  it('releases the microphone when the recorder cannot be created or started', async () => {
    const noRec = new FakeMic(); noRec.createRecorder = () => { throw new Error('no recorder') }
    await expect(startCapture(noRec, setup().options)).rejects.toMatchObject({ kind: 'unsupported' }); expect(noRec.streams[0]?.track.stopped).toBe(1)
    const noStart = new FakeMic(); noStart.onCreate = r => { r.start = () => { throw new Error('cannot start') } }
    await expect(startCapture(noStart, setup().options)).rejects.toBeInstanceOf(MicrophoneError); expect(noStart.streams[0]?.track.stopped).toBe(1)
  })
  it('reports recorder errors', async () => {
    const mic = new FakeMic(), { options, errors } = setup(); await startCapture(mic, options); mic.recorders[0]?.onerror?.()
    expect(errors).toHaveLength(1); expect(errors[0]?.message).toContain('failed')
  })
  it('reads the input level from the meter and closes it on release; a failing meter reads zero', async () => {
    const mic = new FakeMic(); let closed = 0, throwing = false
    const deps: MicrophoneDeps = { getUserMedia: () => mic.getUserMedia(), createRecorder: (s, m) => mic.createRecorder(s, m), isTypeSupported: m => mic.isTypeSupported(m), level: () => ({ read: () => { if (throwing) throw new Error('x'); return 0.5 }, close: () => { closed += 1 } }) }
    const session = await startCapture(deps, setup().options); expect(session.level()).toBe(0.5)
    throwing = true; expect(session.level()).toBe(0); session.cancel(); expect(closed).toBe(1)
  })
})
