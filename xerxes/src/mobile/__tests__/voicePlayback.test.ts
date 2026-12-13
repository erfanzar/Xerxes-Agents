// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { PlaybackError, ResponsePlayback, createWebAudioOutput, type AudioContextLike } from '../voice/playback.js'
import { FakeOutput, flush, ttsFrame, ttsFrameBytes, voiceRig } from './voiceFakes.js'

function playbackRig(start = false) {
  const output = new FakeOutput(), events: string[] = []
  const playback = new ResponsePlayback(output, {
    started: (id, g) => events.push(`started:${id}:${g}`), ended: (id, g) => events.push(`ended:${id}:${g}`), failed: (id, _g, err) => events.push(`failed:${id}:${err.kind}`),
  })
  if (start) playback.start({ responseId: 'r1', generation: 1, codec: 'mp3' })
  return { output, events, playback }
}

describe('ResponsePlayback', () => {
  it('accepts frames only for the current response and generation, in order', () => {
    const { playback, output } = playbackRig()
    expect(playback.frame(ttsFrame(1, 0, [1], { clipEnd: true }))).toBe(false)
    playback.start({ responseId: 'r1', generation: 1, codec: 'mp3' })
    expect([playback.frame(ttsFrame(2, 0, [1], { clipEnd: true })), playback.frame(ttsFrame(1, 0, [1], { clipEnd: true })), playback.frame(ttsFrame(1, 0, [1], { clipEnd: true })), output.scheduled.length]).toEqual([false, true, false, 1])
  })
  it('assembles a container clip from several frames before scheduling it', () => {
    const { playback, output } = playbackRig(); playback.start({ responseId: 'r1', generation: 3, codec: 'mp3' })
    playback.frame(ttsFrame(3, 0, [1, 2])); playback.frame(ttsFrame(3, 1, [3])); expect(output.scheduled).toHaveLength(0)
    playback.frame(ttsFrame(3, 2, [], { clipEnd: true }))
    expect([output.scheduled.length, [...output.scheduled[0]!.clip.bytes], output.scheduled[0]?.clip.codec]).toEqual([1, [1, 2, 3], 'mp3'])
  })
  it('schedules every PCM16 frame with the negotiated sample rate', () => {
    const { playback, output } = playbackRig(); playback.start({ responseId: 'r1', generation: 1, codec: 'pcm16', sampleRate: 24_000 })
    playback.frame(ttsFrame(1, 0, [0, 0, 1, 1], { codec: 'pcm16', clipEnd: true })); playback.frame(ttsFrame(1, 1, [], { codec: 'pcm16', clipEnd: true }))
    expect(output.scheduled).toHaveLength(1); expect(output.scheduled[0]?.clip).toMatchObject({ codec: 'pcm16', sampleRate: 24_000 })
  })
  it('reports started on the first sound and ended only after the stream ended and the last clip finished', async () => {
    const { playback, output, events } = playbackRig(true)
    playback.frame(ttsFrame(1, 0, [1], { clipEnd: true })); playback.frame(ttsFrame(1, 1, [2], { clipEnd: true }))
    output.scheduled[0]?.start(); output.scheduled[0]?.start(); expect([events, playback.playing]).toEqual([['started:r1:1'], true])
    output.scheduled[0]?.finish(); output.scheduled[1]?.finish(); await flush(); expect(events).toEqual(['started:r1:1'])
    playback.end({ responseId: 'r1', generation: 1, interrupted: false }); expect([events, playback.activeResponse]).toEqual([['started:r1:1', 'ended:r1:1'], undefined])
  })
  it('does not report ended for a response that never sounded', async () => {
    const { playback, output, events } = playbackRig(true); playback.end({ responseId: 'r1', generation: 1, interrupted: false })
    expect([events, output.scheduled.length, playback.activeResponse]).toEqual([[], 0, undefined])
  })
  it('interrupt flushes the device, aborts what was scheduled and rejects later frames and events', async () => {
    const { playback, output, events } = playbackRig(true); playback.frame(ttsFrame(1, 0, [1], { clipEnd: true }))
    const scheduled = output.scheduled[0]!; playback.interrupt()
    expect([output.flushes, scheduled.signal.aborted, playback.frame(ttsFrame(1, 1, [2], { clipEnd: true }))]).toEqual([1, true, false])
    scheduled.start(); scheduled.finish(); playback.end({ responseId: 'r1', generation: 1, interrupted: false }); await flush()
    expect(events).toEqual([]); playback.interrupt(); expect(output.flushes).toBe(1)
  })
  it('an interrupted end from the Hub flushes, and an end for another response is ignored', () => {
    const { playback, output } = playbackRig(); playback.start({ responseId: 'r2', generation: 2, codec: 'mp3' })
    playback.end({ responseId: 'r1', generation: 2, interrupted: true }); playback.end({ responseId: 'r2', generation: 1, interrupted: true })
    expect(output.flushes).toBe(0); playback.end({ responseId: 'r2', generation: 2, interrupted: true }); expect(output.flushes).toBe(1)
  })
  it('a new response replaces the old one and flushes it', () => {
    const { playback, output } = playbackRig(true); playback.start({ responseId: 'r2', generation: 2, codec: 'mp3' })
    expect([output.flushes, playback.activeResponse, playback.frame(ttsFrame(1, 0, [1], { clipEnd: true }))]).toEqual([1, { responseId: 'r2', generation: 2 }, false])
  })
  it('an out-of-order frame fails the response and flushes', () => {
    const { playback, output, events } = playbackRig(true)
    expect([playback.frame(ttsFrame(1, 3, [1], { clipEnd: true })), events, output.flushes, playback.activeResponse]).toEqual([false, ['failed:r1:decode'], 1, undefined])
  })
  it('a browser that blocks sound (autoplay) fails the response with a typed error', async () => {
    const { playback, output, events } = playbackRig(true); playback.frame(ttsFrame(1, 0, [1], { clipEnd: true }))
    output.scheduled[0]?.fail(new PlaybackError('blocked', 'blocked')); await flush()
    expect([events, output.flushes]).toEqual([['failed:r1:blocked'], 1]); playback.end({ responseId: 'r1', generation: 1, interrupted: false }); expect(events).toHaveLength(1)
  })
  it('any other device failure becomes a decode error', async () => {
    const { playback, output, events } = playbackRig(true); playback.frame(ttsFrame(1, 0, [1], { clipEnd: true }))
    output.scheduled[0]?.fail(new Error('device exploded')); await flush(); expect(events).toEqual(['failed:r1:decode'])
  })
})

describe('Hub speech through the voice client core', () => {
  const started = async () => {
    const output = new FakeOutput(), rig = voiceRig({ output }); await rig.core.ensureLink()
    rig.hub.socket.server({ type: 'audio_start', response_id: 'r1', generation: 3, delivery: 'buffered', codec: 'mp3' }); return { ...rig, output }
  }
  it('plays a buffered clip and ends the orb when playback ends, not when the stream does', async () => {
    const { hub, output, state } = await started(); expect(state.getSnapshot().phase).toBe('buffering')
    hub.socket.serverFrame(ttsFrameBytes(3, 0, [1, 2])); hub.socket.serverFrame(ttsFrameBytes(3, 1, [3], { clipEnd: true, final: true }))
    expect(output.scheduled).toHaveLength(1); output.scheduled[0]?.start(); expect(state.getSnapshot().phase).toBe('speaking')
    hub.socket.server({ type: 'audio_end', response_id: 'r1', generation: 3, interrupted: false }); expect(state.getSnapshot().phase).toBe('speaking')
    output.scheduled[0]?.finish(); await flush(); expect(state.getSnapshot()).toMatchObject({ phase: 'idle', responseId: undefined })
  })
  it('interrupt flushes playback, tells the Hub, and late audio for that response is stale', async () => {
    const { hub, output, state, core } = await started()
    hub.socket.serverFrame(ttsFrameBytes(3, 0, [1], { clipEnd: true })); const first = output.scheduled[0]!; core.interruptPlayback()
    expect([output.flushes, first.signal.aborted, state.getSnapshot().phase]).toEqual([1, true, 'interrupted'])
    expect(hub.socket.ofType('interrupt')).toEqual([expect.objectContaining({ response_id: 'r1' })])
    hub.socket.serverFrame(ttsFrameBytes(3, 1, [2], { clipEnd: true })); first.start(); first.finish(); await flush()
    expect([output.scheduled.length, state.getSnapshot().phase, hub.socket.controls.map(m => m.type)]).toEqual([1, 'interrupted', ['interrupt']])
  })
  it('blocked autoplay fails the orb with the tap-to-allow recovery and tells the Hub to stop sending', async () => {
    const { hub, output, state } = await started(); hub.socket.serverFrame(ttsFrameBytes(3, 0, [1], { clipEnd: true }))
    output.scheduled[0]?.fail(new PlaybackError('blocked', 'The browser blocked sound.')); await flush()
    expect(state.getSnapshot()).toMatchObject({ phase: 'failed', failure: { code: 'VOICE_BLOCKED' } })
    expect(state.getSnapshot().failure?.recovery).toContain('Tap the button'); expect(hub.socket.ofType('interrupt')).toHaveLength(1)
  })
  it('a frame for an unknown generation is dropped', async () => {
    const { hub, output } = await started(); hub.socket.serverFrame(ttsFrameBytes(9, 0, [1], { clipEnd: true })); expect(output.scheduled).toHaveLength(0)
  })
  it('a dropped link ends playback and the orb', async () => {
    const { hub, output, state } = await started(); hub.socket.drop(); expect([output.flushes, state.getSnapshot().phase]).toEqual([1, 'buffering'])
  })
})

describe('Web Audio output', () => {
  const mkSource = () => { const s = { buffer: null as unknown, onended: null as (() => void) | null, started: false, stopped: false, connect() {}, start() { s.started = true }, stop() { s.stopped = true } }; return s }
  const context = (over: Partial<AudioContextLike> = {}): AudioContextLike => ({
    state: 'running', currentTime: 0, destination: {} as AudioNode, resume: async () => undefined, decodeAudioData: async () => { throw new Error('bad data') },
    createBuffer: (_c: number, len: number, rate: number) => ({ duration: len / rate, getChannelData: () => new Float32Array(len) }) as unknown as AudioBuffer,
    createBufferSource: () => mkSource() as unknown as AudioBufferSourceNode, ...over,
  })
  it('reports blocked sound when the context cannot resume', async () => {
    const res = await createWebAudioOutput(context({ state: 'suspended', resume: async () => { throw new Error('gesture required') } })).schedule({ codec: 'pcm16', bytes: new Uint8Array(4), sampleRate: 24_000 }, new AbortController().signal, () => undefined).catch((e: unknown) => e)
    expect(res).toBeInstanceOf(PlaybackError); expect(res).toMatchObject({ kind: 'blocked' })
    await expect(createWebAudioOutput(context({ state: 'suspended' })).schedule({ codec: 'pcm16', bytes: new Uint8Array(4) }, new AbortController().signal, () => undefined)).rejects.toMatchObject({ kind: 'blocked' })
  })
  it('reports a decode error for audio the browser cannot decode', async () => {
    await expect(createWebAudioOutput(context()).schedule({ codec: 'mp3', bytes: new Uint8Array(4) }, new AbortController().signal, () => undefined)).rejects.toMatchObject({ kind: 'decode' })
  })
  it('flush stops what is sounding and resolves it without reporting a start for an aborted clip', async () => {
    const created: ReturnType<typeof mkSource>[] = [], abort = new AbortController(); let started = 0
    const output = createWebAudioOutput(context({ createBufferSource: () => { const s = mkSource(); created.push(s); return s as unknown as AudioBufferSourceNode } }))
    const done = output.schedule({ codec: 'pcm16', bytes: new Uint8Array(480), sampleRate: 24_000 }, abort.signal, () => { started += 1 })
    await flush(2); expect(created[0]?.started).toBe(true); abort.abort(); output.flush(); await done; expect(created[0]?.stopped).toBe(true); await flush(8); expect(started).toBe(0)
  })
})
