// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it, vi } from 'vitest'

import type { HubTranscriber } from '../voice/hubTranscriber.js'
import type { LiveCapture } from '../voice/liveCapture.js'
import { createPhoneDictation, splitDictation } from '../voice/phoneDictation.js'

const loud = (length: number): Float32Array => new Float32Array(length).fill(0.3)

function rig() {
  let frame = (_s: Float32Array): void => {}
  const close = vi.fn()
  const open = vi.fn(async (): Promise<LiveCapture> => ({ sampleRate: 16_000, onFrame: next => { frame = next }, close }))
  const transcribe = vi.fn<HubTranscriber['transcribe']>(async () => ' hello ')
  return { voice: createPhoneDictation({ capture: { open }, speech: { transcribe } }), open, close, transcribe, feed: (s: Float32Array) => frame(s) }
}

describe('dictation recognized on the Hub Mac', () => {
  it('closes the microphone, sends the recording once and returns its text', async () => {
    const r = rig()
    await r.voice.start(); r.feed(loud(16_000)); expect(r.transcribe).not.toHaveBeenCalled()
    expect(await r.voice.stop()).toBe('hello')
    expect(r.close).toHaveBeenCalledOnce(); expect(r.transcribe).toHaveBeenCalledOnce(); expect(r.transcribe.mock.calls[0]![0]).toHaveLength(16_000)
  })
  it('sends nothing for silence or a tap', async () => {
    const r = rig()
    await r.voice.start(); r.feed(new Float32Array(16_000)); expect(await r.voice.stop()).toBeUndefined()
    await r.voice.start(); r.feed(loud(100)); expect(await r.voice.stop()).toBeUndefined()
    expect(r.transcribe).not.toHaveBeenCalled()
  })
  it('passes on why speech failed, tries nothing else, and works again on the next recording', async () => {
    const r = rig(); r.transcribe.mockRejectedValueOnce(new Error('Could not reach your Mac.'))
    await r.voice.start(); r.feed(loud(16_000)); await expect(r.voice.stop()).rejects.toThrow('Could not reach your Mac.')
    expect(r.transcribe).toHaveBeenCalledOnce()
    await r.voice.start(); r.feed(loud(16_000)); expect(await r.voice.stop()).toBe('hello')
  })
  it('closes the microphone on cancel, and when the microphone opens too late', async () => {
    const r = rig()
    await r.voice.start(); r.voice.cancel(); expect(r.close).toHaveBeenCalledOnce(); expect(await r.voice.stop()).toBeUndefined()
    const late = r.voice.start(); r.voice.cancel()
    await expect(late).rejects.toThrow('cancelled'); expect(r.close).toHaveBeenCalledTimes(2)
  })
  it('stops recognition in progress when a call takes over, and can record again', async () => {
    const r = rig()
    r.transcribe.mockImplementationOnce((_s, signal) => new Promise((_r, reject) => { signal.addEventListener('abort', () => reject(new Error('cancelled'))) }))
    await r.voice.start(); r.feed(loud(16_000))
    const text = r.voice.stop(); r.voice.release!()
    await expect(text).rejects.toThrow('cancelled')
    await r.voice.start(); r.feed(loud(16_000)); expect(await r.voice.stop()).toBe('hello')
  })
  it('sends a long recording in parts, cut at the quietest moment, and loses no audio', async () => {
    const samples = loud(40 * 16_000); samples.fill(0, 27 * 16_000, 27 * 16_000 + 1600)
    expect(splitDictation(samples).map(p => p.length)).toEqual([27 * 16_000 + 800, 13 * 16_000 - 800])
    const r = rig(); r.transcribe.mockResolvedValueOnce('first').mockResolvedValueOnce('second')
    await r.voice.start(); r.feed(samples); expect(await r.voice.stop()).toBe('first second')
  })
})
