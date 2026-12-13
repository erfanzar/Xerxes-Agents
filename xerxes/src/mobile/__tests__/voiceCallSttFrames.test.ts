// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { STT_FRAME_SAMPLES, padToSttFrames } from '../voice/call/logic.js'

describe('speech-to-text input length', () => {
  it('pads to a whole number of 80-sample encoder frames, which Moonshine Streaming needs to not crash', () => {
    const samples = Float32Array.from({ length: 81_466 }, (_, i) => Math.sin(i / 10)), padded = padToSttFrames(samples)
    expect([padded.length % STT_FRAME_SAMPLES, padded.length]).toEqual([0, 81_520])
    expect(padded.subarray(0, samples.length)).toEqual(samples)
    expect(padded.subarray(samples.length).every(v => v === 0)).toBe(true)
  })
  it('leaves an aligned clip untouched and handles one extra sample', () => {
    const aligned = new Float32Array(44_400)
    expect(padToSttFrames(aligned)).toBe(aligned)
    expect([padToSttFrames(new Float32Array(44_401)).length, padToSttFrames(new Float32Array(0)).length]).toEqual([44_480, 0])
  })
})
