// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { CALL_SAMPLE_RATE, CallResampler, VAD_FRAME_SAMPLES } from './logic.js'
import type { CallAudio } from './protocol.js'

/** Chromium's capture AEC is the first line of defence. Reject residual
 * playback by matching delayed PCM before Silero, including the speaker tail.
 * Unlike a half-duplex gate this keeps unrelated speech available for barge-in. */
export class PlaybackGuard {
  private recent: { start: number; end: number; samples: Float32Array }[] = []
  constructor(private readonly now = () => performance.now()) {}

  start(audio: CallAudio, delayMs = 0): void {
    // Capture frames can straddle the start or end of the output.
    const pcm = new CallResampler(audio.sampleRate).push(audio.samples)
    const samples = new Float32Array(pcm.length + 2 * VAD_FRAME_SAMPLES)
    samples.set(pcm, VAD_FRAME_SAMPLES)
    const start = this.now() + delayMs
    this.recent = [...this.recent.slice(-2), { start, end: start + pcm.length / 16, samples }]
  }

  /** Keep a contiguous reference across the 80 ms packet boundaries. The
   * Web Audio schedule, not the speed of inference, determines the offset. */
  append(audio: CallAudio, delayMs: number): void {
    const current = this.recent.at(-1)
    if (!current) return this.start(audio, delayMs)
    const gap = this.now() + delayMs - current.end
    const offset = VAD_FRAME_SAMPLES + Math.round((current.end - current.start + (gap > 12 ? gap : 0)) * 16)
    const pcm = new CallResampler(audio.sampleRate).push(audio.samples)
    const required = offset + pcm.length + VAD_FRAME_SAMPLES
    if (required > current.samples.length) {
      const larger = new Float32Array(Math.max(required, current.samples.length * 2))
      larger.set(current.samples)
      current.samples = larger
    }
    current.samples.set(pcm, offset)
    current.end = current.start + (offset + pcm.length - VAD_FRAME_SAMPLES) / 16
  }

  stop(): void {
    const current = this.recent.at(-1)
    if (!current) return
    current.end = Math.max(current.start, Math.min(current.end, this.now()))
    current.samples.fill(0, VAD_FRAME_SAMPLES + Math.ceil((current.end - current.start) * 16))
  }

  matches(frame: Float32Array): boolean {
    const now = this.now()
    let power = 0
    for (let i = 0; i < frame.length; i += 4) power += frame[i]! ** 2
    if (power < 1e-7) return false
    for (const { start, end, samples } of this.recent) {
      if (now > end + 520 || now < start) continue
      const cursor = VAD_FRAME_SAMPLES + Math.round((now - start) * CALL_SAMPLE_RATE / 1000)
      const last = Math.min(samples.length - frame.length, cursor + 320)
      // Check odd and even sample offsets. Text alone cannot distinguish
      // playback from the owner deliberately repeating the same command.
      for (let offset = Math.max(0, cursor - CALL_SAMPLE_RATE / 2 - frame.length); offset <= last; offset++) {
        let ref = 0, cross = 0
        for (let i = 0; i < frame.length; i += 4) {
          const sample = samples[offset + i]!
          ref += sample * sample
          cross += sample * frame[i]!
        }
        // Require the output to explain most of this frame's energy.
        // Partial correlation is expected when someone speaks over it.
        if (ref > 1e-7 && cross * cross > 0.5 * ref * power) return true
      }
    }
    return false
  }
}
