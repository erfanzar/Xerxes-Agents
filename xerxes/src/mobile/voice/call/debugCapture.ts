// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { CALL_SAMPLE_RATE, type VadUtteranceOffsets } from './logic.js'

export const MAX_DEBUG_UTTERANCE_SAMPLES = 30 * CALL_SAMPLE_RATE

export interface AudioLevelStats { readonly durationSeconds: number; readonly peak: number; readonly rms: number }
export interface CallDebugCapture extends AudioLevelStats {
  readonly samples: Float32Array
  readonly sampleRate: typeof CALL_SAMPLE_RATE
  readonly transcript: string | null
  readonly vad: VadUtteranceOffsets
}

export function audioLevelStats(samples: Float32Array, sampleRate = CALL_SAMPLE_RATE): AudioLevelStats {
  if (!Number.isFinite(sampleRate) || sampleRate <= 0) throw new Error('Invalid audio sample rate.')
  let peak = 0
  let energy = 0
  for (const raw of samples) {
    const sample = Number.isFinite(raw) ? raw : 0
    peak = Math.max(peak, Math.abs(sample))
    energy += sample * sample
  }
  return { durationSeconds: samples.length / sampleRate, peak, rms: samples.length ? Math.sqrt(energy / samples.length) : 0 }
}

export function createDebugCapture(samples: Float32Array, vad: VadUtteranceOffsets): CallDebugCapture {
  if (samples.length > MAX_DEBUG_UTTERANCE_SAMPLES) throw new Error('Debug audio exceeds 30 seconds.')
  return { samples: samples.slice(), sampleRate: CALL_SAMPLE_RATE, transcript: null, vad: { ...vad }, ...audioLevelStats(samples) }
}

export function encodeDebugWav(samples: Float32Array): ArrayBuffer {
  if (samples.length > MAX_DEBUG_UTTERANCE_SAMPLES) throw new Error('Debug audio exceeds 30 seconds.')
  const dataBytes = samples.length * 2
  const buffer = new ArrayBuffer(44 + dataBytes)
  const view = new DataView(buffer)
  const text = (off: number, s: string): void => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)) }
  text(0, 'RIFF'); view.setUint32(4, 36 + dataBytes, true); text(8, 'WAVE'); text(12, 'fmt ')
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true)
  view.setUint32(24, CALL_SAMPLE_RATE, true); view.setUint32(28, CALL_SAMPLE_RATE * 2, true)
  view.setUint16(32, 2, true); view.setUint16(34, 16, true); text(36, 'data'); view.setUint32(40, dataBytes, true)
  for (let i = 0; i < samples.length; i++) {
    const raw = samples[i]!
    const s = Number.isFinite(raw) ? Math.max(-1, Math.min(1, raw)) : 0
    view.setInt16(44 + i * 2, Math.round(s * (s < 0 ? 32768 : 32767)), true)
  }
  return buffer
}
