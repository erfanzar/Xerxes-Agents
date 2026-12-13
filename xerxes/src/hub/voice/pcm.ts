// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Browser-safe little-endian mono PCM16 helpers shared by Hub and phone. */
const IS_LE = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1

export function floatToPcm16(input: Float32Array): Int16Array {
  const n = input.length, out = new Int16Array(n)
  for (let i = 0; i < n; i += 1) { const s = input[i]!; out[i] = !Number.isFinite(s) ? 0 : s >= 1 ? 0x7fff : s <= -1 ? -0x8000 : Math.round(s * (s < 0 ? 0x8000 : 0x7fff)) }
  return out
}

export function pcm16ToBytes(samples: Int16Array): Uint8Array {
  if (IS_LE) return new Uint8Array(samples.buffer, samples.byteOffset, samples.byteLength).slice()
  const out = new Uint8Array(samples.length * 2), view = new DataView(out.buffer)
  for (let i = 0; i < samples.length; i += 1) view.setInt16(i * 2, samples[i]!, true)
  return out
}

export function bytesToPcm16(bytes: Uint8Array): Int16Array {
  const count = bytes.byteLength >>> 1, out = new Int16Array(count)
  if (IS_LE) { new Uint8Array(out.buffer).set(bytes.subarray(0, count * 2)); return out }
  const view = new DataView(bytes.buffer, bytes.byteOffset, count * 2)
  for (let i = 0; i < count; i += 1) out[i] = view.getInt16(i * 2, true)
  return out
}

export function resamplePcm16(input: Int16Array, fromRate: number, toRate: number): Int16Array {
  if (!Number.isInteger(fromRate) || !Number.isInteger(toRate) || fromRate < 1 || toRate < 1) throw new RangeError('sample rates must be positive integers')
  if (fromRate === toRate || input.length === 0) return input.slice()
  const len = Math.max(1, Math.round((input.length * toRate) / fromRate)), out = new Int16Array(len), ratio = fromRate / toRate, last = input.length - 1
  for (let i = 0; i < len; i += 1) {
    const pos = i * ratio, l = pos >= last ? last : Math.floor(pos), r = l < last ? l + 1 : last, lv = input[l]!
    out[i] = Math.round(lv + (input[r]! - lv) * (pos - l))
  }
  return out
}

export const pcm16DurationMs = (byteLength: number, sampleRate: number): number => (byteLength / 2 / sampleRate) * 1000

export class PcmAggregator {
  private parts: Int16Array[] = []; private samples = 0; private readonly minSamples: number
  constructor(sampleRate: number, targetMs = 60) {
    if (!Number.isInteger(sampleRate) || sampleRate < 8000) throw new RangeError('sampleRate must be an integer of at least 8000')
    if (targetMs < 20 || targetMs > 200) throw new RangeError('targetMs must be from 20 to 200')
    this.minSamples = (sampleRate * targetMs) / 1000
  }
  push(frame: Int16Array): Int16Array | undefined {
    if (frame.length === 0) return undefined
    this.parts.push(frame); this.samples += frame.length
    return this.samples >= this.minSamples ? this.flush() : undefined
  }
  flush(): Int16Array | undefined {
    if (this.samples === 0) return undefined
    const out = new Int16Array(this.samples); let off = 0
    for (const p of this.parts) { out.set(p, off); off += p.length }
    this.parts = []; this.samples = 0; return out
  }
}
