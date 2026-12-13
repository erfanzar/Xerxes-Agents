// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { VOICE_LIMITS, VoiceError, type VoiceCodec, type VoiceErrorCode, type VoiceFrame } from './protocol.js'

export type GateVerdict = { readonly ok: true } | { readonly ok: false; readonly error: VoiceError; readonly fatal: boolean }
export interface FrameGateOptions { readonly generation: number; readonly codec: VoiceCodec; readonly maxBytes: number; readonly maxSeconds: number; readonly now: () => number }

const OK: GateVerdict = { ok: true }
const reject = (code: VoiceErrorCode, msg: string, fatal: boolean): GateVerdict => ({ ok: false, error: new VoiceError(code, msg), fatal })

/** Admission control for one upstream binary stream (generation, codec, contiguous seq, byte/time budgets). */
export class FrameGate {
  private nextSeq = 0; private bytes = 0; private byteBase = 0; private timeBaseMs = 0; private lastTs = 0; private startedAt: number; private ended = false

  constructor(private readonly opt: FrameGateOptions) { this.startedAt = opt.now() }
  get generation(): number { return this.opt.generation }
  get byteCount(): number { return this.bytes }
  get durationMs(): number { return this.lastTs }
  extend(): void { this.byteBase = this.bytes; this.timeBaseMs = this.lastTs; this.startedAt = this.opt.now() }

  check({ header: h, payload }: VoiceFrame): GateVerdict {
    if (this.ended) return reject('VOICE_STALE', 'this audio stream already ended', false)
    if (h.stream !== 'mic') return reject('VOICE_PROTOCOL', 'only microphone frames are accepted from the phone', false)
    if (h.generation !== this.opt.generation) return reject('VOICE_STALE', 'audio frame belongs to an older generation', false)
    if (h.codec !== this.opt.codec) return reject('VOICE_FORMAT', 'audio frame codec differs from the one announced at start', true)
    if (h.sequence < this.nextSeq) return reject('VOICE_STALE', 'late or duplicate audio frame', false)
    if (h.sequence > this.nextSeq) return reject('VOICE_PROTOCOL', 'audio frames arrived out of order', true)
    if (payload.byteLength > VOICE_LIMITS.maxFramePayloadBytes) return reject('VOICE_LIMIT', 'audio frame is too large', true)
    if (this.bytes - this.byteBase + payload.byteLength > this.opt.maxBytes) return reject('VOICE_LIMIT', 'the recording exceeds the size limit', true)
    const limitMs = this.opt.maxSeconds * 1000
    if (h.timestampMs - this.timeBaseMs > limitMs || this.opt.now() - this.startedAt > limitMs + 5000) return reject('VOICE_LIMIT', 'the recording exceeds the time limit', true)
    this.nextSeq += 1; this.bytes += payload.byteLength; if (h.timestampMs > this.lastTs) this.lastTs = h.timestampMs; if (h.final) this.ended = true
    return OK
  }
}
