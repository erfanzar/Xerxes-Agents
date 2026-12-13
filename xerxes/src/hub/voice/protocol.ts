// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Browser-safe wire contract for `/api/hub/v1/voice` (JSON control + 16-byte big-endian binary audio frames). */
export const VOICE_PROTOCOL_VERSION = 1 as const
export const VOICE_PATH = '/api/hub/v1/voice'

export const VOICE_LIMITS = Object.freeze({
  headerBytes: 16, maxFramePayloadBytes: 256 * 1024, maxControlBytes: 16 * 1024,
  maxUtteranceSeconds: 60, maxUtteranceBytes: 8 * 1024 * 1024, minSliceMs: 250, maxSliceMs: 1000,
  maxSessionSeconds: 300, idleSeconds: 30, pttIdleSeconds: 120, maxBufferedBytes: 1024 * 1024,
  maxIdLength: 200, maxTextChars: 4000, maxSpokenChars: 1200, leaseTtlMs: 30_000,
})

export const VOICE_ERROR_CODES = [
  'VOICE_UNAVAILABLE', 'VOICE_FORMAT', 'VOICE_BUDGET', 'VOICE_PERMISSION', 'VOICE_PROVIDER',
  'VOICE_LIMIT', 'VOICE_OVERLOADED', 'VOICE_CANCELLED', 'VOICE_STALE', 'VOICE_PROTOCOL', 'VOICE_BUSY',
] as const
export type VoiceErrorCode = (typeof VOICE_ERROR_CODES)[number]

export class VoiceError extends Error {
  readonly code: VoiceErrorCode
  constructor(code: VoiceErrorCode, message: string, cause?: unknown) { super(message, cause === undefined ? undefined : { cause }); this.name = 'VoiceError'; this.code = code }
}

export const VOICE_CODECS = ['pcm16', 'webm-opus', 'ogg-opus', 'mp4-aac', 'mp3', 'aac', 'opus', 'flac', 'wav'] as const
export type VoiceCodec = (typeof VOICE_CODECS)[number]
export type VoiceMode = 'push_to_talk' | 'live'
export type VoiceStreamName = 'mic' | 'tts'
export type VoiceStateName = 'idle' | 'connecting' | 'listening' | 'transcribing' | 'thinking' | 'buffering' | 'speaking' | 'interrupted' | 'failed'
export const RECORDER_CODECS: readonly VoiceCodec[] = ['webm-opus', 'ogg-opus', 'mp4-aac']

const MEDIA_TYPES: Readonly<Record<VoiceCodec, string>> = { pcm16: 'audio/pcm', 'webm-opus': 'audio/webm', 'ogg-opus': 'audio/ogg', 'mp4-aac': 'audio/mp4', mp3: 'audio/mpeg', aac: 'audio/aac', opus: 'audio/opus', flac: 'audio/flac', wav: 'audio/wav' }
const MIME_CODEC: Readonly<Record<string, VoiceCodec>> = { 'audio/webm': 'webm-opus', 'audio/ogg': 'ogg-opus', 'audio/mp4': 'mp4-aac', 'audio/x-m4a': 'mp4-aac', 'audio/aac': 'aac', 'audio/mpeg': 'mp3', 'audio/mp3': 'mp3', 'audio/wav': 'wav', 'audio/x-wav': 'wav', 'audio/flac': 'flac', 'audio/opus': 'opus', 'audio/pcm': 'pcm16' }
const CODEC_ID: Readonly<Record<VoiceCodec, number>> = { pcm16: 1, 'webm-opus': 2, 'ogg-opus': 3, 'mp4-aac': 4, mp3: 5, aac: 6, opus: 7, flac: 8, wav: 9 }

export const mediaTypeForCodec = (codec: VoiceCodec): string => MEDIA_TYPES[codec]
export const codecForMediaType = (mediaType: string): VoiceCodec | undefined => MIME_CODEC[mediaType.toLowerCase().split(';')[0]?.trim() ?? '']
export const isVoiceCodec = (value: unknown): value is VoiceCodec => typeof value === 'string' && value in CODEC_ID

export interface VoiceFrameHeader {
  readonly stream: VoiceStreamName; readonly codec: VoiceCodec; readonly generation: number
  readonly sequence: number; readonly timestampMs: number; readonly final: boolean; readonly clipEnd: boolean
}
export interface VoiceFrame { readonly header: VoiceFrameHeader; readonly payload: Uint8Array }

const protoErr = (msg: string): VoiceError => new VoiceError('VOICE_PROTOCOL', msg)
const readU32 = (b: Uint8Array, o: number): number => ((b[o]! << 24) | (b[o + 1]! << 16) | (b[o + 2]! << 8) | b[o + 3]!) >>> 0
function writeU32(out: Uint8Array, off: number, value: number, field: string): void {
  if (!Number.isInteger(value) || value < 0 || value > 0xffff_ffff) throw protoErr(`${field} must be an unsigned 32-bit integer`)
  out[off] = (value >>> 24) & 0xff; out[off + 1] = (value >>> 16) & 0xff; out[off + 2] = (value >>> 8) & 0xff; out[off + 3] = value & 0xff
}

export function encodeVoiceFrame(h: VoiceFrameHeader, payload: Uint8Array): Uint8Array {
  if (payload.byteLength > VOICE_LIMITS.maxFramePayloadBytes) throw new VoiceError('VOICE_LIMIT', `audio payload exceeds ${VOICE_LIMITS.maxFramePayloadBytes} bytes`)
  const out = new Uint8Array(VOICE_LIMITS.headerBytes + payload.byteLength)
  out[0] = VOICE_PROTOCOL_VERSION; out[1] = h.stream === 'mic' ? 1 : 2; out[2] = CODEC_ID[h.codec]; out[3] = (h.final ? 1 : 0) | (h.clipEnd ? 2 : 0)
  writeU32(out, 4, h.generation, 'generation'); writeU32(out, 8, h.sequence, 'sequence'); writeU32(out, 12, Math.round(h.timestampMs), 'timestampMs')
  out.set(payload, VOICE_LIMITS.headerBytes)
  return out
}

export function decodeVoiceFrame(bytes: Uint8Array, maxPayloadBytes: number = VOICE_LIMITS.maxFramePayloadBytes): VoiceFrame {
  if (bytes.byteLength < VOICE_LIMITS.headerBytes) throw protoErr('audio frame is shorter than its header')
  if (bytes.byteLength - VOICE_LIMITS.headerBytes > maxPayloadBytes) throw new VoiceError('VOICE_LIMIT', `audio payload exceeds ${maxPayloadBytes} bytes`)
  if (bytes[0] !== VOICE_PROTOCOL_VERSION) throw protoErr('unsupported audio frame version')
  if (bytes[1] !== 1 && bytes[1] !== 2) throw protoErr('unknown audio stream')
  const codec = VOICE_CODECS[bytes[2]! - 1]
  if (codec === undefined) throw protoErr('unknown audio codec')
  const flags = bytes[3]!
  return {
    header: { stream: bytes[1] === 1 ? 'mic' : 'tts', codec, generation: readU32(bytes, 4), sequence: readU32(bytes, 8), timestampMs: readU32(bytes, 12), final: (flags & 1) === 1, clipEnd: (flags & 2) === 2 },
    payload: bytes.subarray(VOICE_LIMITS.headerBytes),
  }
}

export interface VoiceCapabilities {
  readonly enabled: boolean; readonly modes: readonly VoiceMode[]
  readonly stt: { readonly available: boolean; readonly provider?: string; readonly reason?: string }
  readonly tts: { readonly available: boolean; readonly provider?: string; readonly delivery?: 'buffered' | 'streaming'; readonly format?: VoiceCodec; readonly reason?: string }
  readonly realtime: { readonly available: boolean; readonly provider?: string; readonly sample_rate?: number; readonly reason?: string }
  readonly limits: { readonly max_utterance_seconds: number; readonly max_utterance_bytes: number; readonly slice_ms_min: number; readonly slice_ms_max: number; readonly max_session_seconds: number; readonly idle_seconds: number }
  readonly language?: string; readonly confirm_transcript: boolean; readonly browser_fallback: boolean; readonly audio_retention: 'none'
}

export type VoiceClientMessage =
  | { readonly type: 'capabilities' }
  | { readonly type: 'start'; readonly mode: VoiceMode; readonly conversation_id: string; readonly utterance_id: string; readonly codec: VoiceCodec; readonly sample_rate?: number; readonly language?: string }
  | { readonly type: 'commit'; readonly utterance_id: string; readonly submit?: boolean }
  | { readonly type: 'submit'; readonly utterance_id: string; readonly text: string }
  | { readonly type: 'interrupt'; readonly response_id?: string; readonly played_ms?: number }
  | { readonly type: 'renew' }
  | { readonly type: 'expect_reply'; readonly enabled?: boolean; readonly conversation_id?: string }
  | { readonly type: 'stop' }

export type VoiceServerMessage =
  | { readonly type: 'capabilities'; readonly capabilities: VoiceCapabilities }
  | { readonly type: 'state'; readonly state: VoiceStateName; readonly generation: number; readonly conversation_id?: string; readonly utterance_id?: string; readonly response_id?: string }
  | { readonly type: 'transcript'; readonly utterance_id: string; readonly revision: number; readonly text: string; readonly final: boolean }
  | { readonly type: 'submitted'; readonly utterance_id: string; readonly duplicate: boolean; readonly message_id?: string }
  | { readonly type: 'reply'; readonly response_id: string; readonly generation: number; readonly text: string; readonly spoken: boolean; readonly message_id?: string }
  | { readonly type: 'audio_start'; readonly response_id: string; readonly generation: number; readonly delivery: 'buffered' | 'streaming'; readonly codec: VoiceCodec; readonly sample_rate?: number }
  | { readonly type: 'audio_end'; readonly response_id: string; readonly generation: number; readonly interrupted: boolean }
  | { readonly type: 'usage'; readonly session_usd: number; readonly daily_usd: number; readonly unknown_cost: boolean; readonly max_session_usd?: number; readonly max_daily_usd?: number }
  | { readonly type: 'lease'; readonly conversation_id: string; readonly held_by_you: boolean; readonly expires_at: string }
  | { readonly type: 'error'; readonly code: VoiceErrorCode; readonly message: string; readonly utterance_id?: string; readonly response_id?: string }

const ID_RE = /^[A-Za-z0-9._:-]{1,200}$/, LANG_RE = /^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*$/, ENCODER = new TextEncoder()
const SERVER_TYPES = new Set(['capabilities', 'state', 'transcript', 'submitted', 'reply', 'audio_start', 'audio_end', 'usage', 'lease', 'error'])
const isRec = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const exceedsUtf8 = (text: string, max: number): boolean => text.length > max || (text.length * 3 > max && ENCODER.encode(text).byteLength > max)

function readId(rec: Record<string, unknown>, field: string): string {
  const v = rec[field]
  if (typeof v !== 'string' || !ID_RE.test(v)) throw protoErr(`${field} must be 1-${VOICE_LIMITS.maxIdLength} characters of letters, digits and . _ : -`)
  return v
}

export function parseVoiceClientMessage(text: string): VoiceClientMessage {
  if (exceedsUtf8(text, VOICE_LIMITS.maxControlBytes)) throw new VoiceError('VOICE_LIMIT', 'control message is too large')
  let v: unknown
  try { v = JSON.parse(text) } catch { throw protoErr('control message is not valid JSON') }
  if (!isRec(v)) throw protoErr('control message must be a JSON object')
  if (v.v !== undefined && v.v !== VOICE_PROTOCOL_VERSION) throw protoErr('unsupported voice protocol version')
  switch (v.type) {
    case 'capabilities': case 'renew': case 'stop': return { type: v.type }
    case 'expect_reply':
      if (v.enabled !== undefined && typeof v.enabled !== 'boolean') throw protoErr('enabled must be a boolean')
      return { type: 'expect_reply', ...(v.enabled === undefined ? {} : { enabled: v.enabled }), ...(v.conversation_id === undefined ? {} : { conversation_id: readId(v, 'conversation_id') }) }
    case 'start': {
      if (v.mode !== 'push_to_talk' && v.mode !== 'live') throw protoErr('mode must be push_to_talk or live')
      if (!isVoiceCodec(v.codec)) throw new VoiceError('VOICE_FORMAT', 'unsupported codec')
      if (v.sample_rate !== undefined && (typeof v.sample_rate !== 'number' || !Number.isInteger(v.sample_rate) || v.sample_rate < 8000 || v.sample_rate > 96000)) throw protoErr('sample_rate must be an integer from 8000 to 96000')
      if (v.language !== undefined && (typeof v.language !== 'string' || !LANG_RE.test(v.language))) throw protoErr('language must be a BCP-47 tag')
      return { type: 'start', mode: v.mode, codec: v.codec, conversation_id: readId(v, 'conversation_id'), utterance_id: readId(v, 'utterance_id'), ...(v.sample_rate === undefined ? {} : { sample_rate: v.sample_rate }), ...(v.language === undefined ? {} : { language: v.language }) }
    }
    case 'commit':
      if (v.submit !== undefined && typeof v.submit !== 'boolean') throw protoErr('submit must be a boolean')
      return { type: 'commit', utterance_id: readId(v, 'utterance_id'), ...(v.submit === undefined ? {} : { submit: v.submit }) }
    case 'submit':
      if (typeof v.text !== 'string' || !v.text.trim() || v.text.length > VOICE_LIMITS.maxTextChars) throw protoErr(`text must be 1-${VOICE_LIMITS.maxTextChars} characters`)
      return { type: 'submit', utterance_id: readId(v, 'utterance_id'), text: v.text }
    case 'interrupt':
      if (v.played_ms !== undefined && (typeof v.played_ms !== 'number' || !Number.isFinite(v.played_ms) || v.played_ms < 0 || v.played_ms > 3_600_000)) throw protoErr('played_ms must be a non-negative number')
      return { type: 'interrupt', ...(v.response_id === undefined ? {} : { response_id: readId(v, 'response_id') }), ...(v.played_ms === undefined ? {} : { played_ms: Math.floor(v.played_ms) }) }
    default: throw protoErr('unknown control message type')
  }
}

export function encodeVoiceServerMessage(message: VoiceServerMessage): string {
  const text = JSON.stringify({ v: VOICE_PROTOCOL_VERSION, ...message })
  if (exceedsUtf8(text, VOICE_LIMITS.maxControlBytes * 4)) throw new VoiceError('VOICE_LIMIT', 'control message is too large')
  return text
}

export function parseVoiceServerMessage(text: string): VoiceServerMessage | undefined {
  let v: unknown; try { v = JSON.parse(text) } catch { return undefined }
  if (!isRec(v) || v.v !== VOICE_PROTOCOL_VERSION || typeof v.type !== 'string' || !SERVER_TYPES.has(v.type)) return undefined
  const { v: _v, ...rest } = v; void _v
  return rest as unknown as VoiceServerMessage
}
