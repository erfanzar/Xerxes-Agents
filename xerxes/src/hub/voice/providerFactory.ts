// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError } from '../../core/errors.js'
import { OpenAiCompatibleTextToSpeechPort } from '../../tools/tts.js'
import { OpenAiCompatibleTranscriptionPort } from '../../tools/transcription.js'
import type { MediaFetch } from '../../tools/mediaHttp.js'
import type { VoicePricing } from './budgets.js'
import { DEFAULT_VOICE_SETTINGS, type VoiceRuntimeConfig, type VoiceSettings, type VoiceUnavailableReasons } from './config.js'
import { adaptBufferedTextToSpeech, adaptTranscriptionPort, type RealtimeVoicePort, type SpeechToTextPort, type TextToSpeechPort } from './ports.js'
import { GeminiLivePort } from './providers/geminiLive.js'
import { OpenAiRealtimePort } from './providers/openaiRealtime.js'
import type { RealtimeSocketFactory } from './providers/realtimeSocket.js'
import type { VoiceTranscriptStore } from './transcripts.js'

export interface VoiceFactoryInput {
  readonly settings?: unknown; readonly env?: Readonly<Record<string, string | undefined>>
  readonly fetchImplementation?: MediaFetch; readonly socketFactory?: RealtimeSocketFactory; readonly transcripts?: VoiceTranscriptStore
}

const TTS_FORMATS = ['mp3', 'opus', 'aac', 'wav', 'flac'] as const
const MODES = ['push_to_talk', 'live', 'both'] as const
const SECTION_KEYS = ['provider', 'base_url', 'model', 'api_key_env', 'voice', 'format', 'vad_silence_ms', 'allow_unauthenticated'] as const
const TRUE_VALS = new Set(['true', '1', 'yes', 'on']), FALSE_VALS = new Set(['false', '0', 'no', 'off'])
const isRec = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)

class Reader {
  constructor(private readonly settings: Record<string, unknown>, private readonly env: Readonly<Record<string, string | undefined>>) {}
  raw(path: string): unknown {
    let cur: unknown = this.settings
    for (const part of path.split('.')) { if (!isRec(cur)) { cur = undefined; break } cur = cur[part] }
    if (cur !== undefined) return cur
    const fromEnv = this.env[`XERXES_HUB_VOICE_${path.replace(/\./g, '_').toUpperCase()}`]?.trim()
    return fromEnv ? fromEnv : undefined
  }
  str(path: string): string | undefined {
    const v = this.raw(path); if (v === undefined) return undefined
    if (typeof v !== 'string' || !v.trim()) throw new ConfigurationError(`hub.voice.${path}`, 'must be a non-empty string')
    return v.trim()
  }
  bool(path: string): boolean | undefined {
    const v = this.raw(path); if (v === undefined || typeof v === 'boolean') return v
    if (typeof v === 'string') { const low = v.toLowerCase(); if (TRUE_VALS.has(low)) return true; if (FALSE_VALS.has(low)) return false }
    throw new ConfigurationError(`hub.voice.${path}`, 'must be true or false')
  }
  num(path: string, min: number, max: number, integer = false): number | undefined {
    const v = this.raw(path); if (v === undefined) return undefined
    const n = typeof v === 'number' ? v : typeof v === 'string' && v.trim() !== '' ? Number(v) : Number.NaN
    if (!Number.isFinite(n) || n < min || n > max || (integer && !Number.isInteger(n))) throw new ConfigurationError(`hub.voice.${path}`, `must be ${integer ? 'an integer' : 'a number'} from ${min} to ${max}`)
    return n
  }
  oneOf<T extends string>(path: string, allowed: readonly T[]): T | undefined {
    const v = this.str(path); if (v === undefined) return undefined
    if (!(allowed as readonly string[]).includes(v)) throw new ConfigurationError(`hub.voice.${path}`, `must be one of ${allowed.join(', ')}`)
    return v as T
  }
  touched(section: string): boolean { return SECTION_KEYS.some(k => this.raw(`${section}.${k}`) !== undefined) }
  cred(section: 'stt' | 'tts' | 'realtime'): string | undefined { const v = this.env[this.str(`${section}.api_key_env`) ?? `XERXES_VOICE_${section.toUpperCase()}_API_KEY`]?.trim(); return v ? v : undefined }
}

interface Built<T> { readonly port?: T; readonly reason?: string }

function openAiBase(r: Reader, section: 'stt' | 'tts', unsupported: string, fetchImpl: MediaFetch | undefined) {
  if (!r.touched(section)) return { reason: 'not configured' } as const
  if ((r.str(`${section}.provider`) ?? 'openai-compatible') !== 'openai-compatible') return { reason: unsupported } as const
  const baseUrl = r.str(`${section}.base_url`); if (baseUrl === undefined) return { reason: 'missing base_url' } as const
  const apiKey = r.cred(section); if (apiKey === undefined && r.bool(`${section}.allow_unauthenticated`) !== true) return { reason: 'missing credentials' } as const
  const model = r.str(`${section}.model`)
  return { opts: { baseUrl, ...(apiKey === undefined ? { allowUnauthenticated: true } : { apiKey }), ...(model === undefined ? {} : { defaultModel: model }), ...(fetchImpl === undefined ? {} : { fetchImplementation: fetchImpl }) } } as const
}

function buildStt(r: Reader, fetchImpl: MediaFetch | undefined, lang: string | undefined): Built<SpeechToTextPort> {
  const b = openAiBase(r, 'stt', 'unsupported speech-to-text provider', fetchImpl)
  return 'reason' in b ? b : { port: adaptTranscriptionPort(new OpenAiCompatibleTranscriptionPort({ ...b.opts, providerName: 'openai-compatible-stt' }), lang === undefined ? {} : { defaultLanguage: lang }) }
}

function buildTts(r: Reader, fetchImpl: MediaFetch | undefined): Built<TextToSpeechPort> {
  const b = openAiBase(r, 'tts', 'unsupported speech provider', fetchImpl)
  if ('reason' in b) return b
  const voice = r.str('tts.voice')
  return { port: adaptBufferedTextToSpeech(new OpenAiCompatibleTextToSpeechPort({ ...b.opts, ...(voice === undefined ? {} : { defaultVoice: voice }), providerName: 'openai-compatible-tts' })) }
}

function buildRealtime(r: Reader, socketFactory: RealtimeSocketFactory | undefined): Built<RealtimeVoicePort> {
  if (!r.touched('realtime')) return { reason: 'not configured' }
  const provider = r.str('realtime.provider')
  if (provider === undefined) return { reason: 'missing provider' }
  if (provider !== 'openai' && provider !== 'gemini') return { reason: 'unsupported realtime provider' }
  const apiKey = r.cred('realtime'); if (apiKey === undefined) return { reason: 'missing credentials' }
  const model = r.str('realtime.model'), baseUrl = r.str('realtime.base_url'), voice = r.str('realtime.voice'), vad = r.num('realtime.vad_silence_ms', 100, 3000, true)
  const opts = { apiKey, ...(model === undefined ? {} : { model }), ...(baseUrl === undefined ? {} : { baseUrl }), ...(voice === undefined ? {} : { voice }), ...(vad === undefined ? {} : { vadSilenceMs: vad }), ...(socketFactory === undefined ? {} : { socketFactory }) }
  return { port: provider === 'openai' ? new OpenAiRealtimePort(opts) : new GeminiLivePort(opts) }
}

export function createVoiceRuntimeConfig(input: VoiceFactoryInput = {}): VoiceRuntimeConfig {
  if (input.settings !== undefined && !isRec(input.settings)) throw new ConfigurationError('hub.voice', 'must be an object')
  const raw = input.settings ?? {}
  for (const s of ['stt', 'tts', 'realtime']) {
    const v = raw[s]
    if (isRec(v) && ('api_key' in v || 'apiKey' in v || 'key' in v || 'token' in v)) throw new ConfigurationError(`hub.voice.${s}`, 'credentials must not be stored in settings; name an environment variable with api_key_env')
  }
  const r = new Reader(raw, input.env ?? {}), d = DEFAULT_VOICE_SETTINGS
  const retention = r.str('audio_retention')
  if (retention !== undefined && retention !== 'none') throw new ConfigurationError('hub.voice.audio_retention', 'audio is never stored; the only supported value is "none"')
  const language = r.str('language')
  if (language !== undefined && !/^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*$/.test(language)) throw new ConfigurationError('hub.voice.language', 'must be a BCP-47 language tag')
  const maxSessionUsd = r.num('max_session_usd', 0, 100_000), maxDailyUserUsd = r.num('max_daily_user_usd', 0, 100_000)
  const sttP = r.num('pricing.stt_usd_per_minute', 0, 1000), ttsP = r.num('pricing.tts_usd_per_million_chars', 0, 100_000), rtP = r.num('pricing.realtime_usd_per_minute', 0, 1000)
  const pricing: VoicePricing = { ...(sttP === undefined ? {} : { sttUsdPerMinute: sttP }), ...(ttsP === undefined ? {} : { ttsUsdPerMillionChars: ttsP }), ...(rtP === undefined ? {} : { realtimeUsdPerMinute: rtP }) }
  const settings: VoiceSettings = {
    enabled: r.bool('enabled') ?? d.enabled, mode: r.oneOf('mode', MODES) ?? d.mode,
    browserFallback: r.bool('browser_fallback') ?? d.browserFallback, confirmTranscript: r.bool('confirm_transcript') ?? d.confirmTranscript,
    maxUtteranceSeconds: r.num('max_utterance_seconds', 1, 600, true) ?? d.maxUtteranceSeconds,
    maxUtteranceBytes: r.num('max_utterance_bytes', 1024, 25 * 1024 * 1024, true) ?? d.maxUtteranceBytes,
    maxSessionSeconds: r.num('max_session_seconds', 30, 3600, true) ?? d.maxSessionSeconds,
    idleSeconds: r.num('idle_seconds', 5, 600, true) ?? d.idleSeconds, pttIdleSeconds: d.pttIdleSeconds,
    pricing, ttsFormat: r.oneOf('tts.format', TTS_FORMATS) ?? d.ttsFormat, audioRetention: 'none',
    ...(language === undefined ? {} : { language }), ...(maxSessionUsd === undefined ? {} : { maxSessionUsd }), ...(maxDailyUserUsd === undefined ? {} : { maxDailyUserUsd }),
  }
  const extra = input.transcripts === undefined ? {} : { transcripts: input.transcripts }
  if (!settings.enabled) { const off = 'voice is disabled on this hub'; return { settings, reasons: { stt: off, tts: off, realtime: off }, ...extra } }
  const stt = buildStt(r, input.fetchImplementation, language), tts = buildTts(r, input.fetchImplementation), realtime = buildRealtime(r, input.socketFactory)
  const reasons: VoiceUnavailableReasons = { ...(stt.reason === undefined ? {} : { stt: stt.reason }), ...(tts.reason === undefined ? {} : { tts: tts.reason }), ...(realtime.reason === undefined ? {} : { realtime: realtime.reason }) }
  return { settings, reasons, ...extra, ...(stt.port === undefined ? {} : { stt: stt.port }), ...(tts.port === undefined ? {} : { tts: tts.port }), ...(realtime.port === undefined ? {} : { realtime: realtime.port }) }
}
