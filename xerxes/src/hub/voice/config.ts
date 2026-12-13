// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { VoicePricing } from './budgets.js'
import type { RealtimeVoicePort, SpeechToTextPort, TextToSpeechPort } from './ports.js'
import { VOICE_LIMITS, type VoiceCapabilities, type VoiceCodec, type VoiceMode } from './protocol.js'
import type { VoiceTranscriptStore } from './transcripts.js'

export interface VoiceSettings {
  readonly enabled: boolean; readonly mode: 'push_to_talk' | 'live' | 'both'; readonly language?: string
  readonly browserFallback: boolean; readonly confirmTranscript: boolean; readonly maxUtteranceSeconds: number
  readonly maxUtteranceBytes: number; readonly maxSessionSeconds: number; readonly idleSeconds: number; readonly pttIdleSeconds: number
  readonly maxSessionUsd?: number; readonly maxDailyUserUsd?: number; readonly pricing: VoicePricing
  readonly ttsFormat: 'mp3' | 'opus' | 'aac' | 'wav' | 'flac' | 'pcm'; readonly audioRetention: 'none'
}

export const DEFAULT_VOICE_SETTINGS: VoiceSettings = Object.freeze({
  enabled: false, mode: 'push_to_talk', browserFallback: false, confirmTranscript: true,
  maxUtteranceSeconds: VOICE_LIMITS.maxUtteranceSeconds, maxUtteranceBytes: VOICE_LIMITS.maxUtteranceBytes,
  maxSessionSeconds: VOICE_LIMITS.maxSessionSeconds, idleSeconds: VOICE_LIMITS.idleSeconds,
  pttIdleSeconds: VOICE_LIMITS.pttIdleSeconds, pricing: Object.freeze({}), ttsFormat: 'mp3', audioRetention: 'none',
})

export interface VoiceUnavailableReasons { readonly stt?: string; readonly tts?: string; readonly realtime?: string }
export interface VoiceRuntimeConfig {
  readonly settings: VoiceSettings; readonly stt?: SpeechToTextPort; readonly tts?: TextToSpeechPort
  readonly realtime?: RealtimeVoicePort; readonly reasons?: VoiceUnavailableReasons; readonly transcripts?: VoiceTranscriptStore
}

export const ttsCodec = (settings: VoiceSettings): VoiceCodec => (settings.ttsFormat === 'pcm' ? 'pcm16' : settings.ttsFormat)

export function allowedModes(config: VoiceRuntimeConfig): readonly VoiceMode[] {
  if (!config.settings.enabled) return []
  const modes: VoiceMode[] = []
  if (config.stt !== undefined && config.settings.mode !== 'live') modes.push('push_to_talk')
  if (config.realtime !== undefined && config.settings.mode !== 'push_to_talk') modes.push('live')
  return modes
}

export function buildCapabilities(config: VoiceRuntimeConfig): VoiceCapabilities {
  const { settings: s, stt, tts, realtime, reasons } = config
  const off = (specific: string | undefined) => ({ available: false as const, reason: s.enabled ? specific ?? 'not configured' : 'voice is disabled on this hub' })
  const modes = allowedModes(config)
  return {
    enabled: s.enabled && modes.length > 0, modes,
    stt: s.enabled && stt !== undefined && modes.includes('push_to_talk') ? { available: true, provider: stt.providerName } : off(reasons?.stt),
    tts: s.enabled && tts !== undefined ? { available: true, provider: tts.providerName, delivery: tts.delivery, format: ttsCodec(s) } : off(reasons?.tts),
    realtime: s.enabled && realtime !== undefined && modes.includes('live') ? { available: true, provider: realtime.providerName, sample_rate: realtime.sampleRate } : off(reasons?.realtime),
    limits: { max_utterance_seconds: s.maxUtteranceSeconds, max_utterance_bytes: s.maxUtteranceBytes, slice_ms_min: VOICE_LIMITS.minSliceMs, slice_ms_max: VOICE_LIMITS.maxSliceMs, max_session_seconds: s.maxSessionSeconds, idle_seconds: s.idleSeconds },
    ...(s.language === undefined ? {} : { language: s.language }),
    confirm_transcript: s.confirmTranscript, browser_fallback: s.browserFallback, audio_retention: 'none',
  }
}
