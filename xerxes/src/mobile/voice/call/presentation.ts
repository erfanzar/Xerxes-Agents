// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { tierDownloadBytes } from '../../../client/voiceModelManifest.js'
import type { VoiceOrbState } from '../../../client/voiceOrbMotion.js'
import type { VoiceCallSnapshot } from './service.js'

export const voiceMegabytes = (bytes: number): string => `${Math.round(bytes / 1_000_000)} MB`

export function voiceStateLine(state: VoiceCallSnapshot): string {
  if (state.call.phase === 'error') return 'Voice ended'
  if (!state.connected) return 'Connecting'
  switch (state.call.phase) {
    case 'idle': return state.checking ? 'Connecting' : state.call.endReason ? 'Voice ended' : 'Ready for voice'
    case 'loading': {
      if (state.call.restoring === true) return 'Restoring speech'
      const cache = state.phoneCache
      const cached = cache ? Math.max(0, cache.cachedBytes) : 0
      const total = cache?.totalBytes ?? state.call.progress?.total ?? tierDownloadBytes(state.tier)
      if (cache && cached >= total) return 'Starting voice'
      const remaining = Math.max(0, total - cached)
      const loaded = Math.min(remaining, Math.max(0, (state.call.progress?.loaded ?? 0) - cached))
      return `Downloading voice (${voiceMegabytes(loaded)} of ${voiceMegabytes(remaining)})`
    }
    case 'listening': case 'hearing': return state.call.muted ? 'Microphone muted' : 'Listening'
    case 'thinking': case 'transcribing': return 'Thinking'
    case 'speaking': return 'Speaking'
  }
}

export function voiceOrbLevel(state: VoiceCallSnapshot): number {
  const raw = state.call.phase === 'speaking' ? state.call.outputLevel ?? 0 : state.call.muted ? 0 : state.call.inputLevel ?? 0
  return Number.isFinite(raw) ? Math.max(0, Math.min(1, raw)) : 0
}

export function voiceOrbInput(state: VoiceCallSnapshot): { state: VoiceOrbState; level: number } {
  const { call } = state
  if (state.error || call.error || call.phase === 'error') return { state: 'error', level: 0 }
  if (call.phase === 'idle') return { state: 'idle', level: 0 }
  if (call.phase === 'listening' || call.phase === 'hearing') {
    const level = voiceOrbLevel(state)
    return call.muted || (call.phase === 'listening' && !level) ? { state: 'idle', level: 0 } : { state: 'hearing', level }
  }
  // Synthesis enters speaking before the first sentence is ready to play.
  if (call.phase === 'speaking' && call.spokenSentence) return { state: 'speaking', level: voiceOrbLevel(state) }
  return { state: 'working', level: 0 }
}

export function shortVoiceCaption(text: string): string {
  const clean = text.replace(/\s+/gu, ' ').trim()
  return clean.length > 220 ? `${clean.slice(0, 217)}…` : clean
}
