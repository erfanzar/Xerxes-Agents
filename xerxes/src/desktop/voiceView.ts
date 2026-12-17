// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { VoiceOrbState } from '../client/voiceOrbMotion.js'
import { isPlainObject } from '../client/wireSchema.js'

export interface VoiceView { readonly state: VoiceOrbState; readonly level: number }
/** Text for the floating hands-free panel only. Never relayed to other workspace views. */
export interface VoiceCaption { readonly heard: string; readonly reply: string; readonly activity: string }

// Other workspace views in the same window can display and end the call.
// Never relay audio, transcripts or the owning renderer's session.
export function voiceViewOf(value: unknown): VoiceView | null {
  if (!isPlainObject(value)) return null
  const { state, level } = value
  if (state !== 'idle' && state !== 'working' && state !== 'hearing' && state !== 'speaking' && state !== 'error') return null
  if (typeof level !== 'number' || !Number.isFinite(level) || level < 0 || level > 1) return null
  return { state, level }
}

const capText = (value: unknown, max: number): string =>
  typeof value === 'string' ? value.replace(/\p{Cc}+/gu, ' ').replace(/\s+/gu, ' ').trim().slice(0, max) : ''

/** Plain capped text, never markup. An object with empty fields still means the panel is in caption mode. */
export function voiceCaptionOf(value: unknown): VoiceCaption | null {
  if (!isPlainObject(value)) return null
  return { heard: capText(value.heard, 160), reply: capText(value.reply, 320), activity: capText(value.activity, 80) }
}
