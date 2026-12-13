// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { RECORDER_CODECS, codecForMediaType, type VoiceCodec } from '../../hub/voice/protocol.js'

export interface RecorderFormat { readonly mimeType: string; readonly codec: VoiceCodec }

const CANDIDATES: readonly string[] = ['audio/webm;codecs=opus', 'audio/mp4;codecs=mp4a.40.2', 'audio/mp4', 'audio/ogg;codecs=opus', 'audio/webm', 'audio/ogg']

export function chooseRecorderFormat(isTypeSupported: (mimeType: string) => boolean, allowed: readonly VoiceCodec[] = RECORDER_CODECS): RecorderFormat | undefined {
  for (const mimeType of CANDIDATES) {
    const codec = codecForMediaType(mimeType)
    if (codec === undefined || !allowed.includes(codec)) continue
    try { if (isTypeSupported(mimeType)) return { mimeType, codec } } catch { /* unsupported */ }
  }
  return undefined
}
