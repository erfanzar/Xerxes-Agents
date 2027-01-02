// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Contract between the phone and the Hub for speech recognized on the Hub's Mac. Browser-safe. */

/** GET says whether the Hub can recognize speech. POST takes one recording and answers with its text. */
export const HUB_SPEECH_PATH = '/api/hub/v1/voice/transcribe'
/** 16 kHz mono, signed 16-bit little-endian. */
export const HUB_SPEECH_MEDIA_TYPE = 'audio/pcm'
export const HUB_SPEECH_SAMPLE_RATE = 16_000
export const HUB_SPEECH_MAX_SECONDS = 30
export const HUB_SPEECH_MAX_BYTES = HUB_SPEECH_MAX_SECONDS * HUB_SPEECH_SAMPLE_RATE * 2
