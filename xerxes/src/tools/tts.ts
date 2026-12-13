// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import type { JsonObject } from '../types/toolCalls.js'
import { HttpMediaClient, MediaPortRegistry, encodeMediaBase64, requiredMediaText, type HttpMediaClientOptions } from './mediaHttp.js'

const DEFAULT_TTS_MODEL = 'tts-1'
const DEFAULT_TTS_VOICE = 'alloy'
const AUDIO_FORMATS = ['aac', 'flac', 'mp3', 'opus', 'pcm', 'wav'] as const

export type AudioFormat = (typeof AUDIO_FORMATS)[number]
export interface TextToSpeechRequest { readonly format?: AudioFormat; readonly model?: string; readonly text: string; readonly voice?: string }
export interface SynthesizedAudio { readonly audio: Uint8Array; readonly format: AudioFormat; readonly model: string; readonly voice: string }
export interface TextToSpeechPort { readonly providerName: string; synthesize(request: TextToSpeechRequest, signal?: AbortSignal): Promise<SynthesizedAudio> }
export interface OpenAiCompatibleTextToSpeechOptions extends HttpMediaClientOptions { readonly defaultModel?: string; readonly defaultVoice?: string }

export class OpenAiCompatibleTextToSpeechPort implements TextToSpeechPort {
  private readonly client: HttpMediaClient
  private readonly defaultModel: string
  private readonly defaultVoice: string
  readonly providerName: string

  constructor(options: OpenAiCompatibleTextToSpeechOptions) {
    this.client = new HttpMediaClient({ ...options, providerName: options.providerName ?? 'openai-compatible-tts' })
    this.defaultModel = requiredMediaText(options.defaultModel ?? DEFAULT_TTS_MODEL, 'defaultModel')
    this.defaultVoice = requiredMediaText(options.defaultVoice ?? DEFAULT_TTS_VOICE, 'defaultVoice')
    this.providerName = this.client.providerName
  }

  async synthesize(request: TextToSpeechRequest, signal?: AbortSignal): Promise<SynthesizedAudio> {
    const text = requiredMediaText(request.text, 'text')
    const model = requiredMediaText(request.model ?? this.defaultModel, 'model')
    const voice = requiredMediaText(request.voice ?? this.defaultVoice, 'voice')
    const format = normalizeAudioFormat(request.format ?? 'mp3')
    const audio = await this.client.postBinary('audio/speech', { model, input: text, voice, format }, signal)
    return Object.freeze({ audio, format, model, voice })
  }
}

export class TextToSpeechRegistry extends MediaPortRegistry<TextToSpeechPort> {
  async synthesize(provider: string, request: TextToSpeechRequest, signal?: AbortSignal): Promise<SynthesizedAudio> {
    return this.resolve(provider).synthesize(request, signal)
  }
}

export const serializableSynthesizedAudio = (result: SynthesizedAudio): JsonObject => ({
  audio_b64: encodeMediaBase64(result.audio), bytes: result.audio.byteLength, format: result.format, model: result.model, voice: result.voice,
})

export function normalizeAudioFormat(value: string): AudioFormat {
  if (!(AUDIO_FORMATS as readonly string[]).includes(value)) throw new ValidationError('audio_format', `must be one of ${AUDIO_FORMATS.join(', ')}`, value)
  return value as AudioFormat
}
