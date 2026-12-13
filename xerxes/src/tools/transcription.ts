// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import type { JsonObject } from '../types/toolCalls.js'
import { HttpMediaClient, MediaPortRegistry, jsonObject, jsonString, requiredMediaText, requiredMediaType, type HttpMediaClientOptions } from './mediaHttp.js'

const DEFAULT_TRANSCRIPTION_MODEL = 'whisper-1'

export interface AudioInput { readonly bytes: Uint8Array; readonly filename: string; readonly mediaType: string }
export interface TranscriptionRequest { readonly audio: AudioInput; readonly language?: string; readonly model?: string; readonly prompt?: string; readonly temperature?: number }
export interface TranscriptionResult { readonly backend: string; readonly model: string; readonly text: string }
export interface TranscriptionPort { readonly providerName: string; transcribe(request: TranscriptionRequest, signal?: AbortSignal): Promise<TranscriptionResult> }
export interface OpenAiCompatibleTranscriptionOptions extends HttpMediaClientOptions { readonly defaultModel?: string }

export class OpenAiCompatibleTranscriptionPort implements TranscriptionPort {
  private readonly client: HttpMediaClient
  private readonly defaultModel: string
  readonly providerName: string

  constructor(options: OpenAiCompatibleTranscriptionOptions) {
    this.client = new HttpMediaClient({ ...options, providerName: options.providerName ?? 'openai-compatible-transcription' })
    this.defaultModel = requiredMediaText(options.defaultModel ?? DEFAULT_TRANSCRIPTION_MODEL, 'defaultModel')
    this.providerName = this.client.providerName
  }

  async transcribe(request: TranscriptionRequest, signal?: AbortSignal): Promise<TranscriptionResult> {
    const audio = normalizeAudioInput(request.audio)
    const model = requiredMediaText(request.model ?? this.defaultModel, 'model')
    const form = new FormData()
    form.set('file', new File([Uint8Array.from(audio.bytes).buffer as ArrayBuffer], audio.filename, { type: audio.mediaType }))
    form.set('model', model)
    if (request.language?.trim()) form.set('language', request.language.trim())
    if (request.prompt?.trim()) form.set('prompt', request.prompt.trim())
    if (request.temperature !== undefined) {
      if (!Number.isFinite(request.temperature) || request.temperature < 0 || request.temperature > 1) {
        throw new ValidationError('temperature', 'must be a number from 0 to 1', request.temperature)
      }
      form.set('temperature', String(request.temperature))
    }
    const response = jsonObject(await this.client.postForm('audio/transcriptions', form, signal), 'response')
    return Object.freeze({ backend: this.providerName, model, text: jsonString(response.text) ?? '' })
  }
}

export class TranscriptionRegistry extends MediaPortRegistry<TranscriptionPort> {
  constructor() { super('backend') }
  async transcribe(provider: string, request: TranscriptionRequest, signal?: AbortSignal): Promise<TranscriptionResult> {
    return this.resolve(provider).transcribe(request, signal)
  }
}

export const serializableTranscription = (r: TranscriptionResult): JsonObject => ({ backend: r.backend, model: r.model, text: r.text })

export function normalizeAudioInput(input: AudioInput): AudioInput {
  if (!(input.bytes instanceof Uint8Array) || input.bytes.byteLength === 0) throw new ValidationError('audio', 'must contain non-empty audio bytes')
  const filename = requiredMediaText(input.filename, 'filename').replace(/^.*[\\/]/, '')
  if (!filename) throw new ValidationError('filename', 'must include a file name', input.filename)
  return Object.freeze({ bytes: new Uint8Array(input.bytes), filename, mediaType: requiredMediaType(input.mediaType, 'audio/', 'media_type') })
}
