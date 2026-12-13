// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { normalizeAudioInput, type TranscriptionPort } from '../../tools/transcription.js'
import type { AudioFormat, SynthesizedAudio, TextToSpeechPort as BaseTextToSpeechPort, TextToSpeechRequest } from '../../tools/tts.js'
import { VoiceError, type VoiceCodec } from './protocol.js'

export interface SpeechToTextRequest { readonly audio: Uint8Array; readonly mediaType: string; readonly language?: string }
export interface SpeechToTextResult { readonly text: string; readonly provider: string; readonly model: string }
export interface SpeechToTextPort { readonly providerName: string; transcribe(request: SpeechToTextRequest, signal: AbortSignal): Promise<SpeechToTextResult> }

const EXT: Readonly<Record<string, string>> = { 'audio/webm': 'webm', 'audio/ogg': 'ogg', 'audio/mp4': 'mp4', 'audio/mpeg': 'mp3', 'audio/wav': 'wav', 'audio/flac': 'flac', 'audio/aac': 'aac' }

export function throwIfAborted(signal: AbortSignal, what: string): void {
  if (signal.aborted) throw new VoiceError('VOICE_CANCELLED', `${what} was cancelled`)
}

function mapProviderError(error: unknown, signal: AbortSignal | undefined, what: string, msg: string): never {
  if (error instanceof VoiceError) throw error
  if (signal?.aborted === true) throw new VoiceError('VOICE_CANCELLED', `${what} was cancelled`, error)
  throw new VoiceError('VOICE_PROVIDER', msg, error)
}

export function adaptTranscriptionPort(port: TranscriptionPort, options: { readonly defaultLanguage?: string } = {}): SpeechToTextPort {
  return {
    providerName: port.providerName,
    async transcribe(request, signal) {
      throwIfAborted(signal, 'transcription')
      const bare = request.mediaType.split(';')[0]?.trim().toLowerCase() ?? ''
      let audio
      try { audio = normalizeAudioInput({ bytes: request.audio, filename: `utterance.${EXT[bare] ?? 'bin'}`, mediaType: request.mediaType }) }
      catch (error) { throw new VoiceError('VOICE_FORMAT', 'the recording is empty or has an unsupported audio type', error) }
      const language = request.language ?? options.defaultLanguage
      let result
      try { result = await port.transcribe({ audio, ...(language === undefined ? {} : { language }) }, signal) }
      catch (error) { mapProviderError(error, signal, 'transcription', 'the transcription provider failed') }
      throwIfAborted(signal, 'transcription')
      return { text: result.text.trim(), provider: result.backend, model: result.model }
    },
  }
}

export interface TextToSpeechPort extends BaseTextToSpeechPort {
  readonly delivery: 'buffered' | 'streaming'
  stream?(request: TextToSpeechRequest, signal: AbortSignal): AsyncIterable<Uint8Array>
}

export function adaptBufferedTextToSpeech(port: BaseTextToSpeechPort): TextToSpeechPort {
  return {
    providerName: port.providerName, delivery: 'buffered',
    async synthesize(request, signal) {
      if (signal !== undefined) throwIfAborted(signal, 'speech synthesis')
      try { const audio = await port.synthesize(request, signal); if (signal !== undefined) throwIfAborted(signal, 'speech synthesis'); return audio }
      catch (error) { mapProviderError(error, signal, 'speech synthesis', 'the speech provider failed') }
    },
  }
}

export const codecForAudioFormat = (format: AudioFormat): VoiceCodec => (format === 'pcm' ? 'pcm16' : format)
export interface SpeechChunk { readonly bytes: Uint8Array; readonly codec: VoiceCodec }

function* sliceBytes(bytes: Uint8Array, codec: VoiceCodec, chunkBytes: number, signal: AbortSignal): Generator<SpeechChunk> {
  for (let off = 0; off < bytes.byteLength; off += chunkBytes) {
    throwIfAborted(signal, 'speech synthesis')
    yield { bytes: bytes.subarray(off, off + chunkBytes), codec }
  }
}

export async function* speechChunks(port: TextToSpeechPort, request: TextToSpeechRequest, signal: AbortSignal, chunkBytes: number): AsyncGenerator<SpeechChunk> {
  throwIfAborted(signal, 'speech synthesis')
  if (port.delivery === 'streaming' && port.stream !== undefined) {
    const codec = codecForAudioFormat(request.format ?? 'mp3')
    try {
      for await (const bytes of port.stream(request, signal)) yield* sliceBytes(bytes, codec, chunkBytes, signal)
    } catch (error) { mapProviderError(error, signal, 'speech synthesis', 'the speech provider failed') }
    return
  }
  const clip: SynthesizedAudio = await port.synthesize(request, signal)
  throwIfAborted(signal, 'speech synthesis')
  if (clip.audio.byteLength === 0) throw new VoiceError('VOICE_PROVIDER', 'the speech provider returned no audio')
  yield* sliceBytes(clip.audio, codecForAudioFormat(clip.format), chunkBytes, signal)
}

export interface RealtimeToolSpec { readonly name: string; readonly description: string; readonly parameters: Readonly<Record<string, unknown>> }
export interface RealtimeSessionOptions { readonly instructions: string; readonly tools: readonly RealtimeToolSpec[]; readonly sampleRate: number; readonly language?: string }

export type RealtimeEvent =
  | { readonly type: 'ready' }
  | { readonly type: 'speech_started' }
  | { readonly type: 'speech_stopped'; readonly itemId?: string }
  | { readonly type: 'transcript'; readonly itemId: string; readonly text: string; readonly final: boolean }
  | { readonly type: 'audio'; readonly responseId: string; readonly itemId?: string; readonly audio: Uint8Array }
  | { readonly type: 'audio_done'; readonly responseId: string }
  | { readonly type: 'tool_call'; readonly callId: string; readonly name: string; readonly arguments: string }
  | { readonly type: 'usage'; readonly inputTokens?: number; readonly outputTokens?: number }
  | { readonly type: 'error'; readonly error: VoiceError }
  | { readonly type: 'closed'; readonly reason: string }

export interface RealtimeVoiceSession {
  readonly supportsTruncate: boolean
  onEvent(listener: (event: RealtimeEvent) => void): () => void
  sendAudio(pcm: Uint8Array): boolean; cancelResponse(): void; truncate(itemId: string, playedMs: number): void
  sendToolResult(callId: string, output: string): void; say(text: string): void; close(): void
}

export interface RealtimeVoicePort {
  readonly providerName: string; readonly sampleRate: number; readonly outputSampleRate?: number
  connect(options: RealtimeSessionOptions, signal: AbortSignal): Promise<RealtimeVoiceSession>
}
