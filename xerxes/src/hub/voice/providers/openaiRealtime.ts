// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { RealtimeSessionOptions, RealtimeVoicePort, RealtimeVoiceSession } from '../ports.js'
import {
  SAY_PROMPT, asRecord, createRealtimeSession, decodeBase64Audio, emitProviderError, emitUsage,
  nonEmptyStr, openRealtimeSocket, parseJsonObject, parseRealtimeConfig, sendJson,
  type RealtimeBaseConfig, type RealtimeBaseOptions, type RealtimeEmitter,
} from './realtimeSocket.js'

export interface OpenAiRealtimeOptions extends RealtimeBaseOptions { readonly transcriptionModel?: string }

const RATE = 24_000

/** OpenAI Realtime adapter (API key in WebSocket header only). */
export class OpenAiRealtimePort implements RealtimeVoicePort {
  readonly providerName = 'openai-realtime'; readonly sampleRate = RATE; readonly outputSampleRate = RATE
  private readonly cfg: RealtimeBaseConfig; private readonly voice: string; private readonly transcriptionModel: string

  constructor(options: OpenAiRealtimeOptions) {
    this.cfg = parseRealtimeConfig(options, { label: 'OpenAI realtime', url: 'wss://api.openai.com/v1/realtime', model: 'gpt-4o-realtime-preview' })
    this.voice = this.cfg.voice ?? 'alloy'
    this.transcriptionModel = options.transcriptionModel?.trim() || 'whisper-1'
  }

  async connect(options: RealtimeSessionOptions, signal: AbortSignal): Promise<RealtimeVoiceSession> {
    const url = new URL(this.cfg.baseUrl); url.searchParams.set('model', this.cfg.model)
    const { socket, emitter, opened } = openRealtimeSocket(
      this.cfg.factory, { url: url.toString(), headers: { Authorization: `Bearer ${this.cfg.apiKey}`, 'OpenAI-Beta': 'realtime=v1' } },
      signal, this.cfg.connectTimeoutMs, mapEvent,
    )
    await opened
    sendJson(socket, {
      type: 'session.update',
      session: {
        modalities: ['audio', 'text'], instructions: options.instructions, voice: this.voice, input_audio_format: 'pcm16', output_audio_format: 'pcm16',
        input_audio_transcription: { model: this.transcriptionModel, ...(options.language === undefined ? {} : { language: options.language }) },
        turn_detection: { type: 'server_vad', threshold: 0.5, prefix_padding_ms: 300, silence_duration_ms: this.cfg.vadSilenceMs, create_response: true },
        tools: options.tools.map(t => ({ type: 'function', name: t.name, description: t.description, parameters: t.parameters })), tool_choice: 'auto',
      },
    })
    return createRealtimeSession(socket, emitter, this.cfg.maxBufferedBytes, true, {
      audio: audio => ({ type: 'input_audio_buffer.append', audio }),
      cancel: () => { sendJson(socket, { type: 'response.cancel' }) },
      truncate: (item_id, ms) => { sendJson(socket, { type: 'conversation.item.truncate', item_id, content_index: 0, audio_end_ms: Math.max(0, Math.floor(ms)) }) },
      toolResult: (call_id, output) => { sendJson(socket, { type: 'conversation.item.create', item: { type: 'function_call_output', call_id, output } }); sendJson(socket, { type: 'response.create' }) },
      say: text => { sendJson(socket, { type: 'response.create', response: { modalities: ['audio', 'text'], instructions: SAY_PROMPT(text) } }) },
    })
  }
}

function mapEvent(data: string, emitter: RealtimeEmitter): void {
  const ev = parseJsonObject(data)
  if (ev === undefined) return
  switch (ev.type) {
    case 'session.updated': emitter.emit({ type: 'ready' }); return
    case 'input_audio_buffer.speech_started': emitter.emit({ type: 'speech_started' }); return
    case 'input_audio_buffer.speech_stopped': { const itemId = nonEmptyStr(ev.item_id); emitter.emit(itemId === undefined ? { type: 'speech_stopped' } : { type: 'speech_stopped', itemId }); return }
    case 'conversation.item.input_audio_transcription.completed': { const itemId = nonEmptyStr(ev.item_id); if (itemId !== undefined && typeof ev.transcript === 'string') emitter.emit({ type: 'transcript', itemId, text: ev.transcript.trim(), final: true }); return }
    case 'response.audio.delta': case 'response.output_audio.delta': {
      const responseId = nonEmptyStr(ev.response_id), audio = decodeBase64Audio(ev.delta), itemId = nonEmptyStr(ev.item_id)
      if (responseId !== undefined && audio !== undefined) emitter.emit(itemId === undefined ? { type: 'audio', responseId, audio } : { type: 'audio', responseId, itemId, audio })
      return
    }
    case 'response.audio.done': case 'response.output_audio.done': { const responseId = nonEmptyStr(ev.response_id); if (responseId !== undefined) emitter.emit({ type: 'audio_done', responseId }); return }
    case 'response.function_call_arguments.done': { const callId = nonEmptyStr(ev.call_id), name = nonEmptyStr(ev.name); if (callId !== undefined && name !== undefined) emitter.emit({ type: 'tool_call', callId, name, arguments: typeof ev.arguments === 'string' ? ev.arguments : '{}' }); return }
    case 'response.done': { const u = asRecord(asRecord(ev.response)?.usage); if (u !== undefined) emitUsage(emitter, u.input_tokens, u.output_tokens); return }
    case 'error': emitProviderError(emitter); return
  }
}
