// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { RealtimeSessionOptions, RealtimeVoicePort, RealtimeVoiceSession } from '../ports.js'
import {
  SAY_PROMPT, asRecord, createRealtimeSession, decodeBase64Audio, emitProviderError, emitUsage,
  openRealtimeSocket, parseJsonObject, parseRealtimeConfig, sendJson, waitForReady,
  type RealtimeBaseConfig, type RealtimeBaseOptions, type RealtimeEmitter,
} from './realtimeSocket.js'

export type GeminiLiveOptions = RealtimeBaseOptions

const DEFAULT_URL = 'wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent'
const INPUT_RATE = 16_000, OUTPUT_RATE = 24_000
interface TurnState { responseSeq: number; inputSeq: number; inputText: string; inputFinalized: boolean; suppress: boolean; callNames: Map<string, string> }

/** Gemini Live adapter (API key in `x-goog-api-key` header only; synthesizes ids, no truncate). */
export class GeminiLivePort implements RealtimeVoicePort {
  readonly providerName = 'gemini-live'; readonly sampleRate = INPUT_RATE; readonly outputSampleRate = OUTPUT_RATE
  private readonly cfg: RealtimeBaseConfig; private readonly model: string

  constructor(options: GeminiLiveOptions) {
    this.cfg = parseRealtimeConfig(options, { label: 'Gemini Live', url: DEFAULT_URL, model: 'gemini-2.0-flash-live-001', forbidQuery: true })
    this.model = this.cfg.model.replace(/^models\//, '')
  }

  async connect(options: RealtimeSessionOptions, signal: AbortSignal): Promise<RealtimeVoiceSession> {
    const st: TurnState = { responseSeq: 1, inputSeq: 1, inputText: '', inputFinalized: false, suppress: false, callNames: new Map() }
    let markReady = (): void => undefined
    const ready = new Promise<void>(resolve => { markReady = resolve })
    const { socket, emitter, opened } = openRealtimeSocket(
      this.cfg.factory, { url: this.cfg.baseUrl.toString(), headers: { 'x-goog-api-key': this.cfg.apiKey } },
      signal, this.cfg.connectTimeoutMs, (data, em) => mapEvent(data, em, st, markReady),
    )
    await opened
    sendJson(socket, {
      setup: {
        model: `models/${this.model}`,
        generationConfig: { responseModalities: ['AUDIO'], ...(this.cfg.voice === undefined ? {} : { speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName: this.cfg.voice } } } }) },
        systemInstruction: { parts: [{ text: options.instructions }] },
        tools: options.tools.length === 0 ? [] : [{ functionDeclarations: options.tools.map(t => ({ name: t.name, description: t.description, parameters: t.parameters })) }],
        inputAudioTranscription: {},
        realtimeInputConfig: { automaticActivityDetection: { silenceDurationMs: this.cfg.vadSilenceMs, prefixPaddingMs: 300 } },
      },
    })
    await waitForReady(ready, signal, this.cfg.connectTimeoutMs, () => { try { socket.close(1000, 'setup failed') } catch { /* closed */ } })
    return createRealtimeSession(socket, emitter, this.cfg.maxBufferedBytes, false, {
      audio: data => ({ realtimeInput: { audio: { data, mimeType: `audio/pcm;rate=${INPUT_RATE}` } } }),
      cancel: () => { st.suppress = true },
      truncate: () => { /* unsupported */ },
      toolResult: (id, output) => { sendJson(socket, { toolResponse: { functionResponses: [{ id, name: st.callNames.get(id) ?? 'unknown', response: { output } }] } }); st.callNames.delete(id) },
      say: text => { st.suppress = false; sendJson(socket, { clientContent: { turns: [{ role: 'user', parts: [{ text: SAY_PROMPT(text) }] }], turnComplete: true } }) },
    })
  }
}

function finalizeInput(emitter: RealtimeEmitter, st: TurnState): void {
  if (st.inputFinalized || !st.inputText.trim()) return
  st.inputFinalized = true; emitter.emit({ type: 'transcript', itemId: `in-${st.inputSeq}`, text: st.inputText.trim(), final: true })
}

function mapEvent(data: string, emitter: RealtimeEmitter, st: TurnState, markReady: () => void): void {
  const msg = parseJsonObject(data)
  if (msg === undefined) return
  if (msg.setupComplete !== undefined) { markReady(); emitter.emit({ type: 'ready' }); return }
  const content = asRecord(msg.serverContent)
  if (content !== undefined) {
    const input = asRecord(content.inputTranscription)
    if (input !== undefined && typeof input.text === 'string' && input.text !== '') {
      if (st.inputFinalized) { st.inputSeq += 1; st.inputText = ''; st.inputFinalized = false }
      if (st.inputText === '') emitter.emit({ type: 'speech_started' })
      st.inputText += input.text
      emitter.emit({ type: 'transcript', itemId: `in-${st.inputSeq}`, text: st.inputText.trim(), final: false })
    }
    if (content.interrupted === true) { st.suppress = false; st.responseSeq += 1; emitter.emit({ type: 'speech_started' }) }
    const parts = asRecord(content.modelTurn)?.parts
    if (Array.isArray(parts)) {
      for (const part of parts) {
        const inline = asRecord(asRecord(part)?.inlineData)
        if (inline === undefined) continue
        finalizeInput(emitter, st)
        const audio = decodeBase64Audio(inline.data)
        if (audio !== undefined && !st.suppress) emitter.emit({ type: 'audio', responseId: `resp-${st.responseSeq}`, audio })
      }
    }
    if (content.turnComplete === true || content.generationComplete === true) {
      finalizeInput(emitter, st)
      if (!st.suppress) emitter.emit({ type: 'audio_done', responseId: `resp-${st.responseSeq}` })
      st.suppress = false; st.responseSeq += 1
    }
  }
  const calls = asRecord(msg.toolCall)?.functionCalls
  if (Array.isArray(calls)) {
    finalizeInput(emitter, st)
    for (const c of calls) {
      const e = asRecord(c)
      if (e !== undefined && typeof e.id === 'string' && typeof e.name === 'string') {
        st.callNames.set(e.id, e.name); emitter.emit({ type: 'tool_call', callId: e.id, name: e.name, arguments: JSON.stringify(asRecord(e.args) ?? {}) })
      }
    }
  }
  const usage = asRecord(msg.usageMetadata)
  if (usage !== undefined) emitUsage(emitter, usage.promptTokenCount, usage.responseTokenCount)
  if (msg.error !== undefined) emitProviderError(emitter)
}
