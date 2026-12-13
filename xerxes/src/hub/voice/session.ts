// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { AuthenticatedContext } from '../identityPort.js'
import { estimateUsd, type Reservation, type VoiceBudget } from './budgets.js'
import { allowedModes, buildCapabilities, ttsCodec, type VoiceRuntimeConfig } from './config.js'
import { FrameGate } from './frameGate.js'
import { bytesToPcm16, pcm16DurationMs, pcm16ToBytes, resamplePcm16 } from './pcm.js'
import { speechChunks, type RealtimeEvent, type RealtimeToolSpec, type RealtimeVoiceSession } from './ports.js'
import {
  RECORDER_CODECS, VOICE_LIMITS, VoiceError, decodeVoiceFrame, encodeVoiceFrame, encodeVoiceServerMessage,
  mediaTypeForCodec, parseVoiceClientMessage, type VoiceClientMessage, type VoiceCodec, type VoiceFrame,
  type VoiceMode, type VoiceServerMessage, type VoiceStateName,
} from './protocol.js'
import type { LeaseHolder, SpeakerLeases } from './speakerLease.js'
import { prepareSpeech } from './speech.js'
import type { ExactlyOnceSubmitter, SupervisorReply, SupervisorSubmitOutcome, SupervisorVoiceBridge } from './supervisorBridge.js'
import type { VoiceTranscriptRecord } from './transcripts.js'

export interface VoiceTransport { sendText(text: string): boolean; sendBinary(bytes: Uint8Array): boolean; bufferedAmount(): number; close(code: number, reason: string): void }
export interface VoiceSessionOptions {
  readonly id: string; readonly context: AuthenticatedContext; readonly config: VoiceRuntimeConfig
  readonly supervisor: SupervisorVoiceBridge; readonly submitter: ExactlyOnceSubmitter
  readonly leases: SpeakerLeases; readonly budget: VoiceBudget; readonly clock: () => number
  readonly transport: VoiceTransport; readonly onError?: (error: unknown, context: string) => void
}

const ARM_MS = 120_000, MAX_TRANSCRIBED = 16, MAX_PROTOCOL_STRIKES = 5, SPEECH_CHUNK_BYTES = 32 * 1024, MAX_TOOL_CALLS = 40, MAX_REPLY_TEXT = 8000

export const REALTIME_INSTRUCTIONS = [
  'You are the voice of XERXES, the supervisor of the user\'s coding agents. You are a voice front end, not a second supervisor.',
  'When the user finishes asking for something, call supervisor_submit exactly once for that request. Do not paraphrase it and do not answer it yourself.',
  'Only report what supervisor_status or a supervisor message tells you. Never claim work was done, started or stopped unless a function result says so.',
  'Call supervisor_cancel only when the user clearly asks to stop XERXES\'s current reply. It does not stop background agents, and you must say so if asked.',
  'You cannot approve, confirm, review or grant anything. If asked, tell the user to do it on the screen.',
  'Keep spoken answers short. Read supervisor messages aloud word for word when asked to.',
].join('\n')

const EMPTY_OBJECT = Object.freeze({ type: 'object', properties: {}, additionalProperties: false })
export const REALTIME_TOOLS: readonly RealtimeToolSpec[] = Object.freeze([
  { name: 'supervisor_submit', description: 'Send the user\'s most recent finished utterance, verbatim, to XERXES. Call once per request.', parameters: EMPTY_OBJECT },
  { name: 'supervisor_status', description: 'Read whether XERXES is busy and how many agents are working.', parameters: EMPTY_OBJECT },
  { name: 'supervisor_cancel', description: 'Stop XERXES\'s current reply on this conversation. Does not stop background agents.', parameters: EMPTY_OBJECT },
])

interface ActiveUtterance {
  readonly id: string; readonly generation: number; readonly codec: VoiceCodec; readonly language: string | undefined
  readonly gate: FrameGate; readonly abort: AbortController; readonly startedAt: number; chunks: Uint8Array[]; phase: 'recording' | 'transcribing'
}
interface ActiveResponse {
  readonly id: string; readonly generation: number; readonly abort: AbortController; readonly providerId: string | undefined
  readonly startedAt: number; itemId: string | undefined; sequence: number; sentMs: number
}
interface LiveState {
  readonly rt: RealtimeVoiceSession; readonly gate: FrameGate; readonly clientRate: number; readonly providerRate: number
  readonly outputRate: number; readonly reservations: Reservation[]; readonly startedAt: number; readonly off: () => void
  readonly revisions: Map<string, number>; readonly cancelled: Set<string>; deadline: number
  lastFinal: { readonly id: string; readonly text: string } | undefined; toolCalls: number
}
type StartMessage = Extract<VoiceClientMessage, { type: 'start' }>
type ErrorIds = { readonly utterance_id?: string; readonly response_id?: string }
const evictOldest = <K, V>(map: Map<K, V>, max: number): void => { while (map.size > max) { const k = map.keys().next().value; if (k === undefined) break; map.delete(k) } }

/** One voice WebSocket session: manages push-to-talk and live relay state machines without retaining audio. */
export class VoiceSession {
  private counter = 0; private responseSeq = 0; private conversationId: string | undefined
  private offReply: (() => void) | undefined; private utterance: ActiveUtterance | undefined
  private response: ActiveResponse | undefined; private live: LiveState | undefined
  private liveAbort: AbortController | undefined; private starting = false; private closed = false
  private strikes = 0; private lastActivity: number; private lastState = ''
  private armedUntil = 0; private armedMessageId: string | undefined
  private readonly leaseHolder: LeaseHolder
  private readonly transcribed = new Map<string, { readonly text: string; readonly provider: string; readonly model: string }>()

  constructor(private readonly options: VoiceSessionOptions) {
    this.lastActivity = options.clock()
    const p = options.context.principal
    this.leaseHolder = { userId: p.id, deviceId: p.kind === 'user' ? p.deviceId : '', connectionId: options.id }
  }

  get id(): string { return this.options.id }
  get isClosed(): boolean { return this.closed }
  get principalId(): string { return this.options.context.principal.id }
  get browserSessionId(): string { return this.options.context.browserSessionId }
  get deviceId(): string { return this.leaseHolder.deviceId }
  get activeConversation(): string | undefined { return this.conversationId }

  async handleText(text: string): Promise<void> {
    if (this.closed) return
    let msg: VoiceClientMessage
    try { msg = parseVoiceClientMessage(text) } catch (e) { this.fail(e); if (++this.strikes >= MAX_PROTOCOL_STRIKES) this.end('too many protocol errors', 1008); return }
    this.lastActivity = this.options.clock()
    try {
      switch (msg.type) {
        case 'capabilities': this.send({ type: 'capabilities', capabilities: buildCapabilities(this.options.config) }); return
        case 'start': await this.onStart(msg); return
        case 'commit': await this.onCommit(msg); return
        case 'submit': await this.onSubmit(msg); return
        case 'interrupt': this.onInterrupt(msg); return
        case 'renew': this.onRenew(); return
        case 'expect_reply': await this.onExpectReply(msg); return
        case 'stop': this.end('stopped'); return
      }
    } catch (e) { this.fail(e) }
  }

  handleBinary(bytes: Uint8Array): void {
    if (this.closed) return
    let frame: VoiceFrame
    try { frame = decodeVoiceFrame(bytes) } catch (e) { this.sendError(e instanceof VoiceError ? e : new VoiceError('VOICE_PROTOCOL', 'malformed audio frame')); this.abortStream(); return }
    const live = this.live, utt = this.utterance?.phase === 'recording' ? this.utterance : undefined, gate = live?.gate ?? utt?.gate
    if (gate === undefined) { this.sendError(new VoiceError('VOICE_STALE', 'no audio stream is open for this frame')); return }
    const conv = this.conversationId
    if (conv === undefined || !this.options.leases.isHolder(conv, this.leaseHolder)) { this.sendError(new VoiceError('VOICE_PERMISSION', 'you no longer hold the speaker lease for this conversation')); this.abortStream(); return }
    const verdict = gate.check(frame)
    if (!verdict.ok) { this.sendError(verdict.error); if (verdict.fatal) this.abortStream(); return }
    this.options.leases.renew(conv, this.leaseHolder)
    if (live !== undefined) { this.feedLive(live, frame); return }
    this.lastActivity = this.options.clock(); utt?.chunks.push(frame.payload.slice())
  }

  dispose(): void { this.teardown() }

  tick(): void {
    if (this.closed) return
    const now = this.options.clock(), { settings } = this.options.config
    if (this.live !== undefined) {
      if (now >= this.live.deadline) { this.sendError(new VoiceError('VOICE_LIMIT', 'the live session reached its time limit; start a new one')); this.end('session limit'); return }
      if (now - this.lastActivity > settings.idleSeconds * 1000) { this.end('idle'); return }
      if (this.conversationId !== undefined) this.options.leases.renew(this.conversationId, this.leaseHolder)
      return
    }
    if (this.utterance?.phase === 'recording' && now - this.utterance.startedAt > settings.maxUtteranceSeconds * 1000 + 5000) { this.sendError(new VoiceError('VOICE_LIMIT', 'the recording exceeded the time limit')); this.abortStream(); return }
    if (now - this.lastActivity > settings.pttIdleSeconds * 1000) this.end('idle')
  }

  private async onStart(msg: StartMessage): Promise<void> {
    const { config } = this.options
    if (!config.settings.enabled) throw new VoiceError('VOICE_UNAVAILABLE', 'voice is disabled on this hub')
    if (!allowedModes(config).includes(msg.mode)) throw new VoiceError('VOICE_UNAVAILABLE', msg.mode === 'live' ? 'live voice is not configured on this hub' : 'speech-to-text is not configured on this hub')
    if (this.options.context.principal.kind !== 'user') throw new VoiceError('VOICE_PERMISSION', 'voice is only available to signed-in people')
    if (this.starting || this.utterance !== undefined || this.live !== undefined) throw new VoiceError('VOICE_BUSY', 'a recording or live session is already in progress on this connection')
    if (msg.mode === 'push_to_talk' && !RECORDER_CODECS.includes(msg.codec)) throw new VoiceError('VOICE_FORMAT', 'unsupported recording format')
    if (msg.mode === 'live') {
      if (msg.codec !== 'pcm16') throw new VoiceError('VOICE_FORMAT', 'live voice needs mono PCM16 audio')
      if (msg.sample_rate === undefined) throw new VoiceError('VOICE_PROTOCOL', 'live voice needs a sample_rate')
    }
    this.starting = true
    try {
      const allowed = await this.options.supervisor.authorize(msg.conversation_id, this.options.context.actor)
      if (this.closed) return
      if (!allowed) throw new VoiceError('VOICE_PERMISSION', 'you cannot use voice on this conversation')
      this.bindConversation(msg.conversation_id); this.takeLease(msg.conversation_id)
      if (msg.mode === 'push_to_talk') this.beginUtterance(msg)
      else await this.beginLive(msg)
    } finally { this.starting = false }
  }

  private bindConversation(conversationId: string): void {
    if (this.conversationId === conversationId) return
    this.offReply?.()
    if (this.conversationId !== undefined) this.options.leases.release(this.conversationId, this.leaseHolder)
    this.conversationId = conversationId
    this.offReply = this.options.supervisor.onReply(conversationId, reply => { void this.onReply(reply).catch(e => this.fail(e)) })
  }

  private takeLease(conversationId: string): void {
    const out = this.options.leases.acquire(conversationId, this.leaseHolder)
    this.send({ type: 'lease', conversation_id: conversationId, held_by_you: out.ok, expires_at: new Date(out.expiresAt).toISOString() })
    if (!out.ok) throw new VoiceError('VOICE_BUSY', 'someone else is speaking on this conversation')
  }

  private beginUtterance(msg: StartMessage): void {
    const { settings } = this.options.config, generation = ++this.counter
    this.utterance = {
      id: msg.utterance_id, generation, codec: msg.codec, language: msg.language ?? settings.language,
      gate: new FrameGate({ generation, codec: msg.codec, maxBytes: settings.maxUtteranceBytes, maxSeconds: settings.maxUtteranceSeconds, now: this.options.clock }),
      abort: new AbortController(), startedAt: this.options.clock(), chunks: [], phase: 'recording',
    }
    this.setState('listening', generation, { utterance_id: msg.utterance_id })
  }

  private async onCommit(msg: Extract<VoiceClientMessage, { type: 'commit' }>): Promise<void> {
    const utt = this.utterance
    if (utt === undefined || utt.id !== msg.utterance_id || utt.phase !== 'recording') throw new VoiceError('VOICE_STALE', 'there is no matching recording to finish')
    const { config } = this.options, stt = config.stt
    if (stt === undefined) { this.clearUtterance(utt); throw new VoiceError('VOICE_UNAVAILABLE', 'speech-to-text is not configured on this hub') }
    utt.phase = 'transcribing'; this.setState('transcribing', utt.generation, { utterance_id: utt.id })
    const audio = utt.chunks.length === 1 ? utt.chunks[0]! : Buffer.concat(utt.chunks); utt.chunks = []
    if (audio.byteLength === 0) { this.send({ type: 'transcript', utterance_id: utt.id, revision: 1, text: '', final: true }); this.clearUtterance(utt); return }
    let res: Reservation
    try { res = this.options.budget.reserve(this.principalId, this.id, 'stt', estimateUsd(config.settings.pricing, 'stt', Math.max(utt.gate.durationMs, this.options.clock() - utt.startedAt) / 60_000)) }
    catch (e) { this.clearUtterance(utt); throw e }
    let result
    try { result = await stt.transcribe({ audio, mediaType: mediaTypeForCodec(utt.codec), ...(utt.language === undefined ? {} : { language: utt.language }) }, utt.abort.signal) }
    catch (e) {
      if (utt.abort.signal.aborted) this.options.budget.release(res); else this.options.budget.settle(res)
      if (this.utterance === utt) this.clearUtterance(utt); this.sendUsage()
      if (e instanceof VoiceError) throw e; throw new VoiceError('VOICE_PROVIDER', 'the transcription provider failed', e)
    }
    this.options.budget.settle(res); this.sendUsage()
    if (this.utterance !== utt || this.closed) return
    const text = result.text.trim()
    this.send({ type: 'transcript', utterance_id: utt.id, revision: 1, text, final: true }); this.clearUtterance(utt)
    if (!text) return
    this.transcribed.set(utt.id, { text, provider: result.provider, model: result.model }); evictOldest(this.transcribed, MAX_TRANSCRIBED)
    this.persist({ ...this.recordBase(), kind: 'transcript', utteranceId: utt.id, displayName: this.options.context.actor.display_name, mode: 'push_to_talk', text, provider: result.provider, model: result.model })
    if (msg.submit === true && !config.settings.confirmTranscript) await this.submitUtterance(utt.id, text, text)
  }

  private async onSubmit(msg: Extract<VoiceClientMessage, { type: 'submit' }>): Promise<void> {
    const rec = this.transcribed.get(msg.utterance_id)
    if (rec === undefined) throw new VoiceError('VOICE_STALE', 'that transcript is no longer available; send the text as a normal message')
    await this.submitUtterance(msg.utterance_id, msg.text, rec.text)
  }

  private async commitSubmission(conv: string, utteranceId: string, text: string, recognized: string, mode: VoiceMode): Promise<SupervisorSubmitOutcome> {
    const actor = this.options.context.actor
    this.armedUntil = this.options.clock() + ARM_MS; this.armedMessageId = undefined
    let outcome: SupervisorSubmitOutcome
    try { outcome = await this.options.submitter.submit(conv, text, actor, `voice:${utteranceId}`) } catch (e) { this.armedUntil = 0; throw e }
    if (!outcome.accepted) { this.armedUntil = 0; return outcome }
    this.send({ type: 'submitted', utterance_id: utteranceId, duplicate: outcome.duplicate, ...(outcome.messageId === undefined ? {} : { message_id: outcome.messageId }) })
    if (outcome.duplicate) { this.armedUntil = 0; return outcome }
    this.armedMessageId = outcome.messageId
    this.persist({ ...this.recordBase(conv), kind: 'submitted', utteranceId, displayName: actor.display_name, mode, text, edited: text !== recognized })
    return outcome
  }

  private async submitUtterance(utteranceId: string, text: string, recognized: string): Promise<void> {
    const conv = this.conversationId; if (conv === undefined) throw new VoiceError('VOICE_STALE', 'no conversation is open')
    if (!(await this.options.supervisor.authorize(conv, this.options.context.actor))) throw new VoiceError('VOICE_PERMISSION', 'you cannot send to this conversation')
    this.takeLease(conv)
    const outcome = await this.commitSubmission(conv, utteranceId, text, recognized, this.live === undefined ? 'push_to_talk' : 'live')
    if (!outcome.accepted) throw new VoiceError('VOICE_PERMISSION', 'the supervisor did not accept the message')
    if (!outcome.duplicate) this.setState('thinking', this.counter)
  }

  private async onExpectReply(msg: Extract<VoiceClientMessage, { type: 'expect_reply' }>): Promise<void> {
    if (msg.enabled === false) { this.armedUntil = 0; return }
    if (msg.conversation_id !== undefined) {
      if (!this.options.config.settings.enabled) throw new VoiceError('VOICE_UNAVAILABLE', 'voice is disabled on this hub')
      if (this.options.context.principal.kind !== 'user') throw new VoiceError('VOICE_PERMISSION', 'voice is only available to signed-in people')
      if (!(await this.options.supervisor.authorize(msg.conversation_id, this.options.context.actor))) throw new VoiceError('VOICE_PERMISSION', 'you cannot use voice on this conversation')
      if (this.closed) return; this.bindConversation(msg.conversation_id)
    }
    if (this.conversationId === undefined) throw new VoiceError('VOICE_STALE', 'no conversation is open')
    this.armedUntil = this.options.clock() + ARM_MS; this.armedMessageId = undefined
  }

  private interruptResponse(resp: ActiveResponse, playedMs: number | undefined, persistPlayed: number | undefined): void {
    this.endResponse(resp, true)
    if (this.live !== undefined) {
      this.live.rt.cancelResponse()
      if (resp.providerId !== undefined) this.live.cancelled.add(resp.providerId)
      if (this.live.rt.supportsTruncate && resp.itemId !== undefined) this.live.rt.truncate(resp.itemId, playedMs ?? resp.sentMs)
    }
    this.persist({ ...this.recordBase(), kind: 'interruption', responseId: resp.id, ...(persistPlayed === undefined ? {} : { playedMs: persistPlayed }) })
  }

  private onInterrupt(msg: Extract<VoiceClientMessage, { type: 'interrupt' }>): void {
    const resp = this.response
    if (resp !== undefined && (msg.response_id === undefined || msg.response_id === resp.id)) { this.interruptResponse(resp, msg.played_ms, msg.played_ms); this.setState('interrupted', this.counter) }
    if (this.utterance !== undefined) this.clearUtterance(this.utterance); this.armedUntil = 0
  }

  private onRenew(): void {
    if (this.conversationId === undefined) throw new VoiceError('VOICE_STALE', 'no conversation is open')
    this.takeLease(this.conversationId)
    if (this.live === undefined) return
    const { settings } = this.options.config
    this.live.reservations.push(this.options.budget.reserve(this.principalId, this.id, 'realtime', estimateUsd(settings.pricing, 'realtime', settings.maxSessionSeconds / 60)))
    this.live.deadline = this.options.clock() + settings.maxSessionSeconds * 1000; this.live.gate.extend(); this.sendUsage()
  }

  private async onReply(reply: SupervisorReply): Promise<void> {
    if (this.closed || this.armedUntil <= this.options.clock()) return
    if (reply.inReplyTo !== undefined && this.armedMessageId !== undefined && reply.inReplyTo !== this.armedMessageId) return
    this.armedUntil = 0; this.armedMessageId = undefined
    if (this.live !== undefined) {
      const spoken = prepareSpeech(reply.text, VOICE_LIMITS.maxSpokenChars).join(' ')
      this.send({ type: 'reply', response_id: `${this.id}-r${++this.responseSeq}`, generation: this.counter, text: reply.text.slice(0, MAX_REPLY_TEXT), spoken: spoken !== '', ...(reply.inReplyTo === undefined ? {} : { message_id: reply.inReplyTo }) })
      if (spoken) this.live.rt.say(spoken); return
    }
    await this.speakReply(reply)
  }

  private newResponse(providerId: string | undefined): ActiveResponse {
    return { id: `${this.id}-r${++this.responseSeq}`, generation: ++this.counter, abort: new AbortController(), providerId, startedAt: this.options.clock(), itemId: undefined, sequence: 0, sentMs: 0 }
  }

  private async speakReply(reply: SupervisorReply): Promise<void> {
    const { config } = this.options, tts = config.tts, sentences = prepareSpeech(reply.text, VOICE_LIMITS.maxSpokenChars)
    if (this.response !== undefined) this.endResponse(this.response, true)
    const resp = this.newResponse(undefined)
    let res: Reservation | undefined
    if (tts !== undefined && sentences.length > 0) { try { res = this.options.budget.reserve(this.principalId, this.id, 'tts', estimateUsd(config.settings.pricing, 'tts', sentences.reduce((s, t) => s + t.length, 0))) } catch (e) { this.fail(e) } }
    this.send({ type: 'reply', response_id: resp.id, generation: resp.generation, text: reply.text.slice(0, MAX_REPLY_TEXT), spoken: res !== undefined, ...(reply.inReplyTo === undefined ? {} : { message_id: reply.inReplyTo }) })
    if (tts === undefined || res === undefined) { this.setState('idle', this.counter); return }
    this.response = resp; this.setState('buffering', resp.generation, { response_id: resp.id })
    this.send({ type: 'audio_start', response_id: resp.id, generation: resp.generation, delivery: tts.delivery, codec: ttsCodec(config.settings) })
    let first = true
    try {
      for (let i = 0; i < sentences.length; i += 1) {
        let codec: VoiceCodec = ttsCodec(config.settings)
        for await (const chunk of speechChunks(tts, { text: sentences[i]!, format: config.settings.ttsFormat }, resp.abort.signal, SPEECH_CHUNK_BYTES)) {
          if (this.response !== resp) return; codec = chunk.codec
          if (!this.sendAudio(resp, codec, chunk.bytes, false, false)) { this.overloaded(resp); return }
          if (first) { first = false; this.setState('speaking', resp.generation, { response_id: resp.id }) }
        }
        if (this.response !== resp) return
        if (!this.sendAudio(resp, codec, new Uint8Array(0), i === sentences.length - 1, true)) { this.overloaded(resp); return }
      }
      if (this.response === resp) { this.response = undefined; this.send({ type: 'audio_end', response_id: resp.id, generation: resp.generation, interrupted: false }); if (this.utterance === undefined) this.setState('idle', this.counter) }
    } catch (e) { if (this.response === resp) { this.endResponse(resp, true); this.fail(e) } }
    finally { this.options.budget.settle(res); this.sendUsage() }
  }

  private sendAudio(resp: ActiveResponse, codec: VoiceCodec, payload: Uint8Array, final: boolean, clipEnd: boolean): boolean {
    const bytes = encodeVoiceFrame({ stream: 'tts', codec, generation: resp.generation, sequence: resp.sequence, timestampMs: Math.max(0, this.options.clock() - resp.startedAt), final, clipEnd }, payload)
    if (this.options.transport.bufferedAmount() + bytes.byteLength > VOICE_LIMITS.maxBufferedBytes || !this.options.transport.sendBinary(bytes)) return false
    resp.sequence += 1; return true
  }

  private overloaded(resp: ActiveResponse): void { this.sendError(new VoiceError('VOICE_OVERLOADED', 'this connection is too slow to stream audio; playback was ended'), { response_id: resp.id }); this.endResponse(resp, true) }
  private endResponse(resp: ActiveResponse, interrupted: boolean): void { if (this.response === resp) this.response = undefined; resp.abort.abort(); this.send({ type: 'audio_end', response_id: resp.id, generation: resp.generation, interrupted }) }

  private async beginLive(msg: StartMessage): Promise<void> {
    const { config } = this.options, { settings } = config, port = config.realtime, clientRate = msg.sample_rate
    if (port === undefined || clientRate === undefined) throw new VoiceError('VOICE_UNAVAILABLE', 'live voice is not configured on this hub')
    const res = this.options.budget.reserve(this.principalId, this.id, 'realtime', estimateUsd(settings.pricing, 'realtime', settings.maxSessionSeconds / 60))
    const abort = new AbortController(); this.liveAbort = abort; const language = msg.language ?? settings.language
    let rt: RealtimeVoiceSession
    try { rt = await port.connect({ instructions: REALTIME_INSTRUCTIONS, tools: REALTIME_TOOLS, sampleRate: port.sampleRate, ...(language === undefined ? {} : { language }) }, abort.signal) }
    catch (e) { this.options.budget.release(res); this.liveAbort = undefined; if (e instanceof VoiceError) throw e; throw new VoiceError('VOICE_PROVIDER', 'the realtime provider is unavailable', e) }
    if (this.closed || abort.signal.aborted) { rt.close(); this.options.budget.release(res); return }
    const generation = ++this.counter, now = this.options.clock()
    this.live = {
      rt, clientRate, providerRate: port.sampleRate, outputRate: port.outputSampleRate ?? port.sampleRate,
      gate: new FrameGate({ generation, codec: 'pcm16', maxBytes: Math.ceil(clientRate * 2 * settings.maxSessionSeconds * 1.25), maxSeconds: settings.maxSessionSeconds, now: this.options.clock }),
      reservations: [res], startedAt: now, deadline: now + settings.maxSessionSeconds * 1000,
      off: rt.onEvent(ev => this.onRealtimeEvent(ev)), revisions: new Map(), cancelled: new Set(), lastFinal: undefined, toolCalls: 0,
    }
    this.lastActivity = now; this.setState('listening', generation, { utterance_id: msg.utterance_id })
  }

  private feedLive(live: LiveState, frame: VoiceFrame): void {
    if (frame.payload.byteLength % 2 !== 0) { this.sendError(new VoiceError('VOICE_FORMAT', 'PCM16 audio must have an even byte length')); this.end('bad audio'); return }
    const bytes = live.clientRate === live.providerRate ? frame.payload : pcm16ToBytes(resamplePcm16(bytesToPcm16(frame.payload), live.clientRate, live.providerRate))
    if (!live.rt.sendAudio(bytes)) { this.sendError(new VoiceError('VOICE_OVERLOADED', 'the realtime provider connection is backed up; the session was ended')); this.end('overloaded') }
  }

  private onRealtimeEvent(ev: RealtimeEvent): void {
    const live = this.live; if (live === undefined || this.closed) return
    switch (ev.type) {
      case 'ready': this.setState('listening', this.counter); return
      case 'speech_started': this.lastActivity = this.options.clock(); if (this.response !== undefined) this.interruptResponse(this.response, this.response.sentMs, Math.floor(this.response.sentMs)); this.setState('listening', this.counter); return
      case 'speech_stopped': this.lastActivity = this.options.clock(); this.setState('thinking', this.counter); return
      case 'transcript': {
        this.lastActivity = this.options.clock()
        const rev = (live.revisions.get(ev.itemId) ?? 0) + 1; live.revisions.set(ev.itemId, rev); evictOldest(live.revisions, 64)
        this.send({ type: 'transcript', utterance_id: ev.itemId, revision: rev, text: ev.text, final: ev.final })
        if (ev.final && ev.text !== '') {
          live.lastFinal = { id: ev.itemId, text: ev.text }
          this.persist({ ...this.recordBase(), kind: 'transcript', utteranceId: ev.itemId, displayName: this.options.context.actor.display_name, mode: 'live', text: ev.text, provider: this.options.config.realtime?.providerName ?? 'realtime' })
        }
        return
      }
      case 'audio': this.onProviderAudio(live, ev); return
      case 'audio_done': {
        if (live.cancelled.delete(ev.responseId)) return
        const resp = this.response; if (resp === undefined || resp.providerId !== ev.responseId) return
        this.sendAudio(resp, 'pcm16', new Uint8Array(0), true, true); this.response = undefined
        this.send({ type: 'audio_end', response_id: resp.id, generation: resp.generation, interrupted: false }); this.setState('listening', this.counter); return
      }
      case 'tool_call': this.lastActivity = this.options.clock(); void this.onToolCall(live, ev.callId, ev.name).catch(e => this.fail(e)); return
      case 'usage': return
      case 'error': this.sendError(ev.error); this.end('provider error'); return
      case 'closed': this.end('provider closed'); return
    }
  }

  private onProviderAudio(live: LiveState, ev: Extract<RealtimeEvent, { type: 'audio' }>): void {
    if (live.cancelled.has(ev.responseId)) return
    this.lastActivity = this.options.clock()
    let resp = this.response
    if (resp === undefined || resp.providerId !== ev.responseId) {
      if (resp !== undefined) this.endResponse(resp, true)
      resp = this.newResponse(ev.responseId); this.response = resp
      this.send({ type: 'audio_start', response_id: resp.id, generation: resp.generation, delivery: 'streaming', codec: 'pcm16', sample_rate: live.outputRate })
      this.setState('speaking', resp.generation, { response_id: resp.id })
    }
    if (ev.itemId !== undefined) resp.itemId = ev.itemId
    for (let off = 0; off < ev.audio.byteLength; off += SPEECH_CHUNK_BYTES) {
      const part = ev.audio.subarray(off, off + SPEECH_CHUNK_BYTES)
      if (!this.sendAudio(resp, 'pcm16', part, false, true)) { this.overloaded(resp); live.rt.cancelResponse(); live.cancelled.add(ev.responseId); return }
      resp.sentMs += pcm16DurationMs(part.byteLength, live.outputRate)
    }
  }

  private async onToolCall(live: LiveState, callId: string, name: string): Promise<void> {
    live.toolCalls += 1
    let output: string
    try {
      if (live.toolCalls > MAX_TOOL_CALLS) throw new VoiceError('VOICE_LIMIT', 'too many function calls in this session')
      const conv = this.conversationId; if (conv === undefined) throw new VoiceError('VOICE_STALE', 'no conversation is open')
      if (name === 'supervisor_submit') {
        const final = live.lastFinal
        if (final === undefined) output = JSON.stringify({ ok: false, error: "the user's words are not finished yet; wait for them to finish speaking" })
        else {
          const out = await this.commitSubmission(conv, final.id, final.text, final.text, 'live')
          output = JSON.stringify(!out.accepted ? { ok: false, error: 'the supervisor did not accept the message' }
            : { ok: true, duplicate: out.duplicate, note: out.duplicate ? 'This request was already sent.' : 'Sent to XERXES. Its answer will be read to the user.' })
        }
      } else if (name === 'supervisor_status') {
        const st = await this.options.supervisor.status(conv)
        output = JSON.stringify({ ok: true, busy: st.busy, ...(st.agentsWorking === undefined ? {} : { agents_working: st.agentsWorking }), ...(st.summary === undefined ? {} : { summary: st.summary.slice(0, 800) }) })
      } else if (name === 'supervisor_cancel') {
        const res = await this.options.supervisor.cancel(conv, this.options.context.actor)
        output = JSON.stringify({ ok: true, cancelled: res.cancelled, note: 'Background agents keep running.' })
      } else output = JSON.stringify({ ok: false, error: 'unknown function' })
    } catch (e) { output = JSON.stringify({ ok: false, error: e instanceof VoiceError ? e.message : 'the request failed' }) }
    if (this.live === live && !this.closed) live.rt.sendToolResult(callId, output)
  }

  end(reason: string, code = 1000): void { if (this.closed) return; this.sendUsage(); this.teardown(); this.options.transport.close(code, reason.slice(0, 100)) }

  private teardown(): void {
    if (this.closed && this.live === undefined) return
    this.closed = true; this.utterance?.abort.abort(); this.utterance = undefined; this.response?.abort.abort(); this.response = undefined; this.liveAbort?.abort()
    if (this.live !== undefined) {
      const live = this.live; this.live = undefined; live.off()
      try { live.rt.close() } catch (e) { this.options.onError?.(e, 'close realtime') }
      const [first, ...rest] = live.reservations
      if (first !== undefined) this.options.budget.settle(first, estimateUsd(this.options.config.settings.pricing, 'realtime', (this.options.clock() - live.startedAt) / 60_000))
      for (const extra of rest) this.options.budget.settle(extra, 0)
    }
    this.offReply?.(); this.offReply = undefined; this.options.leases.releaseConnection(this.id); this.options.budget.endSession(this.id)
  }

  private abortStream(): void { if (this.live !== undefined) this.end('stream error'); else if (this.utterance !== undefined) this.clearUtterance(this.utterance) }
  private clearUtterance(utt: ActiveUtterance): void { utt.abort.abort(); utt.chunks = []; if (this.utterance === utt) this.utterance = undefined; if (!this.closed && this.response === undefined) this.setState('idle', this.counter) }
  private recordBase(conv = this.conversationId ?? '') { return { conversationId: conv, userId: this.principalId, deviceId: this.leaseHolder.deviceId, at: new Date(this.options.clock()).toISOString() } }
  private setState(state: VoiceStateName, generation: number, ids: ErrorIds = {}): void {
    const key = `${state}:${generation}:${ids.utterance_id ?? ''}:${ids.response_id ?? ''}`
    if (key === this.lastState) return; this.lastState = key
    this.send({ type: 'state', state, generation, ...(this.conversationId === undefined ? {} : { conversation_id: this.conversationId }), ...ids })
  }
  private send(msg: VoiceServerMessage): boolean { try { return this.options.transport.sendText(encodeVoiceServerMessage(msg)) } catch (e) { this.options.onError?.(e, 'send'); return false } }
  private sendError(error: VoiceError, ids: ErrorIds = {}): void { this.send({ type: 'error', code: error.code, message: error.message, ...ids }) }
  private sendUsage(): void {
    const u = this.options.budget.usage(this.principalId, this.id)
    this.send({ type: 'usage', session_usd: u.sessionUsd, daily_usd: u.dailyUsd, unknown_cost: u.unknownCost, ...(u.maxSessionUsd === undefined ? {} : { max_session_usd: u.maxSessionUsd }), ...(u.maxDailyUsd === undefined ? {} : { max_daily_usd: u.maxDailyUsd }) })
  }
  private fail(e: unknown): void { if (e instanceof VoiceError) { this.sendError(e); return } this.options.onError?.(e, 'voice'); this.sendError(new VoiceError('VOICE_PROVIDER', 'voice failed unexpectedly')) }
  private persist(record: VoiceTranscriptRecord): void { void this.options.config.transcripts?.append(record).catch(e => this.options.onError?.(e, 'persist transcript')) }
}
