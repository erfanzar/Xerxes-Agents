// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError, ProviderError, StreamTruncatedError } from '../core/errors.js'
import { asRecord } from '../core/parse.js'
import { messageText, type ChatMessage, type ImageUrlContentPart } from '../types/messages.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { collectLlmCompletion, type CompletionRequest, type FetchImplementation, type LlmClient, type LlmCompletion, type LlmDelta, type TokenUsage } from './client.js'
import { credentialFingerprint } from './credentialFingerprint.js'
import { assertOutputTokenLimit } from './outputTokenLimit.js'

const PI_THINKING_LEVELS = new Set(['minimal', 'low', 'medium', 'high', 'xhigh', 'max'])

export interface PiMessagesRewriteImpact { changed: boolean; messageCountChange: number; policyId: string; policyVersion: number; systemPromptChanged: boolean; tokenCountChange: number }
export interface PiWireToolCall { arguments: JsonObject; id: string; name: string; namespace?: string; thoughtSignature?: string; type: 'toolCall' }
export interface PiWireUsage {
  cacheRead: number; cacheWrite: number; cacheWrite1h?: number
  cost: { cacheRead: number; cacheWrite: number; input: number; output: number; total: number }
  input: number; output: number; reasoning?: number; totalTokens: number
}
export type PiMessagesEvent =
  | { type: 'start' }
  | { type: 'text_start'; contentIndex: number }
  | { type: 'text_delta'; contentIndex: number; delta: string }
  | { content: string; contentIndex: number; contentSignature?: string; type: 'text_end' }
  | { contentIndex: number; type: 'thinking_start' }
  | { contentIndex: number; delta: string; type: 'thinking_delta' }
  | { content: string; contentIndex: number; contentSignature?: string; redacted?: boolean; type: 'thinking_end' }
  | { contentIndex: number; id: string; toolName: string; type: 'toolcall_start' }
  | { contentIndex: number; delta: string; type: 'toolcall_delta' }
  | { contentIndex: number; toolCall: PiWireToolCall; type: 'toolcall_end' }
  | { reason: 'stop' | 'length' | 'toolUse'; responseId?: string; rewrite?: PiMessagesRewriteImpact; type: 'done'; usage: PiWireUsage }
  | { errorMessage?: string; reason: 'aborted' | 'error'; responseId?: string; rewrite?: PiMessagesRewriteImpact; type: 'error'; usage: PiWireUsage }
export interface PiMessagesContext { messages: Record<string, unknown>[]; systemPrompt?: string; tools?: Record<string, unknown>[] }
export interface PiMessagesClientOptions {
  readonly apiKey?: string; readonly debug?: boolean; readonly baseUrl?: string
  readonly environment?: Readonly<Record<string, string | undefined>>
  readonly fetchImplementation?: FetchImplementation; readonly headers?: Readonly<Record<string, string>>; readonly providerName?: string
}

export class PiMessagesResponseError extends ProviderError {
  code: string | undefined
  readonly diagnosticDetails: Record<string, unknown>
  constructor(provider: string, message: string, code: string | undefined, diagnosticDetails: Record<string, unknown>) {
    super(provider, message); this.name = 'PiMessagesResponseError'; this.code = code; this.diagnosticDetails = diagnosticDetails
  }
}

function createResponseError(url: URL, response: Response, body: string, providerId: string, modelId: string): PiMessagesResponseError {
  let errObj: Record<string, unknown> | undefined
  try { errObj = asRecord(asRecord(JSON.parse(body))?.error) } catch { /* not JSON */ }
  const message = typeof errObj?.message === 'string' ? errObj.message : undefined
  const code = typeof errObj?.code === 'string' ? errObj.code : undefined
  return new PiMessagesResponseError(providerId, `${response.status} ${response.statusText}: ${message ?? body}${code ? ` (${code})` : ''}`, code, {
    body: errObj ? undefined : (body.length > 8_192 ? `${body.slice(0, 8_192)}…` : body),
    error: errObj, model: modelId, provider: providerId, status: response.status, statusText: response.statusText,
    timestampMs: Date.now(), url: url.toString(), version: 1,
  })
}

const toTokenUsage = (u: PiWireUsage): TokenUsage => ({
  ...(typeof u.cacheWrite === 'number' ? { cacheCreationTokens: u.cacheWrite } : {}),
  ...(typeof u.cacheRead === 'number' ? { cacheReadTokens: u.cacheRead } : {}),
  inputTokens: u.input, outputTokens: u.output,
  ...(typeof u.reasoning === 'number' ? { reasoningTokens: u.reasoning } : {}),
})

class PiMessagesEventConverter {
  private readonly thinkingParts = new Map<number, string>()
  private readonly textParts = new Map<number, string>()
  private readonly toolJson = new Map<number, { id: string; json: string; name: string }>()

  convert(event: PiMessagesEvent): LlmDelta | undefined {
    switch (event.type) {
      case 'start': case 'text_start': case 'thinking_start': return undefined
      case 'text_delta': this.textParts.set(event.contentIndex, (this.textParts.get(event.contentIndex) ?? '') + event.delta); return { content: event.delta }
      case 'text_end': return this.authoritativeDelta(this.textParts, event.contentIndex, event.content, 'text_end')
      case 'thinking_delta': this.thinkingParts.set(event.contentIndex, (this.thinkingParts.get(event.contentIndex) ?? '') + event.delta); return { thinking: event.delta }
      case 'thinking_end': {
        const delta = this.authoritativeDelta(this.thinkingParts, event.contentIndex, event.content, 'thinking_end')
        return event.contentSignature === undefined ? delta : { ...delta, thinkingSignature: event.contentSignature }
      }
      case 'toolcall_start': this.toolJson.set(event.contentIndex, { id: event.id, json: '', name: event.toolName }); return undefined
      case 'toolcall_delta': { const p = this.toolJson.get(event.contentIndex); if (p) p.json += event.delta; return undefined }
      case 'toolcall_end':
        this.toolJson.delete(event.contentIndex)
        return { toolCalls: [{ id: event.toolCall.id, type: 'function', function: { name: event.toolCall.name, arguments: event.toolCall.arguments } }] }
      case 'done': return { finishReason: event.reason === 'toolUse' ? 'tool_calls' : event.reason, usage: toTokenUsage(event.usage) }
      case 'error': throw new ProviderError('pi-messages', event.errorMessage ?? `pi-messages stream failed (${event.reason})`)
    }
  }

  private authoritativeDelta(parts: Map<number, string>, index: number, content: string, eventType: 'text_end' | 'thinking_end'): LlmDelta | undefined {
    const acc = parts.get(index) ?? ''
    parts.set(index, content)
    if (content === acc) return undefined
    if (!content.startsWith(acc)) throw new ProviderError('pi-messages', `${eventType} content diverges from the streamed deltas; the backend rewrote text that was already emitted`)
    const rem = content.slice(acc.length)
    return eventType === 'text_end' ? { content: rem } : { thinking: rem }
  }
}

function parsePiMessagesEvent(raw: string): PiMessagesEvent | undefined {
  const data = raw.split('\n').find(l => l.startsWith('data:'))?.slice(5).trim()
  return !data || data === '[DONE]' ? undefined : JSON.parse(data) as PiMessagesEvent
}

export async function* readPiMessagesEvents(stream: ReadableStream<Uint8Array>): AsyncGenerator<PiMessagesEvent> {
  const decoder = new TextDecoder(), reader = stream.getReader()
  let buffer = ''
  try {
    for (;;) {
      const { done, value } = await reader.read()
      buffer = (buffer + (done ? decoder.decode() : decoder.decode(value, { stream: true }))).replaceAll('\r\n', '\n')
      for (let split = buffer.indexOf('\n\n'); split !== -1; split = buffer.indexOf('\n\n')) {
        const event = parsePiMessagesEvent(buffer.slice(0, split))
        if (event !== undefined) yield event
        buffer = buffer.slice(split + 2)
      }
      if (done) break
    }
    if (buffer.trim()) { const event = parsePiMessagesEvent(buffer); if (event !== undefined) yield event }
  } finally { reader.releaseLock() }
}

const piImagePart = (part: ImageUrlContentPart): Record<string, unknown> => {
  const m = /^data:([^;,]+);base64,([A-Za-z0-9+/=\r\n]+)$/.exec(part.image_url.url)
  return m?.[1] && m[2] ? { type: 'image', data: m[2].replaceAll(/\s/g, ''), mimeType: m[1] } : { type: 'text', text: `[Image: ${part.image_url.url}]` }
}
const zeroedUsage = (): PiWireUsage => ({ cacheRead: 0, cacheWrite: 0, cost: { cacheRead: 0, cacheWrite: 0, input: 0, output: 0, total: 0 }, input: 0, output: 0, totalTokens: 0 })

function piWireMessages(messages: readonly ChatMessage[], wire: { modelId: string; now: () => number; providerId: string }): Record<string, unknown>[] {
  const toolNames = new Map<string, string>()
  for (const m of messages) if (m.role === 'assistant') for (const c of m.tool_calls ?? []) toolNames.set(c.id, c.function.name)
  const out: Record<string, unknown>[] = []
  for (const m of messages) {
    if (m.role === 'system') continue
    if (m.role === 'user') {
      out.push({
        role: 'user',
        content: typeof m.content === 'string' ? m.content : m.content.map(p => p.type === 'text' ? { type: 'text', text: p.text } : piImagePart(p)),
        timestamp: wire.now(),
      })
      continue
    }
    if (m.role === 'assistant') {
      const content: Record<string, unknown>[] = []
      if (m.thinking) content.push({ type: 'thinking', thinking: m.thinking, ...(m.thinking_signature ? { thinkingSignature: m.thinking_signature } : {}) })
      const text = messageText(m)
      if (text) content.push({ type: 'text', text })
      for (const c of m.tool_calls ?? []) content.push({ type: 'toolCall', id: c.id, name: c.function.name, arguments: c.function.arguments })
      out.push({
        role: 'assistant', api: 'pi-messages', provider: wire.providerId, model: wire.modelId, content,
        usage: zeroedUsage(), stopReason: m.tool_calls?.length ? 'toolUse' : 'stop', timestamp: wire.now(),
      })
      continue
    }
    out.push({
      role: 'toolResult', toolCallId: m.tool_call_id, toolName: m.name ?? toolNames.get(m.tool_call_id) ?? '',
      content: [{ type: 'text', text: m.content }],
      ...(m.added_tool_names?.length ? { addedToolNames: [...m.added_tool_names] } : {}),
      isError: m.is_error ?? false, timestamp: wire.now(),
    })
  }
  return out
}

const piWireTool = (t: ToolDefinition): Record<string, unknown> => ({
  name: t.function.name, description: t.function.description, parameters: t.function.parameters,
  ...(t.constrainedSampling ? { constrainedSampling: t.constrainedSampling } : {}),
})

export function piMessagesContext(request: Pick<CompletionRequest, 'messages' | 'tools'>, wire: { modelId: string; now?: () => number; providerId: string }): PiMessagesContext {
  const systemPrompt = request.messages.filter(m => m.role === 'system').map(messageText).filter(Boolean).join('\n\n')
  return {
    messages: piWireMessages(request.messages.filter(m => m.role !== 'system'), { modelId: wire.modelId, now: wire.now ?? (() => Date.now()), providerId: wire.providerId }),
    ...(systemPrompt ? { systemPrompt } : {}),
    ...(request.tools?.length ? { tools: request.tools.map(piWireTool) } : {}),
  }
}

export class PiMessagesClient implements LlmClient {
  private readonly apiKey: string
  private readonly baseUrl: string
  private readonly debug: boolean
  private readonly environment: Readonly<Record<string, string | undefined>>
  private readonly fetchImplementation: FetchImplementation
  private readonly providerLabel: string
  private readonly staticHeaders: Readonly<Record<string, string>> | undefined

  constructor(_model: string, options: PiMessagesClientOptions = {}) {
    this.apiKey = options.apiKey?.trim() ?? ''
    this.baseUrl = options.baseUrl?.replace(/\/+$/g, '') ?? ''
    this.debug = options.debug ?? false
    this.environment = options.environment ?? process.env
    this.fetchImplementation = options.fetchImplementation ?? fetch
    this.providerLabel = options.providerName ?? 'pi-messages'
    this.staticHeaders = options.headers
    if (!this.baseUrl) throw new ConfigurationError('base_url', `No base URL is configured for ${this.providerLabel}`)
    if (!this.apiKey) throw new ConfigurationError('api_key', `No API key is configured for ${this.providerLabel}; it authorizes with a bearer token`)
  }

  async authFingerprint(): Promise<string | undefined> {
    return this.apiKey ? credentialFingerprint({ authorization: `Bearer ${this.apiKey}` }) : undefined
  }

  async complete(request: CompletionRequest, signal?: AbortSignal): Promise<LlmCompletion> { return collectLlmCompletion(this.stream(request, signal)) }

  async *stream(request: CompletionRequest, signal?: AbortSignal): AsyncGenerator<LlmDelta> {
    const bare = request.model.includes('/') ? request.model.slice(request.model.indexOf('/') + 1) : request.model
    const url = new URL(`${this.baseUrl}/messages`)
    if (this.debug) url.searchParams.set('debug', '1')
    const effort = request.thinking?.effort, cacheRetention = this.environment['PI_CACHE_RETENTION'] === 'long' ? 'long' : undefined
    const options: Record<string, unknown> = {
      ...(request.temperature !== undefined ? { temperature: request.temperature } : {}),
      ...(request.maxTokens !== undefined ? { maxTokens: request.maxTokens } : {}),
      ...(effort !== undefined && PI_THINKING_LEVELS.has(effort) ? { reasoning: effort } : {}),
      ...(cacheRetention !== undefined ? { cacheRetention } : {}),
      ...(request.sessionId !== undefined ? { sessionId: request.sessionId } : {}),
      ...(request.toolChoice !== undefined ? { toolChoice: request.toolChoice === 'any' ? 'required' : request.toolChoice } : {}),
    }
    assertOutputTokenLimit(request, options.maxTokens)
    const response = await this.fetchImplementation(url, {
      method: 'POST',
      headers: { authorization: `Bearer ${this.apiKey}`, accept: 'text/event-stream', 'content-type': 'application/json', ...(this.staticHeaders ?? {}) },
      body: JSON.stringify({ model: bare, context: piMessagesContext(request, { modelId: bare, providerId: this.providerLabel }), options }),
      ...(signal ? { signal } : {}),
    })
    if (!response.ok) throw createResponseError(url, response, await response.text(), this.providerLabel, bare)
    if (!response.body) throw new StreamTruncatedError(this.providerLabel, 'response has no body')
    const converter = new PiMessagesEventConverter()
    let terminal = false
    for await (const event of readPiMessagesEvents(response.body)) {
      const delta = converter.convert(event)
      if (delta !== undefined) yield delta
      if (event.type === 'done' || event.type === 'error') { terminal = true; break }
    }
    if (!terminal) throw new StreamTruncatedError(this.providerLabel, 'stream ended without a terminal event')
  }
}
