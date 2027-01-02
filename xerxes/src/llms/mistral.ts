// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError, ProviderError, StreamTruncatedError } from '../core/errors.js'
import { asRecord, finiteNumber } from '../core/parse.js'
import { messageText } from '../types/messages.js'
import type { ToolCall } from '../types/toolCalls.js'
import { internalSseData, type CompletionRequest, type FetchImplementation, type LlmClient, type LlmCompletion, type LlmDelta, type TokenUsage } from './client.js'
import { credentialFingerprint } from './credentialFingerprint.js'
import { wireCapability } from './modelsDev.js'
import { bareModel } from './providerRegistry.js'
import { argumentsErrorField, finalToolArguments } from './streamingJson.js'

const MISTRAL_ID_LEN = 9
const MAX_ERROR_CHARS = 4_000

export interface MistralClientOptions { readonly apiKey?: string; readonly baseUrl?: string; readonly promptCaching?: boolean; readonly fetchImplementation?: FetchImplementation }

type MistralWireChunk = { thinking: { text: string; type: 'text' }[]; type: 'thinking' } | { text: string; type: 'text' } | { imageUrl: string; type: 'image_url' }
interface MistralWireMessage {
  content: MistralWireChunk[] | string
  name?: string
  prefix?: boolean
  role: 'assistant' | 'system' | 'tool' | 'user'
  tool_call_id?: string
  tool_calls?: { function: { arguments: string; name: string }; id: string; index: number; type: 'function' }[]
}
interface MistralUsageShape {
  completion_tokens?: number | undefined
  prompt_tokens?: number | undefined
  prompt_tokens_details?: { cached_tokens?: number | undefined } | undefined
  total_tokens?: number | undefined
}
interface MistralStreamEvent {
  choices?: {
    delta?: { content?: string | Record<string, unknown>[]; tool_calls?: { function?: { arguments?: string | Record<string, unknown>; name?: string }; id?: string; index?: number }[] }
    finish_reason?: string | null
  }[]
  usage?: MistralUsageShape
}

const sanitizeSurrogates = (v: string): string => v.replace(/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g, '')

function shortHash(value: string): string {
  let h1 = 0xdeadbeef, h2 = 0x41c6ce57
  for (let i = 0; i < value.length; i++) {
    const ch = value.charCodeAt(i)
    h1 = Math.imul(h1 ^ ch, 2654435761)
    h2 = Math.imul(h2 ^ ch, 1597334677)
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909)
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909)
  return (h2 >>> 0).toString(36) + (h1 >>> 0).toString(36)
}

function deriveMistralToolCallId(id: string, attempt: number): string {
  const norm = id.replace(/[^a-zA-Z0-9]/g, '')
  if (attempt === 0 && norm.length === MISTRAL_ID_LEN) return norm
  const seed = attempt === 0 ? (norm || id) : `${norm || id}:${attempt}`
  return shortHash(seed).replace(/[^a-zA-Z0-9]/g, '').slice(0, MISTRAL_ID_LEN)
}

export function createMistralToolCallIdNormalizer(): (id: string) => string {
  const idMap = new Map<string, string>(), reverseMap = new Map<string, string>()
  return (id: string) => {
    const existing = idMap.get(id)
    if (existing) return existing
    for (let attempt = 0; ; attempt += 1) {
      const candidate = deriveMistralToolCallId(id, attempt), owner = reverseMap.get(candidate)
      if (owner === undefined || owner === id) { idMap.set(id, candidate); reverseMap.set(candidate, id); return candidate }
    }
  }
}

export function mistralMessages(request: CompletionRequest, normalizeToolCallId: (id: string) => string): MistralWireMessage[] {
  const result: MistralWireMessage[] = []
  const sys = request.messages.filter(m => m.role === 'system').map(m => sanitizeSurrogates(messageText(m))).filter(Boolean)
  if (sys.length) result.push({ content: sys.join('\n\n'), role: 'system' })

  for (const m of request.messages) {
    if (m.role === 'system') continue
    if (m.role === 'user') {
      if (typeof m.content === 'string') { result.push({ content: sanitizeSurrogates(m.content), role: 'user' }); continue }
      const chunks: MistralWireChunk[] = []
      for (const p of m.content) {
        if (p.type === 'text') { const text = sanitizeSurrogates(p.text); if (text) chunks.push({ text, type: 'text' }); continue }
        const match = /^data:([^;,]+);base64,([A-Za-z0-9+/=\r\n]+)$/.exec(p.image_url.url)
        if (match?.[1] && match?.[2]) chunks.push({ imageUrl: `data:${match[1]};base64,${match[2].replaceAll(/\s/g, '')}`, type: 'image_url' })
      }
      if (chunks.length) result.push({ content: chunks, role: 'user' })
      continue
    }
    if (m.role === 'assistant') {
      const content: ({ text: string; type: 'text' } | { thinking: { text: string; type: 'text' }[]; type: 'thinking' })[] = []
      const text = sanitizeSurrogates(messageText(m))
      if (text.trim()) content.push({ text, type: 'text' })
      if (m.thinking?.trim()) content.push({ thinking: [{ text: sanitizeSurrogates(m.thinking), type: 'text' }], type: 'thinking' })
      const toolCalls = (m.tool_calls ?? []).map(c => ({
        function: { arguments: JSON.stringify(c.function.arguments), name: c.function.name },
        id: normalizeToolCallId(c.id), index: 0, type: 'function' as const,
      }))
      if (content.length || toolCalls.length) result.push({ content, prefix: false, role: 'assistant', ...(toolCalls.length ? { tool_calls: toolCalls } : {}) })
      continue
    }
    const trimmed = sanitizeSurrogates(m.content).trim()
    result.push({
      content: [{ text: `${m.is_error === true ? '[tool error] ' : ''}${trimmed || '(no tool output)'}`, type: 'text' }],
      ...(m.name ? { name: m.name } : {}), role: 'tool', tool_call_id: normalizeToolCallId(m.tool_call_id),
    })
  }
  return result
}

export function mistralPayload(request: CompletionRequest, options: { promptCaching: boolean }): Record<string, unknown> {
  const modelId = bareModel(request.model), cap = wireCapability({ provider: 'mistral', model: modelId }).reasoning
  const payload: Record<string, unknown> = { model: modelId, stream: true, messages: mistralMessages(request, createMistralToolCallIdNormalizer()) }
  if (request.tools?.length) {
    payload.tools = request.tools.map(t => ({
      type: 'function', function: { name: t.function.name, description: t.function.description, parameters: t.function.parameters, strict: false },
    }))
    if (request.toolChoice === 'any' || request.toolChoice === 'auto' || request.toolChoice === 'none') payload.tool_choice = request.toolChoice
  }
  if (request.temperature !== undefined) payload.temperature = request.temperature
  if (request.maxTokens !== undefined) payload.max_tokens = request.maxTokens
  if (request.topP !== undefined) payload.top_p = request.topP
  const reasoning = request.thinking?.effort !== undefined && request.thinking.effort !== 'off' ? request.thinking.effort : undefined
  if (reasoning && cap?.supported !== false) {
    if (cap && cap.efforts.length > 0) payload.reasoning_effort = cap.efforts.includes(reasoning) ? reasoning : cap.efforts.at(-1)!
    else payload.prompt_mode = 'reasoning'
  }
  if (options.promptCaching && request.sessionId) payload.prompt_cache_key = request.sessionId
  return payload
}

function mistralUsage(usage: MistralUsageShape): TokenUsage {
  const prompt = usage.prompt_tokens ?? 0, cached = Math.min(prompt, Math.max(0, finiteNumber(usage.prompt_tokens_details?.cached_tokens) ?? 0))
  return { inputTokens: Math.max(0, prompt - cached), outputTokens: usage.completion_tokens ?? 0, ...(cached ? { cacheReadTokens: cached } : {}) }
}

function mapFinishReason(reason: string | null | undefined): string | undefined {
  if (reason === null || reason === undefined) return undefined
  if (reason === 'stop' || reason === 'tool_calls') return reason
  if (reason === 'length' || reason === 'model_length') return 'length'
  throw new ProviderError('mistral', `Provider stopped with: ${reason}`)
}

function contentDeltaText(item: unknown): { thinking?: string; text?: string } {
  if (typeof item === 'string') return { text: item }
  const rec = asRecord(item)
  if (!rec) return {}
  if (rec.type === 'thinking') {
    return Array.isArray(rec.thinking) ? { thinking: rec.thinking.map(p => (typeof asRecord(p)?.text === 'string' ? asRecord(p)!.text as string : '')).join('') } : {}
  }
  return typeof rec.text === 'string' && rec.text ? { text: rec.text } : {}
}

export class MistralClient implements LlmClient {
  private readonly apiKey: string
  private readonly baseUrl: string
  private readonly fetchImplementation: FetchImplementation
  private readonly promptCaching: boolean

  constructor(options: MistralClientOptions = {}) {
    this.apiKey = options.apiKey ?? process.env.MISTRAL_API_KEY ?? ''
    this.baseUrl = (options.baseUrl ?? 'https://api.mistral.ai').replace(/\/+$/, '')
    this.fetchImplementation = options.fetchImplementation ?? fetch
    this.promptCaching = options.promptCaching ?? true
    if (!this.apiKey) throw new ConfigurationError('MISTRAL_API_KEY', 'Mistral API key not provided')
    if (!this.baseUrl) throw new ConfigurationError('base_url', 'No base URL is configured for mistral')
  }

  async authFingerprint(): Promise<string | undefined> {
    return this.apiKey ? credentialFingerprint({ authorization: `Bearer ${this.apiKey}` }) : undefined
  }

  private async post(request: CompletionRequest, stream: boolean, signal?: AbortSignal): Promise<Response> {
    const headers: Record<string, string> = {
      Accept: stream ? 'text/event-stream' : 'application/json',
      Authorization: `Bearer ${this.apiKey}`,
      'Content-Type': 'application/json',
      'User-Agent': 'xerxes-agents/1.1.0',
      ...(this.promptCaching && request.sessionId ? { 'x-affinity': request.sessionId } : {}),
    }
    const response = await this.fetchImplementation(`${this.baseUrl}/v1/chat/completions`, {
      method: 'POST', headers, body: JSON.stringify({ ...mistralPayload(request, { promptCaching: this.promptCaching }), stream }), ...(signal ? { signal } : {}),
    })
    if (!response.ok) {
      const body = (await response.text()).trim()
      const detail = body ? `${body.slice(0, MAX_ERROR_CHARS)}${body.length > MAX_ERROR_CHARS ? `... [truncated ${body.length - MAX_ERROR_CHARS} chars]` : ''}` : response.statusText
      throw new ProviderError('mistral', `Mistral API error (${response.status}): ${detail}`)
    }
    return response
  }

  async complete(request: CompletionRequest, signal?: AbortSignal): Promise<LlmCompletion> {
    const body = await (await this.post(request, false, signal)).json() as {
      choices?: { finish_reason?: string | null; message?: { content?: string; tool_calls?: { function?: { arguments?: string; name?: string }; id?: string; name?: string }[] } }[]
      usage?: MistralUsageShape
    }
    const choice = body.choices?.[0]
    if (!choice?.message) throw new ProviderError('mistral', 'completion response did not include a choice')
    const norm = createMistralToolCallIdNormalizer()
    const toolCalls: ToolCall[] = (choice.message.tool_calls ?? []).map(c => {
      const parse = finalToolArguments(c.function?.arguments)
      return { id: norm(c.id ?? ''), type: 'function', function: { name: c.function?.name ?? c.name ?? '', arguments: parse.arguments }, ...argumentsErrorField(parse) }
    })
    const finishReason = mapFinishReason(choice.finish_reason), usage = body.usage ? mistralUsage(body.usage) : undefined
    return { content: typeof choice.message.content === 'string' ? choice.message.content : '', toolCalls, ...(finishReason ? { finishReason } : {}), ...(usage ? { usage } : {}) }
  }

  async *stream(request: CompletionRequest, signal?: AbortSignal): AsyncGenerator<LlmDelta> {
    const response = await this.post(request, true, signal)
    if (!response.body) throw new StreamTruncatedError('mistral', 'stream response returned no body')
    const pending = new Map<number, { arguments: string; id: string; name: string }>()
    let usage: TokenUsage | undefined, finishReason: string | undefined
    let done = false
    for await (const data of internalSseData(response.body, signal)) {
      if (data === '[DONE]') { done = true; break }
      let event: MistralStreamEvent
      try { event = JSON.parse(data) as MistralStreamEvent } catch { throw new ProviderError('mistral', 'stream produced a malformed SSE event') }
      if (!Array.isArray(event.choices)) throw new ProviderError('mistral', 'Invalid Mistral streaming event')
      if (event.usage) usage = mistralUsage(event.usage)
      const choice = event.choices[0]
      if (!choice) continue
      if (choice.finish_reason !== undefined && choice.finish_reason !== null) finishReason = mapFinishReason(choice.finish_reason)
      const delta = choice.delta
      if (!delta) continue
      for (const item of delta.content == null ? [] : typeof delta.content === 'string' ? [delta.content] : delta.content) {
        const { text, thinking } = contentDeltaText(item)
        if (thinking) yield { thinking }
        if (text) yield { content: text }
      }
      for (const [pos, c] of (delta.tool_calls ?? []).entries()) {
        const idx = c.index ?? pos, existing = pending.get(idx)
        const argDelta = typeof c.function?.arguments === 'string' ? c.function.arguments : JSON.stringify(c.function?.arguments ?? {})
        if (existing) existing.arguments += argDelta
        else pending.set(idx, { id: c.id && c.id !== 'null' ? c.id : deriveMistralToolCallId(`toolcall:${idx}`, 0), name: c.function?.name ?? '', arguments: argDelta })
      }
    }
    if (!done && !finishReason) throw new StreamTruncatedError('mistral', 'stream ended before a finish reason or [DONE]')
    if (pending.size) {
      yield { toolCalls: [...pending.values()].map(c => {
        const parse = finalToolArguments(c.arguments)
        return { id: c.id, type: 'function' as const, function: { name: c.name, arguments: parse.arguments }, ...argumentsErrorField(parse) }
      }) }
    }
    if (usage) yield { usage }
    if (finishReason) yield { finishReason }
  }
}
