// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError, ProviderError, StreamTruncatedError } from '../core/errors.js'
import { asRecord, finiteNumber, isRecord } from '../core/parse.js'
import { splitScreenshotToolMessages } from '../streaming/messages.js'
import { deterministicToolCallId } from '../streaming/toolCallIds.js'
import type { ChatMessage, MessageContent } from '../types/messages.js'
import { isJsonObject, type JsonObject, type ToolCall } from '../types/toolCalls.js'
import type { CompletionRequest, FetchImplementation, LlmClient, LlmCompletion, LlmDelta, TokenUsage } from './client.js'
import { bareModel } from './providerRegistry.js'
import { argumentsErrorField, finalToolArguments } from './streamingJson.js'

export const DEFAULT_OLLAMA_BASE_URL = 'http://localhost:11434'
export const MAX_OLLAMA_NDJSON_LINE_BYTES = 10 * 1024 * 1024

export interface OllamaClientOptions { readonly baseUrl?: string; readonly fetchImplementation?: FetchImplementation; readonly maxLineBytes?: number; readonly topK?: number }
export interface OllamaMessage { readonly content: string; readonly images?: readonly string[]; readonly role: ChatMessage['role']; readonly thinking?: string; readonly tool_calls?: readonly OllamaToolCall[] }
export interface OllamaToolCall { readonly function: { readonly arguments: JsonObject; readonly name: string } }

const rec = (value: unknown): Record<string, unknown> => asRecord(value) ?? {}
const strAt = (obj: Record<string, unknown>, key: string): string | undefined => typeof obj[key] === 'string' ? obj[key] : undefined
const DATA_IMAGE = /^data:image\/[a-z0-9.+-]+;base64,([a-z0-9+/=\s]+)$/i

/** Ollama takes images as bare base64 beside the text. It cannot fetch URLs, so those stay as text. */
function ollamaContent(content: MessageContent): Pick<OllamaMessage, 'content' | 'images'> {
  if (typeof content === 'string') return { content }
  const images: string[] = []
  const text = content.map(p => {
    if (p.type === 'text') return p.text
    const data = DATA_IMAGE.exec(p.image_url.url)?.[1]
    if (!data) return `[Image: ${p.image_url.url}]`
    images.push(data.replace(/\s/g, ''))
    return ''
  }).join('')
  return { content: text, ...(images.length ? { images } : {}) }
}

export function messagesToOllama(messages: readonly ChatMessage[]): OllamaMessage[] {
  return splitScreenshotToolMessages<ChatMessage>(messages).map(m => {
    const base = { role: m.role, ...ollamaContent(m.content) }
    if (m.role !== 'assistant') return base
    return {
      ...base,
      ...(m.thinking ? { thinking: m.thinking } : {}),
      ...(m.tool_calls?.length ? { tool_calls: m.tool_calls.map(c => ({ function: { name: c.function.name, arguments: c.function.arguments } })) } : {}),
    }
  })
}

export class OllamaClient implements LlmClient {
  private readonly baseUrl: string
  private readonly fetchImplementation: FetchImplementation
  private readonly maxLineBytes: number
  private readonly topK: number | undefined

  constructor(options: OllamaClientOptions = {}) {
    this.baseUrl = validBaseUrl(options.baseUrl ?? DEFAULT_OLLAMA_BASE_URL)
    this.fetchImplementation = options.fetchImplementation ?? fetch
    this.maxLineBytes = options.maxLineBytes ?? MAX_OLLAMA_NDJSON_LINE_BYTES
    this.topK = options.topK
    if (!Number.isSafeInteger(this.maxLineBytes) || this.maxLineBytes <= 0) throw new ConfigurationError('maxLineBytes', 'must be a positive integer')
    if (this.topK !== undefined && (!Number.isSafeInteger(this.topK) || this.topK < 0)) throw new ConfigurationError('topK', 'must be a non-negative integer')
  }

  private async post(request: CompletionRequest, stream: boolean, signal?: AbortSignal): Promise<Response> {
    const reqTopK = request.topK ?? this.topK
    const options: Record<string, unknown> = {
      ...(request.temperature !== undefined ? { temperature: request.temperature } : {}),
      ...(request.topP !== undefined ? { top_p: request.topP } : {}),
      ...(request.maxTokens !== undefined ? { num_predict: request.maxTokens } : {}),
      ...(request.stop?.length ? { stop: request.stop } : {}),
      ...(reqTopK !== undefined ? { top_k: reqTopK } : {}),
      ...(request.minP !== undefined ? { min_p: request.minP } : {}),
    }
    const payload = {
      model: bareModel(request.model), messages: messagesToOllama(request.messages), stream,
      ...(Object.keys(options).length ? { options } : {}),
      ...(request.tools?.length ? { tools: request.tools } : {}),
    }
    const response = await this.fetchImplementation(new URL('/api/chat', this.baseUrl), {
      method: 'POST',
      headers: { Accept: stream ? 'application/x-ndjson' : 'application/json', 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      ...(signal ? { signal } : {}),
    })
    if (!response.ok) {
      const body = await response.text(), status = response.statusText ? ` ${response.statusText}` : ''
      throw new ProviderError('ollama', `chat ${stream ? 'stream' : 'completion'} request failed (${response.status}${status}): ${body.slice(0, 4_096)}`)
    }
    return response
  }

  async complete(request: CompletionRequest, signal?: AbortSignal): Promise<LlmCompletion> {
    const chunk = parseChunk(await (await this.post(request, false, signal)).text())
    if (chunk.done !== true) throw new ProviderError('ollama', 'chat completion response missing done:true')
    const msg = rec(chunk.message), rawCalls = msg.tool_calls ?? chunk.tool_calls
    const toolCalls = rawCalls === undefined ? [] : parseToolCalls(rawCalls) ?? []
    const finishReason = toolCalls.length ? 'tool_calls' : strAt(chunk, 'done_reason') || 'stop'
    const thinking = strAt(msg, 'thinking'), usage = ollamaUsage(chunk)
    return {
      content: strAt(msg, 'content') ?? '', toolCalls,
      ...(finishReason === undefined ? {} : { finishReason }),
      ...(thinking === undefined ? {} : { thinking }),
      ...(usage === undefined ? {} : { usage }),
    }
  }

  async *stream(request: CompletionRequest, signal?: AbortSignal): AsyncGenerator<LlmDelta> {
    const response = await this.post(request, true, signal)
    if (!response.body) throw new StreamTruncatedError('ollama', 'chat stream returned no response body')
    let receivedDone = false
    const occurrences = new Map<string, number>()
    for await (const line of ndjsonLines(response.body, this.maxLineBytes)) {
      const chunk = parseChunk(line)
      if (receivedDone) { const trailing = ollamaUsage(chunk); if (trailing) yield { usage: trailing }; continue }
      if (chunk.done === true) receivedDone = true
      const msg = rec(chunk.message), content = strAt(msg, 'content'), thinking = strAt(msg, 'thinking')
      const rawCalls = msg.tool_calls ?? chunk.tool_calls
      const toolCalls = rawCalls === undefined ? undefined : parseToolCalls(rawCalls, occurrences)
      const finishReason = chunk.done === true ? strAt(chunk, 'done_reason') || 'stop' : undefined
      const usage = ollamaUsage(chunk)
      const delta: LlmDelta = {
        ...(content ? { content } : {}), ...(thinking ? { thinking } : {}), ...(toolCalls ? { toolCalls } : {}),
        ...(finishReason ? { finishReason } : {}), ...(usage ? { usage } : {}),
      }
      if (Object.keys(delta).length) yield delta
    }
    if (!receivedDone) throw new StreamTruncatedError('ollama', 'chat stream ended before done:true')
  }
}

function validBaseUrl(value: string): string {
  let parsed: URL
  try { parsed = new URL(value) } catch (error) { throw new ConfigurationError('baseUrl', `must be a valid HTTP URL: ${String(error)}`) }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') throw new ConfigurationError('baseUrl', `must use http:// or https://, got ${parsed.protocol}`)
  return parsed.toString()
}

function parseChunk(line: string): Record<string, unknown> {
  try {
    const parsed: unknown = JSON.parse(line)
    if (!isRecord(parsed)) throw new Error('record expected')
    return parsed
  } catch (error) { throw new ProviderError('ollama', `invalid NDJSON JSON: ${line.slice(0, 200)}`, error) }
}

function parseToolCalls(value: unknown, occurrences = new Map<string, number>()): ToolCall[] | undefined {
  if (value === null) return undefined
  if (!Array.isArray(value)) throw new ProviderError('ollama', 'message.tool_calls must be an array')
  if (!value.length) return undefined
  return value.map((rawCall, index) => {
    const call = rec(rawCall), fn = rec(call.function), name = strAt(fn, 'name')
    if (!name) throw new ProviderError('ollama', `tool call ${index} is missing a function name`)
    const rawArgs = fn.arguments
    if (rawArgs !== undefined && typeof rawArgs !== 'string' && !isJsonObject(rawArgs)) throw new ProviderError('ollama', `tool call ${index} has invalid function arguments`)
    const parse = finalToolArguments(rawArgs), args = parse.arguments
    let id = strAt(call, 'id')
    if (!id) {
      const gen = deterministicToolCallId(name, args), n = occurrences.get(gen) ?? 0
      occurrences.set(gen, n + 1)
      id = n === 0 ? gen : `${gen}#${n + 1}`
    }
    return { id, type: 'function' as const, function: { name, arguments: args }, ...argumentsErrorField(parse) }
  })
}

function ollamaUsage(chunk: Record<string, unknown>): TokenUsage | undefined {
  const inputTokens = finiteNumber(chunk.prompt_eval_count), outputTokens = finiteNumber(chunk.eval_count)
  return inputTokens === undefined && outputTokens === undefined ? undefined : { inputTokens: inputTokens ?? 0, outputTokens: outputTokens ?? 0 }
}

const ensureLineSize = (size: number, max: number): void => {
  if (size > max) throw new ProviderError('ollama', `NDJSON line exceeded maximum size of ${max} bytes`)
}

async function* ndjsonLines(body: ReadableStream<Uint8Array>, maxLineBytes: number): AsyncGenerator<string> {
  const reader = body.getReader(), decoder = new TextDecoder()
  let buf: Uint8Array<ArrayBufferLike> = new Uint8Array()
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      if (!value?.byteLength) continue
      const joined = new Uint8Array(buf.byteLength + value.byteLength)
      joined.set(buf); joined.set(value, buf.byteLength); buf = joined
      let start = 0
      for (let i = 0; i < buf.byteLength; i += 1) {
        if (buf[i] !== 10) continue
        const end = i > start && buf[i - 1] === 13 ? i - 1 : i
        ensureLineSize(end - start, maxLineBytes)
        if (end > start) yield decoder.decode(buf.subarray(start, end))
        start = i + 1
      }
      buf = buf.slice(start)
      ensureLineSize(buf.byteLength - (buf.byteLength > 0 && buf[buf.byteLength - 1] === 13 ? 1 : 0), maxLineBytes)
    }
    if (buf.byteLength) {
      const end = buf[buf.byteLength - 1] === 13 ? buf.byteLength - 1 : buf.byteLength
      ensureLineSize(end, maxLineBytes)
      if (end) yield decoder.decode(buf.subarray(0, end))
    }
  } finally {
    try { await reader.cancel() } catch { /* ignore cleanup failure */ }
    reader.releaseLock()
  }
}
