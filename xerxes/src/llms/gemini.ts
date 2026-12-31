// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError, ProviderError, StreamTruncatedError } from '../core/errors.js'
import { finiteNumber, isRecord, stringValue } from '../core/parse.js'
import { deterministicToolCallId } from '../streaming/toolCallIds.js'
import type { ChatMessage, ContentPart, MessageContent } from '../types/messages.js'
import { isJsonObject, type JsonObject, type JsonSchema, type ToolCall } from '../types/toolCalls.js'
import { internalSseData, type CompletionRequest, type FetchImplementation, type LlmClient, type LlmCompletion, type LlmDelta, type TokenUsage } from './client.js'
import { credentialFingerprint } from './credentialFingerprint.js'
import { screenshotParts } from '../context/screenshotSuperseder.js'
import { GEMINI_SKIP_SIGNATURE, geminiThinkingLevel, geminiToolChoiceConfig, inlineDataFromDataUrl, parseRetryAfterHeader } from './geminiCore.js'
import { geminiKeyId, geminiUsageLedger } from './geminiUsage.js'
import { assertOutputTokenLimit } from './outputTokenLimit.js'
import { bareModel, getApiKey } from './providerRegistry.js'

export { GEMINI_SKIP_SIGNATURE }
export const DEFAULT_GEMINI_BASE_URL = 'https://generativelanguage.googleapis.com/v1beta'

export interface GeminiSafetySetting { readonly category: string; readonly threshold: string }
export interface GeminiGenerationConfig {
  readonly maxOutputTokens?: number; readonly responseMimeType?: string; readonly responseSchema?: JsonSchema
  readonly stopSequences?: readonly string[]; readonly temperature?: number; readonly topK?: number; readonly topP?: number
}
export interface GeminiClientOptions {
  readonly apiKey?: string; readonly baseUrl?: string; readonly environment?: Readonly<Record<string, string | undefined>>
  readonly fetchImplementation?: FetchImplementation; readonly generationConfig?: GeminiGenerationConfig; readonly safetySettings?: readonly GeminiSafetySetting[]
}
export interface GeminiInlineData { readonly data: string; readonly mimeType: string }
export interface GeminiFunctionCall { readonly args?: JsonObject; readonly id?: string; readonly name: string }
export interface GeminiFunctionResponse { readonly id?: string; readonly name: string; readonly response: JsonObject }
export type GeminiPart =
  | { readonly inlineData: GeminiInlineData }
  | { readonly functionCall: GeminiFunctionCall; readonly thoughtSignature?: string }
  | { readonly functionResponse: GeminiFunctionResponse }
  | { readonly text: string; readonly thought?: boolean; readonly thoughtSignature?: string }
export interface GeminiContent { readonly parts: readonly GeminiPart[]; readonly role: 'model' | 'user' }
export interface GeminiMessagePayload { readonly contents: readonly GeminiContent[]; readonly systemInstruction?: { readonly parts: readonly GeminiPart[] } }

const isAbortError = (e: unknown): boolean => typeof e === 'object' && e !== null && (e as { readonly name?: unknown }).name === 'AbortError'
const appendContent = (contents: GeminiContent[], role: GeminiContent['role'], parts: readonly GeminiPart[]): void => { if (parts.length) contents.push({ role, parts }) }
const missingFnResponses = (unresolved: Map<string, string>): GeminiPart[] =>
  [...unresolved].map(([id, name]) => ({ functionResponse: { id, name, response: { error: 'No result provided' } } }))
const geminiContentPart = (p: ContentPart): GeminiPart[] =>
  p.type === 'text' ? (p.text ? [{ text: p.text }] : []) : (inlineDataFromDataUrl(p.image_url.url) ? [{ inlineData: inlineDataFromDataUrl(p.image_url.url)! }] : [{ text: `[Image: ${p.image_url.url}]` }])
const contentToGeminiParts = (c: MessageContent): GeminiPart[] => typeof c === 'string' ? (c ? [{ text: c }] : []) : c.flatMap(geminiContentPart)
const systemContentParts = (c: MessageContent): GeminiPart[] =>
  typeof c === 'string' ? (c ? [{ text: c }] : []) : c.map(p => p.type === 'text' ? { text: p.text } : { text: `[Image: ${p.image_url.url}]` })

function attachAssistantSignature(parts: GeminiPart[], signature: string | undefined): void {
  if (signature) {
    const fcIdx = parts.findIndex(p => 'functionCall' in p), idx = fcIdx >= 0 ? fcIdx : 0, target = parts[idx]
    if (!(target && 'thoughtSignature' in target && target.thoughtSignature === signature)) {
      if (target === undefined) throw new ConfigurationError('messages', 'Gemini assistant signature has no content part to preserve')
      if (!('text' in target) && !('functionCall' in target)) throw new ConfigurationError('messages', 'Gemini assistant signature cannot be attached to an inline data part')
      parts[idx] = { ...target, thoughtSignature: signature }
    }
  }
  const idx = parts.findIndex(p => 'functionCall' in p), call = parts[idx]
  if (call !== undefined && 'functionCall' in call && !call.thoughtSignature) parts[idx] = { ...call, thoughtSignature: GEMINI_SKIP_SIGNATURE }
}

export function messagesToGemini(messages: readonly ChatMessage[]): GeminiMessagePayload {
  const contents: GeminiContent[] = [], systemParts: GeminiPart[] = [], toolNames = new Map<string, string>(), unresolved = new Map<string, string>()
  for (let i = 0; i < messages.length; ) {
    const m = messages[i]
    if (m === undefined) break
    if (m.role === 'system') {
      if (contents.length === 0) systemParts.push(...systemContentParts(m.content))
      else appendContent(contents, 'user', systemContentParts(m.content))
      i += 1; continue
    }
    if (m.role !== 'tool' && unresolved.size) { appendContent(contents, 'user', missingFnResponses(unresolved)); unresolved.clear() }
    if (m.role === 'user') { appendContent(contents, 'user', contentToGeminiParts(m.content)); i += 1; continue }
    if (m.role === 'assistant') {
      const parts = contentToGeminiParts(m.content)
      if (m.thinking) parts.unshift({ text: m.thinking, thought: true, ...(m.thinking_signature && !m.tool_calls?.length ? { thoughtSignature: m.thinking_signature } : {}) })
      for (const c of m.tool_calls ?? []) {
        toolNames.set(c.id, c.function.name); unresolved.set(c.id, c.function.name)
        parts.push({ functionCall: { id: c.id, name: c.function.name, args: c.function.arguments } })
      }
      attachAssistantSignature(parts, m.thinking_signature)
      appendContent(contents, 'model', parts)
      i += 1; continue
    }
    const toolParts: GeminiPart[] = [], shotParts: GeminiPart[] = []
    for (; i < messages.length && messages[i]?.role === 'tool'; i += 1) {
      const tm = messages[i]
      if (tm?.role !== 'tool') break
      const name = tm.name ?? toolNames.get(tm.tool_call_id)
      if (!name) throw new ConfigurationError('messages', `Gemini tool response ${tm.tool_call_id} is missing its function name`)
      // A screenshot result carries its summary as the function output; the pixels follow the
      // function responses in the same user turn as inlineData parts, never as base64 text.
      const shot = screenshotParts(tm.content)
      const body = shot ? `${shot.text}\n(screenshot attached below as an image)` : tm.content
      if (shot) for (const img of shot.images) shotParts.push({ inlineData: { mimeType: img.mediaType, data: img.data } })
      toolParts.push({ functionResponse: { id: tm.tool_call_id, name, response: tm.is_error ? { error: body } : { output: body } } })
      unresolved.delete(tm.tool_call_id)
    }
    toolParts.push(...missingFnResponses(unresolved), ...shotParts)
    unresolved.clear()
    appendContent(contents, 'user', toolParts)
  }
  if (unresolved.size) appendContent(contents, 'user', missingFnResponses(unresolved))
  return { contents, ...(systemParts.length ? { systemInstruction: { parts: systemParts } } : {}) }
}

export function nativeGeminiBaseUrl(value: string): string {
  let url: URL
  try { url = new URL(value) } catch { return value }
  if (url.hostname !== 'generativelanguage.googleapis.com') return value
  url.pathname = url.pathname.replace(/\/openai(\/models)?\/?$/, '$1')
  return url.toString()
}

function validBaseUrl(value: string): string {
  let parsed: URL
  try { parsed = new URL(value) } catch (error) { throw new ConfigurationError('baseUrl', `must be a valid HTTP URL: ${String(error)}`) }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') throw new ConfigurationError('baseUrl', `must use http:// or https://, got ${parsed.protocol}`)
  return parsed.toString()
}

function copyGenerationConfig(v: GeminiGenerationConfig): GeminiGenerationConfig {
  if (v.maxOutputTokens !== undefined && (!Number.isSafeInteger(v.maxOutputTokens) || v.maxOutputTokens <= 0)) throw new ConfigurationError('generationConfig.maxOutputTokens', 'must be a positive integer')
  if (v.topK !== undefined && (!Number.isSafeInteger(v.topK) || v.topK < 0)) throw new ConfigurationError('generationConfig.topK', 'must be a non-negative integer')
  if (v.temperature !== undefined && !Number.isFinite(v.temperature)) throw new ConfigurationError('generationConfig.temperature', 'must be finite')
  if (v.topP !== undefined && (!Number.isFinite(v.topP) || v.topP < 0 || v.topP > 1)) throw new ConfigurationError('generationConfig.topP', 'must be between 0 and 1')
  if (v.stopSequences !== undefined && v.stopSequences.some(s => !s)) throw new ConfigurationError('generationConfig.stopSequences', 'must not contain empty values')
  return {
    ...(v.maxOutputTokens === undefined ? {} : { maxOutputTokens: v.maxOutputTokens }),
    ...(v.responseMimeType === undefined ? {} : { responseMimeType: v.responseMimeType }),
    ...(v.responseSchema === undefined ? {} : { responseSchema: v.responseSchema }),
    ...(v.stopSequences === undefined ? {} : { stopSequences: [...v.stopSequences] }),
    ...(v.temperature === undefined ? {} : { temperature: v.temperature }),
    ...(v.topK === undefined ? {} : { topK: v.topK }),
    ...(v.topP === undefined ? {} : { topP: v.topP }),
  }
}

function copySafetySettings(values: readonly GeminiSafetySetting[]): readonly GeminiSafetySetting[] {
  return values.map((v, i) => {
    if (!v.category.trim()) throw new ConfigurationError(`safetySettings.${i}.category`, 'must not be empty')
    if (!v.threshold.trim()) throw new ConfigurationError(`safetySettings.${i}.threshold`, 'must not be empty')
    return { category: v.category, threshold: v.threshold }
  })
}

function geminiRequestPayload(request: CompletionRequest, converted: GeminiMessagePayload, defaults: GeminiGenerationConfig, safetySettings: readonly GeminiSafetySetting[]): Record<string, unknown> {
  const gc: Record<string, unknown> = {
    ...defaults,
    ...(defaults.stopSequences !== undefined ? { stopSequences: [...defaults.stopSequences] } : {}),
    ...(request.maxTokens !== undefined ? { maxOutputTokens: request.maxTokens } : {}),
    ...(request.temperature !== undefined ? { temperature: request.temperature } : {}),
    ...(request.topK !== undefined ? { topK: request.topK } : {}),
    ...(request.topP !== undefined ? { topP: request.topP } : {}),
    ...(request.stop?.length ? { stopSequences: [...request.stop] } : {}),
  }
  if (request.thinking !== undefined) {
    const model = bareModel(request.model).toLowerCase(), effort = request.thinking.effort?.toLowerCase(), off = effort === 'off' || effort === 'none'
    gc.thinkingConfig = model.includes('gemini-3') || model.includes('gemma-4')
      ? { thinkingLevel: off ? (model.includes('pro') ? 'LOW' : 'MINIMAL') : (geminiThinkingLevel(effort) ?? 'HIGH'), includeThoughts: true }
      : { thinkingBudget: off ? 0 : request.thinking.budgetTokens ?? 10_000, includeThoughts: !off }
  }
  const toolConfig = request.tools?.length ? geminiToolChoiceConfig(request.toolChoice) : undefined
  const payload: Record<string, unknown> = {
    contents: converted.contents,
    ...(converted.systemInstruction ? { systemInstruction: converted.systemInstruction } : {}),
    ...(Object.keys(gc).length ? { generationConfig: gc } : {}),
    ...(safetySettings.length ? { safetySettings } : {}),
    ...(request.tools?.length ? { tools: [{ functionDeclarations: request.tools.map(t => ({ name: t.function.name, description: t.function.description, parametersJsonSchema: t.function.parameters })) }] } : {}),
    ...(toolConfig ? { toolConfig } : {}),
  }
  if (request.extraBody) Object.assign(payload, request.extraBody)
  const oc = payload.generationConfig
  assertOutputTokenLimit(request, oc && typeof oc === 'object' && 'maxOutputTokens' in oc ? oc.maxOutputTokens : undefined)
  return payload
}

export class GeminiClient implements LlmClient {
  private readonly apiKey: string
  private readonly baseUrl: string
  private readonly fetchImplementation: FetchImplementation
  private readonly generationConfig: GeminiGenerationConfig
  private readonly safetySettings: readonly GeminiSafetySetting[]

  constructor(options: GeminiClientOptions = {}) {
    this.baseUrl = validBaseUrl(nativeGeminiBaseUrl(options.baseUrl ?? DEFAULT_GEMINI_BASE_URL))
    this.apiKey = options.apiKey ?? getApiKey('gemini', {}, options.environment ?? process.env, this.baseUrl)
    this.fetchImplementation = options.fetchImplementation ?? fetch
    this.generationConfig = copyGenerationConfig(options.generationConfig ?? {})
    this.safetySettings = copySafetySettings(options.safetySettings ?? [])
    if (!this.apiKey.trim()) throw new ConfigurationError('GEMINI_API_KEY', 'Gemini API key not provided')
  }

  async authFingerprint(): Promise<string | undefined> {
    return this.apiKey ? credentialFingerprint({ 'x-goog-api-key': this.apiKey }) : undefined
  }

  private async post(request: CompletionRequest, stream: boolean, signal?: AbortSignal): Promise<Response> {
    signal?.throwIfAborted()
    const converted = messagesToGemini(request.messages)
    if (!converted.contents.length) throw new ConfigurationError('messages', 'Gemini requires at least one user, assistant, or tool message')
    const name = bareModel(request.model).replace(/^models\//, '')
    if (!name) throw new ConfigurationError('model', 'Gemini model must not be empty')
    const base = this.baseUrl.endsWith('/') ? this.baseUrl : `${this.baseUrl}/`
    const endpoint = new URL(`models/${encodeURIComponent(name)}:${stream ? 'streamGenerateContent' : 'generateContent'}`, base)
    if (stream) endpoint.searchParams.set('alt', 'sse')
    const kind = stream ? 'stream' : 'completion'
    let response: Response
    try {
      response = await this.fetchImplementation(stream ? endpoint : endpoint.toString(), {
        method: 'POST', redirect: 'error', ...(signal === undefined ? {} : { signal }),
        headers: { Accept: stream ? 'text/event-stream' : 'application/json', 'Content-Type': 'application/json', 'x-goog-api-key': this.apiKey },
        body: JSON.stringify(geminiRequestPayload(request, converted, this.generationConfig, this.safetySettings)),
      })
    } catch (error) {
      signal?.throwIfAborted()
      if (isAbortError(error)) throw error
      throw new ProviderError('gemini', `${kind} request failed before receiving a response`, error)
    }
    geminiUsageLedger.recordCall(geminiKeyId(this.apiKey))
    if (!response.ok) {
      const body = await response.text(), status = response.statusText ? ` ${response.statusText}` : ''
      if (response.status === 429) geminiUsageLedger.recordLimit(geminiKeyId(this.apiKey), body, bareModel(request.model))
      const hint = response.status === 404 ? ` (model '${request.model}' is not served by this API version at ${endpoint.toString()}; use a model id this Gemini API root lists)` : ''
      const ms = parseRetryAfterHeader(response.headers.get('retry-after-ms'))
      const retryAfterSeconds = ms === undefined ? parseRetryAfterHeader(response.headers.get('retry-after')) : ms / 1_000
      throw new ProviderError('gemini', `${kind} request failed (${response.status}${status}): ${body.slice(0, 4_096)}${hint}`, undefined, {
        status: response.status, ...(retryAfterSeconds === undefined ? {} : { retryAfterSeconds }),
      })
    }
    return response
  }

  async complete(request: CompletionRequest, signal?: AbortSignal): Promise<LlmCompletion> {
    const completion = parseGeminiEvent(await (await this.post(request, false, signal)).text())
    signal?.throwIfAborted(); throwGeminiApiError(completion); throwGeminiPromptBlock(completion)
    const candidate = geminiCandidates(completion.candidates)[0], usage = geminiUsage(completion.usageMetadata)
    if (candidate === undefined) return { content: '', toolCalls: [], ...(usage === undefined ? {} : { usage }) }
    const p = parseGeminiCandidate(candidate)
    return {
      content: p.content ?? '', toolCalls: p.toolCalls,
      ...(p.finishReason === undefined ? {} : { finishReason: p.finishReason }),
      ...(p.thinking === undefined ? {} : { thinking: p.thinking }),
      ...(p.thinkingSignature === undefined ? {} : { thinkingSignature: p.thinkingSignature }),
      ...(usage === undefined ? {} : { usage }),
    }
  }

  async *stream(request: CompletionRequest, signal?: AbortSignal): AsyncGenerator<LlmDelta> {
    const response = await this.post(request, true, signal)
    if (!response.body) throw new StreamTruncatedError('gemini', 'stream request returned no response body')
    const pending = new Map<string, ToolCall>(), occurrences = new Map<string, number>()
    let emitted = false, terminal = false
    for await (const data of internalSseData(response.body, signal)) {
      signal?.throwIfAborted()
      if (data === '[DONE]') { terminal = true; break }
      if (!data.trim()) continue
      const chunk = parseGeminiEvent(data)
      throwGeminiApiError(chunk)
      const usage = geminiUsage(chunk.usageMetadata)
      if (terminal) { if (usage) yield { usage }; continue }
      throwGeminiPromptBlock(chunk)
      const candidate = geminiCandidates(chunk.candidates)[0]
      let content: string | undefined, thinking: string | undefined, thinkingSignature: string | undefined, finishReason: string | undefined, toolCalls: readonly ToolCall[] | undefined
      if (candidate !== undefined) {
        const p = parseGeminiCandidate(candidate)
        for (const c of p.toolCalls) {
          const seen = occurrences.get(c.id) ?? 0
          occurrences.set(c.id, seen + 1)
          const id = seen === 0 ? c.id : `${c.id}#${seen}`
          pending.set(id, id === c.id ? c : { ...c, id })
        }
        content = p.content; thinking = p.thinking; thinkingSignature = p.thinkingSignature
        if (p.finishReason) { terminal = true; finishReason = p.finishReason; if (pending.size) { toolCalls = [...pending.values()]; emitted = true } }
      }
      const delta: LlmDelta = {
        ...(content ? { content } : {}), ...(thinking ? { thinking } : {}), ...(thinkingSignature ? { thinkingSignature } : {}),
        ...(finishReason ? { finishReason } : {}), ...(toolCalls ? { toolCalls } : {}), ...(usage ? { usage } : {}),
      }
      if (Object.keys(delta).length) yield delta
    }
    if (!terminal) throw new StreamTruncatedError('gemini', 'stream ended before a finish reason or [DONE]')
    if (!emitted && pending.size) yield { toolCalls: [...pending.values()] }
  }
}

function parseGeminiEvent(data: string): Record<string, unknown> {
  try {
    const parsed: unknown = JSON.parse(data)
    if (!isRecord(parsed)) throw new Error('a JSON object was expected')
    return parsed
  } catch (error) { throw new ProviderError('gemini', `invalid Gemini SSE JSON: ${data.slice(0, 200)}`, error) }
}

function throwGeminiApiError(chunk: Record<string, unknown>): void {
  if (chunk.error === undefined) return
  if (!isRecord(chunk.error)) throw new ProviderError('gemini', 'stream returned a malformed API error payload')
  const code = finiteNumber(chunk.error.code), status = stringValue(chunk.error.status), msg = stringValue(chunk.error.message)
  const suffix = [code === undefined ? '' : String(code), status].filter(Boolean).join(' ')
  throw new ProviderError('gemini', `stream returned API error${suffix ? ` (${suffix})` : ''}: ${msg || 'unknown error'}`)
}

function geminiCandidates(value: unknown): Record<string, unknown>[] {
  if (value === undefined) return []
  if (!Array.isArray(value)) throw new ProviderError('gemini', 'Gemini SSE candidates must be an array')
  return value.map((c, i) => { if (!isRecord(c)) throw new ProviderError('gemini', `Gemini SSE candidate ${i} must be an object`); return c })
}

function parseGeminiCandidate(candidate: Record<string, unknown>): {
  readonly content?: string; readonly finishReason?: string; readonly thinking?: string; readonly thinkingSignature?: string; readonly toolCalls: readonly ToolCall[]
} {
  const textParts: string[] = [], thinkingParts: string[] = [], toolCalls: ToolCall[] = []
  let thinkingSignature: string | undefined
  if (candidate.content !== undefined) {
    if (!isRecord(candidate.content)) throw new ProviderError('gemini', 'Gemini SSE candidate content must be an object')
    const parts = candidate.content.parts
    if (parts !== undefined && !Array.isArray(parts)) throw new ProviderError('gemini', 'Gemini SSE candidate content parts must be an array')
    for (const [i, p] of (parts ?? []).entries()) {
      if (!isRecord(p)) throw new ProviderError('gemini', `Gemini SSE content part ${i} must be an object`)
      if (p.text !== undefined) {
        if (typeof p.text !== 'string') throw new ProviderError('gemini', `Gemini SSE text part ${i} must be a string`)
        ;(p.thought === true ? thinkingParts : textParts).push(p.text)
      }
      if (p.thought !== undefined && typeof p.thought !== 'boolean') throw new ProviderError('gemini', `Gemini SSE thought flag ${i} must be a boolean`)
      if (p.thoughtSignature !== undefined) {
        if (typeof p.thoughtSignature !== 'string') throw new ProviderError('gemini', `Gemini SSE thought signature ${i} must be a string`)
        if (p.thoughtSignature) thinkingSignature = p.thoughtSignature
      }
      if (p.functionCall !== undefined) {
        const fc = p.functionCall
        if (!isRecord(fc)) throw new ProviderError('gemini', `Gemini SSE functionCall ${i} must be an object`)
        const name = stringValue(fc.name)
        if (!name) throw new ProviderError('gemini', `Gemini SSE functionCall ${i} is missing a name`)
        if (fc.args !== undefined && !isJsonObject(fc.args)) throw new ProviderError('gemini', `Gemini SSE functionCall ${i} args must be an object`)
        const args = fc.args === undefined ? {} : fc.args
        toolCalls.push({ id: stringValue(fc.id) || deterministicToolCallId(name, args), type: 'function', function: { name, arguments: args } })
      }
    }
  }
  const rawFinish = candidate.finishReason
  if (rawFinish !== undefined && typeof rawFinish !== 'string') throw new ProviderError('gemini', 'Gemini SSE finishReason must be a string')
  const finishReason = rawFinish ? normalizeFinishReason(rawFinish) : undefined
  return {
    ...(textParts.length ? { content: textParts.join('') } : {}), ...(thinkingParts.length ? { thinking: thinkingParts.join('') } : {}),
    ...(thinkingSignature ? { thinkingSignature } : {}), ...(finishReason ? { finishReason } : {}), toolCalls,
  }
}

function tokenCount(v: Record<string, unknown>, key: string): number | undefined {
  const raw = v[key]
  if (raw === undefined) return undefined
  if (typeof raw !== 'number' || !Number.isSafeInteger(raw) || raw < 0) throw new ProviderError('gemini', `Gemini SSE ${key} must be a non-negative integer`)
  return raw
}

function geminiUsage(value: unknown): TokenUsage | undefined {
  if (value === undefined) return undefined
  if (!isRecord(value)) throw new ProviderError('gemini', 'Gemini SSE usageMetadata must be an object')
  const prompt = tokenCount(value, 'promptTokenCount'), output = tokenCount(value, 'candidatesTokenCount')
  const cached = tokenCount(value, 'cachedContentTokenCount'), reasoning = tokenCount(value, 'thoughtsTokenCount')
  if (prompt === undefined && output === undefined && cached === undefined && reasoning === undefined) return undefined
  const cacheReadTokens = cached === undefined ? undefined : Math.min(cached, prompt ?? 0)
  return {
    inputTokens: Math.max(0, (prompt ?? 0) - (cacheReadTokens ?? 0)), outputTokens: (output ?? 0) + (reasoning ?? 0),
    ...(cacheReadTokens === undefined ? {} : { cacheReadTokens }), ...(reasoning === undefined ? {} : { reasoningTokens: reasoning }),
  }
}

function throwGeminiPromptBlock(chunk: Record<string, unknown>): void {
  const pf = chunk.promptFeedback
  if (pf === undefined) return
  if (!isRecord(pf)) throw new ProviderError('gemini', 'Gemini SSE promptFeedback must be an object')
  if (pf.blockReason !== undefined && typeof pf.blockReason !== 'string') throw new ProviderError('gemini', 'Gemini SSE promptFeedback.blockReason must be a string')
  if (pf.blockReason) throw new ProviderError('gemini', `provider blocked prompt with: ${pf.blockReason}`)
}

function normalizeFinishReason(value: string): string {
  const n = value.toLowerCase()
  if (n === 'max_tokens') return 'length'
  if (n === 'stop') return 'stop'
  throw new ProviderError('gemini', `provider stopped with: ${value}`)
}
