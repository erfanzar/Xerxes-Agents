// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ANTHROPIC_OAUTH_IDENTITY_PROMPT, anthropicOAuthHeaders, isAnthropicOAuthToken, toClaudeCodeToolName } from '../auth/anthropicOAuth.js'
import { screenshotParts } from '../context/screenshotSuperseder.js'
import { ConfigurationError, ProviderError, StreamFrameError, StreamTruncatedError } from '../core/errors.js'
import { asRecord, finiteNumber, stringValue } from '../core/parse.js'
import { cacheableSystemPrompt, markLastMessageForCache, wrapSystemSegmentsWithCache, wrapToolsWithCache } from '../streaming/promptCaching.js'
import { deterministicToolCallId } from '../streaming/toolCallIds.js'
import { messageText, type ChatMessage, type ContentPart, type MessageContent } from '../types/messages.js'
import { isJsonObject, type JsonObject, type ToolCall, type ToolDefinition } from '../types/toolCalls.js'
import { internalSseData, type CompletionRequest, type FetchImplementation, type LlmClient, type LlmCompletion, type LlmDelta, type TokenUsage } from './client.js'
import { credentialFingerprint } from './credentialFingerprint.js'
import { anthropicSupportsToolReferences, splitDeferredTools, type DeferredToolSplit } from './deferredTools.js'
import { httpErrorBody } from './httpErrorBody.js'
import { wireCapability } from './modelsDev.js'
import { assertOutputTokenLimit } from './outputTokenLimit.js'
import { DEFAULT_MAX_OUTPUT_TOKENS } from './outputTokens.js'
import { MODEL_REFUSAL_CODE } from '../runtime/errorClassifier.js'
import { bareModel, getApiKey } from './providerRegistry.js'
import { argumentsErrorField, finalToolArguments } from './streamingJson.js'

export interface AnthropicClientOptions {
  readonly apiKey?: string
  readonly baseUrl?: string
  readonly fetchImplementation?: FetchImplementation
  readonly promptCaching?: boolean
  readonly version?: string
  readonly providerName?: string
  readonly resolveOAuthToken?: (signal?: AbortSignal) => Promise<string | undefined>
}

export interface AnthropicMessage { readonly content: AnthropicContent; readonly role: 'assistant' | 'user' }
export type AnthropicContent = string | readonly AnthropicContentBlock[]
type AnthropicToolResultContent = string | readonly (
  | { readonly text: string; readonly type: 'text' }
  | { readonly source: { readonly data: string; readonly media_type: string; readonly type: 'base64' }; readonly type: 'image' }
)[]
export type AnthropicContentBlock =
  | { readonly text: string; readonly type: 'text' }
  | { readonly source: { readonly data: string; readonly media_type: string; readonly type: 'base64' }; readonly type: 'image' }
  | { readonly source: { readonly type: 'url'; readonly url: string }; readonly type: 'image' }
  | { readonly input: JsonObject; readonly id: string; readonly name: string; readonly type: 'tool_use' }
  | { readonly content: AnthropicToolResultContent; readonly is_error?: boolean; readonly tool_use_id: string; readonly type: 'tool_result' }
  | { readonly content: readonly { readonly tool_name: string; readonly type: 'tool_reference' }[]; readonly is_error?: boolean; readonly tool_use_id: string; readonly type: 'tool_result' }
  | { readonly data: string; readonly type: 'redacted_thinking' }
  | { readonly signature: string; readonly thinking: string; readonly type: 'thinking' }

export interface AnthropicMessagePayload { readonly messages: readonly AnthropicMessage[]; readonly system?: string }
export interface AnthropicConversionOptions {
  readonly deferredToolNames?: ReadonlySet<string>
  readonly normalizeToolName?: (name: string) => string
  readonly thinkingEnabled?: boolean
}

interface PendingToolCall { arguments: string; readonly id: string | undefined; readonly name: string; seededFromSnapshot?: boolean }
interface AnthropicDeferredPlacement { readonly enabled: boolean; readonly split: DeferredToolSplit }
interface AnthropicThinkingPlan {
  readonly adaptive: boolean
  readonly canDisable: boolean
  readonly effort: string | undefined
  readonly reasoningModel: boolean
  readonly requested: boolean
  readonly budgetTokens: number | undefined
}
interface AnthropicStreamUsage { cacheCreationTokens?: number; cacheReadTokens?: number; inputTokens?: number; outputTokens?: number; reasoningTokens?: number }

const rec = (value: unknown): Record<string, unknown> => asRecord(value) ?? {}
const strAt = (obj: Record<string, unknown>, key: string): string => stringValue(obj[key])
const numAt = (obj: Record<string, unknown>, key: string): number | undefined => finiteNumber(obj[key])
const missingResultBlock = (toolUseId: string): AnthropicContentBlock => ({ type: 'tool_result', tool_use_id: toolUseId, content: 'No result provided', is_error: true })

function anthropicRedactedThinking(signature: string | undefined): AnthropicContentBlock | undefined {
  if (!signature) return undefined
  try {
    const r = rec(JSON.parse(signature))
    return r.type === 'redacted_thinking' && typeof r.data === 'string' ? { type: 'redacted_thinking', data: r.data } : undefined
  } catch { return undefined }
}

function anthropicContentPart(part: ContentPart): AnthropicContentBlock[] {
  if (part.type === 'text') return part.text ? [{ type: 'text', text: part.text }] : []
  const m = /^data:([^;,]+);base64,([A-Za-z0-9+/=\r\n]+)$/.exec(part.image_url.url)
  return m?.[1] && m[2]
    ? [{ type: 'image', source: { type: 'base64', media_type: m[1], data: m[2].replaceAll(/\s/g, '') } }]
    : /^https?:\/\//i.test(part.image_url.url)
      ? [{ type: 'image', source: { type: 'url', url: part.image_url.url } }]
      : [{ type: 'text', text: `[Image: ${part.image_url.url}]` }]
}

function anthropicUserContent(content: MessageContent): AnthropicContent {
  if (typeof content === 'string') return content
  const blocks = content.flatMap(anthropicContentPart)
  return blocks.some(b => b.type === 'text' && b.text.trim()) ? blocks : [...blocks, { type: 'text', text: '(see attached image)' }]
}

function anthropicToolResultContent(content: string): AnthropicToolResultContent {
  const shot = screenshotParts(content)
  if (!shot) return content
  return [{ type: 'text', text: shot.text }, ...shot.images.map(i => ({ type: 'image' as const, source: { type: 'base64' as const, media_type: i.mediaType, data: i.data } }))]
}

export function messagesToAnthropic(messages: readonly ChatMessage[], options: AnthropicConversionOptions = {}): AnthropicMessagePayload {
  const thinkingEnabled = options.thinkingEnabled ?? false
  const deferred = options.deferredToolNames ?? new Set<string>()
  const normalize = options.normalizeToolName ?? ((n: string): string => n)
  const loaded = new Set<string>(), converted: AnthropicMessage[] = [], systems: string[] = [], unresolved = new Set<string>()
  for (let i = 0; i < messages.length; ) {
    const m = messages[i]
    if (!m) break
    if (m.role === 'system') { systems.push(messageText(m)); i += 1; continue }
    if (m.role !== 'tool' && unresolved.size) {
      converted.push({ role: 'user', content: [...unresolved].map(missingResultBlock) })
      unresolved.clear()
    }
    if (m.role === 'user') {
      const content = anthropicUserContent(m.content)
      if ((typeof content === 'string' && content.trim()) || (Array.isArray(content) && content.length)) converted.push({ role: 'user', content })
      i += 1; continue
    }
    if (m.role === 'assistant') {
      const blocks: AnthropicContentBlock[] = []
      if (thinkingEnabled && m.thinking_blocks?.length) {
        // Several reasoning blocks: replay each in order with its own signature. Unsigned text cannot be replayed.
        for (const b of m.thinking_blocks) {
          if ('redacted' in b) blocks.push({ type: 'redacted_thinking', data: b.redacted })
          else if (b.signature) blocks.push({ type: 'thinking', thinking: b.thinking, signature: b.signature })
        }
      } else {
        const redacted = anthropicRedactedThinking(m.thinking_signature)
        if (thinkingEnabled && redacted) blocks.push(redacted)
        else if (thinkingEnabled && m.thinking && m.thinking_signature) blocks.push({ type: 'thinking', thinking: m.thinking, signature: m.thinking_signature })
      }
      const text = messageText(m)
      if (text) blocks.push({ type: 'text', text })
      for (const c of m.tool_calls ?? []) { blocks.push({ type: 'tool_use', id: c.id, name: normalize(c.function.name), input: c.function.arguments }); unresolved.add(c.id) }
      if (blocks.length) converted.push({ role: 'assistant', content: blocks })
      i += 1; continue
    }
    const toolResults: AnthropicContentBlock[] = [], displaced: AnthropicContentBlock[] = []
    for (; i < messages.length && messages[i]?.role === 'tool'; i += 1) {
      const tm = messages[i]
      if (tm?.role !== 'tool') continue
      const refs = (tm.added_tool_names ?? []).filter(n => deferred.has(normalize(n)) && !loaded.has(normalize(n)))
      for (const n of refs) loaded.add(normalize(n))
      const content = tm.content || '(no tool output)'
      toolResults.push(refs.length
        ? { type: 'tool_result', tool_use_id: tm.tool_call_id, content: refs.map(n => ({ type: 'tool_reference' as const, tool_name: normalize(n) })), ...(tm.is_error ? { is_error: true } : {}) }
        : { type: 'tool_result', tool_use_id: tm.tool_call_id, content: anthropicToolResultContent(content), ...(tm.is_error ? { is_error: true } : {}) })
      if (refs.length) displaced.push({ type: 'text', text: content })
      unresolved.delete(tm.tool_call_id)
    }
    for (const id of unresolved) toolResults.push(missingResultBlock(id))
    unresolved.clear()
    if (toolResults.length || displaced.length) converted.push({ role: 'user', content: [...toolResults, ...displaced] })
  }
  if (unresolved.size) converted.push({ role: 'user', content: [...unresolved].map(missingResultBlock) })
  const sysText = systems.filter(Boolean).join('\n\n')
  return { messages: converted, ...(sysText ? { system: sysText } : {}) }
}

function planAnthropicThinking(request: CompletionRequest, provider: string): AnthropicThinkingPlan {
  const effortRaw = request.thinking?.effort?.trim().toLowerCase()
  const requested = request.thinking !== undefined && effortRaw !== 'off' && effortRaw !== 'none'
  const r = wireCapability({ provider, model: request.model }).reasoning
  const adaptive = Boolean(r && r.efforts.length > 0 && !r.budget)
  return {
    adaptive,
    canDisable: r?.canDisable !== false,
    effort: adaptive && effortRaw && effortRaw !== 'on' && r!.efforts.includes(effortRaw) ? effortRaw : undefined,
    reasoningModel: r?.supported ?? true,
    requested,
    budgetTokens: request.thinking === undefined ? undefined : request.thinking.budgetTokens ?? effortThinkingBudget(effortRaw),
  }
}

// Budget-type (non-adaptive) models only take budget_tokens, so graded effort must map to
// distinct budgets; an explicit budgetTokens always wins.
const EFFORT_BUDGETS: Readonly<Record<string, number>> = {
  minimal: 1_024, low: 4_096, on: 10_000, medium: 10_000, high: 20_000, xhigh: 32_000, max: 48_000,
}
export const effortThinkingBudget = (effort: string | undefined): number => EFFORT_BUDGETS[effort ?? ''] ?? 10_000

const THINKING_REPLY_HEADROOM = 4_096
const MIN_THINKING_BUDGET = 1_024

/** Shrink a thinking budget so budget + reply headroom fits the model's known output limit (never below 1024). */
function fitThinkingBudget(budget: number | undefined, request: CompletionRequest, provider: string): number | undefined {
  if (budget === undefined) return undefined
  const limit = wireCapability({ provider, model: request.model }).maxOutputTokens
  if (limit === undefined || !Number.isSafeInteger(limit) || limit <= 0) return budget
  return Math.max(MIN_THINKING_BUDGET, Math.min(budget, limit - THINKING_REPLY_HEADROOM))
}

/** Default reply cap when the caller sets none: the shared 32k default, clamped to the model's known output limit. */
function defaultAnthropicMaxTokens(request: CompletionRequest, provider: string): number {
  const limit = wireCapability({ provider, model: request.model }).maxOutputTokens
  return limit !== undefined && Number.isSafeInteger(limit) && limit > 0 ? Math.min(DEFAULT_MAX_OUTPUT_TOKENS, limit) : DEFAULT_MAX_OUTPUT_TOKENS
}

const toolToAnthropic = (tool: ToolDefinition, deferLoading: boolean, normalize: (n: string) => string): Record<string, unknown> => ({
  name: normalize(tool.function.name),
  description: tool.function.description,
  input_schema: tool.function.parameters,
  ...(deferLoading ? { defer_loading: true } : {}),
})

function anthropicRequestPayload(
  request: CompletionRequest,
  converted: AnthropicMessagePayload,
  promptCaching: boolean,
  stream: boolean,
  placement: AnthropicDeferredPlacement,
  isOAuthToken: boolean,
  provider: string,
): Record<string, unknown> {
  const plan = planAnthropicThinking(request, provider)
  const thinkingBudget = plan.requested && !plan.adaptive ? fitThinkingBudget(plan.budgetTokens, request, provider) : undefined
  const payload: Record<string, unknown> = {
    model: bareModel(request.model),
    max_tokens: thinkingBudget === undefined ? request.maxTokens ?? defaultAnthropicMaxTokens(request, provider) : Math.max(request.maxTokens ?? 0, thinkingBudget + THINKING_REPLY_HEADROOM),
    messages: promptCaching ? markLastMessageForCache(converted.messages as never) as never : converted.messages,
    stream,
  }
  if (converted.system) {
    const segs = request.systemSegments
    payload.system = !promptCaching
      ? converted.system
      : segs?.length && segs.map(s => s.text).filter(Boolean).join('\n\n') === converted.system
        ? wrapSystemSegmentsWithCache(segs)
        : cacheableSystemPrompt(converted.system)
  }
  if (isOAuthToken) {
    const id = { type: 'text', text: ANTHROPIC_OAUTH_IDENTITY_PROMPT }, cur = payload.system
    payload.system = typeof cur === 'string' ? [id, { type: 'text', text: cur }] : Array.isArray(cur) ? [id, ...cur] : [id]
  }
  if (request.temperature !== undefined && (!plan.requested || request.temperature === 1)) payload.temperature = request.temperature
  if (request.topP !== undefined && !plan.requested) payload.top_p = request.topP
  if (request.stop?.length) payload.stop_sequences = request.stop
  if (plan.reasoningModel) {
    if (plan.requested) {
      if (plan.adaptive) {
        payload.thinking = { type: 'adaptive', display: 'summarized' }
        if (plan.effort) payload.output_config = { effort: plan.effort }
      } else {
        payload.thinking = { type: 'enabled', budget_tokens: thinkingBudget ?? 10_000 }
      }
    } else if (plan.canDisable) {
      payload.thinking = { type: 'disabled' }
    }
  }
  if (request.tools?.length) {
    const norm = isOAuthToken ? toClaudeCodeToolName : ((n: string): string => n)
    let wireTools: Record<string, unknown>[]
    if (placement.enabled) {
      let immediate = [...placement.split.immediate], deferred = [...placement.split.deferred.values()]
      if (!immediate.length && deferred.length) { immediate = deferred; deferred = [] }
      wireTools = [...immediate.map(t => toolToAnthropic(t, false, norm)), ...deferred.map(t => toolToAnthropic(t, true, norm))]
    } else {
      wireTools = request.tools.map(t => toolToAnthropic(t, false, norm))
    }
    payload.tools = promptCaching ? wrapToolsWithCache(wireTools) : wireTools
    if (request.toolChoice === 'any' || request.toolChoice === 'auto' || request.toolChoice === 'none') payload.tool_choice = { type: request.toolChoice }
  }
  if (request.extraBody) Object.assign(payload, request.extraBody)
  assertOutputTokenLimit(request, payload.max_tokens)
  return payload
}

export class AnthropicMessagesClient implements LlmClient {
  private readonly apiKey: string
  private readonly baseUrl: string
  private readonly fetchImplementation: FetchImplementation
  private readonly promptCaching: boolean
  private readonly version: string
  private readonly providerName: string
  private readonly resolveOAuthToken: ((signal?: AbortSignal) => Promise<string | undefined>) | undefined

  constructor(options: AnthropicClientOptions = {}) {
    this.apiKey = options.apiKey ?? getApiKey('anthropic')
    this.baseUrl = options.baseUrl ?? 'https://api.anthropic.com'
    this.fetchImplementation = options.fetchImplementation ?? fetch
    this.promptCaching = options.promptCaching ?? true
    this.version = options.version ?? '2023-06-01'
    this.providerName = options.providerName ?? 'anthropic'
    this.resolveOAuthToken = options.resolveOAuthToken
    if (!this.apiKey && !this.resolveOAuthToken) throw new ConfigurationError('ANTHROPIC_API_KEY', 'Anthropic API key not provided')
  }

  private async resolveOAuthContext(signal?: AbortSignal): Promise<{ readonly isOAuthToken: boolean; readonly token?: string }> {
    const token = (await this.resolveOAuthToken?.(signal))?.trim()
    return token ? { isOAuthToken: isAnthropicOAuthToken(token), token } : { isOAuthToken: false }
  }

  async authFingerprint(signal?: AbortSignal): Promise<string | undefined> {
    try { return credentialFingerprint(this.requestHeaders('application/json', await this.resolveOAuthContext(signal))) } catch { return undefined }
  }

  private requestHeaders(accept: string, oauth: { readonly isOAuthToken: boolean; readonly token?: string }): Record<string, string> {
    if (oauth.token) return { Accept: accept, 'Content-Type': 'application/json', 'anthropic-version': this.version, ...anthropicOAuthHeaders(oauth.token, oauth.isOAuthToken) }
    if (!this.apiKey) throw new ConfigurationError('ANTHROPIC_API_KEY', "Anthropic API key not provided and no subscription session found ('xerxes auth login anthropic')")
    return { Accept: accept, 'Content-Type': 'application/json', 'User-Agent': 'xerxes-agents/1.1.0', 'anthropic-version': this.version, 'x-api-key': this.apiKey }
  }

  private async send(request: CompletionRequest, stream: boolean, signal?: AbortSignal): Promise<Response> {
    const oauth = await this.resolveOAuthContext(signal)
    const enabled = anthropicSupportsToolReferences(request.model, this.providerName)
    const placement: AnthropicDeferredPlacement = { enabled, split: splitDeferredTools(request.tools, request.messages, enabled) }
    const converted = messagesToAnthropic(request.messages, {
      thinkingEnabled: planAnthropicThinking(request, this.providerName).requested,
      ...(oauth.isOAuthToken ? { normalizeToolName: toClaudeCodeToolName } : {}),
      ...(placement.enabled && placement.split.deferred.size ? { deferredToolNames: new Set(placement.split.deferred.keys()) } : {}),
    })
    if (!converted.messages.length) throw new ConfigurationError('messages', 'Anthropic requires at least one user or assistant message')
    const base = this.baseUrl.endsWith('/') ? this.baseUrl : `${this.baseUrl}/`
    const response = await this.fetchImplementation(new URL('v1/messages', base), {
      method: 'POST',
      headers: this.requestHeaders(stream ? 'text/event-stream' : 'application/json', oauth),
      body: JSON.stringify(anthropicRequestPayload(request, converted, this.promptCaching, stream, placement, oauth.isOAuthToken, this.providerName)),
      ...(signal ? { signal } : {}),
    })
    if (!response.ok) {
      const body = await response.text()
      throw anthropicHttpError(`${stream ? 'stream' : 'completion'} request failed (${response.status}): ${httpErrorBody(body)}`, response)
    }
    return response
  }

  async complete(request: CompletionRequest, signal?: AbortSignal): Promise<LlmCompletion> {
    const completion = parseEvent(await (await this.send(request, false, signal)).text())
    if (!Array.isArray(completion.content)) throw new ProviderError('anthropic', 'completion response content must be an array')
    const content: string[] = [], thinking: string[] = [], toolCalls = new Map<number, PendingToolCall>()
    let thinkingSignature: string | undefined
    for (const [index, rawBlock] of completion.content.entries()) {
      const block = rec(rawBlock), type = strAt(block, 'type')
      if (type === 'text') { const t = strAt(block, 'text'); if (t) content.push(t) }
      else if (type === 'thinking') {
        const v = strAt(block, 'thinking'); if (v) thinking.push(v)
        const s = strAt(block, 'signature'); if (s) thinkingSignature = s
      } else if (type === 'redacted_thinking') {
        const d = strAt(block, 'data'); if (d) thinkingSignature = JSON.stringify({ type: 'redacted_thinking', data: d })
      } else if (type === 'tool_use') {
        if (block.input !== undefined && !isJsonObject(block.input)) throw new ProviderError('anthropic', `tool_use block ${index} input must be an object`)
        toolCalls.set(index, { id: strAt(block, 'id') || undefined, name: strAt(block, 'name'), arguments: JSON.stringify(block.input ?? {}) })
      }
    }
    const finishReason = anthropicFinishReason(strAt(completion, 'stop_reason'), strAt(rec(completion.stop_details), 'explanation')) || undefined
    const usage = trackAnthropicUsage({}, completion, true)
    return {
      content: content.join(''),
      toolCalls: completeToolCalls(toolCalls),
      ...(finishReason === undefined ? {} : { finishReason }),
      ...(thinking.length ? { thinking: thinking.join('') } : {}),
      ...(thinkingSignature === undefined ? {} : { thinkingSignature }),
      ...(usage === undefined ? {} : { usage }),
    }
  }

  async *stream(request: CompletionRequest, signal?: AbortSignal): AsyncGenerator<LlmDelta> {
    const response = await this.send(request, true, signal)
    if (!response.body) throw new StreamTruncatedError('anthropic', 'stream request returned no response body')
    const pending = new Map<number, PendingToolCall>(), streamUsage: AnthropicStreamUsage = {}
    let receivedStop = false
    for await (const data of internalSseData(response.body, signal)) {
      if (data === '[DONE]') break
      const event = parseEvent(data), type = strAt(event, 'type'), eventUsage = trackAnthropicUsage(streamUsage, event)
      if (type === 'error') {
        const err = rec(event.error), errType = strAt(err, 'type'), msg = strAt(err, 'message')
        throw new ProviderError('anthropic', `stream returned API error${errType ? ` (${errType})` : ''}: ${msg || 'unknown error'}`)
      }
      if (receivedStop) { if (eventUsage) yield { usage: eventUsage }; continue }
      if (type === 'message_start') { if (eventUsage) yield { usage: eventUsage }; continue }
      if (type === 'content_block_start') {
        const block = rec(event.content_block), bt = strAt(block, 'type'), idx = numAt(event, 'index')
        if (bt === 'tool_use' && idx !== undefined) {
          const snap = isJsonObject(block.input) && Object.keys(block.input).length ? JSON.stringify(block.input) : ''
          pending.set(idx, { id: strAt(block, 'id') || undefined, name: strAt(block, 'name'), arguments: snap, seededFromSnapshot: snap !== '' })
        } else if (bt === 'thinking') { const s = strAt(block, 'signature'); if (s) yield { thinkingSignature: s } }
        else if (bt === 'redacted_thinking') { const d = strAt(block, 'data'); if (d) yield { thinkingSignature: JSON.stringify({ type: 'redacted_thinking', data: d }) } }
        if (eventUsage) yield { usage: eventUsage }
        continue
      }
      if (type === 'content_block_delta') {
        const d = rec(event.delta), dt = strAt(d, 'type')
        if (dt === 'text_delta' && strAt(d, 'text')) yield { content: strAt(d, 'text') }
        else if (dt === 'thinking_delta' && strAt(d, 'thinking')) yield { thinking: strAt(d, 'thinking') }
        else if (dt === 'signature_delta' && strAt(d, 'signature')) yield { thinkingSignature: strAt(d, 'signature') }
        else if (dt === 'input_json_delta') {
          const idx = numAt(event, 'index'), cur = idx === undefined ? undefined : pending.get(idx), partial = strAt(d, 'partial_json')
          if (cur && partial) {
            if (cur.seededFromSnapshot) { cur.arguments = partial; cur.seededFromSnapshot = false }
            else cur.arguments += partial
          }
        }
        if (eventUsage) yield { usage: eventUsage }
        continue
      }
      if (type === 'message_delta') {
        const md = rec(event.delta)
        const stopReason = anthropicFinishReason(strAt(md, 'stop_reason'), strAt(rec(md.stop_details), 'explanation'))
        if (stopReason || eventUsage) yield { ...(stopReason ? { finishReason: stopReason } : {}), ...(eventUsage ? { usage: eventUsage } : {}) }
        continue
      }
      if (type === 'message_stop') {
        receivedStop = true
        if (pending.size) yield { toolCalls: completeToolCalls(pending) }
        if (eventUsage) yield { usage: eventUsage }
      }
    }
    if (!receivedStop) throw new StreamTruncatedError('anthropic', 'stream ended before message_stop')
  }
}

function parseRetryAfterHeader(value: string | null, now = Date.now()): number | undefined {
  if (value === null) return undefined
  const norm = value.trim()
  if (/^\d+(?:\.\d+)?$/.test(norm)) return finiteNumber(Number(norm))
  const retryAt = Date.parse(norm)
  return Number.isFinite(retryAt) ? Math.max(0, Math.ceil((retryAt - now) / 1_000)) : undefined
}

function anthropicHttpError(message: string, response: Response): ProviderError {
  const ms = parseRetryAfterHeader(response.headers.get('retry-after-ms'))
  const retryAfterSeconds = ms === undefined ? parseRetryAfterHeader(response.headers.get('retry-after')) : ms / 1_000
  return new ProviderError('anthropic', message, undefined, { status: response.status, ...(retryAfterSeconds === undefined ? {} : { retryAfterSeconds }) })
}

function anthropicFinishReason(stopReason: string, explanation = ''): string {
  if (stopReason === 'end_turn' || stopReason === 'stop_sequence' || stopReason === 'pause_turn') return 'stop'
  if (stopReason === 'max_tokens') return 'length'
  // The prompt filled the window: a larger reply cap cannot help, so surface it as an
  // overflow error (classifier -> CONTEXT_OVERFLOW) and let the loop compact instead.
  if (stopReason === 'model_context_window_exceeded') {
    throw new ProviderError('anthropic', 'context window exceeded (model_context_window_exceeded): the prompt left no room for output')
  }
  if (stopReason === 'tool_use') return 'tool_calls'
  if (stopReason === 'refusal' || stopReason === 'sensitive') {
    // The model chose to stop; the provider is healthy. Classified FATAL (code model_refusal), never retried.
    throw new ProviderError('anthropic', `the model declined to continue this request (${stopReason})${explanation ? `: ${explanation}` : '.'}`, undefined, { code: MODEL_REFUSAL_CODE })
  }
  return stopReason
}

function completeToolCalls(calls: Map<number, PendingToolCall>): ToolCall[] {
  return [...calls.entries()].sort(([a], [b]) => a - b).map(([, call]) => {
    if (!call.name) throw new ProviderError('anthropic', 'tool_use block missing a name')
    const parse = finalToolArguments(call.arguments), args = parse.arguments
    return { id: call.id ?? deterministicToolCallId(call.name, args), type: 'function', function: { name: call.name, arguments: args }, ...argumentsErrorField(parse) }
  })
}

function trackAnthropicUsage(acc: AnthropicStreamUsage, event: Record<string, unknown>, requireMain = false): TokenUsage | undefined {
  const mu = rec(rec(event.message).usage), du = rec(event.usage)
  const inp = numAt(mu, 'input_tokens') ?? numAt(du, 'input_tokens')
  const out = numAt(mu, 'output_tokens') ?? numAt(du, 'output_tokens')
  const cr = numAt(mu, 'cache_read_input_tokens') ?? numAt(du, 'cache_read_input_tokens')
  const cc = numAt(mu, 'cache_creation_input_tokens') ?? numAt(du, 'cache_creation_input_tokens')
  const rt = numAt(rec(mu.output_tokens_details), 'thinking_tokens') ?? numAt(rec(du.output_tokens_details), 'thinking_tokens')
  if (requireMain ? (inp === undefined && out === undefined) : (inp === undefined && out === undefined && cr === undefined && cc === undefined && rt === undefined)) return undefined
  if (inp !== undefined) acc.inputTokens = inp
  if (out !== undefined) acc.outputTokens = out
  if (cr !== undefined) acc.cacheReadTokens = cr
  if (cc !== undefined) acc.cacheCreationTokens = cc
  if (rt !== undefined) acc.reasoningTokens = rt
  return {
    inputTokens: acc.inputTokens ?? 0,
    outputTokens: acc.outputTokens ?? 0,
    ...(acc.cacheReadTokens === undefined ? {} : { cacheReadTokens: acc.cacheReadTokens }),
    ...(acc.cacheCreationTokens === undefined ? {} : { cacheCreationTokens: acc.cacheCreationTokens }),
    ...(acc.reasoningTokens === undefined ? {} : { reasoningTokens: acc.reasoningTokens }),
  }
}

function parseEvent(data: string): Record<string, unknown> {
  try { return rec(JSON.parse(data)) } catch (error) { throw new StreamFrameError('anthropic', `invalid SSE JSON: ${data.slice(0, 200)}`, error) }
}
