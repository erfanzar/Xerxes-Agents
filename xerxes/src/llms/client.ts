// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { AnthropicOAuthSession } from '../auth/anthropicOAuth.js'
import type { CodexSession } from '../auth/codexAuth.js'
import type { CopilotSession } from '../auth/copilotAuth.js'
import type { KimiCodingOAuthSession } from '../auth/kimiCodingOAuth.js'
import type { OpenRouterOAuthSession } from '../auth/openrouterOAuth.js'
import type { XaiOAuthSession } from '../auth/xaiOAuth.js'
import { ConfigurationError, ProviderError, StreamFrameError, StreamTruncatedError, ValidationError } from '../core/errors.js'
import { asRecord as maybeRecord, finiteNumber } from '../core/parse.js'
const asRecord = (v: unknown): Record<string, unknown> => maybeRecord(v) ?? {}
import { isPluginLlmProviderFactory } from '../extensions/plugins.js'
import type { PluginLlmProviderFactory, PluginLlmProviderOptions, PluginLlmProviderRegistry } from '../extensions/plugins.js'
import { reportedContextLimit } from '../runtime/errorClassifier.js'
import { assertNotLocalOnly, localOnlyActive, localOnlyRefusal } from '../runtime/localOnly.js'
import { screenshotParts } from '../context/screenshotSuperseder.js'
import { screenshotImageParts, splitScreenshotToolMessages } from '../streaming/messages.js'
import type { SystemPromptSegment } from '../streaming/promptCaching.js'
import { SSEParser } from '../streaming/sse.js'
import { deterministicToolCallId } from '../streaming/toolCallIds.js'
import type { ChatMessage, ContentPart, OpenAiChatMessage } from '../types/messages.js'
import { messageText, messagesToOpenAi } from '../types/messages.js'
import type { JsonObject, ToolCall, ToolChoice, ToolDefinition } from '../types/toolCalls.js'
import { AnthropicMessagesClient } from './anthropic.js'
import { AzureOpenAiClient } from './azureOpenAi.js'
import { BedrockConverseClient } from './bedrock.js'
import { chargeModelCall } from './callBudget.js'
import { ClaudeCodeClient } from './claudeCode.js'
import { createCloudflareWorkersAiClient } from './cloudflareWorkersAi.js'
import { credentialFingerprint } from './credentialFingerprint.js'
import { completionsDeferredToolsMode, responsesDeferredToolsMode, splitDeferredTools } from './deferredTools.js'
import { GeminiClient, nativeGeminiBaseUrl } from './gemini.js'
import { createGrammarToolInputProperties, grammarToolInput, resolveGrammar } from './grammarTools.js'
import { httpErrorBody } from './httpErrorBody.js'
import { MistralClient } from './mistral.js'
import type { PublishedSampling } from './modelCards.js'
import { reportedImageInput, reportModelCapability, wireCapability, type WireApi } from './modelsDev.js'
import { OllamaClient } from './ollama.js'
import { assertOutputTokenLimit, type OutputTokenBound } from './outputTokenLimit.js'
import { DEFAULT_MAX_OUTPUT_TOKENS, isOpenAiOutputTokenProvider, resolveMaxOutputTokens } from './outputTokens.js'
import { PiMessagesClient } from './piMessages.js'
import {
  ambientApiKeyWithheldHint, bareModel, getApiKey, getProviderConfig, isLoopbackBaseUrl,
  isProviderName, parseProviderNetworkConfig, providerDefaultHeaders, providerModel, resolveProvider,
  type ProviderConfig, type ProviderName, type ProviderOverrides,
} from './providerRegistry.js'
import { DEFAULT_RADIUS_GATEWAY } from './radiusGateway.js'
import { isGradedEffort } from './reasoningLevels.js'
import { DEFAULT_TEMPERATURE, isLocalSamplingEndpoint, publishedSampling, publishedSamplingProfile } from './samplingDefaults.js'
import { argumentsErrorField, finalToolArguments } from './streamingJson.js'
import { GoogleVertexClient } from './vertex.js'

// ── Neutral LLM Contracts ───────────────────────────────────────────────

export interface TokenUsage {
  readonly cacheCreationTokens?: number
  readonly cacheReadTokens?: number
  readonly inputTokens: number
  readonly outputTokens: number
  readonly reasoningTokens?: number
  readonly serviceTier?: string
}

export type QuerySource = 'main' | 'compaction' | 'session_title' | 'memory_extraction' | 'tool_result_summary' | 'classification' | 'speculation'
export const MAIN_QUERY_SOURCE: QuerySource = 'main'
export const QUERY_SOURCES: readonly QuerySource[] = Object.freeze([
  'main', 'compaction', 'session_title', 'memory_extraction', 'tool_result_summary', 'classification', 'speculation',
])

export function isQuerySource(value: unknown): value is QuerySource {
  return typeof value === 'string' && (QUERY_SOURCES as readonly string[]).includes(value)
}

export function isHousekeepingQuerySource(value: QuerySource): boolean {
  return value !== MAIN_QUERY_SOURCE
}

export interface CompletionRequest extends OutputTokenBound {
  readonly extraBody?: Readonly<Record<string, unknown>>
  readonly frequencyPenalty?: number
  readonly maxTokens?: number
  readonly messages: readonly ChatMessage[]
  readonly minP?: number
  readonly model: string
  readonly presencePenalty?: number
  readonly querySource?: QuerySource
  readonly systemSegments?: readonly SystemPromptSegment[]
  readonly thinking?: ThinkingRequest
  readonly repetitionPenalty?: number
  readonly serviceTier?: string
  readonly sessionId?: string
  readonly stop?: readonly string[]
  readonly temperature?: number
  readonly toolChoice?: ToolChoice
  readonly tools?: readonly ToolDefinition[]
  readonly topK?: number
  readonly topP?: number
}

export interface ThinkingRequest {
  readonly budgetTokens?: number
  readonly effort?: string
}

/** What the provider said when its safety checks declined a request. */
export interface ModelDecline {
  readonly category?: string
  readonly explanation?: string
}

export interface LlmDelta {
  /** Another model answered, because the requested one declined. */
  readonly answeredBy?: string
  readonly content?: string
  /** Everything sent before this was part of a declined attempt and is not an answer. */
  readonly declined?: ModelDecline
  readonly finishReason?: string
  readonly thinking?: string
  readonly thinkingSignature?: string
  readonly toolCalls?: readonly ToolCall[]
  readonly usage?: TokenUsage
}

export interface LlmCompletion {
  readonly answeredBy?: string
  readonly content: string
  readonly declined?: ModelDecline
  readonly finishReason?: string
  readonly thinking?: string
  readonly thinkingSignature?: string
  readonly toolCalls: readonly ToolCall[]
  readonly usage?: TokenUsage
}

export interface LlmModelInfo {
  readonly maxModelLen?: number
  readonly maxTokens: number
  readonly model: string
  readonly provider: ProviderName
  readonly stream: boolean
  readonly temperature: number
}

export interface LlmModelInfoOptions {
  readonly contextLimit?: number
  readonly maxTokens?: number
  readonly stream?: boolean
  readonly temperature?: number
}

export interface LlmClient {
  complete?(request: CompletionRequest, signal?: AbortSignal): Promise<LlmCompletion>
  close?(): Promise<void> | void
  stream(request: CompletionRequest, signal?: AbortSignal): AsyncIterable<LlmDelta>
  authFingerprint?(signal?: AbortSignal): Promise<string | undefined>
}

export type FetchImplementation = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>

// ── Connect Timeout & Shared Fetch Config ───────────────────────────────

export class ProviderConnectTimeoutError extends Error {
  readonly host: string
  readonly timeoutMs: number
  constructor(host: string, timeoutMs: number, options?: { readonly cause?: unknown }) {
    const s = timeoutMs / 1_000
    super(`cannot reach ${host} within ${Number.isInteger(s) ? s : Number(s.toFixed(2))}s`, options)
    this.name = 'ProviderConnectTimeoutError'
    this.host = host
    this.timeoutMs = timeoutMs
  }
}

const connectTimeoutWrapped = new WeakSet<FetchImplementation>()

export function resolveConnectTimeoutMs(
  option?: number,
  override?: unknown,
  environment: Readonly<Record<string, string | undefined>> = process.env,
): number {
  if (option !== undefined) {
    if (!Number.isFinite(option) || option < 0) throw new ConfigurationError('connect_timeout_ms', `must be a non-negative number of milliseconds, got ${String(option)}`)
    return option
  }
  if (override !== undefined && override !== null) return parseProviderNetworkConfig({ provider: { connect_timeout_ms: override } }, {}).connectTimeoutMs
  return parseProviderNetworkConfig({}, environment).connectTimeoutMs
}

export function withConnectTimeout(fetchImplementation: FetchImplementation, timeoutMs: number): FetchImplementation {
  if (!(timeoutMs > 0) || !Number.isFinite(timeoutMs) || connectTimeoutWrapped.has(fetchImplementation)) return fetchImplementation
  const wrapped: FetchImplementation = async (input, init) => {
    let accept = ''
    try { accept = new Headers(init?.headers ?? undefined).get('accept') ?? '' } catch { return fetchImplementation(input, init) }
    if (!/text\/event-stream|ndjson/i.test(accept)) return fetchImplementation(input, init)
    const callerSignal = init?.signal ?? undefined
    callerSignal?.throwIfAborted()
    const timeout = new AbortController()
    const signal = callerSignal ? AbortSignal.any([callerSignal, timeout.signal]) : timeout.signal
    let timer: ReturnType<typeof setTimeout> | undefined
    const expired = new Promise<never>((_resolve, reject) => {
      timer = setTimeout(() => {
        const error = new ProviderConnectTimeoutError(requestHost(input), timeoutMs)
        timeout.abort(error)
        reject(error)
      }, timeoutMs)
    })
    expired.catch(() => undefined)
    try {
      return await Promise.race([fetchImplementation(input, { ...init, signal }), expired])
    } catch (error) {
      if (timeout.signal.aborted && callerSignal?.aborted !== true) {
        const reason: unknown = timeout.signal.reason
        throw reason instanceof ProviderConnectTimeoutError ? reason : new ProviderConnectTimeoutError(requestHost(input), timeoutMs, { cause: error })
      }
      throw error
    } finally {
      clearTimeout(timer)
    }
  }
  connectTimeoutWrapped.add(wrapped)
  return wrapped
}

function requestHost(input: RequestInfo | URL): string {
  try {
    const url = new URL(input instanceof Request ? input.url : String(input))
    return url.port ? url.host : `${url.hostname}:${url.protocol === 'http:' ? 80 : 443}`
  } catch { return 'the provider endpoint' }
}

// ── Client Options & Adapters ───────────────────────────────────────────

type AuthHeaderResolver = (signal?: AbortSignal, request?: CompletionRequest) => Promise<Record<string, string>>
type CodexTransportMode = 'auto' | 'sse' | 'websocket' | 'websocket-cached'

export interface OpenAiCompatibleClientOptions {
  readonly apiKey?: string
  readonly baseUrl?: string
  readonly connectTimeoutMs?: number
  readonly fetchImplementation?: FetchImplementation
  readonly promptCaching?: boolean
  readonly providerName: ProviderName
  readonly responsesApi?: boolean
  readonly resolveAuthHeaders?: AuthHeaderResolver
  readonly codexTransport?: CodexTransportMode
}

export interface LlmClientFactoryOptions extends Omit<OpenAiCompatibleClientOptions, 'providerName'> {
  readonly codexSession?: CodexSession
  readonly copilotSession?: CopilotSession
  readonly anthropicOAuthSession?: AnthropicOAuthSession
  readonly isolatedAuth?: boolean
  readonly claudeEnvironment?: Readonly<Record<string, string | undefined>>
  readonly kimiOAuthSession?: KimiCodingOAuthSession
  readonly openrouterOAuthSession?: OpenRouterOAuthSession
  readonly xaiOAuthSession?: XaiOAuthSession
  readonly pluginRegistry?: PluginLlmProviderRegistry
}

interface OpenAiToolCallDelta {
  readonly custom?: { readonly input?: string; readonly name?: string }
  readonly function?: { readonly arguments?: string; readonly name?: string }
  readonly id?: string
  readonly index?: number
}

interface PendingToolCall {
  arguments: string
  customInput?: string
  id: string | undefined
  name: string
}

const supportsOpenAiGrammarTools = (provider: ProviderName, model: string): boolean =>
  wireCapability({ provider, model }).grammarTools === true

function resolveOpenAiConfig(options: OpenAiCompatibleClientOptions) {
  const providerConfig = getProviderConfig(options.providerName)
  const baseUrl = options.baseUrl ?? providerConfig.baseUrl ?? ''
  if (!baseUrl) throw new ConfigurationError('base_url', `No base URL is configured for ${options.providerName}`)
  return {
    providerName: options.providerName,
    apiKey: options.apiKey ?? getApiKey(options.providerName, {}, process.env, options.baseUrl),
    ambientKeyHint: options.apiKey === undefined && !options.resolveAuthHeaders ? ambientApiKeyWithheldHint(options.providerName, options.baseUrl) : undefined,
    baseUrl,
    fetchImplementation: withConnectTimeout(options.fetchImplementation ?? fetch, resolveConnectTimeoutMs(options.connectTimeoutMs)),
    resolveAuthHeaders: options.resolveAuthHeaders,
  }
}

function bearerJsonHeaders(providerName: ProviderName, apiKey: string, accept: string): Record<string, string> {
  return { Accept: accept, 'Content-Type': 'application/json', ...providerDefaultHeaders(providerName), ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}) }
}

async function resolveHeaders(
  providerName: ProviderName,
  apiKey: string,
  accept: string,
  resolver?: AuthHeaderResolver,
  signal?: AbortSignal,
  request?: CompletionRequest,
): Promise<Record<string, string>> {
  const base = bearerJsonHeaders(providerName, apiKey, accept)
  return resolver ? { ...base, ...(await resolver(signal, request)) } : base
}

export class OpenAiCompatibleClient implements LlmClient {
  private readonly apiKey: string
  private readonly baseUrl: string
  private readonly fetchImplementation: FetchImplementation
  private readonly providerName: ProviderName
  private readonly resolveAuthHeaders: AuthHeaderResolver | undefined
  private readonly ambientKeyHint: string | undefined

  constructor(options: OpenAiCompatibleClientOptions) {
    const cfg = resolveOpenAiConfig(options)
    this.providerName = cfg.providerName
    this.apiKey = cfg.apiKey
    this.ambientKeyHint = cfg.ambientKeyHint
    this.baseUrl = cfg.baseUrl
    this.fetchImplementation = cfg.fetchImplementation
    this.resolveAuthHeaders = cfg.resolveAuthHeaders
  }

  async authFingerprint(signal?: AbortSignal): Promise<string | undefined> {
    try { return credentialFingerprint(await resolveHeaders(this.providerName, this.apiKey, 'application/json', this.resolveAuthHeaders, signal)) }
    catch { return undefined }
  }

  private async post(request: CompletionRequest, stream: boolean, signal?: AbortSignal): Promise<Response> {
    const send = async () => this.fetchImplementation(resolveEndpoint(this.baseUrl, /\/chat\/completions\/?$/i, 'chat/completions'), {
      method: 'POST',
      headers: await resolveHeaders(this.providerName, this.apiKey, stream ? 'text/event-stream' : 'application/json', this.resolveAuthHeaders, signal, request),
      body: JSON.stringify(openAiCompatiblePayload(request, this.providerName, stream, this.baseUrl)),
      ...(signal ? { signal } : {}),
    })
    const response = await send()
    if ((response.status !== 400 && response.status !== 422) || !sendsLocalSampling(this.baseUrl, request)) return response
    // A strict proxy on this machine may refuse fields outside OpenAI's own list. Remember that and ask again without them.
    const body = await response.text()
    if (/\b(?:top_k|min_p|repetition_penalty)\b/.test(body)) { strictLocalRoutes.add(localRoute(this.baseUrl, request)); return send() }
    return new Response(body, { status: response.status, statusText: response.statusText, headers: response.headers })
  }

  async complete(request: CompletionRequest, signal?: AbortSignal): Promise<LlmCompletion> {
    const mapped = wireToolNames(request, this.providerName)
    request = mapped.request
    const response = await this.post(request, false, signal)
    if (!response.ok) {
      throw openAiHttpError(this.providerName, `completion request failed (${response.status}): ${httpErrorBody(await response.text())}`, response, this.ambientKeyHint, request.model)
    }
    const responseBody = parseJsonObject(await response.text(), this.providerName)
    const choice = firstChoice(responseBody)
    if (!choice) throw new ProviderError(this.providerName, 'completion response did not include a choice')
    const grammarProperties = createGrammarToolInputProperties(request.tools, supportsOpenAiGrammarTools(this.providerName, request.model))
    const message = asRecord(choice.message)
    const pendingToolCalls = new Map<number, PendingToolCall>()
    mergeToolDeltas(pendingToolCalls, arrayAt(message, 'tool_calls'))
    const thinking = stringAt(message, 'reasoning_content') ?? stringAt(message, 'reasoning') ?? stringAt(message, 'reasoning_text')
    const finishReason = validatedOpenAiFinishReason(stringAt(choice, 'finish_reason'), this.providerName)
    const usage = openAiUsage(asRecord(responseBody.usage))
    return {
      content: openAiMessageContent(message.content),
      toolCalls: mapped.restore(completedToolCalls(pendingToolCalls, grammarProperties)),
      ...(finishReason === undefined ? {} : { finishReason }),
      ...(thinking === undefined ? {} : { thinking }),
      ...(usage === undefined ? {} : { usage }),
    }
  }

  async *stream(request: CompletionRequest, signal?: AbortSignal): AsyncGenerator<LlmDelta> {
    const mapped = wireToolNames(request, this.providerName)
    request = mapped.request
    const response = await this.post(request, true, signal)
    if (!response.ok) {
      throw openAiHttpError(this.providerName, `stream request failed (${response.status}): ${httpErrorBody(await response.text())}`, response, this.ambientKeyHint, request.model)
    }
    if (!response.body) throw new StreamTruncatedError(this.providerName, 'stream request returned no response body')

    const grammarProperties = createGrammarToolInputProperties(request.tools, supportsOpenAiGrammarTools(this.providerName, request.model))
    const pendingToolCalls = new Map<number, PendingToolCall>()
    let emittedToolCalls = false
    let terminal = false
    let frames = 0
    for await (const data of sseData(response.body, signal, this.providerName)) {
      frames += 1
      if (data === '[DONE]') { terminal = true; break }
      const chunk = parseJsonObject(data, this.providerName)
      throwIfStreamError(chunk, this.providerName)
      const choice = firstChoice(chunk)
      const delta = asRecord(choice?.delta)
      const content = stringAt(delta, 'content')
      const thinking = stringAt(delta, 'reasoning_content') ?? stringAt(delta, 'reasoning') ?? stringAt(delta, 'reasoning_text')
      mergeToolDeltas(pendingToolCalls, arrayAt(delta, 'tool_calls'))
      const finishReason = validatedOpenAiFinishReason(stringAt(choice, 'finish_reason'), this.providerName)
      const usage = openAiUsage(asRecord(chunk.usage)) ?? openAiUsage(asRecord(choice?.usage))
      const event: { content?: string; finishReason?: string; thinking?: string; toolCalls?: readonly ToolCall[]; usage?: TokenUsage } = {}
      if (content) event.content = content
      if (thinking) event.thinking = thinking
      if (usage) event.usage = usage
      if (finishReason) {
        event.finishReason = finishReason
        terminal = true
        if (pendingToolCalls.size) {
          event.toolCalls = mapped.restore(completedToolCalls(pendingToolCalls, grammarProperties))
          emittedToolCalls = true
        }
      }
      if (Object.keys(event).length) yield event
    }
    if (!terminal) {
      if (frames > 0 || /text\/event-stream/i.test(response.headers.get('content-type') ?? '')) {
        throw new StreamTruncatedError(this.providerName, 'stream ended before a terminal completion event')
      }
      throw new ProviderError(this.providerName, 'stream request returned a response with no event stream and no completion')
    }
    if (!emittedToolCalls && pendingToolCalls.size) {
      yield { toolCalls: mapped.restore(completedToolCalls(pendingToolCalls, grammarProperties)) }
    }
  }
}

export class ResponsesApiClient implements LlmClient {
  private readonly apiKey: string
  private readonly baseUrl: string
  private readonly fetchImplementation: FetchImplementation
  private readonly providerName: ProviderName
  private readonly promptCaching: boolean | undefined
  private readonly resolveAuthHeaders: AuthHeaderResolver | undefined
  private readonly codexTransport: CodexTransportMode | undefined
  private readonly ambientKeyHint: string | undefined
  private cachedChatFallback: OpenAiCompatibleClient | undefined

  constructor(options: OpenAiCompatibleClientOptions) {
    const cfg = resolveOpenAiConfig(options)
    this.providerName = cfg.providerName
    this.apiKey = cfg.apiKey
    this.ambientKeyHint = cfg.ambientKeyHint
    this.baseUrl = cfg.baseUrl
    this.fetchImplementation = cfg.fetchImplementation
    this.resolveAuthHeaders = cfg.resolveAuthHeaders
    this.promptCaching = options.promptCaching
    this.codexTransport = options.codexTransport
  }

  private fallbackKey(): string { return `${this.providerName}:${this.baseUrl.replace(/\/+$/, '').toLowerCase()}` }
  private canFallback(): boolean { return this.providerName !== 'openai-codex' }

  private chatFallbackClient(): OpenAiCompatibleClient {
    return this.cachedChatFallback ??= new OpenAiCompatibleClient({
      apiKey: this.apiKey,
      baseUrl: this.baseUrl,
      fetchImplementation: this.fetchImplementation,
      providerName: this.providerName,
      ...(this.promptCaching === undefined ? {} : { promptCaching: this.promptCaching }),
      ...(this.resolveAuthHeaders ? { resolveAuthHeaders: this.resolveAuthHeaders } : {}),
    })
  }

  async authFingerprint(signal?: AbortSignal): Promise<string | undefined> {
    try { return credentialFingerprint(await resolveHeaders(this.providerName, this.apiKey, 'application/json', this.resolveAuthHeaders, signal)) }
    catch { return undefined }
  }

  async complete(request: CompletionRequest, signal?: AbortSignal): Promise<LlmCompletion> {
    if (this.providerName === 'openai-codex') return collectLlmCompletion(this.stream(request, signal))
    if (this.canFallback() && responsesUnsupportedEndpoints.has(this.fallbackKey())) return this.chatFallbackClient().complete(request, signal)
    const mapped = wireToolNames(request)
    const wireRequest = mapped.request
    const response = await this.fetchImplementation(resolveEndpoint(this.baseUrl, /\/responses\/?$/i, 'responses'), {
      method: 'POST',
      headers: await resolveHeaders(this.providerName, this.apiKey, 'application/json', this.resolveAuthHeaders, signal, wireRequest),
      body: JSON.stringify(responsesPayload(wireRequest, this.providerName, false, this.baseUrl)),
      ...(signal ? { signal } : {}),
    })
    if (!response.ok) {
      const body = await response.text()
      if (this.canFallback() && isResponsesRouteUnsupported(response.status, body)) {
        addBounded(responsesUnsupportedEndpoints, this.fallbackKey(), MAX_FALLBACK_CACHE)
        return this.chatFallbackClient().complete(request, signal)
      }
      throw openAiHttpError(this.providerName, `Responses API completion request failed (${response.status}): ${httpErrorBody(body)}`, response, this.ambientKeyHint, wireRequest.model)
    }
    const result = parseResponsesCompletion(parseJsonObject(await response.text(), this.providerName))
    return { ...result, toolCalls: mapped.restore(result.toolCalls) }
  }

  async *stream(request: CompletionRequest, signal?: AbortSignal): AsyncGenerator<LlmDelta> {
    if (this.canFallback() && responsesUnsupportedEndpoints.has(this.fallbackKey())) {
      yield* this.chatFallbackClient().stream(request, signal)
      return
    }
    const mapped = wireToolNames(request)
    for await (const delta of this.streamWire(mapped.request, signal)) {
      if (delta === FALLBACK_TO_CHAT_COMPLETIONS) { yield* this.chatFallbackClient().stream(request, signal); return }
      yield delta.toolCalls ? { ...delta, toolCalls: mapped.restore(delta.toolCalls) } : delta
    }
  }

  private async *streamWire(request: CompletionRequest, signal?: AbortSignal): AsyncGenerator<LlmDelta | typeof FALLBACK_TO_CHAT_COMPLETIONS> {
    if (this.providerName === 'openai-codex') { yield* this.streamCodex(request, signal); return }
    const response = await this.fetchImplementation(resolveEndpoint(this.baseUrl, /\/responses\/?$/i, 'responses'), {
      method: 'POST',
      headers: await resolveHeaders(this.providerName, this.apiKey, 'text/event-stream', this.resolveAuthHeaders, signal, request),
      body: JSON.stringify(responsesPayload(request, this.providerName, true, this.baseUrl)),
      ...(signal ? { signal } : {}),
    })
    if (!response.ok) {
      const body = await response.text()
      if (this.canFallback() && isResponsesRouteUnsupported(response.status, body)) {
        addBounded(responsesUnsupportedEndpoints, this.fallbackKey(), MAX_FALLBACK_CACHE)
        yield FALLBACK_TO_CHAT_COMPLETIONS
        return
      }
      throw openAiHttpError(this.providerName, `Responses API stream request failed (${response.status}): ${httpErrorBody(body)}`, response, this.ambientKeyHint, request.model)
    }
    if (!response.body) throw new StreamTruncatedError(this.providerName, 'Responses API stream returned no response body')
    yield* translateResponsesSse(response.body, this.providerName, request, signal)
  }

  private async *streamCodex(request: CompletionRequest, signal?: AbortSignal): AsyncGenerator<LlmDelta> {
    const ws = await loadCodexWs()
    const transport = this.codexTransport ?? 'auto'
    const sessionId = request.sessionId
    const wsAllowed = transport !== 'sse' && !(sessionId !== undefined && ws.codexWebSocketFallbackActive(sessionId))
    let retriedConnLimit = false
    let retriedMissingPrev = false
    let wsFallbackNote: string | undefined
    while (wsAllowed) {
      let emitted = false
      try {
        for await (const delta of this.streamCodexWebSocket(request, signal)) { emitted = true; yield delta }
        return
      } catch (error) {
        if (signal?.aborted) throw error
        if (emitted) {
          if (error instanceof ws.CodexWsApiError && (error.code === 'websocket_closed' || error.code === 'websocket_error')) {
            throw new StreamTruncatedError(
              this.providerName,
              `stream ended before a terminal event (Codex WebSocket ${error.code}${error.closeCode === undefined ? '' : ` code ${error.closeCode}`})`,
              error,
            )
          }
          throw error
        }
        if (ws.isCodexRetryableWebSocketError(error) && !retriedConnLimit) { retriedConnLimit = true; continue }
        if (error instanceof ws.CodexWsApiError && error.code === 'previous_response_not_found' && !retriedMissingPrev) {
          retriedMissingPrev = true
          if (sessionId) ws.forgetCodexContinuation(sessionId)
          continue
        }
        if (sessionId) ws.recordCodexWebSocketFallback(sessionId)
        wsFallbackNote = ws.codexWebSocketFallbackNote(error)
        break
      }
    }
    yield* this.streamCodexSse(request, signal, wsFallbackNote)
  }

  private async *streamCodexWebSocket(request: CompletionRequest, signal?: AbortSignal): AsyncGenerator<LlmDelta> {
    const [ws, { ResponsesEventTranslator }] = await Promise.all([loadCodexWs(), loadResponsesApi()])
    const transport = this.codexTransport ?? 'auto'
    const sessionId = request.sessionId
    const grammarProperties = createGrammarToolInputProperties(request.tools, supportsOpenAiGrammarTools(this.providerName, request.model))
    const wsHeaders: Record<string, string> = {
      ...(await resolveHeaders(this.providerName, this.apiKey, 'application/json', this.resolveAuthHeaders, signal, request)),
      'OpenAI-Beta': CODEX_WEBSOCKET_BETA_HEADER,
    }
    delete wsHeaders.Accept
    delete wsHeaders.accept
    delete wsHeaders['Content-Type']
    delete wsHeaders['content-type']
    if (sessionId) {
      wsHeaders['x-client-request-id'] = sessionId.slice(0, 64)
      wsHeaders['session-id'] = sessionId.slice(0, 64)
    }
    const body = responsesPayload(request, this.providerName, true, this.baseUrl)
    const useCached = transport === 'auto' || transport === 'websocket-cached'
    const continuation = sessionId && useCached ? ws.codexContinuationFor(sessionId) : undefined
    const prepared = continuation ? ws.buildCachedWebSocketRequestBody(body, continuation) : { body, usedDelta: false }
    const translator = new ResponsesEventTranslator(grammarProperties)
    let responseId: string | undefined
    let assistantText = ''
    let thinkingSignature: string | undefined
    for await (const event of ws.streamCodexWebSocket(prepared.body, {
      baseUrl: this.baseUrl,
      headers: wsHeaders,
      ...(sessionId ? { sessionId } : {}),
      ...(wsHeaders['chatgpt-account-id'] ? { accountId: wsHeaders['chatgpt-account-id'] } : {}),
      transport,
      ...(signal ? { signal } : {}),
    })) {
      if (event.type === 'response.created') {
        const id = asRecord(event.response).id
        if (typeof id === 'string' && id) responseId = id
      }
      for (const delta of translator.translate(event)) {
        if (delta.content) assistantText += delta.content
        if (delta.thinkingSignature) thinkingSignature = delta.thinkingSignature
        yield delta
      }
    }
    translator.finish()
    if (sessionId && useCached && responseId) {
      const next = ws.continuationFromResponse(body, responseId, codexAssistantResponseItems(assistantText, thinkingSignature, translator.usage.toolCalls))
      if (next) ws.rememberCodexContinuation(sessionId, next)
    }
  }

  private async *streamCodexSse(request: CompletionRequest, signal?: AbortSignal, wsFallbackNote?: string): AsyncGenerator<LlmDelta> {
    const ws = await loadCodexWs()
    const endpoint = resolveEndpoint(this.baseUrl, /\/responses\/?$/i, 'responses')
    const rawBody = JSON.stringify(responsesPayload(request, this.providerName, true, this.baseUrl))
    const origin = originOfUrl(endpoint)
    const compressed = isCodexSubscriptionBaseUrl(this.baseUrl) && !(origin !== undefined && zstdRejectedOrigins.has(origin))
      ? ws.compressRequestBodyZstd(rawBody)
      : undefined
    const baseHeaders = await resolveHeaders(this.providerName, this.apiKey, 'text/event-stream', this.resolveAuthHeaders, signal, request)
    const send = (buf: Uint8Array | undefined): Promise<Response> => this.fetchImplementation(endpoint, {
      method: 'POST',
      headers: buf ? { ...baseHeaders, ...ws.CODEX_SSE_COMPRESSION_HEADER } : baseHeaders,
      body: (buf ?? rawBody) as BodyInit,
      ...(signal ? { signal } : {}),
    })
    let response = await send(compressed)
    if (!response.ok) {
      let body = await response.text()
      if (compressed && isZstdRequestRejection(response.status, body)) {
        if (origin) addBounded(zstdRejectedOrigins, origin, MAX_FALLBACK_CACHE)
        response = await send(undefined)
        if (!response.ok) body = await response.text()
      }
      if (!response.ok) {
        throw openAiHttpError(
          this.providerName,
          `Responses API stream request failed (${response.status}): ${httpErrorBody(body)}${wsFallbackNote === undefined ? '' : ` [websocket first attempt: ${wsFallbackNote}]`}`,
          response,
          this.ambientKeyHint,
          request.model,
        )
      }
    }
    if (!response.body) throw new StreamTruncatedError(this.providerName, 'Responses API stream returned no response body')
    yield* translateResponsesSse(response.body, this.providerName, request, signal)
  }
}

let responsesApiMod: Promise<typeof import('../streaming/responsesApi.js')> | undefined
const loadResponsesApi = () => responsesApiMod ??= import('../streaming/responsesApi.js')
let codexWsMod: Promise<typeof import('../streaming/codexWebSocket.js')> | undefined
const loadCodexWs = () => codexWsMod ??= import('../streaming/codexWebSocket.js')

async function* translateResponsesSse(body: ReadableStream<Uint8Array>, providerName: ProviderName, request: CompletionRequest, signal?: AbortSignal): AsyncGenerator<LlmDelta> {
  const { ResponsesEventTranslator } = await loadResponsesApi()
  const translator = new ResponsesEventTranslator(createGrammarToolInputProperties(request.tools, supportsOpenAiGrammarTools(providerName, request.model)))
  for await (const data of sseData(body, signal)) {
    if (data === '[DONE]') break
    for (const delta of translator.translate(parseJsonObject(data, providerName))) yield delta
  }
  translator.finish()
}

// ── Fallback Caches & Endpoint Helpers ──────────────────────────────────

const CODEX_WEBSOCKET_BETA_HEADER = 'responses_websockets=2026-02-06'
const FALLBACK_TO_CHAT_COMPLETIONS = Symbol('fallback-to-chat-completions')
const MAX_FALLBACK_CACHE = 64
const zstdRejectedOrigins = new Set<string>()
const responsesUnsupportedEndpoints = new Set<string>()

function addBounded(set: Set<string>, key: string, max: number): void {
  if (set.size >= max) {
    const oldest = set.values().next().value
    if (oldest !== undefined) set.delete(oldest)
  }
  set.add(key)
}

export function clearCodexZstdFallback(): void { zstdRejectedOrigins.clear() }
export function clearResponsesApiFallback(): void { responsesUnsupportedEndpoints.clear() }

function isResponsesRouteUnsupported(status: number, body: string): boolean {
  if (status !== 404 && status !== 405 && status !== 501) return false
  const trimmed = body.trim()
  if (trimmed.startsWith('{')) {
    try {
      const parsed = asRecord(JSON.parse(trimmed) as unknown)
      const err = asRecord(parsed.error)
      const code = (stringAt(err, 'code') ?? stringAt(parsed, 'code') ?? '').toLowerCase()
      const type = (stringAt(err, 'type') ?? '').toLowerCase()
      const msg = stringAt(err, 'message') ?? stringAt(parsed, 'message') ?? ''
      if (code === 'model_not_found' || type === 'model_not_found' || /\bmodel[_\s]+not[_\s]+found\b|\bunknown\s+model\b|\bmodel\s+['"`]?[^\s'"]+['"`]?\s+(?:not\s+found|does\s+not\s+exist)\b/i.test(msg)) {
        return false
      }
    } catch { /* Non-JSON 404/405/501 means route is absent. */ }
  }
  return true
}

function originOfUrl(value: string): string | undefined {
  try { return new URL(value).origin } catch { return undefined }
}

const DEFAULT_CODEX_BASE_URL = 'https://chatgpt.com/backend-api/codex'
const DEFAULT_COPILOT_API_BASE = 'https://api.individual.githubcopilot.com'
const resolvedCodexBaseUrl = (): string => process.env.CODEX_BASE_URL?.trim() || DEFAULT_CODEX_BASE_URL

export function isCodexSubscriptionBaseUrl(baseUrl: string | undefined): boolean {
  if (!baseUrl) return true
  const origin = originOfUrl(baseUrl)
  const codexOrigin = originOfUrl(resolvedCodexBaseUrl())
  return origin !== undefined && codexOrigin !== undefined && origin === codexOrigin
}

function isOpenAiOrigin(baseUrl: string): boolean {
  const origin = originOfUrl(baseUrl)
  const openAiOrigin = originOfUrl(getProviderConfig('openai').baseUrl ?? '')
  return origin !== undefined && openAiOrigin !== undefined && origin === openAiOrigin
}

const isZstdRequestRejection = (status: number, body: string): boolean =>
  status === 415 || (status === 400 && /invalid_json|not valid json|malformed json|invalid character|content-encoding|zstd|decompress/i.test(body))

function resolveEndpoint(baseUrl: string, suffixPattern: RegExp, relativePath: string): string {
  try {
    const url = new URL(baseUrl)
    if (suffixPattern.test(url.pathname)) {
      url.pathname = url.pathname.replace(/\/+$/, '')
      return url.toString()
    }
  } catch { /* Fall through to standard URL resolution. */ }
  return new URL(relativePath, withTrailingSlash(baseUrl)).toString()
}

function codexAssistantResponseItems(text: string, thinkingSignature: string | undefined, toolCalls: readonly ToolCall[]): Record<string, unknown>[] {
  const items: Record<string, unknown>[] = []
  const reasoning = responsesReasoningItem(thinkingSignature)
  if (reasoning) items.push(reasoning)
  if (text) items.push({ role: 'assistant', content: text })
  for (const call of toolCalls) {
    items.push({ type: 'function_call', call_id: call.id, name: call.function.name, arguments: JSON.stringify(call.function.arguments) })
  }
  return items
}

function openAiHttpError(provider: ProviderName, message: string, response: Response, ambientKeyHint?: string, model?: string): ProviderError {
  const retryMs = parseRetryAfterHeader(response.headers.get('retry-after-ms'))
  const retryAfterSeconds = retryMs === undefined ? parseRetryAfterHeader(response.headers.get('retry-after')) : retryMs / 1_000
  const contextLimit = model !== undefined && response.status === 400 ? reportedContextLimit(message) : undefined
  if (model !== undefined && contextLimit !== undefined) reportModelCapability(provider, model, { contextLimit })
  if (response.status === 401 && ambientKeyHint) message = `${message}\n${ambientKeyHint}`
  return new ProviderError(provider, message, undefined, { status: response.status, ...(retryAfterSeconds === undefined ? {} : { retryAfterSeconds }) })
}

function parseRetryAfterHeader(value: string | null, now = Date.now()): number | undefined {
  if (value === null) return undefined
  const s = value.trim()
  if (/^\d+(?:\.\d+)?$/.test(s)) { const n = Number(s); return Number.isFinite(n) ? n : undefined }
  const at = Date.parse(s)
  return Number.isFinite(at) ? Math.max(0, Math.ceil((at - now) / 1_000)) : undefined
}

// ── Client Factory ──────────────────────────────────────────────────────

export function createLlmClient(model: string, overrides: ProviderOverrides = {}, options: LlmClientFactoryOptions = {}): LlmClient {
  model = requireConfiguredModel(model)
  const pluginProvider = selectedPluginProvider(model, overrides, options.pluginRegistry)
  if (pluginProvider) {
    assertNotLocalOnly(`plugin provider ${pluginProvider.name} for ${model}`)
    const client = pluginProvider.factory.createClient({
      model: bareModel(model),
      options: {
        ...(options.apiKey === undefined ? {} : { apiKey: options.apiKey }),
        ...(options.baseUrl === undefined ? {} : { baseUrl: options.baseUrl }),
        ...(options.fetchImplementation === undefined ? {} : { fetchImplementation: options.fetchImplementation }),
        ...(options.promptCaching === undefined ? {} : { promptCaching: options.promptCaching }),
        ...(options.responsesApi === undefined ? {} : { responsesApi: options.responsesApi }),
      } satisfies PluginLlmProviderOptions,
      overrides,
      providerName: pluginProvider.name,
      requestedModel: model,
    })
    if (!isLlmClient(client)) throw new ConfigurationError('provider', `Plugin provider '${pluginProvider.name}' returned an invalid LlmClient`)
    return client
  }

  const routedOverrides = typeof overrides.base_url === 'string' || typeof overrides.custom_base_url === 'string' || !options.baseUrl
    ? overrides
    : { ...overrides, base_url: options.baseUrl }
  const providerName = resolveProvider(model, routedOverrides)
  const providerConfig = getProviderConfig(providerName)
  const configuredApiKey = typeof overrides.api_key === 'string' ? overrides.api_key : options.apiKey
  const configuredBaseUrl = typeof overrides.base_url === 'string'
    ? overrides.base_url
    : typeof overrides.custom_base_url === 'string' ? overrides.custom_base_url : options.baseUrl
  if (localOnlyActive() && !isLoopbackBaseUrl(configuredBaseUrl ?? providerConfig.baseUrl)) {
    throw localOnlyRefusal(`the model ${model} (provider ${providerName}), which is not served on this machine`)
  }
  const subscriptionAuth = subscriptionAuthApplies(providerConfig.baseUrl, configuredApiKey, configuredBaseUrl)
  const connectTimeoutMs = resolveConnectTimeoutMs(options.connectTimeoutMs, overrides.connect_timeout_ms)
  options = { ...options, connectTimeoutMs, fetchImplementation: withConnectTimeout(options.fetchImplementation ?? fetch, connectTimeoutMs) }
  const fetchOpt = options.fetchImplementation ? { fetchImplementation: options.fetchImplementation } : {}
  const keyOpt = configuredApiKey ? { apiKey: configuredApiKey } : {}
  const baseOpt = configuredBaseUrl ? { baseUrl: configuredBaseUrl } : {}

  if (providerConfig.transport === 'anthropic') {
    const useAnthropicOAuth = providerConfig.name === 'anthropic' && subscriptionAuth && (options.anthropicOAuthSession !== undefined || !options.isolatedAuth)
    const anthropicKey = configuredApiKey || (options.isolatedAuth ? '' : getApiKey(providerName, overrides, process.env, configuredBaseUrl))
    if (!anthropicKey && !useAnthropicOAuth) {
      throw new ConfigurationError((providerConfig as ProviderConfig).apiKeyEnv ?? `${providerName}_api_key`, ambientApiKeyWithheldHint(providerName, configuredBaseUrl) ?? `${providerName} API key not provided`)
    }
    let anthropicSession: AnthropicOAuthSession | undefined = options.anthropicOAuthSession
    return new AnthropicMessagesClient({
      ...(anthropicKey || options.isolatedAuth ? { apiKey: anthropicKey } : {}),
      ...baseOpt,
      ...fetchOpt,
      ...(options.promptCaching === undefined ? {} : { promptCaching: options.promptCaching }),
      providerName: providerConfig.name,
      ...(useAnthropicOAuth ? {
        resolveOAuthToken: async (signal?: AbortSignal) => {
          try {
            const mod = await import('../auth/anthropicOAuth.js')
            anthropicSession ??= new mod.AnthropicOAuthSession()
            const cred = await anthropicSession.credential(signal)
            return mod.isAnthropicOAuthToken(cred.access) ? cred.access : undefined
          } catch (error) {
            if (error instanceof ConfigurationError && !options.isolatedAuth) return undefined
            throw error
          }
        },
      } : {}),
    })
  }
  if (providerConfig.transport === 'claude-code') {
    return new ClaudeCodeClient(options.claudeEnvironment ? {
      environment: options.claudeEnvironment,
      isolatedAuth: true,
      ...(options.anthropicOAuthSession ? { subscriptionSession: options.anthropicOAuthSession } : {}),
    } : {})
  }
  if (providerConfig.transport !== 'openai') throw new ConfigurationError('provider', `${providerName} requires its dedicated adapter.`)

  if (providerName === 'openai-codex') {
    const effectiveCodexBaseUrl = resolvedCodexBaseUrl()
    const targetBaseUrl = configuredBaseUrl ?? effectiveCodexBaseUrl
    if (options.codexSession === undefined && !subscriptionAuthApplies(effectiveCodexBaseUrl, configuredApiKey, configuredBaseUrl)) {
      return new ResponsesApiClient({ ...options, providerName: isOpenAiOrigin(targetBaseUrl) ? 'openai' : 'custom', apiKey: configuredApiKey ?? '', baseUrl: targetBaseUrl })
    }
    const tOverride = overrides.codex_transport
    const codexTransport = tOverride === 'sse' || tOverride === 'websocket' || tOverride === 'websocket-cached' || tOverride === 'auto' ? tOverride : undefined
    if (tOverride !== undefined && codexTransport === undefined) {
      throw new ConfigurationError('codex_transport', `unknown Codex transport '${String(tOverride)}'; expected auto, sse, websocket, or websocket-cached`)
    }
    let codexSession: CodexSession | undefined = options.codexSession
    return new ResponsesApiClient({
      ...options,
      providerName,
      baseUrl: targetBaseUrl,
      resolveAuthHeaders: async (signal, req) => {
        const mod = await import('../auth/codexAuth.js')
        codexSession ??= new mod.CodexSession()
        return mod.codexAuthHeaders(await codexSession.credential(signal), req?.sessionId)
      },
      ...(codexTransport ? { codexTransport } : {}),
    })
  }
  if (providerName === 'github-copilot') {
    const baseFetch = options.fetchImplementation ?? fetch
    let copilotSession: CopilotSession | undefined = options.copilotSession
    const loadCopilot = async () => {
      const mod = await import('../auth/copilotAuth.js')
      copilotSession ??= new mod.CopilotSession()
      return { mod, session: copilotSession }
    }
    return new OpenAiCompatibleClient({
      ...options,
      providerName,
      baseUrl: configuredBaseUrl ?? providerConfig.baseUrl ?? DEFAULT_COPILOT_API_BASE,
      ...(configuredBaseUrl ? {} : {
        fetchImplementation: async (input, init) => {
          const { mod, session } = await loadCopilot()
          const cred = await session.credential()
          const url = new URL(String(input))
          return baseFetch(new URL(url.pathname.replace(/^\/+/, '/') + url.search, withTrailingSlash(mod.copilotApiBase(cred.access))).toString(), init)
        },
      }),
      resolveAuthHeaders: async (signal, req) => {
        const { mod, session } = await loadCopilot()
        const cred = await session.credential(signal)
        const lastRole = req?.messages.at(-1)?.role
        return {
          ...mod.copilotAuthHeaders(cred),
          ...mod.copilotRequestHeaders({
            hasImages: req?.messages.some(m => Array.isArray(m.content) && m.content.some(p => p.type === 'image_url')) ?? false,
            ...(lastRole ? { lastMessageRole: lastRole } : {}),
          }),
        }
      },
    })
  }
  if (providerName === 'azure') return new AzureOpenAiClient({ ...keyOpt, ...baseOpt, ...fetchOpt })
  if (providerName === 'radius') return new PiMessagesClient(bareModel(model), { ...keyOpt, baseUrl: configuredBaseUrl ?? providerConfig.baseUrl ?? DEFAULT_RADIUS_GATEWAY, providerName: 'radius', ...fetchOpt })
  if (providerName === 'amazon-bedrock') return new BedrockConverseClient({ ...keyOpt, ...baseOpt })

  const googleGenerativeRoot = googleGenerativeBaseUrl(configuredBaseUrl)
  if (googleGenerativeRoot !== undefined && providerName !== 'google-vertex') {
    return new GeminiClient({ apiKey: configuredApiKey || (options.isolatedAuth ? '' : getApiKey('gemini', overrides, process.env, googleGenerativeRoot)), baseUrl: googleGenerativeRoot, ...fetchOpt })
  }
  if (providerName === 'gemini') return new GeminiClient({ apiKey: configuredApiKey || (options.isolatedAuth ? '' : getApiKey(providerName, overrides, process.env, configuredBaseUrl)), ...baseOpt, ...fetchOpt })
  if (providerName === 'google-vertex') return new GoogleVertexClient({ ...keyOpt, ...baseOpt, ...fetchOpt })
  if (providerName === 'mistral') return new MistralClient({ apiKey: configuredApiKey || getApiKey(providerName, overrides, process.env, configuredBaseUrl), ...baseOpt, ...fetchOpt })
  if (providerName === 'cloudflare-workers-ai') return createCloudflareWorkersAiClient({ ...fetchOpt, overrides: configuredApiKey ? { apiKey: configuredApiKey } : {} })

  const multiApi = MULTI_API_PROVIDERS.has(providerName) ? routeMultiApiProvider(model, providerName, overrides, options, configuredApiKey, configuredBaseUrl) : undefined
  if (multiApi) return multiApi

  if (options.responsesApi !== undefined ? options.responsesApi === true : overrides.responses_api === true) {
    return new ResponsesApiClient({ ...options, providerName, ...keyOpt, ...baseOpt })
  }
  if (providerName === 'kimi-code' || providerName === 'openrouter' || providerName === 'xai') {
    let session: KimiCodingOAuthSession | OpenRouterOAuthSession | XaiOAuthSession | undefined =
      providerName === 'kimi-code' ? options.kimiOAuthSession
      : providerName === 'openrouter' ? options.openrouterOAuthSession
      : options.xaiOAuthSession
    return new OpenAiCompatibleClient({
      ...options,
      providerName,
      ...keyOpt,
      ...baseOpt,
      ...(subscriptionAuth ? {
        resolveAuthHeaders: async (signal?: AbortSignal) => {
          try {
            if (!session) {
              session = providerName === 'kimi-code' ? new (await import('../auth/kimiCodingOAuth.js')).KimiCodingOAuthSession()
                : providerName === 'openrouter' ? new (await import('../auth/openrouterOAuth.js')).OpenRouterOAuthSession()
                : new (await import('../auth/xaiOAuth.js')).XaiOAuthSession()
            }
            return { Authorization: `Bearer ${(await session.credential(signal)).access}` }
          } catch (error) { if (error instanceof ConfigurationError) return {}; throw error }
        },
      } : {}),
    })
  }
  if (providerName === 'ollama') {
    return new OllamaClient({ ...baseOpt, ...fetchOpt, ...(typeof overrides.top_k === 'number' ? { topK: overrides.top_k } : {}) })
  }
  return new OpenAiCompatibleClient({ ...options, providerName, ...keyOpt, ...baseOpt })
}

function googleGenerativeBaseUrl(configuredBaseUrl: string | undefined): string | undefined {
  if (configuredBaseUrl === undefined) return undefined
  try {
    return new URL(configuredBaseUrl).hostname === 'generativelanguage.googleapis.com' ? nativeGeminiBaseUrl(configuredBaseUrl) : undefined
  } catch { return undefined }
}

function subscriptionAuthApplies(providerBaseUrl: string | undefined, configuredApiKey: string | undefined, configuredBaseUrl: string | undefined): boolean {
  if (configuredApiKey) return false
  if (!configuredBaseUrl) return true
  if (!providerBaseUrl) return false
  const a = originOfUrl(configuredBaseUrl)
  const b = originOfUrl(providerBaseUrl)
  return a !== undefined && b !== undefined && a === b
}

const MULTI_API_PROVIDERS: ReadonlySet<ProviderName> = new Set(['cloudflare-ai-gateway', 'fireworks', 'opencode', 'opencode-go'])

function routeMultiApiProvider(
  model: string,
  providerName: ProviderName,
  overrides: ProviderOverrides,
  options: LlmClientFactoryOptions,
  configuredApiKey: string | undefined,
  configuredBaseUrl: string | undefined,
): LlmClient | undefined {
  const entry = wireCapability({ provider: providerName, model, ...(configuredBaseUrl ? { baseUrl: configuredBaseUrl } : {}) })
  if (!entry.api) return undefined
  const baseUrl = configuredBaseUrl ?? entry.apiBaseUrl ?? gatewayBaseUrl(providerName, entry.api)
  const resolvedApiKey = configuredApiKey || getApiKey(providerName, overrides, process.env, configuredBaseUrl)
  const shared = { ...(resolvedApiKey ? { apiKey: resolvedApiKey } : {}), ...(baseUrl ? { baseUrl } : {}), ...(options.fetchImplementation ? { fetchImplementation: options.fetchImplementation } : {}) }
  if (entry.api === 'anthropic-messages') {
    return new AnthropicMessagesClient({ ...shared, apiKey: resolvedApiKey, ...(options.promptCaching === undefined ? {} : { promptCaching: options.promptCaching }) })
  }
  if (entry.api === 'openai-responses') return new ResponsesApiClient({ ...options, providerName, ...shared })
  if (entry.api === 'google-generative-ai') {
    return new GeminiClient({ ...shared, apiKey: resolvedApiKey, ...(baseUrl ? { baseUrl: nativeGeminiBaseUrl(baseUrl) } : {}) })
  }
  return new OpenAiCompatibleClient({ ...options, providerName, ...shared })
}

function gatewayBaseUrl(providerName: ProviderName, api: WireApi): string | undefined {
  if (providerName === 'cloudflare-ai-gateway') {
    const seg = api === 'anthropic-messages' ? 'anthropic' : api === 'openai-responses' ? 'openai' : 'compat'
    const template = `https://gateway.ai.cloudflare.com/v1/{CLOUDFLARE_ACCOUNT_ID}/{CLOUDFLARE_GATEWAY_ID}/${seg}`
    const accountId = process.env.CLOUDFLARE_ACCOUNT_ID?.trim()
    const gatewayId = process.env.CLOUDFLARE_GATEWAY_ID?.trim()
    if (!accountId || !gatewayId) {
      throw new ConfigurationError('cloudflare_ai_gateway', `${providerName} requires CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_GATEWAY_ID (or an explicit base_url) — the gateway URL is account-scoped`)
    }
    return template.replaceAll('{CLOUDFLARE_ACCOUNT_ID}', accountId).replaceAll('{CLOUDFLARE_GATEWAY_ID}', gatewayId)
  }
  const base = getProviderConfig(providerName).baseUrl
  return !base ? undefined : api === 'anthropic-messages' ? base.replace(/\/v1\/?$/, '') : base
}

export function requireConfiguredModel(model: string | undefined): string {
  const configured = model?.trim() ?? ''
  if (!configured) throw new ConfigurationError('model', 'is not configured; select a provider model or pass an explicit model in runtime configuration')
  return configured
}

// ── Completion & Stream Helpers ─────────────────────────────────────────

export const DEFAULT_COMPLETION_DEADLINE_MS = 180_000

export class CompletionDeadlineError extends Error {
  constructor(readonly timeoutMs: number, options?: { readonly cause?: unknown }) {
    super(`LLM completion did not finish within ${timeoutMs}ms`, options)
    this.name = 'CompletionDeadlineError'
  }
}

export interface CompleteLlmOptions {
  readonly onText?: (text: string) => void
  readonly preferStream?: boolean
  readonly timeoutMs?: number
}

export async function completeLlm(client: LlmClient, request: CompletionRequest, signal?: AbortSignal, options: CompleteLlmOptions = {}): Promise<LlmCompletion> {
  const timeoutMs = options.timeoutMs ?? DEFAULT_COMPLETION_DEADLINE_MS
  signal?.throwIfAborted()
  const recordUsage = chargeModelCall()
  const deadline = Number.isFinite(timeoutMs) ? AbortSignal.timeout(timeoutMs) : undefined
  const parts = [signal, deadline].filter((p): p is AbortSignal => p !== undefined)
  const combined = parts.length === 0 ? new AbortController().signal : parts.length === 1 ? parts[0]! : AbortSignal.any(parts)
  let onCombinedAbort: (() => void) | undefined
  try {
    const work = !options.preferStream && (!options.onText || typeof client.stream !== 'function') && typeof client.complete === 'function'
      ? client.complete(request, combined)
      : collectLlmCompletion(client.stream(request, combined), options.onText && (text => { if (!combined.aborted) options.onText?.(text) }))
    const abortPromise = new Promise<never>((_resolve, reject) => {
      const listener = () => reject(combined.reason)
      onCombinedAbort = listener
      if (combined.aborted) { listener(); return }
      combined.addEventListener('abort', listener, { once: true })
    })
    const result = await Promise.race([work, abortPromise])
    recordUsage?.(result.usage)
    return result
  } catch (error) {
    if (deadline?.aborted && !signal?.aborted) throw new CompletionDeadlineError(timeoutMs, { cause: error })
    throw error
  } finally {
    try { recordUsage?.(undefined, false) }
    finally { if (onCombinedAbort) combined.removeEventListener('abort', onCombinedAbort) }
  }
}

export async function collectLlmCompletion(stream: AsyncIterable<LlmDelta>, onText?: (text: string) => void): Promise<LlmCompletion> {
  const content: string[] = []
  const thinking: string[] = []
  const toolCalls = new Map<string, ToolCall>()
  const occurrences = new Map<string, number>()
  let finishReason: string | undefined
  let thinkingSignature: string | undefined
  let usage: TokenUsage | undefined
  let declined: ModelDecline | undefined
  let answeredBy: string | undefined
  for await (const delta of stream) {
    if (delta.declined) {
      declined = delta.declined
      answeredBy = undefined
      content.length = 0; thinking.length = 0; thinkingSignature = undefined
      toolCalls.clear(); occurrences.clear()
    }
    if (delta.answeredBy) answeredBy = delta.answeredBy
    if (delta.content) { content.push(delta.content); onText?.(delta.content) }
    if (delta.thinking) thinking.push(delta.thinking)
    if (delta.thinkingSignature) thinkingSignature = delta.thinkingSignature
    if (delta.finishReason) finishReason = delta.finishReason
    if (delta.usage) usage = mergeTokenUsage(usage, delta.usage)
    for (const tc of delta.toolCalls ?? []) {
      const n = occurrences.get(tc.id) ?? 0
      occurrences.set(tc.id, n + 1)
      toolCalls.set(n === 0 ? tc.id : `${tc.id}#${n}`, tc)
    }
  }
  return {
    content: content.join(''),
    toolCalls: [...toolCalls.values()],
    ...(answeredBy === undefined ? {} : { answeredBy }),
    ...(declined === undefined ? {} : { declined }),
    ...(finishReason === undefined ? {} : { finishReason }),
    ...(thinking.length ? { thinking: thinking.join('') } : {}),
    ...(thinkingSignature === undefined ? {} : { thinkingSignature }),
    ...(usage === undefined ? {} : { usage }),
  }
}

export async function processLlmStream(stream: AsyncIterable<LlmDelta>, onText: (content: string, delta: LlmDelta) => Promise<void> | void): Promise<string> {
  const content: string[] = []
  for await (const delta of stream) {
    if (!delta.content) continue
    content.push(delta.content)
    await onText(delta.content, delta)
  }
  return content.join('')
}

export async function closeLlmClient(client: LlmClient): Promise<void> {
  if (typeof client.close === 'function') await client.close()
}

export async function withLlmClient<Result>(client: LlmClient, operation: (client: LlmClient) => Promise<Result> | Result): Promise<Result> {
  try { return await operation(client) } finally { await closeLlmClient(client) }
}

export function getLlmModelInfo(model: string, options: LlmModelInfoOptions = {}, overrides: ProviderOverrides = {}): LlmModelInfo {
  const provider = resolveProvider(model, overrides)
  return {
    provider,
    model,
    temperature: options.temperature ?? publishedSampling(model, 'thinking')?.temperature ?? DEFAULT_TEMPERATURE,
    maxTokens: options.maxTokens ?? (isOpenAiOutputTokenProvider(provider) ? DEFAULT_MAX_OUTPUT_TOKENS : 2_048),
    ...(options.contextLimit === undefined ? {} : { maxModelLen: options.contextLimit }),
    stream: options.stream ?? false,
  }
}

export function formatLlmMessages(messages: readonly ChatMessage[], systemPrompt?: string): ChatMessage[] {
  return systemPrompt ? [{ role: 'system', content: systemPrompt }, ...messages] : [...messages]
}

function selectedPluginProvider(
  model: string,
  overrides: ProviderOverrides,
  registry: PluginLlmProviderRegistry | undefined,
): { readonly factory: PluginLlmProviderFactory; readonly name: string } | undefined {
  if (!registry) return undefined
  const configured = typeof overrides.provider === 'string' ? overrides.provider : typeof overrides.provider_type === 'string' ? overrides.provider_type : undefined
  const slash = model.indexOf('/')
  const name = configured?.trim() || (slash > 0 ? model.slice(0, slash) : undefined)
  if (!name || isProviderName(name.toLowerCase())) return undefined
  const factory = registry.getProvider(name)
  if (!factory) return undefined
  if (!isPluginLlmProviderFactory(factory)) throw new ConfigurationError('provider', `Plugin provider '${name}' must expose createClient(request)`)
  return { factory, name }
}

const isLlmClient = (v: unknown): v is LlmClient => typeof v === 'object' && v !== null && typeof (v as { stream?: unknown }).stream === 'function'
const sha256Hex = (value: string): string => new Bun.CryptoHasher('sha256').update(value).digest('hex')

// ── Payload Translation & Tool Aliasing ─────────────────────────────────

function responsesToolDefinition(tool: ToolDefinition, supportsGrammar = false): Record<string, unknown> {
  const grammar = resolveGrammar(tool, supportsGrammar)
  return grammar
    ? { type: 'custom', name: tool.function.name, description: tool.function.description, format: { type: 'grammar', syntax: grammar.syntax, definition: grammar.definition } }
    : { type: 'function', name: tool.function.name, description: tool.function.description, parameters: tool.function.parameters, strict: false }
}

function responsesReasoningItem(signature: string | undefined): Record<string, unknown> | undefined {
  if (!signature) return undefined
  try { const item = asRecord(JSON.parse(signature) as unknown); return item.type === 'reasoning' ? item : undefined } catch { return undefined }
}

function messagesToResponsesInput(
  messages: readonly ChatMessage[],
  textOnly: boolean,
  grammarProperties: ReadonlyMap<string, string> = new Map(),
  deferredTools: ReadonlyMap<string, ToolDefinition> = new Map(),
  deferredMode?: 'additional-tools',
): Record<string, unknown>[] {
  const input: Record<string, unknown>[] = []
  const customCallIds = new Set<string>()
  const loadedToolNames = new Set<string>()
  // Screenshot images split out of function_call_output (text-only) go into ONE
  // user message after the tool-output run, before the next user/assistant item.
  let pendingImages: Record<string, unknown>[] = []
  const flushImages = (): void => { if (pendingImages.length) { input.push({ role: 'user', content: pendingImages }); pendingImages = [] } }
  for (const m of messages) {
    if (m.role !== 'tool') flushImages()
    if (m.role === 'assistant') {
      const reasoning = responsesReasoningItem(m.thinking_signature)
      if (reasoning) input.push(reasoning)
      const text = messageText(m)
      if (text) input.push({ role: 'assistant', content: text })
      for (const call of m.tool_calls ?? []) {
        const gp = grammarProperties.get(call.function.name)
        if (gp !== undefined) {
          customCallIds.add(call.id)
          input.push({ type: 'custom_tool_call', call_id: call.id, name: call.function.name, input: grammarToolInput(call.function.name, gp, call.function.arguments) })
        } else {
          input.push({ type: 'function_call', call_id: call.id, name: call.function.name, arguments: JSON.stringify(call.function.arguments) })
        }
      }
      continue
    }
    if (m.role === 'tool') {
      const shot = screenshotParts(m.content)
      input.push({ type: customCallIds.has(m.tool_call_id) ? 'custom_tool_call_output' : 'function_call_output', call_id: m.tool_call_id, output: shot ? shot.text : m.content })
      if (shot) pendingImages.push(...responsesContentParts(screenshotImageParts(m.tool_call_id, shot), textOnly))
      if (deferredMode !== undefined) {
        const names = (m.added_tool_names ?? []).filter(n => deferredTools.has(n) && !loadedToolNames.has(n))
        if (names.length) {
          for (const n of names) loadedToolNames.add(n)
          const tools = names.map(n => deferredTools.get(n)).filter((d): d is ToolDefinition => d !== undefined)
            .map(d => responsesToolDefinition(d, grammarProperties.has(d.function.name)))
          if (tools.length) input.push({ type: 'additional_tools', role: 'developer', tools })
        }
      }
      continue
    }
    input.push({ role: m.role, content: typeof m.content === 'string' ? m.content : responsesContentParts(m.content, textOnly) })
  }
  flushImages()
  return input
}

function responsesContentParts(content: readonly ContentPart[], textOnly: boolean): Record<string, unknown>[] {
  return content.map(p => {
    if (p.type === 'text') return { type: 'input_text', text: p.text }
    if (textOnly) return { type: 'input_text', text: TEXT_ONLY_IMAGE_NOTE }
    return { type: 'input_image', image_url: p.image_url.url, ...(p.image_url.detail ? { detail: p.image_url.detail } : {}) }
  })
}

function wireToolNames(
  original: CompletionRequest,
  completionsProvider?: ProviderName,
): { request: CompletionRequest; restore: (calls: readonly ToolCall[]) => readonly ToolCall[] } {
  const unchanged = { request: original, restore: (calls: readonly ToolCall[]) => calls }
  const kimi = completionsProvider === 'kimi' || completionsProvider === 'kimi-code' || completionsProvider === 'moonshotai' || completionsProvider === 'moonshotai-cn'
  if (completionsProvider !== undefined && !kimi) return unchanged
  const validName = kimi ? /^[a-zA-Z][a-zA-Z0-9_-]{0,63}$/ : /^[a-zA-Z0-9_-]{1,64}$/
  const names = new Set(original.tools?.map(t => t.function.name) ?? [])
  for (const m of original.messages) {
    if (m.role === 'assistant') for (const c of m.tool_calls ?? []) names.add(c.function.name)
    if (m.role === 'tool') {
      if (m.name !== undefined) names.add(m.name)
      for (const n of m.added_tool_names ?? []) names.add(n)
    }
  }
  const aliases = new Map<string, string>()
  const reverse = new Map<string, string>()
  for (const name of [...names].sort()) {
    if (validName.test(name)) continue
    let alias = 'xerxes_' + sha256Hex(name).slice(0, 48)
    while (names.has(alias) || reverse.has(alias)) alias = 'xerxes_' + sha256Hex(alias + name).slice(0, 48)
    aliases.set(name, alias)
    reverse.set(alias, name)
  }
  if (!aliases.size) return unchanged
  const wireName = (n: string) => aliases.get(n) ?? n
  return {
    request: {
      ...original,
      ...(original.tools ? { tools: original.tools.map(t => ({ ...t, function: { ...t.function, name: wireName(t.function.name) } })) } : {}),
      messages: original.messages.map(m => m.role === 'assistant' && m.tool_calls
        ? { ...m, tool_calls: m.tool_calls.map(c => ({ ...c, function: { ...c.function, name: wireName(c.function.name) } })) }
        : m.role === 'tool' ? { ...m, ...(m.name !== undefined ? { name: wireName(m.name) } : {}), ...(m.added_tool_names ? { added_tool_names: m.added_tool_names.map(wireName) } : {}) } : m),
    },
    restore: calls => calls.map(c => ({ ...c, function: { ...c.function, name: reverse.get(c.function.name) ?? c.function.name } })),
  }
}

export const CODEX_INSTRUCTIONS = 'You are a helpful assistant.'

function responsesPayload(request: CompletionRequest, providerName: ProviderName, stream: boolean, baseUrl: string): Record<string, unknown> {
  const systemPrompt = request.messages.filter(m => m.role === 'system').map(messageText).filter(Boolean).join('\n\n')
  const grammarSupport = supportsOpenAiGrammarTools(providerName, request.model)
  const grammarProperties = createGrammarToolInputProperties(request.tools, grammarSupport)
  const deferredMode = responsesDeferredToolsMode(providerName, request.model)
  const deferredSplit = splitDeferredTools(request.tools, request.messages, deferredMode !== undefined)
  const model = providerModel(request.model, providerName)
  const textOnly = reportedImageInput(baseUrl, model) === false
  const payload: Record<string, unknown> = {
    model,
    input: messagesToResponsesInput(request.messages.filter(m => m.role !== 'system'), textOnly, grammarProperties, deferredSplit.deferred, deferredMode),
    stream,
    store: providerName !== 'openai-codex',
    ...(systemPrompt ? { instructions: systemPrompt } : {}),
  }
  addResponsesSampling(payload, request, providerName)
  if (request.serviceTier !== undefined) payload.service_tier = request.serviceTier
  if (request.tools?.length) {
    const wireTools = deferredMode === undefined ? request.tools : deferredSplit.immediate
    if (wireTools.length) payload.tools = wireTools.map(t => responsesToolDefinition(t, grammarSupport))
    if (request.toolChoice) payload.tool_choice = request.toolChoice === 'any' ? 'required' : request.toolChoice
  }
  const cacheKey = promptCacheKey(request, providerName)
  if (cacheKey) payload.prompt_cache_key = cacheKey
  if (providerName === 'openai-codex') {
    payload.instructions = CODEX_INSTRUCTIONS
    if (systemPrompt) payload.input = [{ role: 'developer', content: systemPrompt }, ...(payload.input as unknown[])]
    delete payload.max_output_tokens
    delete payload.temperature
    delete payload.top_p
    payload.store = false
  }
  applyReasoningReplay(payload, request, providerName)
  assertOutputTokenLimit(request, payload.max_output_tokens)
  return payload
}

/**
 * With store:false the server keeps no reasoning items, so a replayed item resolves only through
 * its encrypted_content. Ask for it whenever reasoning can happen (Codex models reason even with
 * no effort set), and drop a replayed reasoning item that lacks it, since the API would reject
 * the whole request. With store:true, stored items replay by id and only graded effort asks.
 */
function applyReasoningReplay(payload: Record<string, unknown>, request: CompletionRequest, providerName: ProviderName): void {
  const effort = request.thinking?.effort?.trim().toLowerCase()
  const off = effort === 'off' || effort === 'none'
  const stateless = payload.store === false
  const canReason = wireCapability({ provider: providerName, model: request.model }).reasoning?.supported !== false
  if (!off && (isGradedEffort(effort) || (stateless && canReason))) payload.include = ['reasoning.encrypted_content']
  if (stateless && Array.isArray(payload.input)) {
    payload.input = (payload.input as unknown[]).filter(item => {
      const r = asRecord(item)
      return r.type !== 'reasoning' || (typeof r.encrypted_content === 'string' && r.encrypted_content !== '')
    })
  }
}

function providerCacheKey(sessionId: string): string {
  const s = sessionId.trim()
  return s.length <= 64 ? s : sha256Hex(s)
}

function promptCacheKey(request: CompletionRequest, providerName: ProviderName): string | undefined {
  if (providerName !== 'openai' && providerName !== 'openai-codex') return undefined
  if (request.sessionId) return providerCacheKey(request.sessionId)
  const stable = request.systemSegments?.length ? request.systemSegments.map(s => s.text).join('\n') : request.messages.find(m => m.role === 'system')?.content
  const text = typeof stable === 'string' ? stable : (stable ?? []).map(p => p.type === 'text' ? p.text : '').join('')
  return text.trim() ? `xerxes-${sha256Hex(`${providerName}\0${providerModel(request.model, providerName)}\0${text}`).slice(0, 32)}` : undefined
}

export function withCacheBreakpoints(messages: readonly Record<string, unknown>[]): Record<string, unknown>[] {
  const mark = (msg: Record<string, unknown>): Record<string, unknown> => {
    const c = msg.content
    const parts = typeof c === 'string' ? (c ? [{ type: 'text', text: c }] : []) : Array.isArray(c) ? c.map(p => ({ ...(p as Record<string, unknown>) })) : []
    const last = parts.findLastIndex(p => p.type === 'text')
    if (last < 0) return msg
    parts[last] = { ...parts[last], cache_control: { type: 'ephemeral' } }
    return { ...msg, content: parts }
  }
  const sys = messages.findIndex(m => m.role === 'system')
  const fin = messages.length - 1
  return messages.map((m, i) => i === sys || i === fin ? mark(m) : m)
}

function openAiMessagesForProvider(messages: readonly ChatMessage[], providerName: ProviderName, grammarProperties: ReadonlyMap<string, string> = new Map()): OpenAiChatMessage[] {
  const converted = messagesToOpenAi(messages, grammarProperties)
  return providerName !== 'deepseek' ? converted : converted.map(m => m.role === 'assistant' && m.tool_calls?.length ? { ...m, reasoning_content: m.reasoning_content ?? '' } : m)
}

function withKimiDeferredToolMessages(
  converted: readonly OpenAiChatMessage[],
  messages: readonly ChatMessage[],
  deferred: ReadonlyMap<string, ToolDefinition>,
  grammarSupport: boolean,
): Record<string, unknown>[] {
  const output: Record<string, unknown>[] = []
  const loaded = new Set<string>()
  let pending: Record<string, unknown>[] = []
  // Announced after the whole run of results, so parallel calls keep their results together.
  const announce = (): void => { if (pending.length) output.push({ role: 'system', tools: pending }); pending = [] }
  for (const [i, m] of messages.entries()) {
    if (m.role !== 'tool') announce()
    const wire = converted[i]
    if (wire !== undefined) output.push(wire as unknown as Record<string, unknown>)
    if (m.role !== 'tool') continue
    for (const n of m.added_tool_names ?? []) {
      const tool = loaded.has(n) ? undefined : deferred.get(n)
      if (!tool) continue
      loaded.add(n)
      pending.push(completionsToolDefinition(tool, grammarSupport))
    }
  }
  announce()
  return output
}

function completionsToolDefinition(tool: ToolDefinition, supportsGrammar: boolean): Record<string, unknown> {
  const grammar = resolveGrammar(tool, supportsGrammar)
  return grammar
    ? { type: 'custom', custom: { name: tool.function.name, description: tool.function.description, format: { type: 'grammar', grammar: { syntax: grammar.syntax, definition: grammar.definition } } } }
    : { type: 'function', function: { name: tool.function.name, description: tool.function.description, parameters: tool.function.parameters } }
}

export const TEXT_ONLY_IMAGE_NOTE = '[Image not sent: this model\'s server reports text-only input, so you cannot see it. Tell the user that, and suggest an image-capable model. For screen control, computer_use mode="ax" with app returns control labels as text.]'

/** A text-only server would drop or reject pixels, so say plainly that they were not sent. */
function withoutImages(messages: readonly object[]): object[] {
  return messages.map(m => {
    const content = (m as { readonly content?: unknown }).content
    if (!Array.isArray(content) || !content.some(p => asRecord(p).type === 'image_url')) return m
    return { ...m, content: content.map((p: unknown) => asRecord(p).type === 'image_url' ? { type: 'text', text: TEXT_ONLY_IMAGE_NOTE } : p) }
  })
}

function openAiCompatiblePayload(request: CompletionRequest, providerName: ProviderName, stream: boolean, baseUrl: string): Record<string, unknown> {
  const grammarSupport = supportsOpenAiGrammarTools(providerName, request.model)
  const grammarProperties = createGrammarToolInputProperties(request.tools, grammarSupport)
  const kimiDeferred = completionsDeferredToolsMode(providerName, request.model, baseUrl) === 'kimi'
  const deferredSplit = splitDeferredTools(request.tools, request.messages, kimiDeferred)
  const baseMessages = openAiMessagesForProvider(request.messages, providerName, grammarProperties)
  const model = providerModel(request.model, providerName)
  const wireMessages = splitScreenshotToolMessages<object>(kimiDeferred ? withKimiDeferredToolMessages(baseMessages, request.messages, deferredSplit.deferred, grammarSupport) : baseMessages)
  const payload: Record<string, unknown> = {
    model,
    messages: reportedImageInput(baseUrl, model) === false ? withoutImages(wireMessages) : wireMessages,
    stream,
  }
  if (providerName === 'openrouter' && wireCapability({ provider: providerName, model: request.model }).cost?.cacheWrite !== undefined) {
    payload.messages = withCacheBreakpoints(payload.messages as Record<string, unknown>[])
  }
  if (providerName === 'openai' && request.sessionId) payload.prompt_cache_key = providerCacheKey(request.sessionId)
  addSampling(payload, request, providerName, baseUrl)
  if (request.tools?.length) {
    const wireTools = kimiDeferred ? deferredSplit.immediate : request.tools
    if (wireTools.length) payload.tools = wireTools.map(t => completionsToolDefinition(t, grammarSupport))
    if (providerName === 'zhipu') payload.tool_stream = true
    if (request.toolChoice) payload.tool_choice = request.toolChoice === 'any' ? 'required' : request.toolChoice
  }
  if (stream && providerName !== 'minimax') payload.stream_options = { include_usage: true }
  assertOutputTokenLimit(request, payload.max_completion_tokens ?? payload.max_tokens)
  return payload
}

// ── Sampling & Reasoning Effort ─────────────────────────────────────────

const EFFORT_LADDER = ['minimal', 'low', 'medium', 'high', 'xhigh', 'max'] as const
const STRICT_OPENAI_NO_THINKING_BUDGET = new Set<ProviderName>(['openai', 'openai-codex', 'xai', 'groq', 'cerebras', 'together', 'mistral', 'openrouter'])
const OPENAI_COMPATIBLE_RESERVED_BODY_FIELDS = new Set([
  'model', 'messages', 'stream', 'stream_options', 'temperature', 'max_tokens', 'max_completion_tokens', 'store',
  'prompt_cache_key', 'prompt_cache_retention', 'top_p', 'frequency_penalty', 'presence_penalty', 'stop', 'tools',
  'tool_choice', 'reasoning_effort', 'reasoning', 'thinking', 'thinking_budget', 'enable_thinking', 'tool_stream',
])

function fitReasoningEffort(effort: string, supported: readonly string[] | undefined): string | undefined {
  if (!supported?.length || supported.includes(effort)) return effort
  const rank = EFFORT_LADDER.indexOf(effort as (typeof EFFORT_LADDER)[number])
  if (rank < 0) return undefined
  for (let i = rank - 1; i >= 0; i -= 1) if (supported.includes(EFFORT_LADDER[i]!)) return EFFORT_LADDER[i]
  for (let i = rank + 1; i < EFFORT_LADDER.length; i += 1) if (supported.includes(EFFORT_LADDER[i]!)) return EFFORT_LADDER[i]
  return undefined
}

const isOpenAiReasoningChatModel = (provider: ProviderName, model: string): boolean =>
  provider === 'openai' && /^(?:o[134](?:$|-)|gpt-5(?:$|-))/.test(model.trim().toLowerCase().replace(/^openai\//, ''))

const supportsTemperature = (provider: ProviderName, model: string, temperature: number): boolean =>
  provider === 'kimi-code' ? temperature === 1 : wireCapability({ provider, model }).temperature !== false

function addResponsesSampling(payload: Record<string, unknown>, request: CompletionRequest, providerName: ProviderName): void {
  if (request.temperature !== undefined && supportsTemperature(providerName, request.model, request.temperature)) payload.temperature = request.temperature
  if (isOpenAiOutputTokenProvider(providerName)) {
    const modelLimit = wireCapability({ provider: providerName, model: request.model }).maxOutputTokens
    const maxTokens = resolveMaxOutputTokens(request.maxTokens, modelLimit)
    if (maxTokens !== -1) {
      const wireLimit = Math.max(16, maxTokens)
      if (resolveMaxOutputTokens(wireLimit, modelLimit) !== wireLimit) {
        throw new ValidationError('max_tokens', 'model output ceiling is below the Responses minimum of 16', request.maxTokens)
      }
      payload.max_output_tokens = wireLimit
    }
  } else if (request.maxTokens !== undefined) payload.max_output_tokens = Math.max(16, request.maxTokens)
  if (request.topP !== undefined) payload.top_p = request.topP
  const effort = request.thinking?.effort
  const reasoning = wireCapability({ provider: providerName, model: request.model }).reasoning
  if (reasoning?.supported === false) return
  const enabled = request.thinking !== undefined && effort !== 'off' && effort !== 'none'
  if (enabled && effort && isGradedEffort(effort) && effort !== 'none') {
    const valid = fitReasoningEffort(effort, reasoning?.efforts)
    if (valid) payload.reasoning = { effort: valid }
  } else if (!enabled && request.thinking !== undefined && reasoning?.canDisable !== false && reasoning?.offEffort) {
    payload.reasoning = { effort: reasoning.offEffort }
  }
}

const strictLocalRoutes = new Set<string>()
const localRoute = (baseUrl: string, request: CompletionRequest): string => `${baseUrl}\n${request.model}`
const sendsLocalSampling = (baseUrl: string, request: CompletionRequest): boolean =>
  !publishedSamplingProfile(request.model) && isLocalSamplingEndpoint(baseUrl) && !strictLocalRoutes.has(localRoute(baseUrl, request))
  && (request.topK !== undefined || request.minP !== undefined || request.repetitionPenalty !== undefined)

function addSampling(payload: Record<string, unknown>, request: CompletionRequest, providerName: ProviderName, baseUrl: string): void {
  if (request.temperature !== undefined && supportsTemperature(providerName, request.model, request.temperature)) payload.temperature = request.temperature
  const tokenKey = isOpenAiReasoningChatModel(providerName, request.model) ? 'max_completion_tokens' : 'max_tokens'
  if (isOpenAiOutputTokenProvider(providerName)) {
    const maxTokens = resolveMaxOutputTokens(request.maxTokens, wireCapability({ provider: providerName, model: request.model }).maxOutputTokens)
    if (maxTokens !== -1) payload[tokenKey] = maxTokens
  } else if (request.maxTokens !== undefined) payload[tokenKey] = request.maxTokens
  if (request.topP !== undefined) payload.top_p = request.topP
  if (request.frequencyPenalty !== undefined) payload.frequency_penalty = request.frequencyPenalty
  if (request.presencePenalty !== undefined) payload.presence_penalty = request.presencePenalty
  if (request.stop?.length) payload.stop = request.stop

  const effort = request.thinking?.effort
  const reasoning = wireCapability({ provider: providerName, model: request.model }).reasoning
  const rawEffort = isGradedEffort(effort) && effort !== 'none' ? effort : undefined
  const fittedEffort = rawEffort ? fitReasoningEffort(rawEffort, reasoning?.efforts) : undefined
  const enabled = request.thinking !== undefined && effort !== 'off' && effort !== 'none'
  const canDisable = reasoning?.canDisable !== false
  const acceptsEffort = reasoning === undefined || reasoning.efforts.length > 0

  if (reasoning?.supported !== false) {
    if (providerName === 'zhipu') {
      payload.thinking = enabled || !canDisable ? { type: 'enabled', clear_thinking: false } : { type: 'disabled' }
      if (acceptsEffort && fittedEffort) payload.reasoning_effort = fittedEffort
    } else if (providerName === 'deepseek') {
      if (enabled) payload.thinking = { type: 'enabled' }
      else if (canDisable) payload.thinking = { type: 'disabled' }
      if (enabled && acceptsEffort && fittedEffort) payload.reasoning_effort = fittedEffort
    } else if (providerName === 'openrouter') {
      if (enabled && fittedEffort) payload.reasoning = { effort: fittedEffort }
      else if (!enabled && canDisable && reasoning?.offEffort) payload.reasoning = { effort: reasoning.offEffort }
    } else if (providerName === 'qwen') {
      payload.enable_thinking = enabled || !canDisable
      if (acceptsEffort && fittedEffort) payload.reasoning_effort = fittedEffort
    } else if (fittedEffort && acceptsEffort) {
      payload.reasoning_effort = fittedEffort
    } else if (!enabled && request.thinking !== undefined && reasoning?.offEffort) {
      payload.reasoning_effort = reasoning.offEffort
    }
    if (request.thinking?.budgetTokens !== undefined && enabled && !STRICT_OPENAI_NO_THINKING_BUDGET.has(providerName)) {
      payload.thinking_budget = request.thinking.budgetTokens
    }
  }
  if (request.extraBody) {
    for (const [k, v] of Object.entries(request.extraBody)) if (!OPENAI_COMPATIBLE_RESERVED_BODY_FIELDS.has(k)) payload[k] = v
  }
  const published = publishedSamplingProfile(request.model)
  if (published && request.thinking !== undefined && !enabled && canDisable && payload.thinking === undefined && payload.enable_thinking === undefined && !wireDisablesThinking(payload)) {
    const kwargs = payload.chat_template_kwargs
    payload.chat_template_kwargs = { ...(typeof kwargs === 'object' && kwargs !== null && !Array.isArray(kwargs) ? kwargs as Record<string, unknown> : {}), enable_thinking: false }
  }
  if (published) { addPublishedSampling(payload, request, providerName, published); return }
  // Not part of OpenAI's API, so a hosted endpoint may refuse them. Local engines read all three.
  if (providerName !== 'openrouter' && !sendsLocalSampling(baseUrl, request)) return
  if (request.topK !== undefined) payload.top_k = request.topK
  if (request.minP !== undefined) payload.min_p = request.minP
  if (request.repetitionPenalty !== undefined) payload.repetition_penalty = request.repetitionPenalty
}

function addPublishedSampling(payload: Record<string, unknown>, request: CompletionRequest, providerName: ProviderName, profile: PublishedSampling): void {
  const values = wireDisablesThinking(payload) ? profile.instruct : profile.thinking
  if (request.temperature === undefined && payload.temperature === undefined && supportsTemperature(providerName, request.model, values.temperature)) payload.temperature = values.temperature
  payload.top_p ??= values.topP
  payload.top_k ??= request.topK ?? values.topK
  payload.min_p ??= request.minP ?? values.minP
  payload.presence_penalty ??= values.presencePenalty
  const rep = request.repetitionPenalty ?? values.repetitionPenalty
  payload.repetition_penalty ??= rep
  payload.repeat_penalty ??= rep
}

function wireDisablesThinking(payload: Readonly<Record<string, unknown>>): boolean {
  if (payload.enable_thinking === false) return true
  const kwargs = payload.chat_template_kwargs
  if (typeof kwargs === 'object' && kwargs !== null && (kwargs as Record<string, unknown>).enable_thinking === false) return true
  const thinking = payload.thinking
  return typeof thinking === 'object' && thinking !== null && (thinking as Record<string, unknown>).type === 'disabled'
}

// ── Response Parsing & SSE Streaming ────────────────────────────────────

const withTrailingSlash = (v: string): string => v.endsWith('/') ? v : `${v}/`
const arrayAt = (v: Record<string, unknown>, k: string): unknown[] => Array.isArray(v[k]) ? v[k] as unknown[] : []
const stringAt = (v: Record<string, unknown> | undefined, k: string): string | undefined => typeof v?.[k] === 'string' ? v[k] as string : undefined
const numberAt = (v: Record<string, unknown>, k: string): number | undefined => finiteNumber(v[k])
const firstChoice = (chunk: Record<string, unknown>): Record<string, unknown> | undefined => {
  const choices = arrayAt(chunk, 'choices')
  return choices.length ? asRecord(choices[0]) : undefined
}

function throwIfStreamError(chunk: Record<string, unknown>, providerName: string): void {
  const error = chunk.error
  if (error === undefined) return
  if (typeof error === 'string') throw new ProviderError(providerName, `stream returned API error: ${error}`)
  const r = asRecord(error)
  const label = typeof r.code === 'string' || typeof r.code === 'number' ? ` (${String(r.code)})` : ''
  throw new ProviderError(providerName, `stream returned API error${label}: ${stringAt(r, 'message') || 'unknown error'}`)
}

function mergeToolDeltas(target: Map<number, PendingToolCall>, values: unknown[]): void {
  let lastIndex: number | undefined
  for (const value of values) {
    const delta = asRecord(value) as OpenAiToolCallDelta
    let index = typeof delta.index === 'number' ? delta.index : lastIndex ?? (target.size ? Math.max(...target.keys()) : 0)
    if (typeof delta.index !== 'number') {
      const cand = target.get(index)
      const id = typeof delta.id === 'string' && delta.id ? delta.id : undefined
      const name = typeof delta.function?.name === 'string' && delta.function.name ? delta.function.name : undefined
      if (cand !== undefined && (cand.id !== undefined || cand.name !== '') && ((id !== undefined && id !== cand.id) || (name !== undefined && name !== cand.name))) {
        index = Math.max(...target.keys()) + 1
      }
    }
    const existing: PendingToolCall = target.get(index) ?? { id: undefined, name: '', arguments: '' }
    const customDelta = asRecord(delta.custom)
    const isCustom = Object.keys(customDelta).length > 0 && delta.function === undefined
    const fnDelta = delta.function
    target.set(index, {
      id: typeof delta.id === 'string' && delta.id ? delta.id : existing.id,
      name: isCustom ? (typeof customDelta.name === 'string' ? customDelta.name : existing.name) : (typeof fnDelta?.name === 'string' ? fnDelta.name : existing.name),
      arguments: `${existing.arguments}${typeof fnDelta?.arguments === 'string' ? fnDelta.arguments : ''}`,
      ...(isCustom || existing.customInput !== undefined ? { customInput: `${existing.customInput ?? ''}${typeof customDelta.input === 'string' ? customDelta.input : ''}` } : {}),
    })
    lastIndex = index
  }
}

function completedToolCalls(values: Map<number, PendingToolCall>, grammarProperties: ReadonlyMap<string, string> = new Map()): ToolCall[] {
  return [...values.entries()].sort(([a], [b]) => a - b).map(([, v]) => {
    if (!v.name) throw new ProviderError('openai-compatible', 'provider returned a tool call without a function name')
    const parse = v.customInput !== undefined
      ? { arguments: { [grammarProperties.get(v.name) ?? 'input']: v.customInput } satisfies JsonObject }
      : finalToolArguments(v.arguments)
    const args = parse.arguments
    return { id: v.id ?? deterministicToolCallId(v.name, args), type: 'function' as const, function: { name: v.name, arguments: args }, ...argumentsErrorField(parse) }
  })
}

const VALID_FINISH_REASONS = new Set(['stop', 'end', 'length', 'function_call', 'tool_calls'])

function validatedOpenAiFinishReason(reason: string | undefined, providerName: ProviderName): string | undefined {
  if (reason === undefined || VALID_FINISH_REASONS.has(reason)) return reason
  if (reason === 'eos') return 'stop'
  if (reason === 'model_context_window_exceeded') return 'length'
  if (reason === 'insufficient_system_resource' || reason === 'network_error') {
    throw new ProviderError(providerName, `provider finish_reason: ${reason}; the server is temporarily unable to finish the reply`, undefined, { status: 503 })
  }
  throw new ProviderError(providerName, `provider finish_reason: ${reason}`)
}

function openAiUsage(value: Record<string, unknown>): TokenUsage | undefined {
  const inputDetails = asRecord(value.prompt_tokens_details)
  const readFields = [numberAt(inputDetails, 'cached_tokens'), numberAt(value, 'prompt_cache_hit_tokens'), numberAt(value, 'cached_tokens')].filter((n): n is number => n !== undefined)
  const cacheReadTokens = readFields.length ? Math.max(...readFields) : undefined
  const cacheCreationTokens = numberAt(inputDetails, 'cache_write_tokens')
  const cacheMissTokens = numberAt(value, 'prompt_cache_miss_tokens')
  const inputTokens = numberAt(value, 'prompt_tokens') ?? (cacheReadTokens === undefined && cacheMissTokens === undefined ? undefined : (cacheReadTokens ?? 0) + (cacheMissTokens ?? 0))
  const outputTokens = numberAt(value, 'completion_tokens')
  if (inputTokens === undefined && outputTokens === undefined) return undefined
  const reasoningTokens = numberAt(asRecord(value.completion_tokens_details), 'reasoning_tokens')
  return {
    inputTokens: Math.max(0, (inputTokens ?? 0) - (cacheReadTokens ?? 0) - (cacheCreationTokens ?? 0)),
    outputTokens: outputTokens ?? 0,
    ...(cacheReadTokens === undefined ? {} : { cacheReadTokens }),
    ...(cacheCreationTokens === undefined ? {} : { cacheCreationTokens }),
    ...(reasoningTokens === undefined ? {} : { reasoningTokens }),
  }
}

function openAiMessageContent(value: unknown): string {
  if (typeof value === 'string') return value
  if (!Array.isArray(value)) return ''
  return value.map(part => { const r = asRecord(part); return stringAt(r, 'text') ?? stringAt(r, 'content') ?? '' }).join('')
}

function parseResponsesCompletion(response: Record<string, unknown>): LlmCompletion {
  const status = stringAt(response, 'status')
  if (status === 'failed' || status === 'error') {
    const err = asRecord(response.error)
    const label = typeof err.code === 'string' || typeof err.code === 'number' ? ` (${String(err.code)})` : ''
    throw new ProviderError('responses', `stream returned API error${label}: ${stringAt(err, 'message') ?? stringAt(response, 'message') ?? 'unknown error'}`)
  }
  const content: string[] = []
  const thinking: string[] = []
  const toolCalls: ToolCall[] = []
  let thinkingSignature: string | undefined
  for (const [index, rawItem] of arrayAt(response, 'output').entries()) {
    const item = asRecord(rawItem)
    const type = stringAt(item, 'type')
    if (type === 'message') {
      for (const rawPart of arrayAt(item, 'content')) {
        const part = asRecord(rawPart)
        const pt = stringAt(part, 'type')
        const text = stringAt(part, 'text')
        if (pt === 'output_text' && text) content.push(text)
        else if (pt === 'reasoning' && text) thinking.push(text)
      }
    } else if (type === 'reasoning') {
      const summary = arrayAt(item, 'summary').map(p => stringAt(asRecord(p), 'text') ?? '').join('')
      if (summary) thinking.push(summary)
      thinkingSignature = JSON.stringify(item)
    } else if (type === 'function_call' || type === 'tool_call') {
      const name = stringAt(item, 'name')
      if (!name) throw new ProviderError('responses', `function call ${index} is missing a name`)
      const parse = finalToolArguments(item.arguments)
      const args = parse.arguments
      const id = stringAt(item, 'call_id') || stringAt(item, 'id') || deterministicToolCallId(name, args)
      toolCalls.push({ id, type: 'function', function: { name, arguments: args }, ...argumentsErrorField(parse) })
    }
  }
  const usage = responsesUsage(asRecord(response.usage))
  const serviceTier = stringAt(response, 'service_tier') || undefined
  const st = status || undefined
  const incompleteReason = stringAt(asRecord(response.incomplete_details), 'reason')
  const finishReason = st === 'incomplete'
    ? (incompleteReason === 'max_output_tokens' ? 'length' : incompleteReason ?? 'incomplete')
    : toolCalls.length ? 'tool_calls' : st === 'completed' ? 'stop' : st
  return {
    content: content.join(''),
    toolCalls,
    ...(finishReason === undefined ? {} : { finishReason }),
    ...(thinking.length ? { thinking: thinking.join('') } : {}),
    ...(thinkingSignature ? { thinkingSignature } : {}),
    ...(usage === undefined ? {} : { usage: serviceTier === undefined ? usage : { ...usage, serviceTier } }),
  }
}

function responsesUsage(value: Record<string, unknown>): TokenUsage | undefined {
  const inputTokens = numberAt(value, 'input_tokens')
  const outputTokens = numberAt(value, 'output_tokens')
  if (inputTokens === undefined && outputTokens === undefined) return undefined
  const inDetails = asRecord(value.input_tokens_details)
  const outDetails = asRecord(value.output_tokens_details)
  const cacheReadTokens = numberAt(value, 'cache_read_tokens') ?? numberAt(inDetails, 'cached_tokens')
  const cacheCreationTokens = numberAt(value, 'cache_creation_tokens') ?? numberAt(inDetails, 'cache_write_tokens') ?? numberAt(outDetails, 'cache_creation_tokens')
  const reasoningTokens = numberAt(outDetails, 'reasoning_tokens')
  return {
    inputTokens: Math.max(0, (inputTokens ?? 0) - (cacheReadTokens ?? 0) - (cacheCreationTokens ?? 0)),
    outputTokens: outputTokens ?? 0,
    ...(cacheReadTokens === undefined ? {} : { cacheReadTokens }),
    ...(cacheCreationTokens === undefined ? {} : { cacheCreationTokens }),
    ...(reasoningTokens === undefined ? {} : { reasoningTokens }),
  }
}

const maxDefined = (a: number | undefined, b: number | undefined): number | undefined => a === undefined ? b : b === undefined ? a : Math.max(a, b)

function mergeTokenUsage(current: TokenUsage | undefined, next: TokenUsage): TokenUsage {
  if (!current) return next
  const cacheCreationTokens = maxDefined(current.cacheCreationTokens, next.cacheCreationTokens)
  const cacheReadTokens = maxDefined(current.cacheReadTokens, next.cacheReadTokens)
  const reasoningTokens = maxDefined(current.reasoningTokens, next.reasoningTokens)
  const total = (u: TokenUsage) => u.inputTokens + (u.cacheReadTokens ?? 0) + (u.cacheCreationTokens ?? 0)
  return {
    inputTokens: Math.max(0, Math.max(total(current), total(next)) - (cacheReadTokens ?? 0) - (cacheCreationTokens ?? 0)),
    outputTokens: Math.max(current.outputTokens, next.outputTokens),
    ...(cacheCreationTokens === undefined ? {} : { cacheCreationTokens }),
    ...(cacheReadTokens === undefined ? {} : { cacheReadTokens }),
    ...(reasoningTokens === undefined ? {} : { reasoningTokens }),
  }
}

function parseJsonObject(data: string, providerName: string): Record<string, unknown> {
  try { return asRecord(JSON.parse(data) as unknown) }
  catch (error) { throw new StreamFrameError(providerName, `invalid SSE JSON: ${data.slice(0, 200)}`, error) }
}

async function* sseData(body: ReadableStream<Uint8Array>, signal?: AbortSignal, provider?: ProviderName): AsyncGenerator<string> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  const parser = new SSEParser()
  let receivedBytes = false
  const abort = () => { void reader.cancel(signal?.reason).catch(() => undefined) }
  signal?.addEventListener('abort', abort, { once: true })
  try {
    signal?.throwIfAborted()
    for (;;) {
      const { done, value } = await reader.read()
      signal?.throwIfAborted()
      if (done) break
      if (value.byteLength) receivedBytes = true
      parser.feed(decoder.decode(value, { stream: true }))
      for (const event of parser.drain()) yield event.data
    }
    // A proxy can close a successful response before sending even the first
    // byte. Distinguish that from a real non-SSE body (e.g. an HTML login page).
    if (provider && !receivedBytes) throw new StreamTruncatedError(provider, 'stream ended before any response bytes')
    parser.feed(decoder.decode())
    parser.feed('\n\n')
    for (const event of parser.drain()) yield event.data
  } finally {
    signal?.removeEventListener('abort', abort)
    try { await reader.cancel() } catch { /* Cleanup must not mask stream failure. */ }
    reader.releaseLock()
  }
}

export const internalSseData = sseData
