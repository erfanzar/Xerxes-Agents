// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { screenshotParts } from '../context/screenshotSuperseder.js'
import { ConfigurationError, ProviderError, StreamFrameError, StreamTruncatedError } from '../core/errors.js'
import { asRecord, finiteNumber, optionalString } from '../core/parse.js'
import { screenshotImageParts } from '../streaming/messages.js'
import { deterministicToolCallId } from '../streaming/toolCallIds.js'
import { messageText, type ChatMessage, type MessageContent } from '../types/messages.js'
import type { JsonObject, ToolCall } from '../types/toolCalls.js'
import { internalSseData, type CompletionRequest, type FetchImplementation, type LlmClient, type LlmCompletion, type LlmDelta, type TokenUsage } from './client.js'
import { credentialFingerprint } from './credentialFingerprint.js'
import { assertOutputTokenLimit } from './outputTokenLimit.js'
import { isGradedEffort } from './reasoningLevels.js'
import { argumentsErrorField, finalToolArguments } from './streamingJson.js'

const PROVIDER_LABEL = 'azure-openai'
const AZURE_HOST_SUFFIXES = ['.openai.azure.com', '.cognitiveservices.azure.com', '.ai.azure.com']

export type AzureEnv = Readonly<Record<string, string | undefined>>
export interface AzureOpenAiOptions {
  readonly apiKey?: string
  readonly resourceName?: string
  readonly baseUrl?: string
  readonly apiVersion?: string
  readonly deploymentName?: string
  readonly deploymentNameMap?: Readonly<Record<string, string>>
  readonly fetchImplementation?: FetchImplementation
}

const rec = (value: unknown): Record<string, unknown> => asRecord(value) ?? {}
const arrAt = (obj: Record<string, unknown>, key: string): readonly unknown[] => Array.isArray(obj[key]) ? obj[key] : []
const strAt = (obj: Record<string, unknown>, key: string): string | undefined => typeof obj[key] === 'string' && obj[key] ? obj[key] : undefined
const bareModelId = (model: string): string => { const t = model.trim(), i = t.lastIndexOf('/'); return i >= 0 ? t.slice(i + 1) : t }

export function resolveAzureBaseUrl(options: AzureOpenAiOptions, env: AzureEnv): string {
  const configured = optionalString(options.baseUrl) ?? optionalString(env.AZURE_OPENAI_BASE_URL)
  if (configured) {
    let url: URL
    try { url = new URL(configured) } catch { throw new ConfigurationError('base_url', `Azure OpenAI base URL is not a valid URL: ${configured}`) }
    if (url.protocol !== 'https:' && url.protocol !== 'http:') throw new ConfigurationError('base_url', `Azure OpenAI base URL must use http(s): ${configured}`)
    if (AZURE_HOST_SUFFIXES.some(s => url.hostname.toLowerCase().endsWith(s))) { url.pathname = '/openai/v1'; url.search = ''; url.hash = '' }
    return url.toString().replace(/\/+$/, '')
  }
  const resource = optionalString(options.resourceName) ?? optionalString(env.AZURE_OPENAI_RESOURCE_NAME)
  if (!resource) throw new ConfigurationError('base_url', 'Azure OpenAI requires options.baseUrl, AZURE_OPENAI_BASE_URL, or a resource name (options.resourceName / AZURE_OPENAI_RESOURCE_NAME)')
  return `https://${resource}.openai.azure.com/openai/v1`
}

export function resolveAzureDeployment(model: string, options: AzureOpenAiOptions, env: AzureEnv): string {
  const explicit = optionalString(options.deploymentName)
  if (explicit) return explicit
  const rawMap = optionalString(env.AZURE_OPENAI_DEPLOYMENT_NAME_MAP)
  if (rawMap) {
    const ids = new Set([model.trim(), bareModelId(model)].filter(Boolean))
    for (const entry of rawMap.split(',')) {
      const sep = entry.indexOf('=')
      if (sep <= 0) continue
      const k = entry.slice(0, sep).trim(), dep = entry.slice(sep + 1).trim()
      if (k && dep && ids.has(k)) return dep
    }
  }
  const staticMapped = options.deploymentNameMap?.[bareModelId(model)] ?? options.deploymentNameMap?.[model.trim()]
  return optionalString(staticMapped) ?? bareModelId(model)
}

function azureMessageContent(content: MessageContent): unknown {
  if (typeof content === 'string') return content
  return content.map(p => p.type === 'text'
    ? { type: 'input_text', text: p.text }
    : { type: 'input_image', image_url: p.image_url.url, ...(p.image_url.detail ? { detail: p.image_url.detail } : {}) })
}

function messagesToResponsesInput(messages: readonly ChatMessage[]): Record<string, unknown>[] {
  const input: Record<string, unknown>[] = []
  // Screenshot images split out of the text-only function_call_output go into ONE
  // user item after the tool-output run, before the next user/assistant item.
  let pendingImages: Record<string, unknown>[] = []
  const flushImages = (): void => { if (pendingImages.length) { input.push({ role: 'user', content: pendingImages }); pendingImages = [] } }
  for (const m of messages) {
    if (m.role !== 'tool') flushImages()
    if (m.role === 'assistant') {
      if (m.thinking_signature) {
        try { const item = rec(JSON.parse(m.thinking_signature)); if (item.type === 'reasoning') input.push(item) } catch { /* ignore */ }
      }
      const text = messageText(m)
      if (text) input.push({ role: 'assistant', content: text })
      for (const c of m.tool_calls ?? []) input.push({ type: 'function_call', call_id: c.id, name: c.function.name, arguments: JSON.stringify(c.function.arguments) })
      continue
    }
    if (m.role === 'tool') {
      const shot = screenshotParts(m.content)
      input.push({ type: 'function_call_output', call_id: m.tool_call_id, output: shot ? shot.text : m.content })
      if (shot) pendingImages.push(...azureMessageContent(screenshotImageParts(m.tool_call_id, shot)) as Record<string, unknown>[])
      continue
    }
    input.push({ role: m.role, content: azureMessageContent(m.content) })
  }
  flushImages()
  return input
}

function azureResponsesPayload(request: CompletionRequest, deployment: string, stream: boolean): Record<string, unknown> {
  const instructions = request.messages.filter(m => m.role === 'system').map(messageText).filter(Boolean).join('\n\n')
  const payload: Record<string, unknown> = {
    model: deployment,
    input: messagesToResponsesInput(request.messages.filter(m => m.role !== 'system')),
    stream,
    store: false,
    ...(instructions ? { instructions } : {}),
  }
  if (request.temperature !== undefined && !/^(?:o[134](?:$|-)|gpt-5(?:$|-))/i.test(deployment)) payload.temperature = request.temperature
  if (request.maxTokens !== undefined) payload.max_output_tokens = Math.max(16, request.maxTokens)
  if (request.topP !== undefined) payload.top_p = request.topP
  const effort = request.thinking?.effort
  if (isGradedEffort(effort) && effort !== 'none') { payload.reasoning = { effort }; payload.include = ['reasoning.encrypted_content'] }
  if (request.tools?.length) {
    payload.tools = request.tools.map(t => ({ type: 'function', name: t.function.name, description: t.function.description, parameters: t.function.parameters }))
    if (request.toolChoice) payload.tool_choice = request.toolChoice === 'any' ? 'required' : request.toolChoice
  }
  if (request.sessionId) {
    const norm = request.sessionId.trim()
    payload.prompt_cache_key = norm.length <= 64 ? norm : createHash('sha256').update(norm).digest('hex')
  }
  assertOutputTokenLimit(request, payload.max_output_tokens)
  return payload
}

export class AzureOpenAiClient implements LlmClient {
  private readonly apiKey: string
  private readonly baseUrl: string
  private readonly apiVersion: string
  private readonly fetchImplementation: FetchImplementation

  constructor(private readonly options: AzureOpenAiOptions = {}, private readonly env: AzureEnv = process.env) {
    this.apiKey = optionalString(options.apiKey) ?? optionalString(env.AZURE_OPENAI_API_KEY) ?? ''
    if (!this.apiKey) throw new ConfigurationError('api_key', 'Azure OpenAI requires an API key (options.apiKey or AZURE_OPENAI_API_KEY)')
    this.baseUrl = resolveAzureBaseUrl(options, env)
    this.apiVersion = optionalString(options.apiVersion) ?? optionalString(env.AZURE_OPENAI_API_VERSION) ?? 'v1'
    this.fetchImplementation = options.fetchImplementation ?? fetch
  }

  async authFingerprint(): Promise<string | undefined> {
    return this.apiKey ? credentialFingerprint({ 'api-key': this.apiKey }) : undefined
  }

  private async post(request: CompletionRequest, stream: boolean, signal?: AbortSignal): Promise<Response> {
    const url = new URL(`${this.baseUrl}/responses`)
    url.searchParams.set('api-version', this.apiVersion)
    const response = await this.fetchImplementation(url.toString(), {
      method: 'POST',
      headers: { Accept: stream ? 'text/event-stream' : 'application/json', 'Content-Type': 'application/json', 'api-key': this.apiKey },
      body: JSON.stringify(azureResponsesPayload(request, resolveAzureDeployment(request.model, this.options, this.env), stream)),
      ...(signal ? { signal } : {}),
    })
    if (!response.ok) {
      const body = await response.text()
      const ms = parseRetryAfterHeader(response.headers.get('retry-after-ms'))
      const retryAfterSeconds = ms === undefined ? parseRetryAfterHeader(response.headers.get('retry-after')) : ms / 1_000
      throw new ProviderError(PROVIDER_LABEL, `${stream ? 'stream' : 'completion'} request failed (${response.status}): ${body.slice(0, 4_096)}`, undefined, {
        status: response.status,
        ...(retryAfterSeconds === undefined ? {} : { retryAfterSeconds }),
      })
    }
    return response
  }

  async complete(request: CompletionRequest, signal?: AbortSignal): Promise<LlmCompletion> {
    return parseAzureCompletion(parseAzureJson(await (await this.post(request, false, signal)).text()))
  }

  async *stream(request: CompletionRequest, signal?: AbortSignal): AsyncGenerator<LlmDelta> {
    const response = await this.post(request, true, signal)
    if (!response.body) throw new StreamTruncatedError(PROVIDER_LABEL, 'Azure OpenAI stream returned no response body')
    const { ResponsesEventTranslator } = await import('../streaming/responsesApi.js')
    const translator = new ResponsesEventTranslator()
    for await (const data of internalSseData(response.body, signal)) {
      if (data === '[DONE]') break
      for (const delta of translator.translate(parseAzureJson(data))) yield delta
    }
    translator.finish()
  }
}

function parseRetryAfterHeader(value: string | null, now = Date.now()): number | undefined {
  if (value === null) return undefined
  const norm = value.trim()
  if (/^\d+(?:\.\d+)?$/.test(norm)) return finiteNumber(Number(norm))
  const retryAt = Date.parse(norm)
  return Number.isFinite(retryAt) ? Math.max(0, Math.ceil((retryAt - now) / 1_000)) : undefined
}

function parseAzureJson(data: string): Record<string, unknown> {
  try { return rec(JSON.parse(data)) } catch (error) { throw new StreamFrameError(PROVIDER_LABEL, `invalid SSE JSON: ${data.slice(0, 200)}`, error) }
}

function parseAzureCompletion(response: Record<string, unknown>): LlmCompletion {
  const status = strAt(response, 'status')
  if (status === 'failed' || status === 'error') {
    const err = rec(response.error), code = err.code
    const label = typeof code === 'string' || typeof code === 'number' ? ` (${String(code)})` : ''
    throw new ProviderError(PROVIDER_LABEL, `Azure OpenAI returned API error${label}: ${strAt(err, 'message') ?? strAt(response, 'message') ?? 'unknown error'}`)
  }
  const content: string[] = [], thinking: string[] = [], toolCalls: ToolCall[] = []
  let thinkingSignature: string | undefined
  for (const [index, rawItem] of arrAt(response, 'output').entries()) {
    const item = rec(rawItem), type = strAt(item, 'type')
    if (type === 'message') {
      for (const rawPart of arrAt(item, 'content')) {
        const p = rec(rawPart), pt = strAt(p, 'type'), text = strAt(p, 'text')
        if (text && pt === 'output_text') content.push(text)
        else if (text && pt === 'reasoning') thinking.push(text)
      }
      continue
    }
    if (type === 'reasoning') {
      const summary = arrAt(item, 'summary').map(p => strAt(rec(p), 'text') ?? '').join('')
      if (summary) thinking.push(summary)
      thinkingSignature = JSON.stringify(item)
      continue
    }
    if (type !== 'function_call' && type !== 'tool_call') continue
    const name = strAt(item, 'name')
    if (!name) throw new ProviderError(PROVIDER_LABEL, `function call ${index} is missing a name`)
    const parse = finalToolArguments(item.arguments)
    const args = parse.arguments
    toolCalls.push({ id: strAt(item, 'call_id') || strAt(item, 'id') || deterministicToolCallId(name, args), type: 'function', function: { name, arguments: args }, ...argumentsErrorField(parse) })
  }
  const usage = azureUsage(rec(response.usage)), serviceTier = strAt(response, 'service_tier')
  const incompleteReason = strAt(rec(response.incomplete_details), 'reason')
  const finishReason = status === 'incomplete'
    ? (incompleteReason === 'max_output_tokens' ? 'length' : incompleteReason ?? 'incomplete')
    : toolCalls.length ? 'tool_calls' : status === 'completed' ? 'stop' : status
  return {
    content: content.join(''),
    toolCalls,
    ...(finishReason === undefined ? {} : { finishReason }),
    ...(thinking.length ? { thinking: thinking.join('') } : {}),
    ...(thinkingSignature ? { thinkingSignature } : {}),
    ...(usage === undefined ? {} : { usage: serviceTier === undefined ? usage : { ...usage, serviceTier } }),
  }
}

function azureUsage(v: Record<string, unknown>): TokenUsage | undefined {
  const input = finiteNumber(v.input_tokens), output = finiteNumber(v.output_tokens)
  if (input === undefined && output === undefined) return undefined
  const inD = rec(v.input_tokens_details), outD = rec(v.output_tokens_details)
  const cacheReadTokens = finiteNumber(v.cache_read_tokens) ?? finiteNumber(inD.cached_tokens)
  const cacheCreationTokens = finiteNumber(v.cache_creation_tokens) ?? finiteNumber(inD.cache_write_tokens) ?? finiteNumber(outD.cache_creation_tokens)
  const reasoningTokens = finiteNumber(outD.reasoning_tokens)
  return {
    inputTokens: Math.max(0, (input ?? 0) - (cacheReadTokens ?? 0) - (cacheCreationTokens ?? 0)),
    outputTokens: output ?? 0,
    ...(cacheReadTokens === undefined ? {} : { cacheReadTokens }),
    ...(cacheCreationTokens === undefined ? {} : { cacheCreationTokens }),
    ...(reasoningTokens === undefined ? {} : { reasoningTokens }),
  }
}
