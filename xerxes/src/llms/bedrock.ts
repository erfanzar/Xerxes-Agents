// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { BedrockRuntimeClient as BedrockRuntimeClientType, ConverseStreamCommand as ConverseStreamCommandType } from '@aws-sdk/client-bedrock-runtime'
import { screenshotParts } from '../context/screenshotSuperseder.js'
import { ProviderError, StreamTruncatedError } from '../core/errors.js'
import { asRecord, errorMessage, finiteNumber, optionalString } from '../core/parse.js'
import { deterministicToolCallId } from '../streaming/toolCallIds.js'
import { messageText, type ContentPart, type MessageContent } from '../types/messages.js'
import type { ToolCall, ToolDefinition } from '../types/toolCalls.js'
import { collectLlmCompletion, type CompletionRequest, type LlmClient, type LlmCompletion, type LlmDelta, type ThinkingRequest, type TokenUsage } from './client.js'
import { wireCapability, type LiveModelCapability } from './modelsDev.js'
import { assertOutputTokenLimit } from './outputTokenLimit.js'
import { argumentsErrorField, finalToolArguments } from './streamingJson.js'

const PROVIDER_LABEL = 'amazon-bedrock'
const EMPTY_TEXT_PLACEHOLDER = '<empty>'
const REDACTED_THINKING_PLACEHOLDER = '[Reasoning redacted]'
const MIN_ANSWER_TOKENS = 1024
const BEDROCK_DATA_RETENTION_DOCS_URL = 'https://docs.aws.amazon.com/bedrock/latest/userguide/data-retention.html'
const BEDROCK_ERROR_PREFIXES: Readonly<Record<string, string>> = {
  InternalServerException: 'Internal server error', ModelStreamErrorException: 'Model stream error',
  ValidationException: 'Validation error', ThrottlingException: 'Throttling error', ServiceUnavailableException: 'Service unavailable',
}
const STREAM_EXCEPTION_KEYS = ['internalServerException', 'modelStreamErrorException', 'validationException', 'throttlingException', 'serviceUnavailableException'] as const
const IMAGE_FORMATS: Readonly<Record<string, 'jpeg' | 'png' | 'gif' | 'webp'>> = { 'image/jpeg': 'jpeg', 'image/jpg': 'jpeg', 'image/png': 'png', 'image/gif': 'gif', 'image/webp': 'webp' }

interface LoadedBedrockSdk {
  readonly BedrockRuntimeClient: typeof BedrockRuntimeClientType
  readonly ConverseStreamCommand: typeof ConverseStreamCommandType
  readonly BedrockRuntimeServiceException: abstract new (...args: never[]) => Error
  readonly NodeHttpHandler: new () => unknown
}
let loadedBedrockSdkPromise: Promise<LoadedBedrockSdk> | undefined
let loadedBedrockExceptionCtor: (abstract new (...args: never[]) => Error) | undefined

const loadBedrockSdk = (): Promise<LoadedBedrockSdk> => (loadedBedrockSdkPromise ??= Promise.all([
  import('@aws-sdk/client-bedrock-runtime'),
  import('@smithy/node-http-handler'),
]).then(([b, h]) => {
  loadedBedrockExceptionCtor = b.BedrockRuntimeServiceException as unknown as abstract new (...args: never[]) => Error
  return { BedrockRuntimeClient: b.BedrockRuntimeClient, ConverseStreamCommand: b.ConverseStreamCommand, BedrockRuntimeServiceException: loadedBedrockExceptionCtor, NodeHttpHandler: h.NodeHttpHandler as unknown as new () => unknown }
}))

export type BedrockEnv = Readonly<Record<string, string | undefined>>
export interface BedrockClientOptions { readonly apiKey?: string; readonly baseUrl?: string; readonly env?: BedrockEnv; readonly createClient?: BedrockClientFactory }
export type BedrockClientFactory = (config: BedrockResolvedConfig) => BedrockConverseTransport
export interface BedrockConverseTransport { send(input: BedrockConverseInput, signal?: AbortSignal): Promise<{ readonly stream: AsyncIterable<unknown> }> }
export type BedrockConverseInput = Record<string, unknown>
export type BedrockContentBlock = Record<string, unknown>
export interface BedrockMessage { readonly content: readonly BedrockContentBlock[]; readonly role: 'assistant' | 'user' }
export interface BedrockResolvedConfig {
  readonly authSchemePreference?: readonly string[]
  readonly credentials?: { readonly accessKeyId: string; readonly secretAccessKey: string; readonly sessionToken?: string }
  readonly endpoint?: string; readonly profile?: string; readonly region?: string
  readonly requestHandler?: 'http1' | 'http2'; readonly token?: { readonly token: string }
}
export interface BedrockToolConfig {
  readonly toolChoice?: Record<string, unknown>
  readonly tools: readonly { readonly toolSpec: { readonly description?: string; readonly inputSchema: { readonly json: Record<string, unknown> }; readonly name: string } }[]
}
interface ResolvedBedrockModel { readonly adaptiveThinking: boolean; readonly capabilities: LiveModelCapability | undefined; readonly isClaude: boolean; readonly modelId: string; readonly supportsCaching: boolean }
interface BedrockPendingToolCall { readonly id: string; readonly name: string; partialJson: string }

const sanitizeSurrogates = (text: string): string => text.replace(/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g, '')
const envValue = (env: BedrockEnv, name: string): string | undefined => optionalString(env[name])
const strAt = (r: Record<string, unknown> | undefined, k: string): string | undefined => typeof r?.[k] === 'string' ? r[k] : undefined
const numAt = (r: Record<string, unknown> | undefined, k: string): number | undefined => finiteNumber(r?.[k])
const defaultThinkingBudget = (e: string | undefined): number => e === 'minimal' ? 1024 : e === 'low' ? 2048 : e === 'medium' ? 8192 : 16384
const cachePointBlock = (env: BedrockEnv): BedrockContentBlock => ({ cachePoint: { type: 'default', ...(envValue(env, 'PI_CACHE_RETENTION') === 'long' ? { ttl: '1h' } : {}) } })
const configuredRegion = (env: BedrockEnv): string | undefined => envValue(env, 'AWS_REGION') ?? envValue(env, 'AWS_DEFAULT_REGION')

export function normalizeBedrockToolCallId(id: string): string {
  const s = id.replaceAll(/[^a-zA-Z0-9_-]/g, '_')
  return s.length > 64 ? s.slice(0, 64) : s
}

export function resolveBedrockModel(request: CompletionRequest, env: BedrockEnv): ResolvedBedrockModel {
  const configured = request.model.trim(), slash = configured.startsWith('arn:') ? -1 : configured.indexOf('/')
  const modelId = slash >= 0 ? configured.slice(slash + 1) : configured
  const capabilities = wireCapability({ provider: 'amazon-bedrock', model: configured }), r = capabilities.reasoning, lower = modelId.toLowerCase()
  return {
    adaptiveThinking: Boolean(r && r.efforts.length > 0 && !r.budget), capabilities,
    isClaude: lower.includes('anthropic.claude') || lower.includes('anthropic/claude'), modelId,
    supportsCaching: capabilities.cost?.cacheRead !== undefined || envValue(env, 'AWS_BEDROCK_FORCE_CACHE') === '1',
  }
}

function standardEndpointRegion(baseUrl: string | undefined): string | undefined {
  if (!baseUrl) return undefined
  try { return /^bedrock-runtime(?:-fips)?\.([a-z0-9-]+)\.amazonaws\.com(?:\.cn)?$/.exec(new URL(baseUrl).hostname.toLowerCase())?.[1] } catch { return undefined }
}

export const resolveBedrockEndpoint = (baseUrl: string | undefined, region: string | undefined, hasAmbientProfile: boolean): string | undefined =>
  !standardEndpointRegion(baseUrl) || (!region && !hasAmbientProfile) ? baseUrl : undefined

export function resolveBedrockConfig(options: { readonly baseUrl: string | undefined; readonly bearerToken: string | undefined; readonly env: BedrockEnv; readonly modelId: string }): BedrockResolvedConfig {
  const { baseUrl, bearerToken, env, modelId } = options
  const profile = envValue(env, 'AWS_PROFILE'), region = configuredRegion(env), endpointRegion = standardEndpointRegion(baseUrl)
  const useExplicitEndpoint = resolveBedrockEndpoint(baseUrl, region, Boolean(profile)) !== undefined
  const arnMatch = /^arn:aws(?:-[a-z0-9-]+)?:bedrock:([a-z0-9-]+):/.exec(modelId)?.[1]
  const resolvedRegion = arnMatch ?? region ?? (endpointRegion && useExplicitEndpoint ? endpointRegion : undefined) ?? (!profile ? 'us-east-1' : undefined)
  const skipAuth = envValue(env, 'AWS_BEDROCK_SKIP_AUTH') === '1'
  let credentials: BedrockResolvedConfig['credentials']
  if (skipAuth) credentials = { accessKeyId: 'dummy-access-key', secretAccessKey: 'dummy-secret-key' }
  else if (!bearerToken && !profile) {
    const accessKeyId = envValue(env, 'AWS_ACCESS_KEY_ID'), secretAccessKey = envValue(env, 'AWS_SECRET_ACCESS_KEY'), sessionToken = envValue(env, 'AWS_SESSION_TOKEN')
    if (accessKeyId && secretAccessKey) credentials = { accessKeyId, secretAccessKey, ...(sessionToken ? { sessionToken } : {}) }
  }
  const useBearer = bearerToken !== undefined && !skipAuth
  return {
    ...(useBearer ? { authSchemePreference: ['httpBearerAuth'] as const } : {}),
    ...(credentials ? { credentials } : {}),
    ...(useExplicitEndpoint && baseUrl ? { endpoint: baseUrl } : {}),
    ...(profile ? { profile } : {}),
    ...(resolvedRegion ? { region: resolvedRegion } : {}),
    requestHandler: envValue(env, 'AWS_BEDROCK_FORCE_HTTP2') === '1' ? 'http2' : 'http1',
    ...(useBearer ? { token: { token: bearerToken } } : {}),
  }
}

function createProductionClient(config: BedrockResolvedConfig): BedrockConverseTransport {
  let clientPromise: Promise<{ readonly client: BedrockRuntimeClientType; readonly ConverseStreamCommand: typeof ConverseStreamCommandType }> | undefined
  type CommandInput = ConstructorParameters<typeof ConverseStreamCommandType>[0]
  return {
    async send(input, signal) {
      const { client, ConverseStreamCommand } = await (clientPromise ??= loadBedrockSdk().then(sdk => ({
        client: new sdk.BedrockRuntimeClient({
          ...(config.authSchemePreference ? { authSchemePreference: [...config.authSchemePreference] } : {}),
          ...(config.credentials ? { credentials: { ...config.credentials } } : {}),
          ...(config.endpoint ? { endpoint: config.endpoint } : {}),
          ...(config.profile ? { profile: config.profile } : {}),
          ...(config.region ? { region: config.region } : {}),
          ...(config.token ? { token: { ...config.token } } : {}),
          ...(config.requestHandler === 'http1' ? { requestHandler: new sdk.NodeHttpHandler() as never } : {}),
        }),
        ConverseStreamCommand: sdk.ConverseStreamCommand,
      })))
      const response = await client.send(new ConverseStreamCommand(input as unknown as CommandInput), ...(signal ? [{ abortSignal: signal }] as const : []))
      return { stream: response.stream ?? (async function* () {})() }
    },
  }
}

function imageBlock(part: Extract<ContentPart, { type: 'image_url' }>): BedrockContentBlock {
  const m = /^data:([^;,]+);base64,([A-Za-z0-9+/=\r\n]+)$/.exec(part.image_url.url)
  if (!m?.[1] || !m[2]) throw new ProviderError(PROVIDER_LABEL, 'Bedrock requires base64 data URLs for images')
  const format = IMAGE_FORMATS[m[1]]
  if (!format) throw new ProviderError(PROVIDER_LABEL, `unsupported image type: ${m[1]}`)
  return { image: { format, source: { bytes: Uint8Array.from(atob(m[2].replaceAll(/\s/g, '')), c => c.charCodeAt(0)) } } }
}

const optionalTextBlock = (text: string): BedrockContentBlock | undefined => { const s = sanitizeSurrogates(text); return s.trim().length ? { text: s } : undefined }

/**
 * A screenshot tool result becomes its summary text plus Converse image blocks (raw bytes, as for
 * user images above); unsupported image types are noted in the summary, never sent as base64 text.
 * Every other result is the plain text block, unchanged.
 */
function toolResultContent(content: string): BedrockContentBlock[] {
  const shot = screenshotParts(content)
  if (!shot) return [optionalTextBlock(content) ?? { text: EMPTY_TEXT_PLACEHOLDER }]
  const images: BedrockContentBlock[] = [], skipped: string[] = []
  for (const img of shot.images) {
    const format = IMAGE_FORMATS[img.mediaType]
    if (format) images.push({ image: { format, source: { bytes: Uint8Array.from(atob(img.data), c => c.charCodeAt(0)) } } })
    else skipped.push(img.mediaType)
  }
  const note = skipped.length ? `\n(${skipped.length} screenshot image(s) omitted: unsupported type ${[...new Set(skipped)].join(', ')})` : ''
  const suffix = images.length ? '\n(screenshot attached below as an image)' : ''
  return [optionalTextBlock(`${shot.text}${suffix}${note}`) ?? { text: EMPTY_TEXT_PLACEHOLDER }, ...images]
}

function sanitizeBedrockDocument(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(sanitizeBedrockDocument)
  if (value !== null && typeof value === 'object') {
    return Object.fromEntries(Object.entries(value as Record<string, unknown>).filter(([k]) => k.length > 0).map(([k, v]) => [k, sanitizeBedrockDocument(v)]))
  }
  return value
}

function userContentBlocks(content: MessageContent): BedrockContentBlock[] {
  if (typeof content === 'string') return [optionalTextBlock(content) ?? { text: EMPTY_TEXT_PLACEHOLDER }]
  const blocks: BedrockContentBlock[] = []
  for (const p of content) {
    if (p.type === 'text') { const b = optionalTextBlock(p.text); if (b) blocks.push(b) }
    else blocks.push(imageBlock(p))
  }
  return blocks.length ? blocks : [{ text: EMPTY_TEXT_PLACEHOLDER }]
}

const thinkingBudgetFor = (t: ThinkingRequest): number => {
  const e = t.effort === 'xhigh' || t.effort === 'max' ? 'high' : t.effort
  return t.budgetTokens ?? (e !== undefined ? defaultThinkingBudget(e) : defaultThinkingBudget('high'))
}

export function buildBedrockThinkingFields(options: {
  readonly adaptiveThinking: boolean; readonly budgetTokens?: number; readonly capabilities: LiveModelCapability | undefined; readonly govCloud: boolean; readonly thinking: ThinkingRequest
}): Record<string, unknown> | undefined {
  const { adaptiveThinking, budgetTokens, capabilities, govCloud, thinking } = options
  if (!capabilities?.reasoning?.supported) return undefined
  const display = govCloud ? undefined : 'summarized'
  if (adaptiveThinking) {
    const effort = thinking.effort && capabilities.reasoning.efforts.includes(thinking.effort) ? thinking.effort : undefined
    return { thinking: { type: 'adaptive', ...(display !== undefined ? { display } : {}) }, ...(effort ? { output_config: { effort } } : {}) }
  }
  return {
    thinking: { type: 'enabled', budget_tokens: budgetTokens ?? thinkingBudgetFor(thinking), ...(display !== undefined ? { display } : {}) },
    anthropic_beta: ['interleaved-thinking-2025-05-14'],
  }
}

export function buildBedrockMessages(request: CompletionRequest, model: ResolvedBedrockModel, env: BedrockEnv): BedrockMessage[] {
  const messages: BedrockMessage[] = [], idMap = new Map<string, string>()
  for (let i = 0; i < request.messages.length; i++) {
    const m = request.messages[i]
    if (!m || m.role === 'system') continue
    if (m.role === 'user') { messages.push({ role: 'user', content: userContentBlocks(m.content) }); continue }
    if (m.role === 'assistant') {
      const content: BedrockContentBlock[] = [], tb = optionalTextBlock(messageText(m))
      if (tb) content.push(tb)
      for (const c of m.tool_calls ?? []) {
        const toolUseId = normalizeBedrockToolCallId(c.id)
        idMap.set(c.id, toolUseId)
        content.push({ toolUse: { toolUseId, name: c.function.name, input: sanitizeBedrockDocument(c.function.arguments) as Record<string, unknown> } })
      }
      if (model.isClaude && m.thinking_blocks?.length) {
        // Interleaved thinking: one reasoning block per provider block, each with its own signature.
        for (const b of m.thinking_blocks) {
          if ('redacted' in b) content.push({ reasoningContent: { redactedContent: new Uint8Array(Buffer.from(b.redacted, 'base64')) } })
          // Bedrock's own redacted blocks stream as the placeholder text with the base64 payload as signature.
          else if (b.thinking === REDACTED_THINKING_PLACEHOLDER && b.signature) content.push({ reasoningContent: { redactedContent: new Uint8Array(Buffer.from(b.signature, 'base64')) } })
          else if (b.signature?.trim()) content.push({ reasoningContent: { reasoningText: { text: sanitizeSurrogates(b.thinking), signature: b.signature } } })
          else if (b.thinking.trim()) content.push({ text: sanitizeSurrogates(b.thinking) })
        }
      } else if (m.thinking?.trim()) {
        content.push(model.isClaude && m.thinking_signature?.trim()
          ? { reasoningContent: { reasoningText: { text: sanitizeSurrogates(m.thinking), signature: m.thinking_signature } } }
          : { text: sanitizeSurrogates(m.thinking) })
      }
      if (content.length) messages.push({ role: 'assistant', content })
      continue
    }
    const results: BedrockContentBlock[] = []
    let cursor = i
    for (; cursor < request.messages.length && request.messages[cursor]?.role === 'tool'; cursor += 1) {
      const tm = request.messages[cursor]
      if (tm?.role === 'tool') {
        results.push({
          toolResult: {
            toolUseId: idMap.get(tm.tool_call_id) ?? normalizeBedrockToolCallId(tm.tool_call_id),
            content: toolResultContent(tm.content),
            status: tm.is_error ? 'error' : 'success',
          },
        })
      }
    }
    i = cursor - 1
    if (results.length) messages.push({ role: 'user', content: results })
  }
  const last = messages.at(-1)
  if (model.supportsCaching && last) messages[messages.length - 1] = { ...last, content: [...last.content, cachePointBlock(env)] }
  return messages
}

export function buildBedrockToolConfig(tools: readonly ToolDefinition[] | undefined, toolChoice: CompletionRequest['toolChoice']): BedrockToolConfig | undefined {
  if (!tools?.length || toolChoice === 'none') return undefined
  const choice = toolChoice === 'auto' ? { auto: {} } : toolChoice === 'any' ? { any: {} } : undefined
  return {
    tools: tools.map(t => ({ toolSpec: { description: t.function.description, inputSchema: { json: sanitizeBedrockDocument(t.function.parameters) as Record<string, unknown> }, name: t.function.name } })),
    ...(choice ? { toolChoice: choice } : {}),
  }
}

export function buildBedrockConverseInput(request: CompletionRequest, options: { readonly env: BedrockEnv; readonly model: ResolvedBedrockModel }): BedrockConverseInput {
  const { env, model } = options, cap = model.capabilities
  const sysJoined = request.messages.filter(m => m.role === 'system').map(messageText).filter(t => t.trim().length > 0).join('\n\n')
  const system: BedrockContentBlock[] | undefined = sysJoined ? [{ text: sanitizeSurrogates(sysJoined) }, ...(model.supportsCaching ? [cachePointBlock(env)] : [])] : undefined
  const modelMax = model.isClaude ? cap?.maxOutputTokens : undefined
  let maxTokens = request.maxTokens ?? modelMax
  const effort = request.thinking?.effort?.trim().toLowerCase(), disabled = effort === 'off' || effort === 'none' || effort === 'disabled'
  let thinkingFields: Record<string, unknown> | undefined
  if (request.thinking && !disabled && cap?.reasoning?.supported && model.isClaude) {
    let budget: number | undefined
    if (!model.adaptiveThinking) {
      budget = thinkingBudgetFor(request.thinking)
      if (request.maxTokens !== undefined) maxTokens = modelMax === undefined ? request.maxTokens + budget : Math.min(request.maxTokens + budget, modelMax)
      if (maxTokens !== undefined && maxTokens <= budget) budget = Math.min(budget, Math.max(0, maxTokens - MIN_ANSWER_TOKENS))
    }
    const lowerId = model.modelId.toLowerCase()
    const govCloud = Boolean(configuredRegion(env)?.toLowerCase().startsWith('us-gov-') || lowerId.startsWith('us-gov.') || lowerId.startsWith('arn:aws-us-gov:'))
    thinkingFields = buildBedrockThinkingFields({ adaptiveThinking: model.adaptiveThinking, capabilities: cap, govCloud, thinking: request.thinking, ...(budget !== undefined ? { budgetTokens: budget } : {}) })
  }
  const toolConfig = buildBedrockToolConfig(request.tools, request.toolChoice)
  const input: Record<string, unknown> = {
    modelId: model.modelId, messages: buildBedrockMessages(request, model, env),
    ...(system ? { system } : {}),
    inferenceConfig: { ...(maxTokens !== undefined ? { maxTokens } : {}), ...(request.temperature !== undefined && thinkingFields === undefined ? { temperature: request.temperature } : {}) },
    ...(toolConfig ? { toolConfig } : {}),
    ...(thinkingFields ? { additionalModelRequestFields: thinkingFields } : {}),
  }
  if (request.extraBody) Object.assign(input, request.extraBody)
  const inf = input.inferenceConfig
  assertOutputTokenLimit(request, inf && typeof inf === 'object' && 'maxTokens' in inf ? inf.maxTokens : undefined)
  return input
}

export function bedrockFinishReason(stopReason: string | undefined): string {
  if (stopReason === 'end_turn' || stopReason === 'stop_sequence' || stopReason === 'pause_turn') return 'stop'
  if (stopReason === 'max_tokens' || stopReason === 'model_context_window_exceeded') return 'length'
  if (stopReason === 'tool_use') return 'tool_calls'
  throw new ProviderError(PROVIDER_LABEL, `provider stopped with: ${stopReason ?? 'unknown reason'}`)
}

export function formatBedrockError(error: unknown): string {
  const message = errorMessage(error)
  const hint = /data retention mode/i.test(message) ? ` See ${BEDROCK_DATA_RETENTION_DOCS_URL} for supported data retention modes.` : ''
  const isSvc = (loadedBedrockExceptionCtor !== undefined && error instanceof loadedBedrockExceptionCtor) || (error instanceof Error && '$fault' in error && '$metadata' in error)
  return isSvc ? `${BEDROCK_ERROR_PREFIXES[(error as Error).name] ?? (error as Error).name}: ${message}${hint}` : `${message}${hint}`
}

const bedrockHttpError = (error: unknown): ProviderError => {
  const status = (error as { readonly $metadata?: { readonly httpStatusCode?: number } } | undefined)?.$metadata?.httpStatusCode
  return new ProviderError(PROVIDER_LABEL, formatBedrockError(error), undefined, { ...(typeof status === 'number' ? { status } : {}) })
}

function finalizeBedrockToolCall(pending: BedrockPendingToolCall): ToolCall {
  if (!pending.name) throw new ProviderError(PROVIDER_LABEL, 'toolUse block missing a name')
  const parse = finalToolArguments(pending.partialJson), args = parse.arguments
  return { id: pending.id || deterministicToolCallId(pending.name, args), type: 'function', function: { name: pending.name, arguments: args }, ...argumentsErrorField(parse) }
}
const flushPendingCalls = (pending: Map<number, BedrockPendingToolCall>): ToolCall[] =>
  [...pending.entries()].sort(([a], [b]) => a - b).map(([, p]) => finalizeBedrockToolCall(p))

export class BedrockConverseClient implements LlmClient {
  private readonly apiKey: string | undefined
  private readonly baseUrl: string | undefined
  private readonly createClient: BedrockClientFactory
  private readonly env: BedrockEnv

  constructor(options: BedrockClientOptions = {}) {
    this.apiKey = options.apiKey; this.baseUrl = options.baseUrl
    this.createClient = options.createClient ?? createProductionClient; this.env = options.env ?? process.env
  }

  async complete(request: CompletionRequest, signal?: AbortSignal): Promise<LlmCompletion> { return collectLlmCompletion(this.stream(request, signal)) }

  async *stream(request: CompletionRequest, signal?: AbortSignal): AsyncGenerator<LlmDelta> {
    const model = resolveBedrockModel(request, this.env)
    const config = resolveBedrockConfig({
      baseUrl: this.baseUrl ?? 'https://bedrock-runtime.us-east-1.amazonaws.com',
      bearerToken: this.apiKey ?? envValue(this.env, 'AWS_BEARER_TOKEN_BEDROCK'),
      env: this.env, modelId: model.modelId,
    })
    const client = this.createClient(config), input = buildBedrockConverseInput(request, { env: this.env, model })
    let response: { readonly stream: AsyncIterable<unknown> }
    try { response = await client.send(input, signal) } catch (error) { throw bedrockHttpError(error) }

    const pending = new Map<number, BedrockPendingToolCall>()
    let emitted = false, receivedStop = false
    try {
      for await (const rawEvent of response.stream) {
        const event = asRecord(rawEvent)
        if (!event) continue
        if (event.contentBlockDelta != null) {
          const de = asRecord(event.contentBlockDelta), delta = asRecord(de?.delta), idx = numAt(de, 'contentBlockIndex')
          if (delta) {
            const text = strAt(delta, 'text'); if (text !== undefined) yield { content: text }
            const toolUse = asRecord(delta.toolUse)
            if (toolUse && typeof toolUse.input === 'string' && idx !== undefined) { const p = pending.get(idx); if (p) p.partialJson += toolUse.input }
            const r = asRecord(delta.reasoningContent)
            if (r) {
              const rt = asRecord(r.reasoningText), t = strAt(rt, 'text'), sig = strAt(rt, 'signature')
              if (t) yield { thinking: t }
              if (sig) yield { thinkingSignature: sig }
              if (r.redactedContent instanceof Uint8Array && r.redactedContent.length > 0) {
                yield { thinking: REDACTED_THINKING_PLACEHOLDER, thinkingSignature: Buffer.from(r.redactedContent).toString('base64') }
              }
            }
          }
          continue
        }
        if (event.contentBlockStart != null) {
          const se = asRecord(event.contentBlockStart), idx = numAt(se, 'contentBlockIndex'), tu = asRecord(asRecord(se?.start)?.toolUse)
          if (tu && idx !== undefined) pending.set(idx, { id: strAt(tu, 'toolUseId') ?? '', name: strAt(tu, 'name') ?? '', partialJson: '' })
          continue
        }
        if (event.contentBlockStop != null) {
          const idx = numAt(asRecord(event.contentBlockStop), 'contentBlockIndex'), p = idx === undefined ? undefined : pending.get(idx)
          if (p && idx !== undefined) { pending.delete(idx); emitted = true; yield { toolCalls: [finalizeBedrockToolCall(p)] } }
          continue
        }
        if (event.messageStop != null) {
          receivedStop = true
          if (pending.size) { const calls = flushPendingCalls(pending); pending.clear(); emitted = true; yield { toolCalls: calls } }
          yield { finishReason: bedrockFinishReason(strAt(asRecord(event.messageStop), 'stopReason')) }
          continue
        }
        if (event.metadata != null) {
          const u = asRecord(asRecord(event.metadata)?.usage)
          if (u) {
            const cacheReadTokens = numAt(u, 'cacheReadInputTokens'), cacheCreationTokens = numAt(u, 'cacheWriteInputTokens')
            yield { usage: { inputTokens: numAt(u, 'inputTokens') ?? 0, outputTokens: numAt(u, 'outputTokens') ?? 0, ...(cacheReadTokens !== undefined ? { cacheReadTokens } : {}), ...(cacheCreationTokens !== undefined ? { cacheCreationTokens } : {}) } }
          }
          continue
        }
        for (const k of STREAM_EXCEPTION_KEYS) if (event[k] != null) throw event[k]
      }
    } catch (error) {
      if (error instanceof ProviderError) throw error
      if (signal?.aborted) throw new ProviderError(PROVIDER_LABEL, 'request was aborted')
      throw bedrockHttpError(error)
    }
    if (!receivedStop) throw new StreamTruncatedError(PROVIDER_LABEL, 'Bedrock stream ended without a stop reason')
    if (!emitted && pending.size) yield { toolCalls: flushPendingCalls(pending) }
  }
}
