// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createSign } from 'node:crypto'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { screenshotParts } from '../context/screenshotSuperseder.js'
import { ConfigurationError, ProviderError, StreamTruncatedError } from '../core/errors.js'
import { finiteNumber, isRecord, optionalString } from '../core/parse.js'
import { messageText, type ChatMessage, type ContentPart } from '../types/messages.js'
import { parseToolArguments, type JsonObject, type ToolCall } from '../types/toolCalls.js'
import { internalSseData, type CompletionRequest, type FetchImplementation, type LlmClient, type LlmCompletion, type LlmDelta, type TokenUsage } from './client.js'
import {
  GEMINI_SKIP_SIGNATURE,
  geminiDisabledThinkingConfig,
  geminiThinkingLevel,
  geminiToolChoiceConfig,
  inlineDataFromDataUrl,
  isValidThoughtSignature,
  sanitizeForOpenApi,
  sanitizeSurrogates,
} from './geminiCore.js'
import { wireCapability } from './modelsDev.js'
import { assertOutputTokenLimit } from './outputTokenLimit.js'
import { bareModel } from './providerRegistry.js'
import { argumentsErrorField, finalToolArguments } from './streamingJson.js'

const API_VERSION = 'v1'
const VERTEX_EXPRESS_API_ROOT = 'https://aiplatform.googleapis.com'
const GCP_VERTEX_CREDENTIALS_MARKER = 'gcp-vertex-credentials'
const CLOUD_PLATFORM_SCOPE = 'https://www.googleapis.com/auth/cloud-platform'
const METADATA_TOKEN_URL = 'http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token'
const METADATA_PROBE_TIMEOUT_MS = 2_000
const TOKEN_REFRESH_SKEW_MS = 60_000
const FATAL_FINISH_REASONS = new Set([
  'SAFETY', 'BLOCKLIST', 'PROHIBITED_CONTENT', 'SPII', 'RECITATION', 'LANGUAGE', 'MALFORMED_FUNCTION_CALL',
  'IMAGE_SAFETY', 'IMAGE_PROHIBITED_CONTENT', 'IMAGE_RECITATION', 'IMAGE_OTHER', 'IMAGE_NO_IMAGE',
  'UNEXPECTED_TOOL_CALL', 'FINISH_REASON_UNSPECIFIED', 'OTHER',
])

export interface GoogleVertexClientOptions {
  readonly apiKey?: string
  readonly baseUrl?: string
  readonly project?: string
  readonly location?: string
  readonly env?: Readonly<Record<string, string | undefined>>
  readonly fetchImplementation?: FetchImplementation
  readonly home?: string
}

interface ServiceAccountKeyFile { readonly client_email: string; readonly private_key: string; readonly token_uri?: string; readonly type: 'service_account' }
interface AuthorizedUserKeyFile { readonly client_id: string; readonly client_secret: string; readonly refresh_token: string; readonly type: 'authorized_user' }
type GcpKeyFile = ServiceAccountKeyFile | AuthorizedUserKeyFile

type VertexPart = {
  text?: string
  thought?: boolean
  thoughtSignature?: string
  functionCall?: { args?: JsonObject; id?: string; name?: string }
  functionResponse?: { id?: string; name?: string; parts?: { inlineData: { data: string; mimeType: string } }[]; response?: Record<string, string> }
  inlineData?: { data: string; mimeType: string }
}
interface VertexContent { parts: VertexPart[]; role: 'model' | 'user' }
interface VertexPayload {
  contents: VertexContent[]
  generationConfig?: { maxOutputTokens?: number; temperature?: number; thinkingConfig?: Record<string, unknown> }
  systemInstruction?: { parts: VertexPart[] }
  toolConfig?: { functionCallingConfig: { mode: 'ANY' | 'AUTO' | 'NONE' } }
  tools?: { functionDeclarations: Record<string, unknown>[] }[]
}
interface VertexChunk {
  promptFeedback?: { blockReason?: string }
  candidates?: {
    content?: { parts?: { functionCall?: { args?: unknown; id?: string; name?: string }; text?: string; thought?: boolean; thoughtSignature?: string }[] }
    finishReason?: string
  }[]
  responseId?: string
  usageMetadata?: { cachedContentTokenCount?: number; candidatesTokenCount?: number; promptTokenCount?: number; thoughtsTokenCount?: number; totalTokenCount?: number }
}

const tokenCache = new Map<string, { readonly expiresAtMs: number; readonly token: string }>()
const envValue = (name: string, env: Readonly<Record<string, string | undefined>>): string | undefined => optionalString(env[name])
const base64Url = (value: string | Uint8Array): string => Buffer.from(value).toString('base64url')

export function resolveVertexApiKey(options: GoogleVertexClientOptions): string | undefined {
  const apiKey = (options.apiKey ?? options.env?.GOOGLE_VERTEX_API_KEY ?? '').trim()
  return !apiKey || apiKey === GCP_VERTEX_CREDENTIALS_MARKER || /^<[^>]+>$/.test(apiKey) ? undefined : apiKey
}

export function resolveVertexProject(options: GoogleVertexClientOptions): string {
  const env = options.env ?? process.env
  const project = options.project?.trim() || envValue('GOOGLE_CLOUD_PROJECT', env) || envValue('GCLOUD_PROJECT', env)
  if (!project) throw new ConfigurationError('GOOGLE_CLOUD_PROJECT', 'Vertex AI requires a project ID. Set GOOGLE_CLOUD_PROJECT/GCLOUD_PROJECT or pass project in options.')
  return project
}

export function resolveVertexLocation(options: GoogleVertexClientOptions): string {
  const location = options.location?.trim() || envValue('GOOGLE_CLOUD_LOCATION', options.env ?? process.env)
  if (!location) throw new ConfigurationError('GOOGLE_CLOUD_LOCATION', 'Vertex AI requires a location. Set GOOGLE_CLOUD_LOCATION or pass location in options.')
  return location
}

async function loadKeyFile(path: string): Promise<GcpKeyFile | undefined> {
  let raw: string
  try { raw = await readFile(path, 'utf8') } catch { return undefined }
  let parsed: unknown
  try { parsed = JSON.parse(raw) } catch { throw new ConfigurationError('GOOGLE_APPLICATION_CREDENTIALS', `credential file ${path} is not valid JSON`) }
  if (!isRecord(parsed)) throw new ConfigurationError('GOOGLE_APPLICATION_CREDENTIALS', `credential file ${path} is not a JSON object`)
  if (parsed.type === 'service_account' && typeof parsed.client_email === 'string' && typeof parsed.private_key === 'string') {
    return { client_email: parsed.client_email, private_key: parsed.private_key, ...(typeof parsed.token_uri === 'string' ? { token_uri: parsed.token_uri } : {}), type: 'service_account' }
  }
  if (parsed.type === 'authorized_user' && typeof parsed.client_id === 'string' && typeof parsed.client_secret === 'string' && typeof parsed.refresh_token === 'string') {
    return { client_id: parsed.client_id, client_secret: parsed.client_secret, refresh_token: parsed.refresh_token, type: 'authorized_user' }
  }
  throw new ConfigurationError('GOOGLE_APPLICATION_CREDENTIALS', `credential file ${path} has unsupported type '${String(parsed.type)}'; expected service_account or authorized_user`)
}

function signServiceAccountJwt(keyFile: ServiceAccountKeyFile, nowSec: number): string {
  const header = base64Url(JSON.stringify({ alg: 'RS256', typ: 'JWT' }))
  const claims = base64Url(JSON.stringify({ aud: keyFile.token_uri ?? 'https://oauth2.googleapis.com/token', exp: nowSec + 3_600, iat: nowSec, iss: keyFile.client_email, scope: CLOUD_PLATFORM_SCOPE }))
  const signer = createSign('RSA-SHA256')
  signer.update(`${header}.${claims}`)
  return `${header}.${claims}.${base64Url(new Uint8Array(signer.sign(keyFile.private_key)))}`
}

function tokenFromPayload(payload: Record<string, unknown>, source: string): { accessToken: string; expiresInSeconds: number } {
  if (typeof payload.access_token !== 'string' || !payload.access_token) throw new ProviderError('google-vertex', `GCP credential ${source} returned no access_token`)
  return { accessToken: payload.access_token, expiresInSeconds: finiteNumber(payload.expires_in) ?? 3_600 }
}

function parseTokenJson(body: string, label: string): Record<string, unknown> {
  let parsed: unknown
  try { parsed = JSON.parse(body) } catch { throw new ProviderError('google-vertex', `${label} token response was not JSON`) }
  if (!isRecord(parsed)) throw new ProviderError('google-vertex', `${label} token response was not an object`)
  return parsed
}

export async function resolveVertexAccessToken(
  options: GoogleVertexClientOptions,
  fetchImplementation: FetchImplementation,
  nowMs = Date.now(),
): Promise<string> {
  const env = options.env ?? process.env
  const home = options.home ?? envValue('HOME', env) ?? ''
  const adcPath = envValue('GOOGLE_APPLICATION_CREDENTIALS', env) ?? (home ? join(home, '.config', 'gcloud', 'application_default_credentials.json') : undefined)
  const keyFile = adcPath ? await loadKeyFile(adcPath) : undefined
  const cacheKey = keyFile ? `file:${adcPath}` : 'metadata'
  const cached = tokenCache.get(cacheKey)
  if (cached && cached.expiresAtMs - TOKEN_REFRESH_SKEW_MS > nowMs) return cached.token

  let accessToken: string, expiresInSeconds: number
  if (keyFile) {
    const isSa = keyFile.type === 'service_account'
    const url = isSa ? (keyFile.token_uri ?? 'https://oauth2.googleapis.com/token') : 'https://oauth2.googleapis.com/token'
    const params = isSa
      ? { assertion: signServiceAccountJwt(keyFile, Math.floor(Date.now() / 1000)), grant_type: 'urn:ietf:params:oauth:grant-type:jwt-bearer' }
      : { client_id: keyFile.client_id, client_secret: keyFile.client_secret, grant_type: 'refresh_token', refresh_token: keyFile.refresh_token }
    const res = await fetchImplementation(url, { method: 'POST', headers: { 'Content-Type': 'application/x-www-form-urlencoded' }, body: new URLSearchParams(params).toString() })
    const body = await res.text()
    if (!res.ok) throw new ProviderError('google-vertex', `GCP token request failed (${res.status}): ${body.slice(0, 512)}`)
    ;({ accessToken, expiresInSeconds } = tokenFromPayload(parseTokenJson(body, 'GCP'), adcPath ?? 'file'))
  } else {
    let res: Response
    try {
      res = await fetchImplementation(METADATA_TOKEN_URL, { headers: { 'Metadata-Flavor': 'Google' }, signal: AbortSignal.timeout(METADATA_PROBE_TIMEOUT_MS) })
    } catch (error) {
      throw new ConfigurationError(
        'GOOGLE_APPLICATION_CREDENTIALS',
        `No Application Default Credentials found (metadata server unreachable: ${String(error)}). Set GOOGLE_APPLICATION_CREDENTIALS, run \`gcloud auth application-default login\`, or provide a Vertex express API key.`,
      )
    }
    const body = await res.text()
    if (!res.ok) throw new ProviderError('google-vertex', `metadata server token request failed (${res.status})`)
    ;({ accessToken, expiresInSeconds } = tokenFromPayload(parseTokenJson(body, 'metadata server'), 'metadata server'))
  }
  tokenCache.set(cacheKey, { token: accessToken, expiresAtMs: nowMs + expiresInSeconds * 1_000 })
  return accessToken
}

export const clearVertexTokenCache = (): void => { tokenCache.clear() }

function requiresToolCallId(modelId: string): boolean {
  if (modelId.startsWith('claude-') || modelId.startsWith('gpt-oss-')) return true
  const m = modelId.toLowerCase().match(/^gemini(?:-live)?-(\d+)/)
  return m?.[1] !== undefined && Number.parseInt(m[1], 10) >= 3
}

function userParts(content: ContentPart[] | string): VertexPart[] {
  if (typeof content === 'string') { const text = sanitizeSurrogates(content); return text ? [{ text }] : [] }
  const parts: VertexPart[] = []
  for (const p of content) {
    if (p.type === 'text') { const text = sanitizeSurrogates(p.text); if (text) parts.push({ text }) }
    else { const inlineData = inlineDataFromDataUrl(p.image_url.url, true); if (inlineData) parts.push({ inlineData }) }
  }
  return parts
}

export function vertexContentsFromMessages(messages: readonly ChatMessage[], modelId: string): VertexContent[] {
  const contents: VertexContent[] = [], toolNamesById = new Map<string, string>(), needId = requiresToolCallId(modelId)
  // Screenshot pixels from a run of tool results go after all its functionResponse parts, in the same user turn.
  let shotParts: VertexPart[] = []
  const flushShots = (): void => {
    const last = contents.at(-1)
    if (shotParts.length && last?.role === 'user') last.parts.push(...shotParts)
    shotParts = []
  }
  for (const m of messages) {
    if (m.role === 'system') continue
    if (m.role !== 'tool') flushShots()
    if (m.role === 'user') { const parts = userParts(m.content); if (parts.length) contents.push({ role: 'user', parts }); continue }
    if (m.role === 'assistant') {
      const parts: VertexPart[] = []
      const text = sanitizeSurrogates(messageText(m))
      if (text) parts.push({ text })
      const validSig = isValidThoughtSignature(m.thinking_signature) ? m.thinking_signature : undefined
      if (m.thinking?.trim()) {
        parts.push({ thought: true, text: sanitizeSurrogates(m.thinking), ...(validSig && !m.tool_calls?.length ? { thoughtSignature: validSig } : {}) })
      }
      for (const [idx, c] of (m.tool_calls ?? []).entries()) {
        toolNamesById.set(c.id, c.function.name)
        const callSig = idx === 0 ? (validSig ?? GEMINI_SKIP_SIGNATURE) : undefined
        parts.push({
          functionCall: { args: parseToolArguments(c.function.arguments), ...(needId ? { id: c.id } : {}), name: c.function.name },
          ...(callSig ? { thoughtSignature: callSig } : {}),
        })
      }
      if (parts.length) contents.push({ role: 'model', parts })
      continue
    }
    const shot = screenshotParts(m.content)
    if (shot) for (const img of shot.images) shotParts.push({ inlineData: { mimeType: img.mediaType, data: img.data } })
    const val = sanitizeSurrogates(shot ? `${shot.text}\n(screenshot attached below as an image)` : m.content || '(no tool output)')
    const part: VertexPart = {
      functionResponse: {
        ...(needId ? { id: m.tool_call_id } : {}),
        name: m.name ?? toolNamesById.get(m.tool_call_id) ?? m.tool_call_id,
        response: m.is_error ? { error: val } : { output: val },
      },
    }
    const last = contents.at(-1)
    if (last?.role === 'user' && last.parts.some(e => e.functionResponse !== undefined)) last.parts.push(part)
    else contents.push({ role: 'user', parts: [part] })
  }
  flushShots()
  return contents
}

export function vertexPayload(request: CompletionRequest): VertexPayload {
  const modelId = bareModel(request.model)
  const cap = wireCapability({ provider: 'google-vertex', model: modelId }).reasoning
  const config: Omit<VertexPayload, 'contents'> = {}
  const gc: NonNullable<VertexPayload['generationConfig']> = {}
  if (request.temperature !== undefined) gc.temperature = request.temperature
  if (request.maxTokens !== undefined) gc.maxOutputTokens = request.maxTokens
  assertOutputTokenLimit(request, gc.maxOutputTokens)

  const leading = request.messages.findIndex(m => m.role !== 'system')
  const head = leading < 0 ? request.messages : request.messages.slice(0, leading)
  const rest = leading < 0 ? [] : request.messages.slice(leading)
  const sysParts = head.map(m => sanitizeSurrogates(messageText(m))).filter(Boolean)
  if (sysParts.length) config.systemInstruction = { parts: [{ text: sysParts.join('\n\n') }] }

  if (request.tools?.length) {
    config.tools = [{ functionDeclarations: request.tools.map(t => ({ name: t.function.name, description: t.function.description, parametersJsonSchema: sanitizeForOpenApi(t.function.parameters) })) }]
    const tc = geminiToolChoiceConfig(request.toolChoice)
    if (tc) config.toolConfig = tc
  }
  if (request.thinking && cap?.supported !== false) {
    const norm = request.thinking.effort?.trim().toLowerCase()
    if (norm === 'off' || norm === 'none' || norm === 'disabled') {
      gc.thinkingConfig = geminiDisabledThinkingConfig(modelId)
    } else {
      const level = geminiThinkingLevel(request.thinking.effort)
      gc.thinkingConfig = {
        includeThoughts: true,
        ...(level ? { thinkingLevel: level } : request.thinking.budgetTokens !== undefined ? { thinkingBudget: request.thinking.budgetTokens } : {}),
      }
    }
  }
  if (Object.keys(gc).length) config.generationConfig = gc
  return {
    contents: vertexContentsFromMessages(rest.map(m => m.role === 'system' ? { role: 'user' as const, content: messageText(m) } : m), modelId),
    ...config,
  }
}

function vertexUsage(m: NonNullable<VertexChunk['usageMetadata']>): TokenUsage {
  const cached = m.cachedContentTokenCount ?? 0, thoughts = m.thoughtsTokenCount ?? 0
  return { inputTokens: Math.max(0, (m.promptTokenCount ?? 0) - cached), outputTokens: (m.candidatesTokenCount ?? 0) + thoughts, ...(cached ? { cacheReadTokens: cached } : {}), ...(thoughts ? { reasoningTokens: thoughts } : {}) }
}

let vertexToolCallCounter = 0
const synthesizedToolCallId = (name: string): string => `${name}_${Date.now()}_${++vertexToolCallCounter}`

const throwOnFatalFinish = (reason: string | undefined): void => {
  if (reason && FATAL_FINISH_REASONS.has(reason)) throw new ProviderError('google-vertex', `Provider stopped with: ${reason}`)
}
const mapFinishReason = (reason: string | undefined, hasCalls: boolean): string | undefined =>
  reason === 'MAX_TOKENS' ? 'length' : reason === 'STOP' ? (hasCalls ? 'tool_calls' : 'stop') : undefined

async function requestVertex(request: CompletionRequest, options: GoogleVertexClientOptions, stream: boolean, signal: AbortSignal | undefined): Promise<Response> {
  const fetchImpl = options.fetchImplementation ?? fetch
  const apiKey = resolveVertexApiKey(options)
  const location = apiKey ? undefined : resolveVertexLocation(options)
  const project = apiKey ? undefined : resolveVertexProject(options)
  const root = options.baseUrl?.trim() ? options.baseUrl.trim().replaceAll('{location}', location ?? '').replace(/\/+$/, '') : undefined
  const method = stream ? 'streamGenerateContent' : 'generateContent'
  const path = apiKey
    ? `${root ?? VERTEX_EXPRESS_API_ROOT}/${API_VERSION}/publishers/google/models/${bareModel(request.model)}:${method}`
    : `${root ?? `${location}-aiplatform.googleapis.com`}/${API_VERSION}/projects/${project}/locations/${location}/publishers/google/models/${bareModel(request.model)}:${method}`
  const url = `${path.startsWith('http') ? path : `https://${path}`}${stream ? '?alt=sse' : ''}`
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    ...(apiKey ? { 'x-goog-api-key': apiKey } : { Authorization: `Bearer ${await resolveVertexAccessToken(options, fetchImpl)}` }),
  }
  const response = await fetchImpl(url, { method: 'POST', headers, body: JSON.stringify(vertexPayload(request)), ...(signal ? { signal } : {}) })
  if (!response.ok) throw new ProviderError('google-vertex', `generateContent request failed (${response.status}): ${(await response.text()).slice(0, 4_096)}`)
  return response
}

export class GoogleVertexClient implements LlmClient {
  constructor(private readonly options: GoogleVertexClientOptions = {}) {}

  async complete(request: CompletionRequest, signal?: AbortSignal): Promise<LlmCompletion> {
    const chunk = await (await requestVertex(request, this.options, false, signal)).json() as VertexChunk
    const candidate = chunk.candidates?.[0]
    throwOnFatalFinish(candidate?.finishReason)
    const content: string[] = [], thinking: string[] = [], toolCalls: ToolCall[] = []
    let thinkingSignature: string | undefined
    for (const part of candidate?.content?.parts ?? []) {
      const sig = isValidThoughtSignature(part.thoughtSignature) ? part.thoughtSignature : undefined
      if (part.functionCall) {
        if (sig) thinkingSignature = sig
        const parse = finalToolArguments(part.functionCall.args)
        toolCalls.push({ id: part.functionCall.id || synthesizedToolCallId(part.functionCall.name ?? ''), type: 'function', function: { name: part.functionCall.name ?? '', arguments: parse.arguments }, ...argumentsErrorField(parse) })
        continue
      }
      if (typeof part.text !== 'string' || !part.text) continue
      if (sig) thinkingSignature = sig
      ;(part.thought === true ? thinking : content).push(part.text)
    }
    const finishReason = mapFinishReason(candidate?.finishReason, toolCalls.length > 0)
    return {
      content: content.join(''),
      toolCalls,
      ...(finishReason ? { finishReason } : {}),
      ...(thinking.length ? { thinking: thinking.join('') } : {}),
      ...(thinkingSignature ? { thinkingSignature } : {}),
      ...(chunk.usageMetadata ? { usage: vertexUsage(chunk.usageMetadata) } : {}),
    }
  }

  async *stream(request: CompletionRequest, signal?: AbortSignal): AsyncGenerator<LlmDelta> {
    const response = await requestVertex(request, this.options, true, signal)
    if (!response.body) throw new StreamTruncatedError('google-vertex', 'streamGenerateContent returned no response body')
    const pending = new Map<string, ToolCall>()
    let seq = 0, rawFinish: string | undefined, usage: TokenUsage | undefined
    for await (const data of internalSseData(response.body, signal)) {
      if (data === '[DONE]') break
      let chunk: VertexChunk
      try { chunk = JSON.parse(data) as VertexChunk } catch { throw new ProviderError('google-vertex', 'streamGenerateContent produced a malformed SSE event') }
      if (chunk.promptFeedback?.blockReason) throw new ProviderError('google-vertex', 'Provider blocked the prompt')
      const candidate = chunk.candidates?.[0]
      for (const part of candidate?.content?.parts ?? []) {
        const sig = isValidThoughtSignature(part.thoughtSignature) ? part.thoughtSignature : undefined
        if (part.functionCall) {
          const id = part.functionCall.id || synthesizedToolCallId(part.functionCall.name ?? '')
          const parse = finalToolArguments(part.functionCall.args)
          pending.set(part.functionCall.id || `seq-${seq++}`, { id, type: 'function', function: { name: part.functionCall.name ?? '', arguments: parse.arguments }, ...argumentsErrorField(parse) })
          continue
        }
        if (typeof part.text !== 'string' || !part.text) continue
        yield part.thought === true ? { thinking: part.text, ...(sig ? { thinkingSignature: sig } : {}) } : { content: part.text, ...(sig ? { thinkingSignature: sig } : {}) }
      }
      if (candidate?.finishReason) { throwOnFatalFinish(candidate.finishReason); rawFinish = candidate.finishReason }
      if (chunk.usageMetadata) usage = vertexUsage(chunk.usageMetadata)
    }
    if (!rawFinish) throw new StreamTruncatedError('google-vertex', 'stream ended before a finish reason')
    const finish = mapFinishReason(rawFinish, pending.size > 0)
    if (!finish) throw new ProviderError('google-vertex', 'Provider returned an unknown finish reason')
    if (pending.size) yield { toolCalls: [...pending.values()] }
    if (usage) yield { usage }
    yield { finishReason: finish }
  }
}
