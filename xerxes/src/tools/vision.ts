// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import { optionalString } from '../core/parse.js'
import { requireConfiguredModel } from '../llms/client.js'
import type { JsonObject, JsonValue } from '../types/toolCalls.js'
import { HttpMediaClient, MediaPortRegistry, decodeMediaBase64, jsonArray, jsonObject, jsonString, requiredMediaText, requiredMediaType, type HttpMediaClientOptions } from './mediaHttp.js'

const DEFAULT_VISION_PROMPT = 'Describe this image in detail.', DEFAULT_VISION_MAX_TOKENS = 1024

export type VisionImageSource = { readonly kind: 'base64'; readonly mediaType: string; readonly data: string } | { readonly kind: 'url'; readonly url: string }
export interface VisionAnalysisRequest { readonly image: VisionImageSource; readonly maxTokens?: number; readonly model?: string; readonly prompt?: string }
export interface VisionAnalysisResult { readonly model: string; readonly prompt: string; readonly provider: string; readonly raw?: JsonValue; readonly response: string }
export interface VisionPort { readonly providerName: string; analyze(request: VisionAnalysisRequest, signal?: AbortSignal): Promise<VisionAnalysisResult> }
export interface OpenAiCompatibleVisionOptions extends HttpMediaClientOptions { readonly defaultMaxTokens?: number; readonly defaultModel?: string }
export interface AnthropicVisionOptions extends Omit<HttpMediaClientOptions, 'authHeader' | 'authScheme'> { readonly defaultMaxTokens?: number; readonly defaultModel?: string; readonly version?: string }

abstract class BaseVisionPort implements VisionPort {
  protected readonly client: HttpMediaClient
  private readonly defaultMaxTokens: number
  private readonly defaultModel: string | undefined
  readonly providerName: string
  constructor(client: HttpMediaClient, defaultModel?: string, defaultMaxTokens?: number) {
    this.client = client; this.defaultModel = optionalString(defaultModel)
    this.defaultMaxTokens = validMaxTokens(defaultMaxTokens ?? DEFAULT_VISION_MAX_TOKENS); this.providerName = client.providerName
  }
  protected prepare(req: VisionAnalysisRequest) {
    return { prompt: requiredMediaText(req.prompt ?? DEFAULT_VISION_PROMPT, 'prompt'), model: requireConfiguredModel(req.model ?? this.defaultModel), maxTokens: validMaxTokens(req.maxTokens ?? this.defaultMaxTokens) }
  }
  abstract analyze(request: VisionAnalysisRequest, signal?: AbortSignal): Promise<VisionAnalysisResult>
}

export class OpenAiCompatibleVisionPort extends BaseVisionPort {
  constructor(options: OpenAiCompatibleVisionOptions) {
    super(new HttpMediaClient({ ...options, providerName: options.providerName ?? 'openai-compatible-vision' }), options.defaultModel, options.defaultMaxTokens)
  }
  async analyze(request: VisionAnalysisRequest, signal?: AbortSignal): Promise<VisionAnalysisResult> {
    const { prompt, model, maxTokens } = this.prepare(request)
    const raw = await this.client.postJson('chat/completions', {
      model, max_tokens: maxTokens, messages: [{ role: 'user', content: [{ type: 'text', text: prompt }, { type: 'image_url', image_url: { url: openAiImageUrl(request.image) } }] }],
    }, signal)
    return Object.freeze({ provider: this.providerName, model, prompt, response: openAiResponseText(raw), raw })
  }
}

export class AnthropicVisionPort extends BaseVisionPort {
  constructor(options: AnthropicVisionOptions) {
    super(new HttpMediaClient({ ...options, authHeader: 'x-api-key', authScheme: '', headers: { 'anthropic-version': options.version ?? '2023-06-01', ...(options.headers ?? {}) }, providerName: options.providerName ?? 'anthropic-vision' }), options.defaultModel, options.defaultMaxTokens)
  }
  async analyze(request: VisionAnalysisRequest, signal?: AbortSignal): Promise<VisionAnalysisResult> {
    const { prompt, model, maxTokens } = this.prepare(request)
    if (request.image.kind !== 'base64') throw new ValidationError('image_url', 'Anthropic vision requires image_b64 and image_media_type; inject a downloader explicitly before calling this port', request.image.url)
    const mediaType = requiredMediaType(request.image.mediaType, 'image/', 'image_media_type'), data = requiredMediaText(request.image.data, 'image_b64')
    const raw = await this.client.postJson('v1/messages', {
      model, max_tokens: maxTokens, messages: [{ role: 'user', content: [{ type: 'image', source: { type: 'base64', media_type: mediaType, data } }, { type: 'text', text: prompt }] }],
    }, signal)
    return Object.freeze({ provider: this.providerName, model, prompt, response: anthropicResponseText(raw), raw })
  }
}

export class VisionRegistry extends MediaPortRegistry<VisionPort> {
  async analyze(provider: string, request: VisionAnalysisRequest, signal?: AbortSignal): Promise<VisionAnalysisResult> { return this.resolve(provider).analyze(request, signal) }
}

export const serializableVisionAnalysis = (r: VisionAnalysisResult): JsonObject => ({ answer: r.response, model: r.model, prompt: r.prompt, provider: r.provider, ...(r.raw === undefined ? {} : { raw: r.raw }) })

export function visionImageFromBase64(data: string, mediaType = 'image/png'): Extract<VisionImageSource, { readonly kind: 'base64' }> {
  const normalized = data.replace(/\s/g, '')
  decodeMediaBase64(normalized, 'image_b64')
  return Object.freeze({ kind: 'base64', data: normalized, mediaType: requiredMediaType(mediaType, 'image/', 'image_media_type') })
}

export function visionImageFromUrl(url: string): Extract<VisionImageSource, { readonly kind: 'url' }> {
  let parsed: URL
  try { parsed = new URL(requiredMediaText(url, 'image_url')) } catch { throw new ValidationError('image_url', 'must be an absolute HTTP(S) URL', url) }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') throw new ValidationError('image_url', 'must use HTTP or HTTPS', url)
  return Object.freeze({ kind: 'url', url: parsed.toString() })
}

const openAiImageUrl = (img: VisionImageSource): string =>
  img.kind === 'url' ? visionImageFromUrl(img.url).url : `data:${requiredMediaType(img.mediaType, 'image/', 'image_media_type')};base64,${requiredMediaText(img.data, 'image_b64')}`

function openAiResponseText(value: JsonValue): string {
  const first = jsonArray(jsonObject(value, 'response').choices ?? [], 'choices')[0]
  const msg = first === undefined ? undefined : jsonObject(first, 'choices[0]').message
  if (msg === undefined) return ''
  const c = jsonObject(msg, 'choices[0].message').content
  return typeof c === 'string' ? c : Array.isArray(c) ? c.map(p => (typeof p === 'object' && p !== null && !Array.isArray(p) ? jsonString(p.text) ?? '' : '')).join('') : ''
}

function anthropicResponseText(value: JsonValue): string {
  return jsonArray(jsonObject(value, 'response').content ?? [], 'content').map((item, i) => {
    const part = jsonObject(item, `content[${i}]`)
    return jsonString(part.type) === 'text' ? jsonString(part.text) ?? '' : ''
  }).join('')
}

function validMaxTokens(v: number): number {
  if (!Number.isInteger(v) || v < 1 || v > 16_384) throw new ValidationError('max_tokens', 'must be an integer from 1 to 16384', v)
  return v
}
