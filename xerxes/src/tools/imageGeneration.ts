// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir } from 'node:fs/promises'
import { dirname } from 'node:path'

import { ProviderError, ValidationError } from '../core/errors.js'
import type { JsonObject, JsonValue } from '../types/toolCalls.js'
import { HttpMediaClient, MediaPortRegistry, decodeMediaBase64, jsonArray, jsonObject, jsonString, requiredMediaText, type HttpMediaClientOptions } from './mediaHttp.js'

const DEFAULT_IMAGE_MODEL = 'gpt-image-1', DEFAULT_IMAGE_SIZE = '1024x1024', MAX_IMAGE_COUNT = 10

export interface ImageGenerationRequest { readonly count?: number; readonly model?: string; readonly prompt: string; readonly size?: string }
export interface GeneratedImage { readonly b64?: string; readonly format: string; readonly revisedPrompt?: string; readonly url?: string }
export interface ImageGenerationResult { readonly count: number; readonly images: readonly GeneratedImage[]; readonly model: string; readonly size: string }
export interface ImageGenerationPort { readonly providerName: string; generate(request: ImageGenerationRequest, signal?: AbortSignal): Promise<ImageGenerationResult> }
export interface OpenAiCompatibleImageGenerationOptions extends HttpMediaClientOptions { readonly defaultModel?: string }

export class OpenAiCompatibleImageGenerationPort implements ImageGenerationPort {
  private readonly client: HttpMediaClient
  private readonly defaultModel: string
  readonly providerName: string

  constructor(options: OpenAiCompatibleImageGenerationOptions) {
    this.client = new HttpMediaClient({ ...options, providerName: options.providerName ?? 'openai-compatible-image' })
    this.defaultModel = requiredMediaText(options.defaultModel ?? DEFAULT_IMAGE_MODEL, 'defaultModel')
    this.providerName = this.client.providerName
  }

  async generate(request: ImageGenerationRequest, signal?: AbortSignal): Promise<ImageGenerationResult> {
    const prompt = requiredMediaText(request.prompt, 'prompt'), model = requiredMediaText(request.model ?? this.defaultModel, 'model')
    const size = requiredMediaText(request.size ?? DEFAULT_IMAGE_SIZE, 'size'), count = request.count ?? 1
    if (!Number.isInteger(count) || count < 1 || count > MAX_IMAGE_COUNT) throw new ValidationError('count', `must be an integer from 1 to ${MAX_IMAGE_COUNT}`, count)
    const data = await this.client.postJson('images/generations', { model, prompt, size, n: count, response_format: 'b64_json' }, signal)
    const images = jsonArray(jsonObject(data, 'response').data ?? [], 'data').map((entry, i) => parseImage(entry, i))
    return Object.freeze({ model, size, count: images.length, images: Object.freeze(images) })
  }
}

export class ImageGenerationRegistry extends MediaPortRegistry<ImageGenerationPort> {
  async generate(provider: string, request: ImageGenerationRequest, signal?: AbortSignal): Promise<ImageGenerationResult> { return this.resolve(provider).generate(request, signal) }
}

export async function writeGeneratedImage(image: GeneratedImage, outputPath: string): Promise<{ readonly bytes: number; readonly path: string }> {
  if (!image.b64) throw new ValidationError('image.b64', 'is required to write an image; URL-only provider responses need an explicit downloader', image.b64)
  const bytes = decodeMediaBase64(image.b64, 'image.b64')
  await mkdir(dirname(outputPath), { recursive: true })
  await Bun.write(outputPath, bytes)
  return Object.freeze({ path: outputPath, bytes: bytes.byteLength })
}

export const serializableImageGenerationResult = (r: ImageGenerationResult): JsonObject => ({
  count: r.count, model: r.model, size: r.size,
  images: r.images.map(i => ({ format: i.format, ...(i.b64 === undefined ? {} : { b64: i.b64 }), ...(i.revisedPrompt === undefined ? {} : { revised_prompt: i.revisedPrompt }), ...(i.url === undefined ? {} : { url: i.url }) })),
})

function parseImage(value: JsonValue, index: number): GeneratedImage {
  const e = jsonObject(value, `data[${index}]`), b64 = jsonString(e.b64_json), url = jsonString(e.url), revisedPrompt = jsonString(e.revised_prompt)
  if (!b64 && !url) throw new ProviderError('media', `image response data[${index}] did not include b64_json or url`)
  return Object.freeze({ format: jsonString(e.format)?.trim() || 'png', ...(b64 === undefined ? {} : { b64 }), ...(revisedPrompt === undefined ? {} : { revisedPrompt }), ...(url === undefined ? {} : { url }) })
}
