// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { ProviderError, ValidationError } from '../core/errors.js'
import { sniffImageMediaType } from '../core/multimodal.js'
import { ToolRegistry } from '../executors/toolRegistry.js'
import { generateImages, resolveImageModel, type AssistantImages, type ImagesContent, type ImagesModel, type ImagesOptions } from '../images/index.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { optionalString, requiredString } from './inputs.js'
import { decodeMediaBase64 } from './mediaHttp.js'
import { WorkspacePathResolver } from './pathSafety.js'
import { sStr, toolDef } from './schemaKit.js'

export const GENERATE_IMAGE_DEFINITION: ToolDefinition = toolDef('generate_image', 'Generate images from a text prompt through a catalogued image model (default: OpenRouter auto router). Files are saved into the workspace.', {
  prompt: sStr('Non-empty image description.'),
  model: sStr('Catalogued image-model reference such as "openrouter/google/gemini-3-pro-image" or a bare route id. Defaults to the OpenRouter auto router.'),
  output_path: sStr('Optional workspace-relative destination file. Defaults to images/<slug>-<timestamp>.<ext>.'),
}, ['prompt'])

export interface GenerateImageToolOptions {
  readonly resolveApiKey: () => string; readonly workspaceRoot: string; readonly defaultModel?: string
  readonly fetch?: (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>; readonly timeoutMs?: number
}
export interface SavedGeneratedImage { readonly bytes: number; readonly mediaType: string; readonly path: string }

export async function generateImageTool(inputs: JsonObject, options: GenerateImageToolOptions): Promise<JsonObject> {
  const prompt = requiredString(inputs, 'prompt'), outputPath = optionalString(inputs, 'output_path')
  const model = resolveImageModel(optionalString(inputs, 'model') ?? options.defaultModel), apiKey = options.resolveApiKey()?.trim()
  if (!apiKey) throw new ValidationError('api_key', `no image API key configured; set the credential for provider '${model.provider}' and retry`)
  const result = await generateImages(model, { input: [{ type: 'text', text: prompt }] }, {
    apiKey, ...(options.fetch ? { fetch: options.fetch } : {}), ...(options.timeoutMs === undefined ? {} : { timeoutMs: options.timeoutMs }),
  } satisfies ImagesOptions)
  if (result.stopReason !== 'stop') throw new ProviderError('images', result.errorMessage ?? `image generation ${result.stopReason}`)
  const images = result.output.filter((p): p is Extract<ImagesContent, { type: 'image' }> => p.type === 'image')
  if (images.length === 0) throw new ProviderError('images', 'image generation produced no images (text-only response)')
  const paths = new WorkspacePathResolver(options.workspaceRoot), saved: SavedGeneratedImage[] = []
  for (const [i, img] of images.entries()) saved.push(await saveGeneratedImage(paths, model, img, outputPath, images.length > 1 ? i : undefined))
  return serializableGenerateImageResult(result, model, saved)
}

export const registerGenerateImageTool = (registry: ToolRegistry, options: GenerateImageToolOptions): void => {
  registry.register(GENERATE_IMAGE_DEFINITION, inputs => generateImageTool(inputs, options))
}

export function serializableGenerateImageResult(result: AssistantImages, model: ImagesModel, saved: readonly SavedGeneratedImage[]): JsonObject {
  const texts = result.output.filter((p): p is Extract<ImagesContent, { type: 'text' }> => p.type === 'text'), u = result.usage
  return {
    model: `${model.provider}/${model.id}`, provider: model.provider, response_id: result.responseId ?? '',
    saved: saved.map(i => ({ bytes: i.bytes, media_type: i.mediaType, path: i.path })),
    ...(texts.length > 0 ? { text: texts.map(t => t.text).join('\n') } : {}),
    stop_reason: result.stopReason,
    ...(u ? { usage: { cost_usd: u.cost.total, input_tokens: u.input, output_tokens: u.output, total_tokens: u.totalTokens } } : {}),
  }
}

async function saveGeneratedImage(paths: WorkspacePathResolver, model: ImagesModel, image: Extract<ImagesContent, { type: 'image' }>, outputPath?: string, index?: number): Promise<SavedGeneratedImage> {
  const bytes = decodeMediaBase64(image.data, 'image.data'), mediaType = sniffImageMediaType(bytes) ?? image.mimeType
  const dot = outputPath?.lastIndexOf('.') ?? -1
  const dest = outputPath === undefined
    ? join('images', `${model.id.toLowerCase().replaceAll(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '') || 'image'}-${Date.now()}${index === undefined ? '' : `-${index + 1}`}.${mediaType.toLowerCase() === 'image/jpeg' ? 'jpg' : mediaType.toLowerCase() === 'image/gif' || mediaType.toLowerCase() === 'image/webp' ? mediaType.toLowerCase().slice(6) : 'png'}`)
    : index === undefined ? outputPath : dot > 0 ? `${outputPath.slice(0, dot)}-${index + 1}${outputPath.slice(dot)}` : `${outputPath}-${index + 1}`
  const target = await paths.resolve(dest)
  await mkdir(dirname(target), { recursive: true })
  await Bun.write(target, bytes)
  return { bytes: bytes.byteLength, mediaType, path: await paths.relative(target) }
}
