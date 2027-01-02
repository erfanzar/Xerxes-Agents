// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { stat } from 'node:fs/promises'

import { DEFAULT_VIEW_EDGE, MAX_VIEW_EDGE, viewImage, type ImageCrop } from '../core/imageView.js'
import { ValidationError } from '../core/errors.js'
import { errorMessage, isRecord } from '../core/parse.js'
import type { ToolRegistry } from '../executors/toolRegistry.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { optionalInteger, requireRange } from './inputs.js'
import { isEnoent, type WorkspacePathResolver } from './pathSafety.js'
import { sArr, sInt, sObj, sStr, toolDef } from './schemaKit.js'

export const VIEW_IMAGE_TOOL_NAME = 'ViewImage'
export const MAX_IMAGES_PER_VIEW = 8
const MAX_IMAGE_FILE_BYTES = 32 * 1024 * 1024
const MIN_VIEW_EDGE = 64

export const VIEW_IMAGE_DEFINITION: ToolDefinition = toolDef(
  VIEW_IMAGE_TOOL_NAME,
  `Look at image files silently: PNG, JPEG, WebP or GIF (first frame) are attached so you can see them, and no app or window opens. Use this instead of opening an image in Preview, a browser or any other app. Pass up to ${MAX_IMAGES_PER_VIEW} images in one call to compare them. Paths may be in the workspace or this session's scratch folder, or be a saved path from an omitted image note; anything else is refused. Each image is shrunk so its longest side is at most max_edge pixels and the result states the original size. To read small text, call again with a crop in pixels of the original image.`,
  {
    images: sArr(sObj({
      path: sStr('Image file path.', { minLength: 1 }),
      crop: sObj({
        x: sInt('Left edge in original pixels.', { minimum: 0 }), y: sInt('Top edge in original pixels.', { minimum: 0 }),
        width: sInt('Width in original pixels.', { minimum: 1 }), height: sInt('Height in original pixels.', { minimum: 1 }),
      }, ['x', 'y', 'width', 'height'], { description: 'Show only this part of the image, at higher detail.' }),
    }, ['path']), 'Images to look at, in order.', { minItems: 1, maxItems: MAX_IMAGES_PER_VIEW }),
    max_edge: sInt('Longest side of each attached image in pixels.', { minimum: MIN_VIEW_EDGE, maximum: MAX_VIEW_EDGE, default: DEFAULT_VIEW_EDGE }),
  },
  ['images'],
)

export function registerViewImageTool(registry: ToolRegistry, paths: WorkspacePathResolver): void {
  registry.register(VIEW_IMAGE_DEFINITION, (inputs, _context, signal) => viewImages(inputs, paths, signal), 'default', {
    concurrencySafe: true, defer: false, destructive: false, openWorld: false, readOnly: true,
  })
}

interface ImageRequest { readonly path: string; readonly crop?: ImageCrop }

/** The result uses the same envelope as screen captures, which every provider adapter already sends as real images. */
export async function viewImages(inputs: JsonObject, paths: WorkspacePathResolver, signal?: AbortSignal): Promise<JsonObject> {
  const requests = imageRequests(inputs.images)
  const maxEdge = requireRange(optionalInteger(inputs, 'max_edge', DEFAULT_VIEW_EDGE), 'max_edge', MIN_VIEW_EDGE, MAX_VIEW_EDGE)
  const lines: string[] = [], parts: JsonObject[] = [], sources: string[] = []
  for (const [i, request] of requests.entries()) {
    signal?.throwIfAborted()
    const field = `images[${i}]`, { bytes, target } = await readImageFile(request.path, field, paths)
    const view = await viewImage(bytes, { maxEdge, ...(request.crop ? { crop: request.crop } : {}) })
      .catch((error: unknown) => { throw new ValidationError(field, errorMessage(error), request.path) })
    const { crop } = request
    lines.push(`Image ${i + 1}: ${request.path} (${view.format.toUpperCase()}, ${view.sourceWidth}x${view.sourceHeight})`
      + `${crop ? `, crop x=${crop.x} y=${crop.y} ${crop.width}x${crop.height}` : ''}, shown at ${view.width}x${view.height}`)
    parts.push({ type: 'image_url', image_url: { url: `data:${view.image.mediaType};base64,${view.image.data}` } })
    sources.push(target)
  }
  const summary = lines.join('\n')
  return { _multimodal: true, content: [{ type: 'text', text: summary }, ...parts], text_summary: summary, image_paths: sources }
}

async function readImageFile(path: string, field: string, paths: WorkspacePathResolver): Promise<{ readonly bytes: Uint8Array; readonly target: string }> {
  const target = await paths.resolveReadable(path)
  const info = await stat(target).catch((error: unknown) => {
    if (isEnoent(error)) throw new ValidationError(field, 'does not exist', path)
    throw error
  })
  if (!info.isFile()) throw new ValidationError(field, 'is not a regular file', path)
  if (info.size > MAX_IMAGE_FILE_BYTES) throw new ValidationError(field, `is ${info.size} bytes, over the ${MAX_IMAGE_FILE_BYTES}-byte limit`, path)
  return { bytes: await Bun.file(target).bytes(), target }
}

function imageRequests(value: unknown): readonly ImageRequest[] {
  if (!Array.isArray(value) || !value.length || value.length > MAX_IMAGES_PER_VIEW) {
    throw new ValidationError('images', `must list 1 to ${MAX_IMAGES_PER_VIEW} images`)
  }
  return value.map((entry: unknown, i) => {
    if (!isRecord(entry) || typeof entry.path !== 'string' || !entry.path.trim()) throw new ValidationError(`images[${i}].path`, 'must be a file path')
    if (entry.crop === undefined) return { path: entry.path }
    const c: unknown = entry.crop
    if (!isRecord(c) || typeof c.x !== 'number' || typeof c.y !== 'number' || typeof c.width !== 'number' || typeof c.height !== 'number') {
      throw new ValidationError(`images[${i}].crop`, 'must have numeric x, y, width and height')
    }
    return { path: entry.path, crop: { x: c.x, y: c.y, width: c.width, height: c.height } }
  })
}
