// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { viewImage } from '../core/imageView.js'
import { errorMessage } from '../core/parse.js'
import { saveScratchImage } from '../runtime/sessionScratch.js'
import type { JsonObject } from '../types/toolCalls.js'
import type { MCPToolCallResult } from './types.js'

export const MAX_RESULT_IMAGES = 8

/**
 * Tool result text for the model. Image blocks become real images in the envelope every provider adapter understands,
 * and their base64 never appears in the text, including copies a server repeats in structuredContent.
 */
export async function renderMcpResult(result: MCPToolCallResult, scratch?: string): Promise<string> {
  const labels = new Map<string, string>(), parts: JsonObject[] = [], paths: string[] = []
  for (const block of result.content) {
    if (block.type !== 'image' || !block.data || labels.has(block.data)) continue
    if (parts.length >= MAX_RESULT_IMAGES) {
      labels.set(block.data, `[image not shown: only the first ${MAX_RESULT_IMAGES} images of a result are attached]`)
      continue
    }
    try {
      const bytes = Buffer.from(block.data, 'base64'), view = await viewImage(bytes)
      // The attached copy may be smaller, so keep the original for cropping into detail.
      const path = scratch && keepOriginal(scratch, bytes, `image/${view.format}`)
      parts.push({ type: 'image_url', image_url: { url: `data:${view.image.mediaType};base64,${view.image.data}` } })
      if (path) paths.push(path)
      labels.set(block.data, `[attached image ${parts.length}, shown at ${view.width}x${view.height}${path ? `; original ${view.sourceWidth}x${view.sourceHeight} at ${path}, crop it with ViewImage` : ''}]`)
    } catch (error) { labels.set(block.data, `[image not shown: it ${errorMessage(error)}]`) }
  }
  const text = JSON.stringify(result, (_key, value: unknown) => typeof value === 'string' ? labels.get(value) ?? value : value)
  if (!parts.length) return text
  return JSON.stringify({
    _multimodal: true, content: [{ type: 'text', text }, ...parts], text_summary: text,
    ...(paths.length === parts.length ? { image_paths: paths } : {}),
  })
}

function keepOriginal(scratch: string, bytes: Uint8Array, mediaType: string): string | undefined {
  try { return saveScratchImage(scratch, bytes, mediaType) } catch (error) {
    console.error(`Could not keep an MCP image for later viewing: ${errorMessage(error)}`)
    return undefined
  }
}

/** Failure text without image data. */
export const mcpErrorText = (result: MCPToolCallResult): string =>
  JSON.stringify({ ...result, content: result.content.map(c => c.type === 'image' ? { type: c.type, mimeType: c.mimeType } : c) })
