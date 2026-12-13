// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { copyTurnOutcome } from '../types/turnOutcome.js'
import type { ChatMessage } from '../types/messages.js'
import { isRecord } from './shared.js'

export const SCREENSHOT_RESULT_PREFIX = '{"_multimodal":true'
export const SCREENSHOT_OMITTED_PREFIX = '[screenshot omitted:'
export interface ScreenshotParts { readonly text: string; readonly images: readonly { readonly mediaType: string; readonly data: string }[] }

const CAPTURE_DIMENSIONS_RE = /Screen capture:\s*(\d+)\s*x\s*(\d+)/
const DATA_URL_RE = /^data:(image\/[a-z0-9+.-]+);base64,([A-Za-z0-9+/=\r\n]+)$/i
const BASE64_RE = /;base64,([A-Za-z0-9+/=\r\n]+)/

export const isScreenshotToolResult = (content: unknown): content is string =>
  typeof content === 'string' && content.startsWith(SCREENSHOT_RESULT_PREFIX)

export function supersedeScreenshotToolResults(messages: ChatMessage[]): number {
  const indexes: number[] = []
  for (let i = 0; i < messages.length; i += 1) if (messages[i]?.role === 'tool' && isScreenshotToolResult(messages[i]!.content)) indexes.push(i)
  let superseded = 0
  for (let i = 0; i < indexes.length - 1; i += 1) {
    const idx = indexes[i]!
    const m = messages[idx]
    if (m?.role !== 'tool') continue
    messages[idx] = copyTurnOutcome(m, { ...m, content: omittedScreenshotMarker(m.content) })
    superseded += 1
  }
  return superseded
}

function parseEnvelope(content: string): { readonly summary: string; readonly texts: string[]; readonly hrefs: string[] } | undefined {
  let parsed: unknown
  try { parsed = JSON.parse(content) } catch { return undefined }
  if (!isRecord(parsed)) return undefined
  const texts: string[] = []; const hrefs: string[] = []
  if (Array.isArray(parsed.content)) {
    for (const part of parsed.content) {
      if (!isRecord(part)) continue
      if (part.type === 'text' && typeof part.text === 'string') texts.push(part.text)
      if (isRecord(part.image_url) && typeof part.image_url.url === 'string') hrefs.push(part.image_url.url)
    }
  }
  return { summary: typeof parsed.text_summary === 'string' ? parsed.text_summary : '', texts, hrefs }
}

export function screenshotParts(content: unknown): ScreenshotParts | undefined {
  if (!isScreenshotToolResult(content)) return undefined
  const env = parseEnvelope(content)
  if (!env) return undefined
  const images: { mediaType: string; data: string }[] = []
  for (const href of env.hrefs) {
    const m = DATA_URL_RE.exec(href)
    if (m?.[1] && m[2]) images.push({ mediaType: m[1].toLowerCase(), data: m[2].replaceAll(/\s/g, '') })
  }
  return images.length ? { text: (env.summary || env.texts.join('\n')) || 'Screen capture', images } : undefined
}

export function omittedScreenshotMarker(content: string): string {
  if (content.startsWith(SCREENSHOT_OMITTED_PREFIX)) return content
  let bytes: number | undefined; let dims: string | undefined
  const env = parseEnvelope(content)
  if (env) {
    const d = CAPTURE_DIMENSIONS_RE.exec(env.summary)
    if (d?.[1] && d[2]) dims = `${d[1]}x${d[2]}`
    for (const href of env.hrefs) {
      const b64 = BASE64_RE.exec(href)?.[1]?.replaceAll(/\s/g, '')
      if (b64) bytes = (bytes ?? 0) + Math.floor((b64.length * 3) / 4)
    }
  }
  return `[screenshot omitted: ${bytes === undefined ? 'unknown bytes' : `${bytes} bytes`}, ${dims ?? 'unknown dimensions'}]`
}
