// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { copyTurnOutcome } from '../types/turnOutcome.js'
import type { ChatMessage } from '../types/messages.js'
import { safeSlicePrefix } from './failureSalientPreview.js'
import { isRecord } from './shared.js'

export const SCREENSHOT_RESULT_PREFIX = '{"_multimodal":true'
export const SCREENSHOT_OMITTED_PREFIX = '[screenshot omitted:'
export interface ScreenshotParts { readonly text: string; readonly images: readonly { readonly mediaType: string; readonly data: string }[] }

const CAPTURE_DIMENSIONS_RE = /Screen capture:\s*(\d+)\s*x\s*(\d+)/
const DATA_URL_RE = /^data:(image\/[a-z0-9+.-]+);base64,([A-Za-z0-9+/=\r\n]+)$/i
const BASE64_RE = /;base64,([A-Za-z0-9+/=\r\n]+)/
/** Element lists of an old capture are stale, so they go with the image. Any other text stays. */
const CAPTURE_TEXT_RE = /^(?:Screen capture|Action): /
const REOPEN_RE = /^\[screenshot omitted:[^\n]*?; reopen with ViewImage: (\[[^\n]*\])\]/
const DEFAULT_IMAGE_BUDGET = 8, MAX_IMAGE_BUDGET = 12, CONTEXT_TOKENS_PER_IMAGE = 20_000
const MAX_INLINE_IMAGE_CHARS = 20_000_000

/** How many recent images stay in the conversation: about a tenth of the context window. */
export const imageBudget = (contextWindow?: number): number =>
  contextWindow === undefined || !Number.isFinite(contextWindow) || contextWindow <= 0 ? DEFAULT_IMAGE_BUDGET
    : Math.min(MAX_IMAGE_BUDGET, Math.max(1, Math.floor(contextWindow / CONTEXT_TOKENS_PER_IMAGE)))

export const isScreenshotToolResult = (content: unknown): content is string =>
  typeof content === 'string' && content.startsWith(SCREENSHOT_RESULT_PREFIX)

/**
 * Replace the oldest image results with notes once the budget is exceeded. The newest result always stays whole.
 * It drops to half the budget at once: each change to an old message makes the provider reprocess everything after it.
 */
export function supersedeScreenshotToolResults(messages: ChatMessage[], maxImages = DEFAULT_IMAGE_BUDGET): number {
  const shots: { readonly index: number; readonly images: number; readonly chars: number }[] = []
  for (const [index, m] of messages.entries()) {
    if (m.role !== 'tool' || !isScreenshotToolResult(m.content)) continue
    // Quotes inside text are escaped, so this only matches real image parts.
    shots.push({ index, images: Math.max(1, m.content.split('"type":"image_url"').length - 1), chars: m.content.length })
  }
  let images = shots.reduce((sum, s) => sum + s.images, 0), chars = shots.reduce((sum, s) => sum + s.chars, 0), superseded = 0
  if (images <= maxImages && chars <= MAX_INLINE_IMAGE_CHARS) return 0
  const target = Math.max(1, Math.floor(maxImages / 2))
  for (const shot of shots.slice(0, -1)) {
    if (images <= target && chars <= MAX_INLINE_IMAGE_CHARS / 2) break
    const m = messages[shot.index]
    if (m?.role !== 'tool') continue
    messages[shot.index] = copyTurnOutcome(m, { ...m, content: omittedScreenshotMarker(m.content, Number.MAX_SAFE_INTEGER) })
    images -= shot.images; chars -= shot.chars; superseded += 1
  }
  return superseded
}

function parseEnvelope(content: string): { readonly summary: string; readonly texts: string[]; readonly hrefs: string[]; readonly paths: string[] } | undefined {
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
  return { summary: typeof parsed.text_summary === 'string' ? parsed.text_summary : '', texts, hrefs, paths: strings(parsed.image_paths) }
}

const strings = (value: unknown): string[] => Array.isArray(value) ? value.filter((v): v is string => typeof v === 'string' && v !== '') : []

/** Files an image result, or the note left in its place, can be viewed from again. */
export function savedImagePaths(content: unknown): string[] {
  if (isScreenshotToolResult(content)) return parseEnvelope(content)?.paths ?? []
  const listed = typeof content === 'string' ? REOPEN_RE.exec(content)?.[1] : undefined
  if (!listed) return []
  try { return strings(JSON.parse(listed)) } catch { return [] }
}

/** Change only the text of an image result, for example to shorten it. The images are untouched. */
export function withResultText(content: string, change: (text: string) => string): string {
  let parsed: unknown
  try { parsed = JSON.parse(content) } catch { return content }
  if (!isRecord(parsed) || typeof parsed.text_summary !== 'string' || !Array.isArray(parsed.content)) return content
  const text = change(parsed.text_summary)
  if (text === parsed.text_summary) return content
  const images = parsed.content.filter(part => !isRecord(part) || part.type !== 'text')
  return JSON.stringify({ ...parsed, content: [{ type: 'text', text }, ...images], text_summary: text })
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

export function omittedScreenshotMarker(content: string, maxTextChars = 1_000): string {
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
  const size = dims ?? (env && env.hrefs.length > 1 ? `${env.hrefs.length} images` : 'unknown dimensions')
  const reopen = env?.paths.length ? `; reopen with ViewImage: ${JSON.stringify(env.paths)}` : ''
  const marker = `[screenshot omitted: ${bytes === undefined ? 'unknown bytes' : `${bytes} bytes`}, ${size}${reopen}]`
  const text = env && !CAPTURE_TEXT_RE.test(env.summary) ? env.summary : ''
  return text ? `${marker}\n${text.length > maxTextChars ? `${safeSlicePrefix(text, maxTextChars)}…` : text}` : marker
}
