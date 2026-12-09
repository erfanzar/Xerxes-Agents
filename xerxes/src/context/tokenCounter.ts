// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { screenshotParts } from './screenshotSuperseder.js'

export type TokenCountInput = string | readonly Record<string, unknown>[]

/** Provider-aware token estimator with a deterministic dependency-free fallback. */
export class ProviderTokenCounter {
  static countTokensForProvider(input: TokenCountInput, provider?: string, model?: string): number {
    const text = typeof input === 'string' ? input : this.messagesToText(input)
    const resolved = provider ?? (model ? this.detectProvider(model) : undefined)
    const fallback = estimateTextTokens(text)
    const images = typeof input === 'string' ? 0 : countImageParts(input) * TOKENS_PER_IMAGE
    return (resolved === 'google' ? Math.ceil(fallback * 1.1) : fallback) + images
  }

  /** No model-name guessing: only an explicit `provider/model` prefix names the provider. */
  static detectProvider(model: string): string | undefined {
    const slash = model.indexOf('/')
    return slash > 0 ? model.slice(0, slash).toLowerCase() : undefined
  }


  static messagesToText(messages: readonly Record<string, unknown>[]): string {
    return messages.map(message => {
      const role = typeof message.role === 'string' ? message.role : ''
      const parts = [`${role}: ${contentToText(message.content)}`]
      // tool_calls arguments are often the largest payload in a window; count every
      // additional token-bearing field instead of silently treating it as free.
      for (const [key, value] of Object.entries(message)) {
        if (key === 'role' || key === 'content' || value === undefined || value === null) {
          continue
        }
        const serialized = contentToText(value)
        if (serialized) {
          parts.push(`${key}=${serialized}`)
        }
      }
      return parts.join(' ')
    }).join('\n')
  }
}

export interface SmartTokenCounterOptions {
  readonly model?: string
  readonly provider?: string
}

export class SmartTokenCounter {
  readonly model: string | undefined
  readonly provider: string | undefined

  constructor(options: SmartTokenCounterOptions = {}) {
    this.model = options.model
    this.provider = options.provider ?? (options.model ? ProviderTokenCounter.detectProvider(options.model) : undefined)
  }

  countRemainingCapacity(input: TokenCountInput, maxTokens: number): number {
    return Math.max(0, maxTokens - this.countTokens(input))
  }

  countTokens(input: TokenCountInput): number {
    return ProviderTokenCounter.countTokensForProvider(input, this.provider, this.model)
  }

  estimateCompressionRatio(original: string, compressed: string): number {
    const originalTokens = this.countTokens(original)
    return originalTokens === 0 ? 0 : 1 - this.countTokens(compressed) / originalTokens
  }
}

/**
 * Estimated tokens for one image part, whatever its encoded size.
 *
 * Providers bill an image by its pixels after their own downscaling, not by
 * its base64 payload: Anthropic caps an image near 1.15 MP (~1,600 tokens) and
 * OpenAI's high-detail tiling stays below that. Counting the data URL as text
 * priced a 300 KB screenshot at ~100K tokens, so the compaction check failed
 * every turn that carried one and calibration collapsed to its floor.
 */
const TOKENS_PER_IMAGE = 1_600

const IMAGE_PART_PLACEHOLDER = '[image]'

/** OpenAI `image_url`/`input_image` and Anthropic/MCP `image` content parts. */
function isImagePart(value: unknown): boolean {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false
  const type = (value as Record<string, unknown>).type
  return type === 'image_url' || type === 'image' || type === 'input_image'
}

function countImageParts(value: unknown): number {
  if (typeof value === 'string') return screenshotParts(value)?.images.length ?? 0
  if (isImagePart(value)) return 1
  if (Array.isArray(value)) return value.reduce((total: number, item) => total + countImageParts(item), 0)
  if (!value || typeof value !== 'object') return 0
  let total = 0
  for (const item of Object.values(value)) total += countImageParts(item)
  return total
}

function contentToText(value: unknown): string {
  if (typeof value === 'string') {
    const shot = screenshotParts(value)
    if (!shot) return value
    const placeholders = Array.from({ length: shot.images.length }, () => IMAGE_PART_PLACEHOLDER).join(' ')
    return `${shot.text} ${placeholders}`.trim()
  }
  if (isImagePart(value)) return IMAGE_PART_PLACEHOLDER
  if (Array.isArray(value)) return value.map(contentToText).join(' ')
  if (value === undefined || value === null) return ''
  // Image parts nested in a structured value (a tool result's content array)
  // are priced by countImageParts, so their payload must not be counted again.
  return JSON.stringify(value, (_key, item: unknown) => isImagePart(item) ? IMAGE_PART_PLACEHOLDER : item)
}

/**
 * CJK code-point ranges counted individually by the estimator: CJK punctuation
 * and symbols (U+3000-U+303F), Hiragana (U+3040-U+309F), Katakana
 * (U+30A0-U+30FF), Han unified ideographs Extension A (U+3400-U+4DBF) and the
 * URO (U+4E00-U+9FFF), Hangul syllables (U+AC00-U+D7AF), compatibility
 * ideographs (U+F900-U+FAFF), and fullwidth forms (U+FF00-U+FFEF).
 */
const CJK_CODE_POINT_PATTERN =
  /[\u3000-\u303f\u3040-\u309f\u30a0-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]/gu
const CJK_TEST_PATTERN =
  /[\u3000-\u303f\u3040-\u309f\u30a0-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]/u
const LEXICAL_TOKEN_PATTERN = /\p{L}+[\p{L}\p{N}_-]*|\p{N}+|[^\s\p{L}\p{N}]+/gu

const TOKENS_PER_CJK_CODE_POINT = 0.75

/**
 * Single-pass zero-allocation ASCII lexical counter matching
 * `/\p{L}+[\p{L}\p{N}_-]*|\p{N}+|[^\s\p{L}\p{N}]+/gu` exactly.
 * Returns `-1` immediately if any non-ASCII code unit (>= 128) is encountered.
 */
function countAsciiLexicalTokens(text: string): number {
  const len = text.length
  let i = 0
  let count = 0
  while (i < len) {
    const c = text.charCodeAt(i)
    if (c >= 128) return -1
    // ASCII whitespace: space (32), \t (9), \n (10), \v (11), \f (12), \r (13)
    if (c === 32 || (c >= 9 && c <= 13)) {
      i += 1
      continue
    }
    // ASCII letter: A-Z (65-90) or a-z (97-122)
    if ((c >= 65 && c <= 90) || (c >= 97 && c <= 122)) {
      count += 1
      i += 1
      while (i < len) {
        const n = text.charCodeAt(i)
        if (n >= 128) return -1
        if (
          (n >= 65 && n <= 90) ||
          (n >= 97 && n <= 122) ||
          (n >= 48 && n <= 57) ||
          n === 95 ||
          n === 45
        ) {
          i += 1
        } else {
          break
        }
      }
      continue
    }
    // ASCII digit: 0-9 (48-57)
    if (c >= 48 && c <= 57) {
      count += 1
      i += 1
      while (i < len) {
        const n = text.charCodeAt(i)
        if (n >= 128) return -1
        if (n >= 48 && n <= 57) i += 1
        else break
      }
      continue
    }
    // Run of ASCII punctuation/symbols (non-space, non-letter, non-digit)
    count += 1
    i += 1
    while (i < len) {
      const n = text.charCodeAt(i)
      if (n >= 128) return -1
      if (
        n === 32 ||
        (n >= 9 && n <= 13) ||
        (n >= 65 && n <= 90) ||
        (n >= 97 && n <= 122) ||
        (n >= 48 && n <= 57)
      ) {
        break
      }
      i += 1
    }
  }
  return count
}

function countUnicodeLexicalTokens(text: string): number {
  LEXICAL_TOKEN_PATTERN.lastIndex = 0
  let count = 0
  while (LEXICAL_TOKEN_PATTERN.exec(text) !== null) {
    count += 1
  }
  return count
}

function countCjkCodePoints(text: string): number {
  CJK_CODE_POINT_PATTERN.lastIndex = 0
  let count = 0
  while (CJK_CODE_POINT_PATTERN.exec(text) !== null) {
    count += 1
  }
  return count
}

/**
 * Deterministic provider-independent token estimate.
 *
 * Formula:
 * 1. Baseline (legacy behavior, unchanged): the number of lexical tokens
 *    (word/number runs count one each, a run of punctuation/symbols counts
 *    once per run), floored at 1 and at `ceil(text.length / 4)`.
 * 2. Script-aware correction: each CJK code point (ranges documented on
 *    {@link CJK_CODE_POINT_PATTERN}) contributes ~0.75 tokens via
 *    `ceil(cjkCodePoints * 0.75)` because lexical splitting would otherwise
 *    charge a whole Han/Hangul/Kana paragraph as one token (~4x undercount).
 * 3. Result: `max(baseline, cjkContribution + nonCjkBaseline)` where
 *    nonCjkBaseline re-applies the baseline heuristic to the text with CJK
 *    code points removed. Inputs without CJK characters therefore keep their
 *    exact previous estimates; empty input still estimates 0.
 */
export function estimateTextTokens(text: string): number {
  if (!text) return 0
  const asciiLexical = countAsciiLexicalTokens(text)
  if (asciiLexical >= 0) {
    // Pure ASCII has zero CJK code points by definition.
    return Math.max(1, asciiLexical, Math.ceil(text.length / 4))
  }
  const baseline = heuristicEstimate(text)
  if (!CJK_TEST_PATTERN.test(text)) {
    return baseline
  }
  const cjkCount = countCjkCodePoints(text)
  const cjkContribution = Math.ceil(cjkCount * TOKENS_PER_CJK_CODE_POINT)
  const nonCjkText = text.replace(CJK_CODE_POINT_PATTERN, '')
  return Math.max(baseline, cjkContribution + heuristicEstimate(nonCjkText))
}

/** Lexical-token plus chars-per-4 estimate for a single script run. */
function heuristicEstimate(text: string): number {
  if (!text) return 0
  const asciiLexical = countAsciiLexicalTokens(text)
  const lexical = asciiLexical >= 0 ? asciiLexical : countUnicodeLexicalTokens(text)
  return Math.max(1, lexical, Math.ceil(text.length / 4))
}
