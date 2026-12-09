// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * One syntax highlighter for the whole renderer: chat code blocks and the
 * file editor both use lowlight (highlight.js grammars). The editor needs the
 * result split into lines, with a token that spans lines (a docstring, a block
 * comment, a template string) keeping its class on every line it covers.
 */

import { common, createLowlight } from 'lowlight'

type LowlightInstance = ReturnType<typeof createLowlight>
let cachedLowlight: LowlightInstance | null = null

/** Lazily register highlight.js common grammars on first syntax-highlight use. */
export function getLowlight(): LowlightInstance {
  if (!cachedLowlight) {
    cachedLowlight = createLowlight(common)
  }
  return cachedLowlight
}
/** Above this, highlighting costs more than it gives; the code stays plain. */
export const HIGHLIGHT_LIMIT = 100_000
const HIGHLIGHT_LINES_CACHE_LIMIT = 64
const highlightLinesCache = new Map<string, LineSpan[][]>()

export interface HastNode {
  readonly type: string
  readonly value?: string
  readonly properties?: { readonly className?: unknown }
  readonly children?: readonly HastNode[]
}

export function classOf(value: unknown): string | undefined {
  if (Array.isArray(value)) return value.filter((item): item is string => typeof item === 'string').join(' ') || undefined
  return typeof value === 'string' ? value : undefined
}

export interface LineSpan { readonly text: string; readonly className?: string }

/**
 * The code as lines of classed spans, or null when the language is unknown,
 * the file is too large, or the grammar throws (the caller then falls back).
 * The spans of line N concatenate back to exactly line N of the input.
 */
export function highlightLines(code: string, language: string): LineSpan[][] | null {
  const lang = language.toLowerCase()
  if (!lang || code.length > HIGHLIGHT_LIMIT) return null
  const hl = getLowlight()
  if (!hl.registered(lang)) return null
  const cacheKey = `${lang}\0${code}`
  const cached = highlightLinesCache.get(cacheKey)
  if (cached !== undefined) {
    highlightLinesCache.delete(cacheKey)
    highlightLinesCache.set(cacheKey, cached)
    return cached
  }
  let nodes: readonly HastNode[]
  try { nodes = hl.highlight(lang, code).children } catch { return null }
  const lines: LineSpan[][] = [[]]
  const walk = (list: readonly HastNode[], classes: string): void => {
    for (const node of list) {
      if (node.type === 'text') {
        const parts = (node.value ?? '').split('\n')
        parts.forEach((part, index) => {
          if (index > 0) lines.push([])
          if (part) lines[lines.length - 1]!.push(classes ? { text: part, className: classes } : { text: part })
        })
      } else if (node.type === 'element') {
        const own = classOf(node.properties?.className)
        walk(node.children ?? [], own ? (classes ? `${classes} ${own}` : own) : classes)
      }
    }
  }
  walk(nodes, '')
  if (highlightLinesCache.size >= HIGHLIGHT_LINES_CACHE_LIMIT) {
    const oldest = highlightLinesCache.keys().next().value
    if (oldest !== undefined) highlightLinesCache.delete(oldest)
  }
  highlightLinesCache.set(cacheKey, lines)
  return lines
}
