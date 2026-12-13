// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
// Theme-aware native SyntaxStyle cache for <markdown>/<code>.
import { SyntaxStyle } from '@opentui/core'
import type { Theme } from '../theme.js'
import { toRenderableColor } from './primitives.js'

const cache = new Map<string, SyntaxStyle>()
const col = (s: string) => toRenderableColor(s)

const paletteKey = ({ color: c, ds: d }: Theme): string =>
  [c.text, c.primary, c.accent, c.muted, c.system, c.toolName, c.completionBg, c.border, c.ok, c.warn, c.diffAddedWord, c.diffRemovedWord, d.strong, d.title, d.secondary, d.card].join('|')

export function getSyntaxStyle(t: Theme): SyntaxStyle {
  const key = paletteKey(t)
  const existing = cache.get(key)
  if (existing) return existing

  const { color: c, ds: d } = t
  const heading = { bold: true, fg: col(c.accent) }, strong = { bold: true, fg: col(d.strong) }
  const mutedItalic = { dim: true, fg: col(c.muted), italic: true }, link = { fg: col(c.accent), underline: true }
  const accent = { fg: col(c.accent) }, warn = { fg: col(c.warn) }, primary = { fg: col(c.primary) }

  const style = SyntaxStyle.fromStyles({
    default: { fg: col(c.text) },
    'markup.heading': heading, 'markup.heading.1': heading, 'markup.heading.2': heading, 'markup.heading.3': heading,
    'markup.bold': strong, 'markup.strong': strong, 'markup.italic': { fg: col(d.secondary), italic: true },
    'markup.raw': accent, 'markup.raw.block': { bg: col(d.card), fg: col(c.text) },
    'markup.link': link, 'markup.link.label': accent, 'markup.link.url': link,
    'markup.list': { fg: col(d.secondary) }, 'markup.quote': mutedItalic, 'markup.separator': { fg: col(c.border) },
    code: { bg: col(c.completionBg), fg: col(c.text) }, comment: mutedItalic, string: { fg: col(c.ok) },
    constant: warn, number: warn, keyword: { fg: col(c.system) }, function: accent, constructor: accent,
    type: { fg: col(c.toolName) }, property: primary, operator: primary, punctuation: { fg: col(c.muted) },
    variable: { fg: col(c.text) }, inserted: { fg: col(c.diffAddedWord) }, deleted: { fg: col(c.diffRemovedWord) }
  })
  if (cache.size >= 32) cache.clear()
  cache.set(key, style)
  return style
}
