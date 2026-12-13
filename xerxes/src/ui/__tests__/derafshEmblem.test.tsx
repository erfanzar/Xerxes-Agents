// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { describe, expect, it } from 'vitest'
import { DERAFSH_EMBLEM_DIMENSIONS, DerafshEmblem, buildDerafshSubpixels, compileHalfBlockGrid, type DerafshEmblemSize } from '../opentui/derafshEmblem.js'
import { DARK_THEME, LIGHT_THEME, themeForAppearance } from '../theme.js'
import { frameText, withScreen } from './support/overlayRenderHarness.js'

describe('DerafshEmblem (official Xerxes celestial Simurgh logo)', () => {
  const sizes: readonly DerafshEmblemSize[] = ['full', 'compact', 'mini']

  it.each(sizes)('builds a %s 1:1 square half-block pixel matrix in the official amethyst palette', size => {
    const { cols, rows } = DERAFSH_EMBLEM_DIMENSIONS[size]
    const dark = buildDerafshSubpixels(size, DARK_THEME), light = buildDerafshSubpixels(size, LIGHT_THEME)
    for (const pixels of [dark, light]) { expect(pixels).toHaveLength(rows * 2); expect(pixels.every(r => r.length === cols)).toBe(true) }
    const darkColors = new Set(dark.flat().filter((c): c is string => Boolean(c))), lightColors = new Set(light.flat().filter((c): c is string => Boolean(c)))
    expect(darkColors.size).toBeGreaterThanOrEqual(12); expect(lightColors.size).toBeGreaterThanOrEqual(12)
    for (const hex of [...darkColors, ...lightColors]) {
      const n = Number.parseInt(hex.slice(1), 16), g = (n >> 8) & 0xff
      expect(n & 0xff).toBeGreaterThan(g); expect((n >> 16) & 0xff).toBeGreaterThan(g)
    }
    const compiled = compileHalfBlockGrid(dark)
    expect(compiled).toHaveLength(rows)
    for (const rowRuns of compiled) {
      const rowText = rowRuns.map(run => run.text).join('')
      expect(rowText).toHaveLength(cols); expect(rowText).toMatch(/[▀▄█]/); expect(rowText).toMatch(/^[ ▀▄█]+$/)
      for (const run of rowRuns) if (run.text.trim() === '') { expect(run.fg).toBeUndefined(); expect(run.bg).toBeUndefined() }
    }
  })

  it('renders crisp truecolor half-block glyphs across full, compact, and mini sizes', async () => {
    for (const size of sizes) {
      const { cols, rows } = DERAFSH_EMBLEM_DIMENSIONS[size]
      const frame = await withScreen(<DerafshEmblem size={size} t={DARK_THEME} />, async ({ screen }) => frameText(screen), { height: rows + 2, width: cols + 4 })
      expect(frame).toMatch(/[▀▄█]/); expect(frame.split('\n').filter(line => /[▀▄█]/.test(line))).toHaveLength(rows)
    }
  })

  it('keeps empty outer cells 100% transparent on transparent dark and light themes', async () => {
    const { cols, rows } = DERAFSH_EMBLEM_DIMENSIONS.full
    for (const base of [DARK_THEME, LIGHT_THEME]) {
      await withScreen(<DerafshEmblem size="full" t={themeForAppearance(base, 'transparent')} />, async ({ screen }) => {
        const captured = (screen as unknown as { captureSpans: () => { lines: { spans: { bg?: { buffer: Record<string, number> }; text: string }[] }[] } }).captureSpans()
        const emptyLeading = captured.lines[0]?.spans.filter(span => span.text.trim() === '') ?? []
        expect(emptyLeading.length).toBeGreaterThan(0)
        for (const span of emptyLeading) expect(span.bg?.buffer['3'] ?? 0).toBe(0)
      }, { height: rows + 2, width: cols + 4 })
    }
  })
})
