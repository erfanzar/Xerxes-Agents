// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { testRender } from '@opentui/react/test-utils'
import { act } from 'react'
import { describe, expect, it } from 'vitest'

import {
  DERAFSH_EMBLEM_DIMENSIONS,
  DerafshEmblem,
  buildDerafshSubpixels,
  compileHalfBlockGrid,
  type DerafshEmblemSize
} from '../opentui/derafshEmblem.js'
import { DARK_THEME, LIGHT_THEME, themeForAppearance } from '../theme.js'

const renderFrame = async (node: JSX.Element, width: number, height: number): Promise<string> => {
  const setup = await testRender(node, { height, width })
  try {
    await setup.flush()
    return setup.captureCharFrame()
  } finally {
    act(() => setup.renderer.destroy())
  }
}

describe('DerafshEmblem (official Xerxes celestial Simurgh logo)', () => {
  const sizes: readonly DerafshEmblemSize[] = ['full', 'compact', 'mini']

  it.each(sizes)('builds a %s 1:1 square half-block pixel matrix in the official amethyst palette', size => {
    const { cols, rows } = DERAFSH_EMBLEM_DIMENSIONS[size]
    const darkPixels = buildDerafshSubpixels(size, DARK_THEME)
    const lightPixels = buildDerafshSubpixels(size, LIGHT_THEME)

    expect(darkPixels).toHaveLength(rows * 2)
    expect(darkPixels.every(row => row.length === cols)).toBe(true)
    expect(lightPixels).toHaveLength(rows * 2)
    expect(lightPixels.every(row => row.length === cols)).toBe(true)

    const darkColors = new Set(darkPixels.flat().filter((c): c is string => Boolean(c)))
    const lightColors = new Set(lightPixels.flat().filter((c): c is string => Boolean(c)))
    expect(darkColors.size).toBeGreaterThanOrEqual(12)
    expect(lightColors.size).toBeGreaterThanOrEqual(12)

    // Verify official amethyst/violet hue family (blue & red channels lead green across the ramp).
    for (const hex of [...darkColors, ...lightColors]) {
      const n = Number.parseInt(hex.slice(1), 16)
      const r = (n >> 16) & 0xff
      const g = (n >> 8) & 0xff
      const b = n & 0xff
      expect(b).toBeGreaterThan(g)
      expect(r).toBeGreaterThan(g)
    }

    // Verify compiled half-block grid has exact terminal dimensions and non-empty art on every row.
    const compiled = compileHalfBlockGrid(darkPixels)
    expect(compiled).toHaveLength(rows)
    for (const rowRuns of compiled) {
      const rowText = rowRuns.map(run => run.text).join('')
      expect(rowText).toHaveLength(cols)
      expect(rowText).toMatch(/[▀▄█]/)
      expect(rowText).toMatch(/^[ ▀▄█]+$/)
      for (const run of rowRuns) {
        if (run.text.trim() === '') {
          expect(run.fg).toBeUndefined()
          expect(run.bg).toBeUndefined()
        }
      }
    }
  })

  it('renders crisp truecolor half-block glyphs across full, compact, and mini sizes', async () => {
    for (const size of sizes) {
      const { cols, rows } = DERAFSH_EMBLEM_DIMENSIONS[size]
      const frame = await renderFrame(<DerafshEmblem size={size} t={DARK_THEME} />, cols + 4, rows + 2)
      expect(frame).toMatch(/[▀▄█]/)
      expect(frame.split('\n').filter(line => /[▀▄█]/.test(line))).toHaveLength(rows)
    }
  })

  it('keeps empty outer cells 100% transparent on transparent dark and light themes', async () => {
    for (const base of [DARK_THEME, LIGHT_THEME]) {
      const transparent = themeForAppearance(base, 'transparent')
      const { cols, rows } = DERAFSH_EMBLEM_DIMENSIONS.full
      const setup = await testRender(<DerafshEmblem size="full" t={transparent} />, {
        height: rows + 2,
        width: cols + 4
      })
      try {
        await setup.flush()
        const captured = (
          setup as unknown as {
            captureSpans: () => { lines: { spans: { bg?: { buffer: Record<string, number> }; text: string }[] }[] }
          }
        ).captureSpans()
        const emptyLeading = captured.lines[0]?.spans.filter(span => span.text.trim() === '') ?? []
        expect(emptyLeading.length).toBeGreaterThan(0)
        for (const span of emptyLeading) {
          expect(span.bg?.buffer['3'] ?? 0).toBe(0)
        }
      } finally {
        act(() => setup.renderer.destroy())
      }
    }
  })
})
