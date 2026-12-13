// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { describe, expect, it } from 'vitest'

import { compactBrailleRows, DERAFSH_ANIMATION_FRAME_COUNT, DERAFSH_ANIMATION_FRAME_MS, DERAFSH_KAVIANI_ART, DERAFSH_KAVIANI_COMPACT_ART, DERAFSH_KAVIANI_GLYPH, DERAFSH_KAVIANI_MINI_ART, DERAFSH_KAVIANI_WIDTH, derafshAnimationEnabled, derafshCompactGradientFrame, derafshGradientFrame, derafshGradientPalette, derafshGradientRamp, derafshKaviani, derafshMiniGradientFrame, derafshWavePosition } from '../banner.js'
import { DARK_THEME, LIGHT_THEME } from '../theme.js'

const BRAILLE_DOT_BIT: readonly (readonly [number, number])[] = [[0, 3], [1, 4], [2, 5], [6, 7]]
const allBraille = (art: readonly string[]) => art.every(l => [...l].every(g => /[\u2800-\u28ff]/u.test(g)))
const isBrailleHorizontallySymmetric = (lines: readonly string[]): boolean => {
  for (const line of lines) {
    const cols = [...line], w = cols.length * 2
    for (let dy = 0; dy < 4; dy++) for (let x = 0; x < w; x++) {
      const mx = w - 1 - x
      const lm = (cols[Math.floor(x / 2)]!.codePointAt(0) ?? 0x2800) - 0x2800
      const rm = (cols[Math.floor(mx / 2)]!.codePointAt(0) ?? 0x2800) - 0x2800
      if (Boolean(lm & (1 << BRAILLE_DOT_BIT[dy]![x % 2]!)) !== Boolean(rm & (1 << BRAILLE_DOT_BIT[dy]![mx % 2]!))) return false
    }
  }
  return true
}

describe('Derafsh Kaviani terminal mark', () => {
  it('renders a mathematically symmetrical 20-row Braille Derafsh Kaviani emblem', () => {
    const lines = derafshKaviani(DARK_THEME.color)
    expect(DERAFSH_KAVIANI_GLYPH).toBe('✦'); expect(DERAFSH_KAVIANI_ART).toHaveLength(20); expect(DERAFSH_KAVIANI_WIDTH).toBeGreaterThan(20)
    expect(DERAFSH_KAVIANI_ART.every(l => l.length === DERAFSH_KAVIANI_WIDTH)).toBe(true); expect(allBraille(DERAFSH_KAVIANI_ART)).toBe(true)
    expect(isBrailleHorizontallySymmetric(DERAFSH_KAVIANI_ART)).toBe(true)
    expect(isBrailleHorizontallySymmetric(DERAFSH_KAVIANI_COMPACT_ART)).toBe(true)
    expect(isBrailleHorizontallySymmetric(DERAFSH_KAVIANI_MINI_ART)).toBe(true)
    expect(lines.map(([, text]) => text)).toEqual(DERAFSH_KAVIANI_ART)
    expect(lines.map(([color]) => color)).toEqual(Array.from({ length: 20 }, () => DARK_THEME.color.warn))
  })

  it('keeps skin-provided mark art on the existing markup path', () => {
    expect(derafshKaviani(DARK_THEME.color, '[#abcdef]custom mark[/]')).toEqual([['#abcdef', 'custom mark']])
  })

  it('OR-downsamples pairs of Braille rows without changing the mark width', () => {
    expect(compactBrailleRows(['⣿', '⣿'])).toEqual(['⣿']); expect(compactBrailleRows(['⣿', '⠀'])).toEqual(['⠛']); expect(compactBrailleRows(['⠀', '⣿'])).toEqual(['⣤'])
    expect(DERAFSH_KAVIANI_COMPACT_ART).toHaveLength(10)
    expect(DERAFSH_KAVIANI_COMPACT_ART.every(l => l.length === DERAFSH_KAVIANI_WIDTH)).toBe(true)
    expect(allBraille(DERAFSH_KAVIANI_COMPACT_ART)).toBe(true)
  })

  it('preserves every Derafsh glyph while shifting a cyclic gradient', () => {
    const first = derafshGradientFrame(DARK_THEME.color, 0), next = derafshGradientFrame(DARK_THEME.color, 1)
    expect(first.map(([, t]) => t)).toEqual(DERAFSH_KAVIANI_ART); expect(next.map(([, t]) => t)).toEqual(DERAFSH_KAVIANI_ART)
    expect(new Set(first.map(([c]) => c)).size).toBeGreaterThan(3)
    expect(next.map(([c]) => c)).not.toEqual(first.map(([c]) => c))
    expect(derafshGradientFrame(DARK_THEME.color, DERAFSH_ANIMATION_FRAME_COUNT)).toEqual(first)
    expect(derafshGradientFrame(DARK_THEME.color, -1)).toEqual(derafshGradientFrame(DARK_THEME.color, DERAFSH_ANIMATION_FRAME_COUNT - 1))
  })

  it('moves a fast, non-linear colour wave without moving the art', () => {
    const rows = DERAFSH_KAVIANI_ART.length
    const first = Array.from({ length: rows }, (_, r) => derafshWavePosition(r, rows, 0))
    const next = Array.from({ length: rows }, (_, r) => derafshWavePosition(r, rows, 1))
    expect(DERAFSH_ANIMATION_FRAME_MS).toBeLessThan(100); expect(next).not.toEqual(first)
    expect(first.slice(1).map((p, r) => p - first[r]!).some(s => Math.abs(s - 1 / (rows - 1)) > 0.01)).toBe(true)
    expect(Array.from({ length: rows }, (_, r) => derafshWavePosition(r, rows, DERAFSH_ANIMATION_FRAME_COUNT))).toEqual(first)
    expect(derafshWavePosition(-10, rows, 0)).toBe(derafshWavePosition(0, rows, 0))
    expect(derafshWavePosition(rows + 10, rows, 0)).toBe(derafshWavePosition(rows - 1, rows, 0))
  })

  it('keeps the compact Derafsh on the same animated gradient cycle', () => {
    const first = derafshCompactGradientFrame(DARK_THEME.color, 0), next = derafshCompactGradientFrame(DARK_THEME.color, 1)
    expect(first.map(([, t]) => t)).toEqual(DERAFSH_KAVIANI_COMPACT_ART)
    expect(new Set(first.map(([c]) => c)).size).toBeGreaterThan(3)
    expect(next.map(([c]) => c)).not.toEqual(first.map(([c]) => c))
    expect(derafshCompactGradientFrame(DARK_THEME.color, DERAFSH_ANIMATION_FRAME_COUNT)).toEqual(first)
  })

  it('anchors the gradient in lapis blue, royal purple, and deep azure', () => {
    const palette = derafshGradientPalette(DARK_THEME.color)
    expect(palette).toContain('#6ea8fe'); expect(palette).toContain(DARK_THEME.color.brandGold); expect(palette).toContain(DARK_THEME.color.system)
  })

  it('samples a static wordmark ramp across the palette without repeating hues', () => {
    const ramp = derafshGradientRamp(DARK_THEME.color, 6)
    expect(ramp).toHaveLength(6); expect(new Set(ramp).size).toBe(6); expect(ramp[0]).toBe('#6ea8fe')
    expect(derafshGradientRamp(DARK_THEME.color, 6)).toEqual(ramp)
  })

  it('handles degenerate wordmark lengths', () => {
    expect(derafshGradientRamp(DARK_THEME.color, 0)).toEqual([]); expect(derafshGradientRamp(DARK_THEME.color, -3)).toEqual([]); expect(derafshGradientRamp(DARK_THEME.color, 1)).toEqual(['#6ea8fe'])
  })

  it('animates only in motion-capable interactive terminals', () => {
    expect(derafshAnimationEnabled({}, true)).toBe(true); expect(derafshAnimationEnabled({}, false)).toBe(false)
    expect(derafshAnimationEnabled({ CI: '1' }, true)).toBe(false); expect(derafshAnimationEnabled({ TERM: 'dumb' }, true)).toBe(false)
    expect(derafshAnimationEnabled({ NO_COLOR: '' }, true)).toBe(true); expect(derafshAnimationEnabled({ XERXES_TUI_ANIMATIONS: '0' }, true)).toBe(false)
    expect(derafshAnimationEnabled({ CI: '1', XERXES_TUI_ANIMATIONS: '1' }, true)).toBe(true)
  })
})

describe('mini Derafsh Kaviani emblem', () => {
  it('provides a 5-row Braille Derafsh Kaviani emblem on the Nocturne gradient', () => {
    expect(DERAFSH_KAVIANI_MINI_ART).toHaveLength(5)
    expect(DERAFSH_KAVIANI_MINI_ART.every(l => l.length === DERAFSH_KAVIANI_WIDTH)).toBe(true); expect(allBraille(DERAFSH_KAVIANI_MINI_ART)).toBe(true)
    const dark = derafshMiniGradientFrame(DARK_THEME.color, 0), next = derafshMiniGradientFrame(DARK_THEME.color, 1), light = derafshMiniGradientFrame(LIGHT_THEME.color, 0)
    expect(dark.map(([, t]) => t)).toEqual(DERAFSH_KAVIANI_MINI_ART); expect(new Set(dark.map(([c]) => c)).size).toBeGreaterThan(2)
    expect(next.map(([c]) => c)).not.toEqual(dark.map(([c]) => c))
    expect(light.map(([, t]) => t)).toEqual(DERAFSH_KAVIANI_MINI_ART); expect(light.map(([c]) => c)).not.toEqual(dark.map(([c]) => c))
  })
})
