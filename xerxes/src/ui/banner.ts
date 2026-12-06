// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
//
// Code-native terminal art for Xerxes. The default mark is the supplied
// Xerxes Derafsh Kaviani glyph. Keep the original Braille-pixel payload intact
// so the visual identity is not silently replaced by a generic ornament.

import {
  DARK_DERAFSH_AZURE,
  DARK_DERAFSH_BLUE,
  DARK_DERAFSH_BRIDGE,
  DARK_DERAFSH_PURPLE,
  LIGHT_DERAFSH_AZURE,
  LIGHT_DERAFSH_BLUE,
  LIGHT_DERAFSH_BRIDGE,
  LIGHT_DERAFSH_PURPLE,
  type ThemeColors
} from './theme.js'

export type ArtLine = [color: string, text: string]

const RICH_RE = /\[(?:bold\s+)?(?:dim\s+)?(#(?:[0-9a-fA-F]{3,8}))\]([\s\S]*?)(\[\/\])/g

export function parseRichMarkup(markup: string): ArtLine[] {
  const lines: ArtLine[] = []
  for (const raw of markup.split('\n')) {
    const trimmed = raw.trimEnd()
    if (!trimmed) {
      lines.push(['', ' '])
      continue
    }
    const matches = [...trimmed.matchAll(RICH_RE)]
    if (!matches.length) {
      lines.push(['', trimmed])
      continue
    }
    let cursor = 0
    for (const match of matches) {
      const before = trimmed.slice(cursor, match.index)
      if (before) {
        lines.push(['', before])
      }
      lines.push([match[1]!, match[2]!])
      cursor = match.index! + match[0].length
    }
    if (cursor < trimmed.length) {
      lines.push(['', trimmed.slice(cursor)])
    }
  }
  return lines
}

const BRAILLE_BASE = 0x2800
const BRAILLE_LAST = 0x28ff
const BRAILLE_COLUMN_BITS = [
  [0, 1, 2, 6],
  [3, 4, 5, 7]
] as const

const BRAILLE_DOT_BIT: readonly (readonly [number, number])[] = [
  [0, 3],
  [1, 4],
  [2, 5],
  [6, 7]
]

/**
 * Procedural 2x4 Braille subpixel canvas that mirrors every plotted dot
 * horizontally (`x` and `W - 1 - x`), guaranteeing exact left-right symmetry
 * with zero stray orphan dots across all three Derafsh Kaviani emblem sizes.
 */
class SymmetricBrailleCanvas {
  readonly width: number
  readonly height: number
  private readonly dots: Uint8Array

  constructor(cols: number, rows: number) {
    this.width = cols * 2
    this.height = rows * 4
    this.dots = new Uint8Array(this.width * this.height)
  }

  set(x: number, y: number, on = true): void {
    const ix = Math.round(x)
    const iy = Math.round(y)
    if (ix < 0 || ix >= this.width || iy < 0 || iy >= this.height) {
      return
    }
    const v = on ? 1 : 0
    this.dots[iy * this.width + ix] = v
    this.dots[iy * this.width + (this.width - 1 - ix)] = v
  }

  get(x: number, y: number): boolean {
    if (x < 0 || x >= this.width || y < 0 || y >= this.height) {
      return false
    }
    return this.dots[y * this.width + x] === 1
  }

  hline(x0: number, x1: number, y: number, on = true): void {
    const a = Math.min(x0, x1)
    const b = Math.max(x0, x1)
    for (let x = a; x <= b; x += 1) {
      this.set(x, y, on)
    }
  }

  vline(x: number, y0: number, y1: number, on = true): void {
    const a = Math.min(y0, y1)
    const b = Math.max(y0, y1)
    for (let y = a; y <= b; y += 1) {
      this.set(x, y, on)
    }
  }

  line(x0: number, y0: number, x1: number, y1: number, on = true): void {
    const steps = Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0), 1)
    for (let i = 0; i <= steps; i += 1) {
      const t = i / steps
      this.set(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, on)
    }
  }

  toLines(): string[] {
    const cols = this.width / 2
    const rows = this.height / 4
    const out: string[] = []
    for (let row = 0; row < rows; row += 1) {
      let line = ''
      for (let col = 0; col < cols; col += 1) {
        let mask = 0
        for (let dy = 0; dy < 4; dy += 1) {
          for (let dx = 0; dx < 2; dx += 1) {
            if (this.get(col * 2 + dx, row * 4 + dy)) {
              mask |= 1 << BRAILLE_DOT_BIT[dy]![dx]!
            }
          }
        }
        line += String.fromCodePoint(BRAILLE_BASE + mask)
      }
      out.push(line)
    }
    return out
  }
}

const DERAFSH_COLS = 25

function buildFullDerafshArt(): readonly string[] {
  // 25 cols × 20 rows = 50 × 80 Braille dots (exact symmetry axis at x = 24.5)
  const g = new SymmetricBrailleCanvas(DERAFSH_COLS, 20)
  const cx = 24

  // 1. Crowned Simurgh / Eagle Finial & Spearhead (y = 0..15)
  g.vline(cx, 0, 15)
  g.vline(cx - 1, 2, 12)
  g.line(cx - 2, 6, 15, 5)
  g.line(15, 5, 11, 3)
  g.line(11, 3, 10, 4)
  g.hline(11, cx - 2, 5)
  g.hline(11, cx - 2, 6)
  g.hline(12, cx - 2, 7)
  g.hline(14, cx - 2, 8)
  g.hline(16, cx - 2, 9)
  g.set(14, 9)
  g.set(17, 10)
  g.hline(19, cx - 2, 10)
  g.set(17, 6, false)
  g.set(20, 7, false)
  g.hline(cx - 3, cx, 12)
  g.hline(cx - 2, cx, 13)
  g.set(cx - 1, 14)

  // 2. Double-Bordered Royal Standard Banner (x = 6..43, y = 16..55)
  g.hline(6, cx, 16)
  g.hline(6, cx, 55)
  g.vline(6, 16, 55)
  g.hline(9, cx, 19)
  g.hline(9, cx, 52)
  g.vline(9, 19, 52)

  // Subtle inlaid pearl dots along border channel
  for (const py of [24, 30, 36, 42, 48]) {
    g.set(7, py)
  }
  for (const px of [14, 19]) {
    g.set(px, 17)
    g.set(px, 54)
  }

  // 4 Symmetrical Corner Lotus Finials
  const cornerLotus = (x0: number, y0: number, dx: number, dy: number) => {
    g.set(x0, y0)
    g.set(x0 + dx, y0)
    g.set(x0, y0 + dy)
    g.set(x0 + dx, y0 + dy)
    g.set(x0 + dx * 2, y0 + dy)
    g.set(x0 + dx, y0 + dy * 2)
    g.set(x0 + dx * 2, y0 + dy * 2)
    g.set(x0 + dx * 3, y0 + dy * 2)
    g.set(x0 + dx * 2, y0 + dy * 3)
  }
  cornerLotus(6, 16, -1, -1)
  cornerLotus(6, 55, -1, 1)

  // 3. Double-Rail 4-Fold Diagonal Cross (Derafsh Saltire)
  const cy = 35.5
  const drawSaltireArm = (xStart: number, yStart: number, xEnd: number, yEnd: number) => {
    const dx = xEnd - xStart
    const dy = yEnd - yStart
    const len = Math.hypot(dx, dy)
    const nx = -dy / len
    const ny = dx / len
    const steps = Math.ceil(len * 1.5)
    for (let i = 0; i <= steps; i += 1) {
      const t = i / steps
      const px = xStart + dx * t
      const py = yStart + dy * t
      g.set(px + nx * 1.9, py + ny * 1.9)
      g.set(px - nx * 1.9, py - ny * 1.9)
      if (i % 4 === 2 && t > 0.14 && t < 0.88) {
        g.set(px, py)
      }
    }
  }
  drawSaltireArm(10, 20, 22, 33)
  drawSaltireArm(10, 51, 22, 38)

  // 4. Central 8-Pointed Lotus Medallion
  for (let y = 30; y <= 41; y += 1) {
    for (let x = 19; x <= cx; x += 1) {
      if (Math.hypot(x - 24.5, y - cy) <= 5.4) {
        g.set(x, y, false)
      }
    }
  }
  for (let y = 29; y <= 42; y += 1) {
    for (let x = 18; x <= cx; x += 1) {
      const dist = Math.hypot(x - 24.5, y - cy)
      if (dist >= 4.4 && dist <= 5.6) {
        g.set(x, y)
      }
    }
  }
  g.set(cx, 28)
  g.set(cx, 29)
  g.set(cx, 42)
  g.set(cx, 43)
  g.set(17, 35)
  g.set(17, 36)
  g.set(18, 35)
  g.set(18, 36)
  g.set(cx, 35)
  g.set(cx, 36)
  g.set(cx - 1, 35)
  g.set(cx - 1, 36)
  g.set(cx, 34)
  g.set(cx, 37)

  // 5. 4 Symmetrical Cardinal Persian Star-Rosettes
  const drawQuadStar = (sx: number, sy: number) => {
    g.set(sx, sy)
    g.set(sx, sy + 1)
    g.set(sx, sy - 2)
    g.set(sx, sy - 3)
    g.set(sx, sy + 3)
    g.set(sx, sy + 4)
    g.set(sx - 2, sy)
    g.set(sx - 3, sy)
    g.set(sx - 2, sy + 1)
    g.set(sx - 3, sy + 1)
    g.set(sx + 2, sy)
    g.set(sx + 3, sy)
    g.set(sx + 2, sy + 1)
    g.set(sx + 3, sy + 1)
    g.set(sx - 1, sy - 1)
    g.set(sx + 1, sy - 1)
    g.set(sx - 1, sy + 2)
    g.set(sx + 1, sy + 2)
  }
  drawQuadStar(14, 35)

  const drawSpineStar = (sy: number) => {
    g.set(cx, sy)
    g.set(cx, sy + 1)
    g.set(cx, sy - 2)
    g.set(cx, sy + 3)
    g.set(cx - 2, sy)
    g.set(cx - 2, sy + 1)
    g.set(cx - 3, sy)
    g.set(cx - 3, sy + 1)
    g.set(cx - 1, sy - 1)
    g.set(cx - 1, sy + 2)
  }
  drawSpineStar(23)
  drawSpineStar(47)

  // 6. 3 Symmetrical Hanging Ribbons & Spear Shaft (y = 56..79)
  g.vline(cx, 56, 79)
  g.hline(cx - 2, cx, 64)
  g.hline(cx - 2, cx, 65)
  g.set(cx - 1, 63)
  g.set(cx - 1, 66)
  g.set(cx - 1, 77)
  g.set(cx - 1, 78)

  for (let y = 56; y <= 73; y += 1) {
    const t = (y - 56) / 17
    const rx = Math.round(13.5 - t * 1.8 + Math.sin(t * Math.PI * 1.85) * 2.8)
    g.set(rx, y)
    g.set(rx + 1, y)
  }
  const tipX = Math.round(13.5 - 1.8 + Math.sin(Math.PI * 1.85) * 2.8)
  g.hline(tipX - 1, tipX + 2, 74)
  g.hline(tipX - 1, tipX + 2, 75)
  g.hline(tipX, tipX + 1, 76)
  g.set(tipX, 77)
  g.set(tipX + 1, 77)

  return Object.freeze(g.toLines())
}

function buildCompactDerafshArt(): readonly string[] {
  // 25 cols × 10 rows = 50 × 40 Braille dots — crisp balanced mid-size standard
  const g = new SymmetricBrailleCanvas(DERAFSH_COLS, 10)
  const cx = 24

  g.vline(cx, 0, 7)
  g.vline(cx - 1, 1, 5)
  g.line(cx - 2, 3, 15, 2)
  g.hline(15, cx - 2, 3)
  g.hline(17, cx - 2, 4)
  g.hline(20, cx - 2, 5)
  g.hline(cx - 2, cx, 6)

  g.hline(10, cx, 8)
  g.hline(10, cx, 28)
  g.vline(10, 8, 28)
  g.hline(12, cx, 10)
  g.hline(12, cx, 26)
  g.vline(12, 10, 26)

  for (const [y0, dy] of [
    [8, -1],
    [28, 1]
  ] as const) {
    g.set(9, y0 + dy)
    g.set(8, y0 + dy)
    g.set(8, y0 + dy * 2)
    g.set(9, y0 + dy * 2)
  }

  g.line(13, 11, 21, 17)
  g.line(13, 12, 20, 18)
  g.line(13, 25, 21, 19)
  g.line(13, 24, 20, 18)

  for (let y = 15; y <= 21; y += 1) {
    for (let x = 20; x <= cx; x += 1) {
      const d = Math.hypot(x - 24.5, y - 18)
      if (d <= 2.1) {
        g.set(x, y, false)
      } else if (d <= 3.5) {
        g.set(x, y)
      }
    }
  }
  g.set(cx, 18)
  g.set(cx - 1, 18)

  g.set(16, 18)
  g.set(15, 18)
  g.set(17, 18)
  g.set(16, 17)
  g.set(16, 19)
  g.set(cx, 12)
  g.set(cx - 1, 12)
  g.set(cx, 13)
  g.set(cx, 24)
  g.set(cx - 1, 24)
  g.set(cx, 23)

  g.vline(cx, 29, 39)
  g.set(cx - 1, 33)
  g.set(cx - 1, 34)
  for (let y = 29; y <= 37; y += 1) {
    const t = (y - 29) / 8
    const rx = Math.round(16 - t * 1.4 + Math.sin(t * Math.PI * 1.7) * 1.8)
    g.set(rx, y)
    g.set(rx + 1, y)
  }
  const tipX = Math.round(16 - 1.4 + Math.sin(Math.PI * 1.7) * 1.8)
  g.hline(tipX, tipX + 1, 38)

  return Object.freeze(g.toLines())
}

function buildMiniDerafshArt(): readonly string[] {
  // 25 cols × 5 rows = 50 × 20 Braille dots — crisp compact standard
  const g = new SymmetricBrailleCanvas(DERAFSH_COLS, 5)
  const cx = 24

  g.vline(cx, 0, 3)
  g.hline(18, cx - 1, 1)
  g.hline(20, cx - 1, 2)

  g.hline(14, cx, 4)
  g.hline(14, cx, 14)
  g.vline(14, 4, 14)
  g.set(13, 3)
  g.set(13, 15)

  g.line(15, 5, 22, 9)
  g.line(15, 13, 22, 9)
  g.set(cx, 9)
  g.set(cx - 1, 9)
  g.set(cx, 8)
  g.set(cx, 10)
  g.set(18, 9)
  g.set(cx, 6)
  g.set(cx, 12)

  g.vline(cx, 15, 19)
  g.line(18, 15, 16, 18)
  g.set(17, 18)

  return Object.freeze(g.toLines())
}

export const DERAFSH_KAVIANI_ART = buildFullDerafshArt()

export const DERAFSH_KAVIANI_GLYPH = '✦'
export const DERAFSH_KAVIANI_WIDTH = Math.max(...DERAFSH_KAVIANI_ART.map(line => line.length))
// 12.5 native-only colour updates per second feels lively without asking React
// to reconcile the welcome layout or making idle terminals work unnecessarily.
export const DERAFSH_ANIMATION_FRAME_MS = 80
export const DERAFSH_ANIMATION_FRAME_COUNT = 80

const brailleMaskAt = (line: string, column: number): number => {
  const codePoint = line.codePointAt(column) ?? BRAILLE_BASE
  return codePoint >= BRAILLE_BASE && codePoint <= BRAILLE_LAST ? codePoint - BRAILLE_BASE : 0
}

/**
 * Collapse each pair of four-pixel-high Braille rows into one row.
 * Adjacent vertical pixels are ORed, retaining a mark's silhouette while
 * halving its terminal height.
 */
export function compactBrailleRows(lines: readonly string[]): string[] {
  const compact: string[] = []

  for (let row = 0; row < lines.length; row += 2) {
    const upper = lines[row] ?? ''
    const lower = lines[row + 1] ?? ''
    const width = Math.max(upper.length, lower.length)
    let output = ''

    for (let column = 0; column < width; column += 1) {
      const sourceMasks = [brailleMaskAt(upper, column), brailleMaskAt(lower, column)] as const
      let outputMask = 0

      for (let sourceRow = 0; sourceRow < sourceMasks.length; sourceRow += 1) {
        const sourceMask = sourceMasks[sourceRow]!
        for (const bits of BRAILLE_COLUMN_BITS) {
          for (let pair = 0; pair < 2; pair += 1) {
            const sourceBitA = bits[pair * 2]!
            const sourceBitB = bits[pair * 2 + 1]!
            if (sourceMask & ((1 << sourceBitA) | (1 << sourceBitB))) {
              outputMask |= 1 << bits[sourceRow * 2 + pair]!
            }
          }
        }
      }

      output += String.fromCodePoint(BRAILLE_BASE + outputMask)
    }

    compact.push(output)
  }

  return compact
}

export const DERAFSH_KAVIANI_COMPACT_ART = buildCompactDerafshArt()

/** Five-row symmetrical Braille Derafsh Kaviani emblem for tight 80x24 welcome viewports. */
export const DERAFSH_KAVIANI_MINI_ART = buildMiniDerafshArt()

/**
 * The wordmark, in block letters.
 *
 * The canvas draws XERXES at 40px over 13px body text — three times the body
 * size, dominating the screen. A terminal has exactly one font size, so the
 * only way to say "three times bigger" is to spend three times the rows.
 * Letter-spacing a 13px word does not read as a wordmark; it reads as a word
 * with gaps in it, which is what the first pass shipped.
 *
 * Six rows, one glyph per letter. A brand name using a letter with no glyph
 * falls back to the letter-spaced form — better a modest wordmark than a hole
 * where a letter should be.
 */
const WORDMARK_GLYPHS: Readonly<Record<string, readonly string[]>> = {
  X: ['██╗  ██╗', '╚██╗██╔╝', ' ╚███╔╝ ', ' ██╔██╗ ', '██╔╝ ██╗', '╚═╝  ╚═╝'],
  E: ['███████╗', '██╔════╝', '█████╗  ', '██╔══╝  ', '███████╗', '╚══════╝'],
  R: ['██████╗ ', '██╔══██╗', '██████╔╝', '██╔══██╗', '██║  ██║', '╚═╝  ╚═╝'],
  S: ['███████╗', '██╔════╝', '███████╗', '╚════██║', '███████║', '╚══════╝']
}

export const WORDMARK_ROWS = 6

/** True when every letter of `name` can be drawn in block form. */
export const canRenderWordmark = (name: string): boolean =>
  name.length > 0 && [...name.toUpperCase()].every(letter => letter in WORDMARK_GLYPHS)

/**
 * Render `name` as `WORDMARK_ROWS` block-letter rows.
 *
 * Returns [] when a letter has no glyph; callers fall back to the
 * letter-spaced form rather than printing a gap.
 */
export function wordmarkRows(name: string): string[] {
  const letters = [...name.toUpperCase()]

  if (!canRenderWordmark(name)) {
    return []
  }

  return Array.from({ length: WORDMARK_ROWS }, (_, row) =>
    letters.map(letter => WORDMARK_GLYPHS[letter]![row]!).join('')
  )
}

const HEX_COLOR_RE = /^#[0-9a-f]{6}$/i
const TRUE_RE = /^(?:1|true|yes|on)$/i
const FALSE_RE = /^(?:0|false|no|off)$/i

const positiveModulo = (value: number, divisor: number): number => ((value % divisor) + divisor) % divisor

const rgb = (color: string): readonly [number, number, number] | null => {
  if (!HEX_COLOR_RE.test(color)) {
    return null
  }

  return [
    Number.parseInt(color.slice(1, 3), 16),
    Number.parseInt(color.slice(3, 5), 16),
    Number.parseInt(color.slice(5, 7), 16)
  ]
}

const mixHex = (from: string, to: string, amount: number): string => {
  const a = rgb(from)
  const b = rgb(to)

  if (!a || !b) {
    return amount < 0.5 ? from : to
  }

  const channel = (index: 0 | 1 | 2) => Math.round(a[index] + (b[index] - a[index]) * amount)

  return `#${[channel(0), channel(1), channel(2)].map(value => value.toString(16).padStart(2, '0')).join('')}`
}

const isLightSurface = (color: string): boolean => {
  const value = rgb(color)

  if (!value) {
    return false
  }

  const linearize = (channel: number) => {
    const normalized = channel / 255
    return normalized <= 0.04045 ? normalized / 12.92 : ((normalized + 0.055) / 1.055) ** 2.4
  }
  const [red, green, blue] = value

  return 0.2126 * linearize(red) + 0.7152 * linearize(green) + 0.0722 * linearize(blue) >= 0.6
}

const colorOr = (color: string, fallback: string): string => (HEX_COLOR_RE.test(color) ? color : fallback)

/** A cyclic, theme-aware lapis → ice-cyan → royal amethyst → warm Persian gold palette. */
export function derafshGradientPalette(colors: ThemeColors): readonly string[] {
  const light = isLightSurface(colors.statusBg)
  const blue = light ? LIGHT_DERAFSH_BLUE : DARK_DERAFSH_BLUE
  const cyan = light ? '#0e7490' : '#7dd3fc'
  const purple = colorOr(colors.system, light ? LIGHT_DERAFSH_PURPLE : DARK_DERAFSH_PURPLE)
  const gold = light ? '#9a6700' : '#f0c975'
  const azure = colorOr(colors.brandGold, light ? LIGHT_DERAFSH_AZURE : DARK_DERAFSH_AZURE)
  const bridge = light ? LIGHT_DERAFSH_BRIDGE : DARK_DERAFSH_BRIDGE

  return [blue, cyan, purple, gold, azure, bridge]
}

const gradientColor = (palette: readonly string[], position: number): string => {
  const scaled = positiveModulo(position, 1) * palette.length
  const index = Math.floor(scaled) % palette.length
  const next = (index + 1) % palette.length

  return mixHex(palette[index]!, palette[next]!, scaled - Math.floor(scaled))
}

/**
 * Sample the Derafsh gradient at `steps` evenly spaced, non-repeating stops for
 * static consumers such as the per-letter home wordmark. The animated frames
 * keep their own cyclic sampling, which is deliberately untouched.
 *
 * Stops are interpolated across the UNIQUE Derafsh hues only. In the shipped v3
 * theme `brandGold` equals the lapis blue, so a naive cyclic walk revisits the
 * opening hue mid-word; deduplicating first keeps every letter of the word on a
 * strictly advancing blue → purple → azure blend no matter which skin is live.
 */
export function derafshGradientRamp(colors: ThemeColors, steps: number): string[] {
  const count = Math.trunc(steps)

  if (count <= 0) {
    return []
  }

  const stops: string[] = []
  for (const stop of derafshGradientPalette(colors)) {
    if (!stops.includes(stop)) {
      stops.push(stop)
    }
  }

  const lastStop = stops.length - 1

  return Array.from({ length: count }, (_, index) => {
    if (count === 1 || lastStop <= 0) {
      return stops[0]!
    }

    // `index / count` never reaches 1, mirroring the wave's cyclic convention:
    // the final letter sits just short of the closing hue instead of repeating
    // the first one.
    const scaled = (index / count) * lastStop
    const low = Math.floor(scaled)
    const high = Math.min(low + 1, lastStop)

    return mixHex(stops[low]!, stops[high]!, scaled - low)
  })
}

const DERAFSH_WAVE_PRIMARY_TURNS = 1.35
const DERAFSH_WAVE_SECONDARY_TURNS = 2.7
const DERAFSH_WAVE_PRIMARY_AMPLITUDE = 0.085
const DERAFSH_WAVE_SECONDARY_AMPLITUDE = 0.025
const TAU = Math.PI * 2

/**
 * Return a stable colour-space position for one row of the travelling wave.
 *
 * Only colour phase moves: the Braille payload and its terminal cells stay
 * fixed, avoiding the layout jitter that horizontal padding animation causes.
 */
export function derafshWavePosition(row: number, rowCount: number, frame: number): number {
  const phase = positiveModulo(frame, DERAFSH_ANIMATION_FRAME_COUNT) / DERAFSH_ANIMATION_FRAME_COUNT
  const verticalPosition = Math.max(0, Math.min(row, Math.max(0, rowCount - 1))) / Math.max(1, rowCount - 1)
  const primaryWave =
    Math.sin(TAU * (verticalPosition * DERAFSH_WAVE_PRIMARY_TURNS - phase)) * DERAFSH_WAVE_PRIMARY_AMPLITUDE
  const secondaryWave =
    Math.sin(TAU * (verticalPosition * DERAFSH_WAVE_SECONDARY_TURNS + phase * 2)) *
    DERAFSH_WAVE_SECONDARY_AMPLITUDE

  return phase + verticalPosition + primaryWave + secondaryWave
}

const derafshGradientFrameFor = (art: readonly string[], colors: ThemeColors, frame: number): ArtLine[] => {
  const palette = derafshGradientPalette(colors)

  return art.map((text, row) => [gradientColor(palette, derafshWavePosition(row, art.length, frame)), text])
}

/** Build one low-cost travelling colour-wave frame while preserving every glyph. */
export function derafshGradientFrame(colors: ThemeColors, frame: number): ArtLine[] {
  return derafshGradientFrameFor(DERAFSH_KAVIANI_ART, colors, frame)
}

/** Build an animated gradient frame for the half-height Derafsh. */
export function derafshCompactGradientFrame(colors: ThemeColors, frame: number): ArtLine[] {
  return derafshGradientFrameFor(DERAFSH_KAVIANI_COMPACT_ART, colors, frame)
}

/** Build an animated gradient frame for the five-row mini Derafsh. */
export function derafshMiniGradientFrame(colors: ThemeColors, frame: number): ArtLine[] {
  return derafshGradientFrameFor(DERAFSH_KAVIANI_MINI_ART, colors, frame)
}

/** Respect explicit/reduced-motion terminal policy without changing the art. */
export function derafshAnimationEnabled(
  env: Readonly<Record<string, string | undefined>> = process.env,
  stdoutIsTty = Boolean(process.stdout.isTTY)
): boolean {
  if (!stdoutIsTty) {
    return false
  }

  const override = (env.XERXES_TUI_ANIMATIONS ?? '').trim()
  if (FALSE_RE.test(override)) {
    return false
  }
  if (TRUE_RE.test(override)) {
    return true
  }
  if (TRUE_RE.test((env.REDUCED_MOTION ?? '').trim())) {
    return false
  }

  return env.TERM !== 'dumb' && env.NODE_ENV !== 'test' && !TRUE_RE.test((env.CI ?? '').trim())
}

/**
 * Render the default Xerxes terminal mark or a skin-provided replacement.
 * Custom skin artwork keeps the existing rich-markup input path.
 */
export function derafshKaviani(colors: ThemeColors, customMark?: string): ArtLine[] {
  if (customMark) {
    return parseRichMarkup(customMark)
  }

  return DERAFSH_KAVIANI_ART.map(text => [colors.warn, text])
}

export const artWidth = (lines: readonly ArtLine[]): number =>
  lines.reduce((width, [, text]) => Math.max(width, text.length), 0)
