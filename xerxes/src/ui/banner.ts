// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
// Code-native terminal art for Xerxes (Derafsh Kaviani Braille mark).

import {
  DARK_DERAFSH_AZURE, DARK_DERAFSH_BLUE, DARK_DERAFSH_BRIDGE, DARK_DERAFSH_PURPLE,
  LIGHT_DERAFSH_AZURE, LIGHT_DERAFSH_BLUE, LIGHT_DERAFSH_BRIDGE, LIGHT_DERAFSH_PURPLE,
  type ThemeColors
} from './theme.js'

export type ArtLine = [color: string, text: string]

const RICH_RE = /\[(?:bold\s+)?(?:dim\s+)?(#(?:[0-9a-fA-F]{3,8}))\]([\s\S]*?)(\[\/\])/g
const BRAILLE_BASE = 0x2800
const BRAILLE_LAST = 0x28ff
const BRAILLE_COLUMN_BITS = [[0, 1, 2, 6], [3, 4, 5, 7]] as const
const BRAILLE_DOT_BIT: readonly (readonly [number, number])[] = [[0, 3], [1, 4], [2, 5], [6, 7]]
const DERAFSH_COLS = 25

export function parseRichMarkup(markup: string): ArtLine[] {
  const lines: ArtLine[] = []
  for (const raw of markup.split('\n')) {
    const trimmed = raw.trimEnd()
    if (!trimmed) { lines.push(['', ' ']); continue }
    const matches = [...trimmed.matchAll(RICH_RE)]
    if (!matches.length) { lines.push(['', trimmed]); continue }
    let cursor = 0
    for (const m of matches) {
      if (m.index! > cursor) lines.push(['', trimmed.slice(cursor, m.index)])
      lines.push([m[1]!, m[2]!])
      cursor = m.index! + m[0].length
    }
    if (cursor < trimmed.length) lines.push(['', trimmed.slice(cursor)])
  }
  return lines
}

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
    const ix = Math.round(x), iy = Math.round(y)
    if (ix < 0 || ix >= this.width || iy < 0 || iy >= this.height) return
    const v = on ? 1 : 0
    this.dots[iy * this.width + ix] = v
    this.dots[iy * this.width + (this.width - 1 - ix)] = v
  }
  pts(points: readonly (readonly [number, number])[], on = true): void {
    for (const [x, y] of points) this.set(x, y, on)
  }
  get(x: number, y: number): boolean {
    return x >= 0 && x < this.width && y >= 0 && y < this.height && this.dots[y * this.width + x] === 1
  }
  hline(x0: number, x1: number, y: number, on = true): void {
    for (let x = Math.min(x0, x1), b = Math.max(x0, x1); x <= b; x += 1) this.set(x, y, on)
  }
  vline(x: number, y0: number, y1: number, on = true): void {
    for (let y = Math.min(y0, y1), b = Math.max(y0, y1); y <= b; y += 1) this.set(x, y, on)
  }
  line(x0: number, y0: number, x1: number, y1: number, on = true): void {
    const steps = Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0), 1)
    for (let i = 0; i <= steps; i += 1) this.set(x0 + (x1 - x0) * (i / steps), y0 + (y1 - y0) * (i / steps), on)
  }
  toLines(): string[] {
    const cols = this.width / 2, rows = this.height / 4, out: string[] = []
    for (let row = 0; row < rows; row += 1) {
      let line = ''
      for (let col = 0; col < cols; col += 1) {
        let mask = 0
        for (let dy = 0; dy < 4; dy += 1)
          for (let dx = 0; dx < 2; dx += 1)
            if (this.get(col * 2 + dx, row * 4 + dy)) mask |= 1 << BRAILLE_DOT_BIT[dy]![dx]!
        line += String.fromCodePoint(BRAILLE_BASE + mask)
      }
      out.push(line)
    }
    return out
  }
}

function buildFullDerafshArt(): readonly string[] {
  const g = new SymmetricBrailleCanvas(DERAFSH_COLS, 20), cx = 24, cy = 35.5
  g.vline(cx, 0, 15); g.vline(cx - 1, 2, 12)
  g.line(cx - 2, 6, 15, 5); g.line(15, 5, 11, 3); g.line(11, 3, 10, 4)
  for (const [x0, x1, y] of [[11, cx - 2, 5], [11, cx - 2, 6], [12, cx - 2, 7], [14, cx - 2, 8], [16, cx - 2, 9], [19, cx - 2, 10], [cx - 3, cx, 12], [cx - 2, cx, 13]] as const) g.hline(x0, x1, y)
  g.pts([[14, 9], [17, 10], [cx - 1, 14]])
  g.pts([[17, 6], [20, 7]], false)
  g.hline(6, cx, 16); g.hline(6, cx, 55); g.vline(6, 16, 55)
  g.hline(9, cx, 19); g.hline(9, cx, 52); g.vline(9, 19, 52)
  for (const py of [24, 30, 36, 42, 48]) g.set(7, py)
  for (const px of [14, 19]) g.pts([[px, 17], [px, 54]])
  const lotus = [[0, 0], [1, 0], [0, 1], [1, 1], [2, 1], [1, 2], [2, 2], [3, 2], [2, 3]] as const
  for (const [x0, y0, dx, dy] of [[6, 16, -1, -1], [6, 55, -1, 1]] as const)
    for (const [ox, oy] of lotus) g.set(x0 + dx * ox, y0 + dy * oy)
  for (const [xs, ys, xe, ye] of [[10, 20, 22, 33], [10, 51, 22, 38]] as const) {
    const dx = xe - xs, dy = ye - ys, len = Math.hypot(dx, dy), nx = -dy / len, ny = dx / len, steps = Math.ceil(len * 1.5)
    for (let i = 0; i <= steps; i += 1) {
      const t = i / steps, px = xs + dx * t, py = ys + dy * t
      g.set(px + nx * 1.9, py + ny * 1.9); g.set(px - nx * 1.9, py - ny * 1.9)
      if (i % 4 === 2 && t > 0.14 && t < 0.88) g.set(px, py)
    }
  }
  for (let y = 30; y <= 41; y += 1) for (let x = 19; x <= cx; x += 1) if (Math.hypot(x - 24.5, y - cy) <= 5.4) g.set(x, y, false)
  for (let y = 29; y <= 42; y += 1) for (let x = 18; x <= cx; x += 1) { const d = Math.hypot(x - 24.5, y - cy); if (d >= 4.4 && d <= 5.6) g.set(x, y) }
  g.pts([[cx, 28], [cx, 29], [cx, 42], [cx, 43], [17, 35], [17, 36], [18, 35], [18, 36], [cx, 35], [cx, 36], [cx - 1, 35], [cx - 1, 36], [cx, 34], [cx, 37]])
  for (const [ox, oy] of [[0, 0], [0, 1], [0, -2], [0, -3], [0, 3], [0, 4], [-2, 0], [-3, 0], [-2, 1], [-3, 1], [2, 0], [3, 0], [2, 1], [3, 1], [-1, -1], [1, -1], [-1, 2], [1, 2]] as const) g.set(14 + ox, 35 + oy)
  for (const sy of [23, 47]) for (const [ox, oy] of [[0, 0], [0, 1], [0, -2], [0, 3], [-2, 0], [-2, 1], [-3, 0], [-3, 1], [-1, -1], [-1, 2]] as const) g.set(cx + ox, sy + oy)
  g.vline(cx, 56, 79); g.hline(cx - 2, cx, 64); g.hline(cx - 2, cx, 65)
  g.pts([[cx - 1, 63], [cx - 1, 66], [cx - 1, 77], [cx - 1, 78]])
  for (let y = 56; y <= 73; y += 1) {
    const t = (y - 56) / 17, rx = Math.round(13.5 - t * 1.8 + Math.sin(t * Math.PI * 1.85) * 2.8)
    g.pts([[rx, y], [rx + 1, y]])
  }
  const tipX = Math.round(13.5 - 1.8 + Math.sin(Math.PI * 1.85) * 2.8)
  g.hline(tipX - 1, tipX + 2, 74); g.hline(tipX - 1, tipX + 2, 75); g.hline(tipX, tipX + 1, 76); g.pts([[tipX, 77], [tipX + 1, 77]])
  return Object.freeze(g.toLines())
}

function buildCompactDerafshArt(): readonly string[] {
  const g = new SymmetricBrailleCanvas(DERAFSH_COLS, 10), cx = 24
  g.vline(cx, 0, 7); g.vline(cx - 1, 1, 5); g.line(cx - 2, 3, 15, 2)
  for (const [x0, x1, y] of [[15, cx - 2, 3], [17, cx - 2, 4], [20, cx - 2, 5], [cx - 2, cx, 6], [10, cx, 8], [10, cx, 28], [12, cx, 10], [12, cx, 26]] as const) g.hline(x0, x1, y)
  g.vline(10, 8, 28); g.vline(12, 10, 26)
  for (const [y0, dy] of [[8, -1], [28, 1]] as const) g.pts([[9, y0 + dy], [8, y0 + dy], [8, y0 + dy * 2], [9, y0 + dy * 2]])
  for (const [x0, y0, x1, y1] of [[13, 11, 21, 17], [13, 12, 20, 18], [13, 25, 21, 19], [13, 24, 20, 18]] as const) g.line(x0, y0, x1, y1)
  for (let y = 15; y <= 21; y += 1) for (let x = 20; x <= cx; x += 1) {
    const d = Math.hypot(x - 24.5, y - 18)
    if (d <= 2.1) g.set(x, y, false); else if (d <= 3.5) g.set(x, y)
  }
  g.pts([[cx, 18], [cx - 1, 18], [16, 18], [15, 18], [17, 18], [16, 17], [16, 19], [cx, 12], [cx - 1, 12], [cx, 13], [cx, 24], [cx - 1, 24], [cx, 23], [cx - 1, 33], [cx - 1, 34]])
  g.vline(cx, 29, 39)
  for (let y = 29; y <= 37; y += 1) {
    const t = (y - 29) / 8, rx = Math.round(16 - t * 1.4 + Math.sin(t * Math.PI * 1.7) * 1.8)
    g.pts([[rx, y], [rx + 1, y]])
  }
  const tipX = Math.round(16 - 1.4 + Math.sin(Math.PI * 1.7) * 1.8)
  g.hline(tipX, tipX + 1, 38)
  return Object.freeze(g.toLines())
}

function buildMiniDerafshArt(): readonly string[] {
  const g = new SymmetricBrailleCanvas(DERAFSH_COLS, 5), cx = 24
  g.vline(cx, 0, 3); g.hline(18, cx - 1, 1); g.hline(20, cx - 1, 2)
  g.hline(14, cx, 4); g.hline(14, cx, 14); g.vline(14, 4, 14)
  g.line(15, 5, 22, 9); g.line(15, 13, 22, 9); g.vline(cx, 15, 19); g.line(18, 15, 16, 18)
  g.pts([[13, 3], [13, 15], [cx, 9], [cx - 1, 9], [cx, 8], [cx, 10], [18, 9], [cx, 6], [cx, 12], [17, 18]])
  return Object.freeze(g.toLines())
}

export const DERAFSH_KAVIANI_ART = buildFullDerafshArt()
export const DERAFSH_KAVIANI_GLYPH = '✦'
export const DERAFSH_KAVIANI_WIDTH = Math.max(...DERAFSH_KAVIANI_ART.map(line => line.length))
export const DERAFSH_ANIMATION_FRAME_MS = 80
export const DERAFSH_ANIMATION_FRAME_COUNT = 80

const brailleMaskAt = (line: string, col: number): number => {
  const cp = line.codePointAt(col) ?? BRAILLE_BASE
  return cp >= BRAILLE_BASE && cp <= BRAILLE_LAST ? cp - BRAILLE_BASE : 0
}

export function compactBrailleRows(lines: readonly string[]): string[] {
  const out: string[] = []
  for (let row = 0; row < lines.length; row += 2) {
    const upper = lines[row] ?? '', lower = lines[row + 1] ?? '', width = Math.max(upper.length, lower.length)
    let line = ''
    for (let col = 0; col < width; col += 1) {
      const masks = [brailleMaskAt(upper, col), brailleMaskAt(lower, col)] as const
      let mask = 0
      for (let sr = 0; sr < 2; sr += 1)
        for (const bits of BRAILLE_COLUMN_BITS)
          for (let pair = 0; pair < 2; pair += 1)
            if (masks[sr]! & ((1 << bits[pair * 2]!) | (1 << bits[pair * 2 + 1]!))) mask |= 1 << bits[sr * 2 + pair]!
      line += String.fromCodePoint(BRAILLE_BASE + mask)
    }
    out.push(line)
  }
  return out
}

export const DERAFSH_KAVIANI_COMPACT_ART = buildCompactDerafshArt()
export const DERAFSH_KAVIANI_MINI_ART = buildMiniDerafshArt()

const WORDMARK_GLYPHS: Readonly<Record<string, readonly string[]>> = {
  X: ['██╗  ██╗', '╚██╗██╔╝', ' ╚███╔╝ ', ' ██╔██╗ ', '██╔╝ ██╗', '╚═╝  ╚═╝'],
  E: ['███████╗', '██╔════╝', '█████╗  ', '██╔══╝  ', '███████╗', '╚══════╝'],
  R: ['██████╗ ', '██╔══██╗', '██████╔╝', '██╔══██╗', '██║  ██║', '╚═╝  ╚═╝'],
  S: ['███████╗', '██╔════╝', '███████╗', '╚════██║', '███████║', '╚══════╝']
}

export const WORDMARK_ROWS = 6
export const canRenderWordmark = (name: string): boolean =>
  name.length > 0 && [...name.toUpperCase()].every(letter => letter in WORDMARK_GLYPHS)

export function wordmarkRows(name: string): string[] {
  if (!canRenderWordmark(name)) return []
  const letters = [...name.toUpperCase()]
  return Array.from({ length: WORDMARK_ROWS }, (_, row) => letters.map(l => WORDMARK_GLYPHS[l]![row]!).join(''))
}

const HEX_COLOR_RE = /^#[0-9a-f]{6}$/i
const TRUE_RE = /^(?:1|true|yes|on)$/i
const FALSE_RE = /^(?:0|false|no|off)$/i
const TAU = Math.PI * 2
const posMod = (v: number, d: number): number => ((v % d) + d) % d
const rgb = (c: string): readonly [number, number, number] | null =>
  HEX_COLOR_RE.test(c) ? [Number.parseInt(c.slice(1, 3), 16), Number.parseInt(c.slice(3, 5), 16), Number.parseInt(c.slice(5, 7), 16)] : null
const mixHex = (from: string, to: string, amount: number): string => {
  const a = rgb(from), b = rgb(to)
  if (!a || !b) return amount < 0.5 ? from : to
  return `#${([0, 1, 2] as const).map(i => Math.round(a[i] + (b[i] - a[i]) * amount).toString(16).padStart(2, '0')).join('')}`
}
const isLightSurface = (color: string): boolean => {
  const v = rgb(color)
  if (!v) return false
  const lin = (c: number) => { const n = c / 255; return n <= 0.04045 ? n / 12.92 : ((n + 0.055) / 1.055) ** 2.4 }
  return 0.2126 * lin(v[0]) + 0.7152 * lin(v[1]) + 0.0722 * lin(v[2]) >= 0.6
}
const colorOr = (c: string, fallback: string): string => (HEX_COLOR_RE.test(c) ? c : fallback)

export function derafshGradientPalette(colors: ThemeColors): readonly string[] {
  const light = isLightSurface(colors.statusBg)
  return [
    light ? LIGHT_DERAFSH_BLUE : DARK_DERAFSH_BLUE,
    light ? '#0e7490' : '#7dd3fc',
    colorOr(colors.system, light ? LIGHT_DERAFSH_PURPLE : DARK_DERAFSH_PURPLE),
    light ? '#9a6700' : '#f0c975',
    colorOr(colors.brandGold, light ? LIGHT_DERAFSH_AZURE : DARK_DERAFSH_AZURE),
    light ? LIGHT_DERAFSH_BRIDGE : DARK_DERAFSH_BRIDGE
  ]
}

const gradientColor = (palette: readonly string[], position: number): string => {
  const scaled = posMod(position, 1) * palette.length
  const index = Math.floor(scaled) % palette.length
  return mixHex(palette[index]!, palette[(index + 1) % palette.length]!, scaled - Math.floor(scaled))
}

export function derafshGradientRamp(colors: ThemeColors, steps: number): string[] {
  const count = Math.trunc(steps)
  if (count <= 0) return []
  const stops = [...new Set(derafshGradientPalette(colors))], lastStop = stops.length - 1
  return Array.from({ length: count }, (_, i) => {
    if (count === 1 || lastStop <= 0) return stops[0]!
    const scaled = (i / count) * lastStop, low = Math.floor(scaled)
    return mixHex(stops[low]!, stops[Math.min(low + 1, lastStop)]!, scaled - low)
  })
}

export function derafshWavePosition(row: number, rowCount: number, frame: number): number {
  const phase = posMod(frame, DERAFSH_ANIMATION_FRAME_COUNT) / DERAFSH_ANIMATION_FRAME_COUNT
  const v = Math.max(0, Math.min(row, Math.max(0, rowCount - 1))) / Math.max(1, rowCount - 1)
  return phase + v + Math.sin(TAU * (v * 1.35 - phase)) * 0.085 + Math.sin(TAU * (v * 2.7 + phase * 2)) * 0.025
}

const frameFor = (art: readonly string[], colors: ThemeColors, frame: number): ArtLine[] => {
  const palette = derafshGradientPalette(colors)
  return art.map((text, row) => [gradientColor(palette, derafshWavePosition(row, art.length, frame)), text])
}

export const derafshGradientFrame = (colors: ThemeColors, frame: number): ArtLine[] => frameFor(DERAFSH_KAVIANI_ART, colors, frame)
export const derafshCompactGradientFrame = (colors: ThemeColors, frame: number): ArtLine[] => frameFor(DERAFSH_KAVIANI_COMPACT_ART, colors, frame)
export const derafshMiniGradientFrame = (colors: ThemeColors, frame: number): ArtLine[] => frameFor(DERAFSH_KAVIANI_MINI_ART, colors, frame)

export function derafshAnimationEnabled(
  env: Readonly<Record<string, string | undefined>> = process.env,
  stdoutIsTty = Boolean(process.stdout.isTTY)
): boolean {
  if (!stdoutIsTty) return false
  const override = (env.XERXES_TUI_ANIMATIONS ?? '').trim()
  if (FALSE_RE.test(override)) return false
  if (TRUE_RE.test(override)) return true
  if (TRUE_RE.test((env.REDUCED_MOTION ?? '').trim())) return false
  return env.TERM !== 'dumb' && env.NODE_ENV !== 'test' && !TRUE_RE.test((env.CI ?? '').trim())
}

export function derafshKaviani(colors: ThemeColors, customMark?: string): ArtLine[] {
  return customMark ? parseRichMarkup(customMark) : DERAFSH_KAVIANI_ART.map(text => [colors.warn, text])
}

export const artWidth = (lines: readonly ArtLine[]): number =>
  lines.reduce((width, [, text]) => Math.max(width, text.length), 0)
