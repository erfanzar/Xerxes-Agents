// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
//
// Option 1 — Majestic Persian Simurgh (Airborne Soaring Phoenix-Peacock)
// 2x2 quadrant-block (U+2580–U+259F) subpixel sprites and visual roster
// primitives shared by the Immortals Swarm Board (`swarmOverlay.tsx`) and
// F6 Agent View (`agentPanel.tsx`).
//
// Each terminal cell encodes a 2x2 block of 4 subpixels using Unicode Block
// Elements (`▀▄█▌▐▘▝▖▗▞▚▛▜▙▟`). Any cell containing empty subpixels leaves `bg`
// unset so sprites float crisply over both solid and transparent terminals with
// zero background rectangle.
import { GLYPH } from '../domain/nocturne.js'
import { stringWidth } from '../lib/terminalRuntime.opentui.js'
import type { Theme } from '../theme.js'

import { Box, Span, Text, toRenderableColor } from './primitives.js'

export type ImmortalSpriteState = 'done' | 'failed' | 'waiting' | 'working'

// ── 8 Hand-Crafted 10-Shade Persian Jewel Palettes ───────────────────────

export interface JewelSpritePalette {
  /** Accessible text accent for member name on dark Nocturne surfaces (>= 4.5:1). */
  textDark: string
  /** Accessible text accent for member name on light Nocturne surfaces (>= 4.5:1). */
  textLight: string
  /** Deep dark contour / outline / feather stripe. */
  outline: string
  /** Deep shadow (underbelly, lower wing edge). */
  shadow: string
  /** Rich saturated base plumage midtone. */
  base: string
  /** Warm/vibrant lit mid-highlight (upper chest, shoulder). */
  bright: string
  /** Luminous top-right highlight (crest glow, breast gleam). */
  highlight: string
  /** Translucent gossamer mid-wing color. */
  wing: string
  /** Pure/icy glowing wing-tip & eye specular gleam. */
  wingGlow: string
  /** Golden/ivory beak & royal trim color. */
  beak: string
  /** Deep eye pupil color. */
  eye: string
  /** Iridescent peacock-plume & flame-tail jewel eye-spot accent. */
  accent: string
}

const COORDINATOR_PALETTE: JewelSpritePalette = {
  textDark: '#f0b84c',
  textLight: '#8a5b00',
  outline: '#1e1308',
  shadow: '#8f4f12',
  base: '#d98422',
  bright: '#f5b53d',
  highlight: '#ffe99e',
  wing: '#9ecbff',
  wingGlow: '#f8fcff',
  beak: '#ffd56b',
  eye: '#0f0904',
  accent: '#64d2ff'
}

const WORKER_PALETTES: readonly JewelSpritePalette[] = [
  // Celestial Sapphire / Xerxes Lapis
  {
    textDark: '#6ea8fe',
    textLight: '#1f64b5',
    outline: '#0b1224',
    shadow: '#1e428a',
    base: '#417be0',
    bright: '#75b0ff',
    highlight: '#d0e6ff',
    wing: '#b8dcff',
    wingGlow: '#f5fbff',
    beak: '#f5c258',
    eye: '#070b17',
    accent: '#a78bfa'
  },
  // Simurgh Emerald / Jade
  {
    textDark: '#57ca85',
    textLight: '#17754b',
    outline: '#091f16',
    shadow: '#176641',
    base: '#2fa668',
    bright: '#5fd694',
    highlight: '#c4fae0',
    wing: '#b8f2e6',
    wingGlow: '#f2fffd',
    beak: '#f5c258',
    eye: '#06140e',
    accent: '#56c8d8'
  },
  // Royal Amethyst / Persian Violet
  {
    textDark: '#b39cf0',
    textLight: '#7047b5',
    outline: '#160d29',
    shadow: '#4c2e94',
    base: '#7f5ad9',
    bright: '#b08ff7',
    highlight: '#e6d8ff',
    wing: '#d9ccff',
    wingGlow: '#faf7ff',
    beak: '#f5c258',
    eye: '#0d071a',
    accent: '#f472b6'
  },
  // Persian Turquoise / Caspian Cyan
  {
    textDark: '#56c8d8',
    textLight: '#0c6983',
    outline: '#0a222b',
    shadow: '#14697d',
    base: '#2ca9be',
    bright: '#63d8e8',
    highlight: '#cbf7fc',
    wing: '#c4f1ff',
    wingGlow: '#f2fdff',
    beak: '#f5c258',
    eye: '#07161c',
    accent: '#ffd166'
  },
  // Khorasan Crimson / Ruby
  {
    textDark: '#f47067',
    textLight: '#b4233f',
    outline: '#260b10',
    shadow: '#8a1e2e',
    base: '#d43f4d',
    bright: '#f7747b',
    highlight: '#ffc9c9',
    wing: '#ffd4d8',
    wingGlow: '#fff5f6',
    beak: '#f7cc62',
    eye: '#170609',
    accent: '#fb923c'
  },
  // Shiraz Rose / Orchid Magenta
  {
    textDark: '#e88bc4',
    textLight: '#9c286a',
    outline: '#2b0f24',
    shadow: '#8c286a',
    base: '#cf55a4',
    bright: '#f28cd0',
    highlight: '#ffd4f0',
    wing: '#f5d0eb',
    wingGlow: '#fff5fc',
    beak: '#f7cc62',
    eye: '#1c0917',
    accent: '#7dd3fc'
  },
  // Saffron Tangerine / Phoenix Ember
  {
    textDark: '#f0a265',
    textLight: '#9a4f1f',
    outline: '#2c1408',
    shadow: '#9c4314',
    base: '#de6f28',
    bright: '#fa9c52',
    highlight: '#ffe0b5',
    wing: '#ffe4c4',
    wingGlow: '#fffaf2',
    beak: '#ffe066',
    eye: '#1c0d04',
    accent: '#fde047'
  }
]

const ALL_PALETTES: readonly JewelSpritePalette[] = [COORDINATOR_PALETTE, ...WORKER_PALETTES]

// ── Color helpers ────────────────────────────────────────────────────────

const HEX_RE = /^#?([0-9a-f]{6})$/i

function parseHex(hex: string): readonly [number, number, number] | null {
  const match = HEX_RE.exec(hex.trim())
  if (!match) {
    return null
  }
  const value = Number.parseInt(match[1]!, 16)
  return [(value >> 16) & 0xff, (value >> 8) & 0xff, value & 0xff]
}

function rgbDistSq(a: string, b: string): number {
  const pa = parseHex(a)
  const pb = parseHex(b)
  if (!pa || !pb) {
    return a === b ? 0 : 195_075
  }
  const dr = pa[0] - pb[0]
  const dg = pa[1] - pb[1]
  const db = pa[2] - pb[2]
  return dr * dr + dg * dg + db * db
}

function mixHex(from: string, to: string, amount: number): string {
  const a = parseHex(from)
  const b = parseHex(to)
  if (!a || !b) {
    return from
  }
  const lerp = (index: 0 | 1 | 2) => Math.max(0, Math.min(255, Math.round(a[index] + (b[index] - a[index]) * amount)))
  return `#${[lerp(0), lerp(1), lerp(2)].map(v => v.toString(16).padStart(2, '0')).join('')}`
}

function isLightTheme(t: Theme): boolean {
  const rgb = parseHex(t.ds.screen) ?? parseHex(t.color.overlayBg)
  if (!rgb) {
    return false
  }
  return (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) / 255 >= 0.6
}

function hashMemberName(name: string): number {
  let hash = 2166136261
  const normalized = name.trim().toLowerCase()
  for (let index = 0; index < normalized.length; index += 1) {
    hash ^= normalized.charCodeAt(index)
    hash = Math.imul(hash, 16777619)
  }
  return hash >>> 0
}

function paletteForMember(name: string, isCoordinator = false): JewelSpritePalette {
  if (isCoordinator) {
    return COORDINATOR_PALETTE
  }
  return WORKER_PALETTES[hashMemberName(name) % WORKER_PALETTES.length]!
}

function paletteFromColor(color: string | undefined, coordinator: boolean, t: Theme): JewelSpritePalette {
  if (coordinator && !color) {
    return COORDINATOR_PALETTE
  }
  if (!color) {
    return WORKER_PALETTES[0]!
  }
  const lower = color.trim().toLowerCase()
  const matched = ALL_PALETTES.find(
    entry =>
      entry.textDark.toLowerCase() === lower ||
      entry.textLight.toLowerCase() === lower ||
      entry.base.toLowerCase() === lower
  )
  if (matched) {
    return matched
  }
  if (lower === t.color.warn.toLowerCase()) {
    return COORDINATOR_PALETTE
  }
  return {
    textDark: color,
    textLight: color,
    outline: mixHex(color, '#0a0c14', 0.82),
    shadow: mixHex(color, '#0f1422', 0.48),
    base: color,
    bright: mixHex(color, '#ffffff', 0.28),
    highlight: mixHex(color, '#fffaf0', 0.68),
    wing: mixHex(color, '#e2efff', 0.65),
    wingGlow: '#f8fbff',
    beak: '#f5c258',
    eye: '#0b0e16',
    accent: '#64d2ff'
  }
}

/**
 * Deterministic Nocturne jewel accent color for a swarm member or subagent.
 * Coordinators receive royal Persian gold (`t.color.warn`); workers hash
 * stably onto accessible dark/light Nocturne jewel tones (>= 4.5:1 contrast).
 */
export function memberAccentColor(name: string, t: Theme, isCoordinator = false): string {
  if (isCoordinator) {
    return t.color.warn
  }
  const palette = paletteForMember(name, false)
  return isLightTheme(t) ? palette.textLight : palette.textDark
}

// ── 2x2 Quadrant-Block (U+2580–U+259F) Subpixel Compiler ─────────────────

/**
 * 16 Unicode Block Element glyphs indexed by 4-bit quadrant bitmask:
 * bit 0 (1) = top-left, bit 1 (2) = top-right, bit 2 (4) = bottom-left, bit 3 (8) = bottom-right.
 */
const QUADRANT_GLYPH: readonly string[] = [
  ' ', // 0000
  '▘', // 0001: tl
  '▝', // 0010: tr
  '▀', // 0011: tl + tr
  '▖', // 0100: bl
  '▌', // 0101: tl + bl
  '▞', // 0110: tr + bl
  '▛', // 0111: tl + tr + bl
  '▗', // 1000: br
  '▚', // 1001: tl + br
  '▐', // 1010: tr + br
  '▜', // 1011: tl + tr + br
  '▄', // 1100: bl + br
  '▙', // 1101: tl + bl + br
  '▟', // 1110: tr + bl + br
  '█'  // 1111: all 4
]

export interface SpriteRun {
  bg?: string
  fg?: string
  text: string
}

/**
 * Compile a `(2*rows) × (2*cols)` subpixel color matrix (`string | null`) into
 * `rows × cols` terminal cells using Unicode 2x2 Quadrant Blocks (`U+2580–U+259F`).
 *
 * - Cells with any `null` subpixel leave `bg` unset (`undefined`) so sprites float
 *   crisply over transparent terminals with zero background box.
 * - Fully filled cells with 2 colors render exact 4-subpixel `fg`/`bg` pairs;
 *   3-4 color cells quantize smoothly to the lowest-error 2-color pair.
 */
export function compileQuadrantGrid(
  pixels: readonly (readonly (string | null)[])[],
  charOverlay?: { ch: string; col: number; fg: string; row: number }
): SpriteRun[][] {
  const rows: SpriteRun[][] = []
  const pixelRows = pixels.length
  const pixelCols = pixels.reduce((max, row) => Math.max(max, row.length), 0)
  const termRows = Math.ceil(pixelRows / 2)
  const termCols = Math.ceil(pixelCols / 2)

  for (let termRow = 0; termRow < termRows; termRow += 1) {
    const r0 = pixels[termRow * 2] ?? []
    const r1 = pixels[termRow * 2 + 1] ?? []
    const runs: SpriteRun[] = []

    const pushCell = (text: string, fg?: string, bg?: string) => {
      const prev = runs.at(-1)
      if (prev && prev.fg === fg && prev.bg === bg) {
        prev.text += text
      } else {
        runs.push({ text, ...(fg === undefined ? {} : { fg }), ...(bg === undefined ? {} : { bg }) })
      }
    }

    for (let termCol = 0; termCol < termCols; termCol += 1) {
      if (charOverlay && charOverlay.row === termRow && charOverlay.col === termCol) {
        pushCell(charOverlay.ch, charOverlay.fg)
        continue
      }

      const quad: readonly (string | null)[] = [
        r0[termCol * 2] ?? null,
        r0[termCol * 2 + 1] ?? null,
        r1[termCol * 2] ?? null,
        r1[termCol * 2 + 1] ?? null
      ]

      const filled: string[] = []
      let nonNullMask = 0
      for (let i = 0; i < 4; i += 1) {
        const c = quad[i]
        if (c !== null && c !== undefined) {
          filled.push(c)
          nonNullMask |= 1 << i
        }
      }

      if (nonNullMask === 0) {
        pushCell(' ')
        continue
      }

      // Partial cell (contains transparent subpixels): never paint `bg`!
      if (nonNullMask !== 0b1111) {
        const counts = new Map<string, number>()
        for (const c of filled) {
          counts.set(c, (counts.get(c) ?? 0) + 1)
        }
        let dominant = filled[0]!
        let bestCount = -1
        for (const [color, count] of counts) {
          if (count > bestCount) {
            dominant = color
            bestCount = count
          }
        }
        pushCell(QUADRANT_GLYPH[nonNullMask]!, dominant)
        continue
      }

      // Fully filled 2x2 cell: check unique colors.
      const unique: string[] = []
      for (const c of filled) {
        if (!unique.includes(c)) {
          unique.push(c)
        }
      }

      if (unique.length === 1) {
        pushCell('█', unique[0]!)
        continue
      }

      let colorA = unique[0]!
      let colorB = unique[1]!
      if (unique.length > 2) {
        let bestErr = Number.POSITIVE_INFINITY
        for (let i = 0; i < unique.length; i += 1) {
          for (let j = i + 1; j < unique.length; j += 1) {
            const ca = unique[i]!
            const cb = unique[j]!
            let err = 0
            for (const px of filled) {
              err += Math.min(rgbDistSq(px, ca), rgbDistSq(px, cb))
            }
            if (err < bestErr) {
              bestErr = err
              colorA = ca
              colorB = cb
            }
          }
        }
      }

      let maskA = 0
      for (let i = 0; i < 4; i += 1) {
        const px = quad[i]!
        if (px === colorA || (px !== colorB && rgbDistSq(px, colorA) <= rgbDistSq(px, colorB))) {
          maskA |= 1 << i
        }
      }

      if (maskA === 0b1111) {
        pushCell('█', colorA)
      } else if (maskA === 0) {
        pushCell('█', colorB)
      } else {
        pushCell(QUADRANT_GLYPH[maskA]!, colorA, colorB)
      }
    }

    rows.push(runs)
  }

  return rows
}

function mapTokenGrid(
  grid: readonly string[],
  palette: Readonly<Record<string, string>>
): (string | null)[][] {
  return grid.map(line =>
    [...line].map(ch => (ch === '.' ? null : (palette[ch] ?? null)))
  )
}

function PixelSpriteRows({ rows, width }: { rows: readonly (readonly SpriteRun[])[]; width: number }) {
  return (
    <Box flexDirection="column" flexShrink={0} width={width}>
      {rows.map((runs, rowIndex) => (
        <Text key={rowIndex} wrap="truncate-end">
          {runs.map((run, runIndex) =>
            run.fg === undefined && run.bg === undefined ? (
              run.text
            ) : (
              <span
                bg={run.bg === undefined ? undefined : toRenderableColor(run.bg)}
                fg={run.fg === undefined ? undefined : toRenderableColor(run.fg)}
                key={runIndex}
              >
                {run.text}
              </span>
            )
          )}
        </Text>
      ))}
    </Box>
  )
}

function tokenColorsFor(
  p: JewelSpritePalette,
  state: ImmortalSpriteState,
  t: Theme
): Record<string, string> {
  if (state === 'failed') {
    return {
      A: t.color.error,
      B: mixHex(p.base, '#474c59', 0.62),
      E: t.color.error,
      H: mixHex(p.highlight, '#787f90', 0.64),
      K: mixHex(p.beak, '#7d3a3a', 0.55),
      L: mixHex(p.bright, '#5b6170', 0.62),
      O: p.outline,
      S: mixHex(p.shadow, '#232732', 0.6),
      W: t.color.error,
      w: mixHex(p.wing, '#3b414f', 0.7)
    }
  }
  if (state === 'waiting') {
    return {
      A: mixHex(p.accent, p.shadow, 0.25),
      B: mixHex(p.base, p.shadow, 0.18),
      E: p.eye,
      H: mixHex(p.highlight, p.bright, 0.28),
      K: mixHex(p.beak, p.shadow, 0.16),
      L: mixHex(p.bright, p.base, 0.2),
      O: p.outline,
      S: p.shadow,
      W: mixHex(p.wingGlow, p.wing, 0.25),
      w: mixHex(p.wing, p.shadow, 0.25)
    }
  }
  if (state === 'done') {
    return {
      A: t.color.ok,
      B: p.base,
      E: p.eye,
      H: p.highlight,
      K: mixHex(p.beak, t.color.ok, 0.28),
      L: p.bright,
      O: p.outline,
      S: p.shadow,
      W: p.wingGlow,
      w: mixHex(p.wing, t.color.ok, 0.28)
    }
  }
  return {
    A: p.accent,
    B: p.base,
    E: p.eye,
    H: p.highlight,
    K: p.beak,
    L: p.bright,
    O: p.outline,
    S: p.shadow,
    W: p.wingGlow,
    w: p.wing
  }
}

// ── 1. ImmortalCrestSprite (6 terminal rows × 18 cols = 36×12 subpixels) ─
// Option 1: Majestic Persian Simurgh — airborne soaring phoenix-peacock with
// swept luminous wings, graceful S-neck, backward-swept royal crest plume,
// cascading cyan-gold peacock tail feathers, and zero stubby legs.

const CREST_ACTIVE_FRAMES: readonly (readonly string[])[] = [
  // Frame 0: soaring high wingbeat + cascading glowing peacock tail plumes
  [
    '......WWWWWW..............WW........',
    '....WWWWwwwwOO..........AAHHLL......',
    '...WWwwwwwwBBBOO..........OOLLHH....',
    '.....OOwwwwBBBBBOO........OLLLLHO...',
    '........OOBBBBLLLLOO....OOLLLEEWKK..',
    '....AA....OOSSBBLLLLOOOOLLLLHHLLKK..',
    '..AAHHAA....OOSSBBBBLLLLHHHHLLSOO...',
    '....KKBBSS....OOSSSSBBBBLLLLSOO.....',
    '..KKLL..BBSS....OOOOSSSSSSOOO.......',
    'AAHH....OOSSBB......AAKK............',
    '..AA......KKLL....AAHH..............',
    '............AA......................'
  ],
  // Frame 1: graceful wide gliding sweep + fluttering tail ribbons
  [
    '..........................WW........',
    '....WWWWWW..............AAHHLL......',
    '..WWWWwwwwBBBOO...........OOLLHH....',
    '.WWwwwwwwBBBBBOO..........OLLLLHO...',
    '....OOwwwwBBBBLLLLOO....OOLLLEEWKK..',
    '...AA...OOSSBBBBLLLLOOOOLLLLHHLLKK..',
    '.AAHHAA...OOSSBBBBBBLLLLHHHHLLSOO...',
    '...KKBBSS...OOSSSSBBBBBBLLLLSOO.....',
    '.KKLL..BBSS.....OOOOSSSSSSOOO.......',
    '..AAHH..OOSSBB......AAKK............',
    '....AA....KKLL....AAHH..............',
    '............AA......................'
  ]
]

const CREST_IDLE_GRID: readonly string[] = [
  '..........................WW........',
  '........................AAHHLL......',
  '........WWWWwwOO..........OOLLHH....',
  '......WWWWwwwwBBBOO.......OLLLLHO...',
  '........OOwwwwBBBBBOO...OOLLLOOLLK..',
  '.....AA...OOSSBBLLLLOOOOLLLLHHLLKK..',
  '...AAHHAA...OOSSBBBBLLLLHHHHLLSOO...',
  '.....KKBBSS...OOSSSSBBBBLLLLSOO.....',
  '...KKLL..BBSS...OOOOSSSSSSOOO.......',
  '.AAHH....OOSSBB.....AAKK............',
  '...AA......KKLL.....................',
  '....................................'
]

export interface ImmortalCrestSpriteProps {
  /** Animate soaring wings when true; show calm resting Simurgh with `z` when false. */
  active?: boolean
  /** Animation tick counter (cycles active frames on `frame % 2`). */
  frame?: number
  t: Theme
}

/**
 * 6-row × 18-col (36×12 true-subpixel) 2x2 quadrant-block Majestic Persian
 * Simurgh Crest in royal gold, celestial lapis & iridescent cyan tones for
 * the Immortals Board and F6 Agent View header.
 */
export function ImmortalCrestSprite({ active = false, frame = 0, t }: ImmortalCrestSpriteProps) {
  const colors = tokenColorsFor(COORDINATOR_PALETTE, active ? 'working' : 'waiting', t)
  const grid = active ? CREST_ACTIVE_FRAMES[Math.abs(Math.trunc(frame)) % CREST_ACTIVE_FRAMES.length]! : CREST_IDLE_GRID
  const rows = compileQuadrantGrid(
    mapTokenGrid(grid, colors),
    active ? undefined : { ch: 'z', col: 0, fg: t.ds.meta, row: 0 }
  )

  return <PixelSpriteRows rows={rows} width={18} />
}

// ── 2. ImmortalSprite (3 terminal rows × 12 cols = 24×6 subpixels) ───────

const SPRITE_WORKING_FRAMES: readonly (readonly string[])[] = [
  // Frame 0: soaring airborne Simurgh — lifted luminous wings, backward-swept crest, iridescent tail
  [
    '....WWWWWW....AAHH......',
    '..WWwwwwBBBOO..OLLHH....',
    'AA..OOBBBBLLLOOLLEEWKK..',
    '..KKBBSSBBLLLLHHHLLSO...',
    'AAHH..OOSSSSBBLLSSOO....',
    '..AA....KKLL..AA........'
  ],
  // Frame 1: wide gliding wingbeat + trailing glowing tail shimmer
  [
    '..WWWWWW......AAHH......',
    'WWwwwwBBBBBOO..OLLHH....',
    '.AA.OOBBBBLLLOOLLEEWKK..',
    '..KKBBSSBBLLLLHHHLLSO...',
    '.AAHH.OOSSSSBBLLSSOO....',
    '...AA...KKLL..AA........'
  ]
]

const SPRITE_WORKING_COORDINATOR_FRAMES: readonly (readonly string[])[] = [
  [
    '....WWWWWW...KAAHH......',
    '..WWwwwwBBBOO..OLLHH....',
    'AA..OOBBBBLLLOOLLEEWKK..',
    '..KKBBSSBBLLLLHHHLLSO...',
    'AAHH..OOSSSSBBLLSSOO....',
    '..AA....KKLL..AA........'
  ],
  [
    '..WWWWWW.....KAAHH......',
    'WWwwwwBBBBBOO..OLLHH....',
    '.AA.OOBBBBLLLOOLLEEWKK..',
    '..KKBBSSBBLLLLHHHLLSO...',
    '.AAHH.OOSSSSBBLLSSOO....',
    '...AA...KKLL..AA........'
  ]
]

const SPRITE_WAITING_GRID: readonly string[] = [
  '..............AAHH......',
  '......WWwwBBOO.OLLHH....',
  '..AA..OOBBBBLLLOLLOOLK..',
  '...KKBSSBBLLLLHHHLLSO...',
  '.AAHH.OOSSSSBBLLSSOO....',
  '........KKLL............'
]

const SPRITE_WAITING_COORDINATOR_GRID: readonly string[] = [
  '.............KAAHH......',
  '......WWwwBBOO.OLLHH....',
  '..AA..OOBBBBLLLOLLOOLK..',
  '...KKBSSBBLLLLHHHLLSO...',
  '.AAHH.OOSSSSBBLLSSOO....',
  '........KKLL............'
]

const SPRITE_DONE_GRID: readonly string[] = [
  '..WWWWWW....AAHHAA......',
  'WWwwwwBBBBBOO..OLLHH....',
  'AA..OOBBBBLLLOOLLEEWKK..',
  '..KKBBSSBBLLLLHHHLLSO...',
  'AAHH..OOSSSSBBLLSSOO....',
  '..AA....KKLL..AA........'
]

const SPRITE_FAILED_GRID: readonly string[] = [
  '......WWww....SSOO......',
  '....OOwwSSBOO..OSSOO....',
  'SS..OOSSSSSSOOOSEEOK....',
  '..SSSSBBBBSSSSSSSOO.....',
  '....OOSSSSSSSSOO........',
  '........................'
]

export interface ImmortalSpriteProps {
  /** Member jewel accent color; defaults to `t.color.accent` (or gold for coordinator). */
  color?: string
  /** Adds a royal gold plume gleam for the swarm coordinator. */
  coordinator?: boolean
  /** Animation tick counter used when `state === 'working'`. */
  frame?: number
  state: ImmortalSpriteState
  t: Theme
}

/**
 * Compact 3-row × 12-col (24×6 true-subpixel) 2x2 quadrant-block airborne
 * Majestic Persian Simurgh sprite for roster cards.
 */
export function ImmortalSprite({ color, coordinator = false, frame = 0, state, t }: ImmortalSpriteProps) {
  const jewel = paletteFromColor(color, coordinator, t)
  const colors = tokenColorsFor(jewel, state, t)

  const tick = Math.abs(Math.trunc(frame)) % 2
  const grid =
    state === 'working'
      ? (coordinator ? SPRITE_WORKING_COORDINATOR_FRAMES[tick]! : SPRITE_WORKING_FRAMES[tick]!)
      : state === 'waiting'
        ? (coordinator ? SPRITE_WAITING_COORDINATOR_GRID : SPRITE_WAITING_GRID)
        : state === 'done'
          ? SPRITE_DONE_GRID
          : SPRITE_FAILED_GRID

  const rows = compileQuadrantGrid(
    mapTokenGrid(grid, colors),
    state === 'waiting' ? { ch: 'z', col: 0, fg: t.ds.meta, row: 0 } : undefined
  )

  return <PixelSpriteRows rows={rows} width={12} />
}

// ── 3. ImmortalRosterStrip ───────────────────────────────────────────────

export interface ImmortalRosterItem {
  id: string
  name: string
  role?: string
  state: ImmortalSpriteState
  subtitle?: string
  isCoordinator?: boolean
  /** Optional explicit accent color; defaults to `memberAccentColor(name, t, isCoordinator)`. */
  color?: string
}

export interface ImmortalRosterStripProps {
  /** Omit pixel sprites on ultra-short viewports (`height < 20`). */
  compact?: boolean
  /** Animation tick counter forwarded to working sprites. */
  frame?: number
  items: readonly ImmortalRosterItem[]
  onSelect?: (id: string) => void
  selectedId?: string | null
  t: Theme
}

const stateBadge = (state: ImmortalSpriteState, t: Theme): { color: string; glyph: string; label: string } => {
  switch (state) {
    case 'working':
      return { color: t.color.accent, glyph: GLYPH.state, label: 'working' }
    case 'done':
      return { color: t.color.ok, glyph: '✓', label: 'done' }
    case 'failed':
      return { color: t.color.error, glyph: '✗', label: 'failed' }
    default:
      return { color: t.ds.meta, glyph: GLYPH.thinking, label: 'waiting' }
  }
}

/**
 * Horizontal wrapping visual roster strip pairing each member's animated
 * airborne Simurgh sprite with their jewel-tinted name, live state, and subtitle.
 */
export function ImmortalRosterStrip({
  compact = false,
  frame = 0,
  items,
  onSelect,
  selectedId = null,
  t
}: ImmortalRosterStripProps) {
  if (!items.length) {
    return null
  }

  return (
    <Box flexDirection="row" flexShrink={0} flexWrap="wrap" gap={2} width="100%">
      {items.map(item => {
        const accent = item.color ?? memberAccentColor(item.name, t, Boolean(item.isCoordinator))
        const badge = stateBadge(item.state, t)
        const selected = selectedId !== null && selectedId === item.id
        const detail = item.subtitle ?? item.role ?? ''

        return (
          <Box
            backgroundColor={selected ? t.ds.selected : undefined}
            flexDirection="row"
            flexShrink={0}
            gap={1}
            key={item.id}
            onMouseDown={onSelect ? () => onSelect(item.id) : undefined}
            paddingX={selected ? 1 : 0}
          >
            {compact ? null : (
              <ImmortalSprite
                color={accent}
                coordinator={Boolean(item.isCoordinator)}
                frame={frame}
                state={item.state}
                t={t}
              />
            )}
            <Box flexDirection="column" flexShrink={0}>
              <Text wrap="truncate-end">
                {selected ? <Span bold color={t.color.accent}>{`${GLYPH.prompt} `}</Span> : null}
                <Span bold color={accent}>{item.name}</Span>
                {item.isCoordinator ? <Span color={t.color.warn}> ♛</Span> : null}
              </Text>
              <Text wrap="truncate-end">
                <Span color={badge.color}>{`${badge.glyph} `}</Span>
                <Span color={item.state === 'waiting' ? t.ds.meta : t.ds.secondary}>{badge.label}</Span>
              </Text>
              {detail ? (
                <Text color={t.ds.meta} wrap="truncate-end">
                  {detail}
                </Text>
              ) : null}
            </Box>
          </Box>
        )
      })}
    </Box>
  )
}

// ── 4. SectionRuleHeader & MiniProgressBar ───────────────────────────────

export interface SectionRuleHeaderProps {
  label: string
  meta?: string
  t: Theme
  width: number
}

/**
 * Full-width section header (`Overview · 2 of 6 tasks done ──────────`) used
 * across the Immortals Board and F6 Agent View.
 */
export function SectionRuleHeader({ label, meta, t, width }: SectionRuleHeaderProps) {
  const headText = meta ? `${label} ${GLYPH.separator} ${meta}` : label
  const ruleWidth = Math.max(0, Math.floor(width) - stringWidth(headText) - 1)

  return (
    <Box flexShrink={0} height={1} width="100%">
      <Text wrap="truncate-end">
        <Span bold color={t.color.primary}>{label}</Span>
        {meta ? (
          <>
            <Span color={t.ds.separator}>{` ${GLYPH.separator} `}</Span>
            <Span color={t.ds.meta}>{meta}</Span>
          </>
        ) : null}
        {ruleWidth > 0 ? <Span color={t.ds.hairline}>{` ${'─'.repeat(ruleWidth)}`}</Span> : null}
      </Text>
    </Box>
  )
}

export interface MiniProgressBarProps {
  done: number
  total: number
  t: Theme
  width?: number
}

/**
 * Compact `▓`/`░` progress meter (emerald when complete, lapis while active).
 */
export function MiniProgressBar({ done, total, t, width = 5 }: MiniProgressBarProps) {
  const cells = Math.max(1, Math.floor(width))
  const safeTotal = Math.max(0, total)
  const safeDone = Math.max(0, Math.min(safeTotal, done))
  const complete = safeTotal > 0 && safeDone >= safeTotal
  let filled = safeTotal > 0 ? Math.round((safeDone / safeTotal) * cells) : 0
  if (safeDone > 0 && filled === 0) {
    filled = 1
  }
  filled = Math.min(cells, filled)
  const empty = cells - filled
  const fillColor = complete ? t.color.ok : t.color.accent

  return (
    <Text wrap="truncate-end">
      {filled > 0 ? <Span color={fillColor}>{'▓'.repeat(filled)}</Span> : null}
      {empty > 0 ? <Span color={t.ds.separator}>{'░'.repeat(empty)}</Span> : null}
    </Text>
  )
}
