// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
// 2x2 quadrant-block (U+2580–U+259F) Persian Simurgh subpixel sprites and roster
// primitives shared by the Immortals Swarm Board and F6 Agent View.
import { GLYPH } from '../domain/nocturne.js'
import { stringWidth } from '../lib/terminalRuntime.opentui.js'
import type { Theme } from '../theme.js'
import { Box, Span, Text, toRenderableColor } from './primitives.js'

export type ImmortalSpriteState = 'done' | 'failed' | 'waiting' | 'working'

export interface JewelSpritePalette {
  textDark: string; textLight: string; outline: string; shadow: string; base: string; bright: string
  highlight: string; wing: string; wingGlow: string; beak: string; eye: string; accent: string
}

const PALETTE_KEYS = [
  'textDark', 'textLight', 'outline', 'shadow', 'base', 'bright', 'highlight', 'wing', 'wingGlow', 'beak', 'eye', 'accent'
] as const

const mkPalette = (hexes: string): JewelSpritePalette => {
  const parts = hexes.split(' ')
  return Object.fromEntries(PALETTE_KEYS.map((k, i) => [k, `#${parts[i]!}`])) as unknown as JewelSpritePalette
}

const COORDINATOR_PALETTE = mkPalette('f0b84c 8a5b00 1e1308 8f4f12 d98422 f5b53d ffe99e 9ecbff f8fcff ffd56b 0f0904 64d2ff')
const WORKER_PALETTES: readonly JewelSpritePalette[] = [
  mkPalette('6ea8fe 1f64b5 0b1224 1e428a 417be0 75b0ff d0e6ff b8dcff f5fbff f5c258 070b17 a78bfa'),
  mkPalette('57ca85 17754b 091f16 176641 2fa668 5fd694 c4fae0 b8f2e6 f2fffd f5c258 06140e 56c8d8'),
  mkPalette('b39cf0 7047b5 160d29 4c2e94 7f5ad9 b08ff7 e6d8ff d9ccff faf7ff f5c258 0d071a f472b6'),
  mkPalette('56c8d8 0c6983 0a222b 14697d 2ca9be 63d8e8 cbf7fc c4f1ff f2fdff f5c258 07161c ffd166'),
  mkPalette('f47067 b4233f 260b10 8a1e2e d43f4d f7747b ffc9c9 ffd4d8 fff5f6 f7cc62 170609 fb923c'),
  mkPalette('e88bc4 9c286a 2b0f24 8c286a cf55a4 f28cd0 ffd4f0 f5d0eb fff5fc f7cc62 1c0917 7dd3fc'),
  mkPalette('f0a265 9a4f1f 2c1408 9c4314 de6f28 fa9c52 ffe0b5 ffe4c4 fffaf2 ffe066 1c0d04 fde047')
]
const ALL_PALETTES: readonly JewelSpritePalette[] = [COORDINATOR_PALETTE, ...WORKER_PALETTES]

const HEX_RE = /^#?([0-9a-f]{6})$/i
const parseHex = (hex: string): readonly [number, number, number] | null => {
  const m = HEX_RE.exec(hex.trim())
  if (!m) return null
  const n = Number.parseInt(m[1]!, 16)
  return [(n >> 16) & 0xff, (n >> 8) & 0xff, n & 0xff]
}

const rgbDistSq = (a: string, b: string): number => {
  const pa = parseHex(a), pb = parseHex(b)
  if (!pa || !pb) return a === b ? 0 : 195_075
  return (pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2 + (pa[2] - pb[2]) ** 2
}

const mixHex = (from: string, to: string, amount: number): string => {
  const a = parseHex(from), b = parseHex(to)
  if (!a || !b) return from
  const c = (i: 0 | 1 | 2) => Math.max(0, Math.min(255, Math.round(a[i] + (b[i] - a[i]) * amount))).toString(16).padStart(2, '0')
  return `#${c(0)}${c(1)}${c(2)}`
}

export function isLightTheme(t: Theme): boolean {
  const rgb = parseHex(t.ds.screen) ?? parseHex(t.color.overlayBg)
  return Boolean(rgb && (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) / 255 >= 0.6)
}

function hashMemberName(name: string): number {
  let hash = 2166136261
  const s = name.trim().toLowerCase()
  for (let i = 0; i < s.length; i += 1) hash = Math.imul(hash ^ s.charCodeAt(i), 16777619)
  return hash >>> 0
}

function paletteFromColor(color: string | undefined, coordinator: boolean, t: Theme): JewelSpritePalette {
  if (!color) return coordinator ? COORDINATOR_PALETTE : WORKER_PALETTES[0]!
  const lower = color.trim().toLowerCase()
  const matched = ALL_PALETTES.find(e => e.textDark.toLowerCase() === lower || e.textLight.toLowerCase() === lower || e.base.toLowerCase() === lower)
  if (matched) return matched
  if (lower === t.color.warn.toLowerCase()) return COORDINATOR_PALETTE
  return {
    textDark: color, textLight: color, outline: mixHex(color, '#0a0c14', 0.82), shadow: mixHex(color, '#0f1422', 0.48),
    base: color, bright: mixHex(color, '#ffffff', 0.28), highlight: mixHex(color, '#fffaf0', 0.68),
    wing: mixHex(color, '#e2efff', 0.65), wingGlow: '#f8fbff', beak: '#f5c258', eye: '#0b0e16', accent: '#64d2ff'
  }
}

/** Deterministic Nocturne jewel accent color for a swarm member or subagent (>= 4.5:1 contrast). */
export function memberAccentColor(name: string, t: Theme, isCoordinator = false): string {
  if (isCoordinator) return t.color.warn
  const p = WORKER_PALETTES[hashMemberName(name) % WORKER_PALETTES.length]!
  return isLightTheme(t) ? p.textLight : p.textDark
}

const QUADRANT_GLYPH = ' ▘▝▀▖▌▞▛▗▚▐▜▄▙▟█'

export interface SpriteRun { bg?: string; fg?: string; text: string }

/** Compile a `(2*rows) × (2*cols)` subpixel matrix into `rows × cols` 2x2 Quadrant Block runs. */
export function compileQuadrantGrid(
  pixels: readonly (readonly (string | null)[])[],
  charOverlay?: { ch: string; col: number; fg: string; row: number }
): SpriteRun[][] {
  const rows: SpriteRun[][] = []
  const termRows = Math.ceil(pixels.length / 2)
  const termCols = Math.ceil(pixels.reduce((m, r) => Math.max(m, r.length), 0) / 2)

  for (let tr = 0; tr < termRows; tr += 1) {
    const r0 = pixels[tr * 2] ?? [], r1 = pixels[tr * 2 + 1] ?? []
    const runs: SpriteRun[] = []
    const push = (text: string, fg?: string, bg?: string) => {
      const prev = runs.at(-1)
      if (prev && prev.fg === fg && prev.bg === bg) prev.text += text
      else runs.push({ text, ...(fg === undefined ? {} : { fg }), ...(bg === undefined ? {} : { bg }) })
    }

    for (let tc = 0; tc < termCols; tc += 1) {
      if (charOverlay && charOverlay.row === tr && charOverlay.col === tc) { push(charOverlay.ch, charOverlay.fg); continue }
      const quad = [r0[tc * 2] ?? null, r0[tc * 2 + 1] ?? null, r1[tc * 2] ?? null, r1[tc * 2 + 1] ?? null] as const
      const filled: string[] = []
      let mask = 0
      for (let i = 0; i < 4; i += 1) if (quad[i] !== null) { filled.push(quad[i]!); mask |= 1 << i }
      if (mask === 0) { push(' '); continue }

      if (mask !== 0b1111) {
        const counts = new Map<string, number>()
        let dom = filled[0]!, best = -1
        for (const c of filled) counts.set(c, (counts.get(c) ?? 0) + 1)
        for (const [c, n] of counts) if (n > best) { dom = c; best = n }
        push(QUADRANT_GLYPH[mask]!, dom)
        continue
      }

      const uniq: string[] = []
      for (const c of filled) if (!uniq.includes(c)) uniq.push(c)
      if (uniq.length === 1) { push('█', uniq[0]!); continue }

      let ca = uniq[0]!, cb = uniq[1]!
      if (uniq.length > 2) {
        let bestErr = Number.POSITIVE_INFINITY
        for (let i = 0; i < uniq.length; i += 1) {
          for (let j = i + 1; j < uniq.length; j += 1) {
            let err = 0
            for (const px of filled) err += Math.min(rgbDistSq(px, uniq[i]!), rgbDistSq(px, uniq[j]!))
            if (err < bestErr) { bestErr = err; ca = uniq[i]!; cb = uniq[j]! }
          }
        }
      }
      let maskA = 0
      for (let i = 0; i < 4; i += 1) {
        const px = quad[i]!
        if (px === ca || (px !== cb && rgbDistSq(px, ca) <= rgbDistSq(px, cb))) maskA |= 1 << i
      }
      if (maskA === 0b1111) push('█', ca)
      else if (maskA === 0) push('█', cb)
      else push(QUADRANT_GLYPH[maskA]!, ca, cb)
    }
    rows.push(runs)
  }
  return rows
}

export const decodeRle = (s: string): string => s.replace(/(\d+)([^\d])/g, (_, n: string, ch: string) => ch.repeat(Number(n)))
const decodeGrid = (s: string): readonly string[] => decodeRle(s).split('|')
const mapTokenGrid = (grid: readonly string[], palette: Readonly<Record<string, string>>): (string | null)[][] =>
  grid.map(line => [...line].map(ch => (ch === '.' ? null : (palette[ch] ?? null))))

export function PixelSpriteRows({ rows, width }: { rows: readonly (readonly SpriteRun[])[]; width: number }) {
  return (
    <Box flexDirection="column" flexShrink={0} width={width}>
      {rows.map((runs, r) => (
        <Text key={r} wrap="truncate-end">
          {runs.map((run, i) => run.fg === undefined && run.bg === undefined ? run.text : (
            <span bg={run.bg === undefined ? undefined : toRenderableColor(run.bg)} fg={run.fg === undefined ? undefined : toRenderableColor(run.fg)} key={i}>{run.text}</span>
          ))}
        </Text>
      ))}
    </Box>
  )
}

function tokenColorsFor(p: JewelSpritePalette, state: ImmortalSpriteState, t: Theme): Record<string, string> {
  if (state === 'failed') {
    return {
      A: t.color.error, B: mixHex(p.base, '#474c59', 0.62), E: t.color.error, H: mixHex(p.highlight, '#787f90', 0.64),
      K: mixHex(p.beak, '#7d3a3a', 0.55), L: mixHex(p.bright, '#5b6170', 0.62), O: p.outline,
      S: mixHex(p.shadow, '#232732', 0.6), W: t.color.error, w: mixHex(p.wing, '#3b414f', 0.7)
    }
  }
  if (state === 'waiting') {
    return {
      A: mixHex(p.accent, p.shadow, 0.25), B: mixHex(p.base, p.shadow, 0.18), E: p.eye, H: mixHex(p.highlight, p.bright, 0.28),
      K: mixHex(p.beak, p.shadow, 0.16), L: mixHex(p.bright, p.base, 0.2), O: p.outline, S: p.shadow,
      W: mixHex(p.wingGlow, p.wing, 0.25), w: mixHex(p.wing, p.shadow, 0.25)
    }
  }
  if (state === 'done') {
    return { A: t.color.ok, B: p.base, E: p.eye, H: p.highlight, K: mixHex(p.beak, t.color.ok, 0.28), L: p.bright, O: p.outline, S: p.shadow, W: p.wingGlow, w: mixHex(p.wing, t.color.ok, 0.28) }
  }
  return { A: p.accent, B: p.base, E: p.eye, H: p.highlight, K: p.beak, L: p.bright, O: p.outline, S: p.shadow, W: p.wingGlow, w: p.wing }
}

// ── 1. ImmortalCrestSprite (6×18 cells = 36×12 subpixels) ────────────────
const CREST_ACTIVE_FRAMES = [
  decodeGrid('6.6W14.WW8.|4.4W4wOO10.AAHHLL6.|3.WW6w3BOO10.OOLLHH4.|5.OO4w5BOO8.O4LHO3.|8.OO4B4LOO4.OO3LEEWKK..|4.AA4.OOSSBB4L4O4LHHLLKK..|..AAHHAA4.OOSS4B4L4HLLSOO3.|4.KKBBSS4.OO4S4B4LSOO5.|..KKLL..BBSS4.4O6S3O7.|AAHH4.OOSSBB6.AAKK12.|..AA6.KKLL4.AAHH14.|12.AA22.'),
  decodeGrid('26.WW8.|4.6W14.AAHHLL6.|..4W4w3BOO11.OOLLHH4.|.WW6w5BOO10.O4LHO3.|4.OO4w4B4LOO4.OO3LEEWKK..|3.AA3.OOSS4B4L4O4LHHLLKK..|.AAHHAA3.OOSS6B4L4HLLSOO3.|3.KKBBSS3.OO4S6B4LSOO5.|.KKLL..BBSS5.4O6S3O7.|..AAHH..OOSSBB6.AAKK12.|4.AA4.KKLL4.AAHH14.|12.AA22.')
] as const
const CREST_IDLE_GRID = decodeGrid('26.WW8.|24.AAHHLL6.|8.4WwwOO10.OOLLHH4.|6.4W4w3BOO7.O4LHO3.|8.OO4w5BOO3.OO3LOOLLK..|5.AA3.OOSSBB4L4O4LHHLLKK..|3.AAHHAA3.OOSS4B4L4HLLSOO3.|5.KKBBSS3.OO4S4B4LSOO5.|3.KKLL..BBSS3.4O6S3O7.|.AAHH4.OOSSBB5.AAKK12.|3.AA6.KKLL21.|36.')

export interface ImmortalCrestSpriteProps { active?: boolean; frame?: number; t: Theme }

/** 6×18 cell (36×12 subpixel) 2x2 quadrant-block Majestic Persian Simurgh Crest. */
export function ImmortalCrestSprite({ active = false, frame = 0, t }: ImmortalCrestSpriteProps) {
  const colors = tokenColorsFor(COORDINATOR_PALETTE, active ? 'working' : 'waiting', t)
  const grid = active ? CREST_ACTIVE_FRAMES[Math.abs(Math.trunc(frame)) % CREST_ACTIVE_FRAMES.length]! : CREST_IDLE_GRID
  const rows = compileQuadrantGrid(mapTokenGrid(grid, colors), active ? undefined : { ch: 'z', col: 0, fg: t.ds.meta, row: 0 })
  return <PixelSpriteRows rows={rows} width={18} />
}

// ── 2. ImmortalSprite (3×12 cells = 24×6 subpixels) ──────────────────────
const withCrown = (g: readonly string[]): readonly string[] => [`${g[0]!.slice(0, 13)}K${g[0]!.slice(14)}`, ...g.slice(1)]
const SPRITE_WORKING_FRAMES = [
  decodeGrid('4.6W4.AAHH6.|..WW4w3BOO..OLLHH4.|AA..OO4B3LOOLLEEWKK..|..KKBBSSBB4L3HLLSO3.|AAHH..OO4SBBLLSSOO4.|..AA4.KKLL..AA8.'),
  decodeGrid('..6W6.AAHH6.|WW4w5BOO..OLLHH4.|.AA.OO4B3LOOLLEEWKK..|..KKBBSSBB4L3HLLSO3.|.AAHH.OO4SBBLLSSOO4.|3.AA3.KKLL..AA8.')
] as const
const SPRITE_WAITING_GRID = decodeGrid('14.AAHH6.|6.WWwwBBOO.OLLHH4.|..AA..OO4B3LOLLOOLK..|3.KKBSSBB4L3HLLSO3.|.AAHH.OO4SBBLLSSOO4.|8.KKLL12.')
const SPRITE_DONE_GRID = decodeGrid('..6W4.AAHHAA6.|WW4w5BOO..OLLHH4.|AA..OO4B3LOOLLEEWKK..|..KKBBSSBB4L3HLLSO3.|AAHH..OO4SBBLLSSOO4.|..AA4.KKLL..AA8.')
const SPRITE_FAILED_GRID = decodeGrid('6.WWww4.SSOO6.|4.OOwwSSBOO..OSSOO4.|SS..OO6S3OSEEOK4.|..4S4B7SOO5.|4.OO8SOO8.|24.')

export interface ImmortalSpriteProps { color?: string; coordinator?: boolean; frame?: number; state: ImmortalSpriteState; t: Theme }

/** Compact 3×12 cell (24×6 subpixel) airborne Persian Simurgh sprite for roster cards. */
export function ImmortalSprite({ color, coordinator = false, frame = 0, state, t }: ImmortalSpriteProps) {
  const colors = tokenColorsFor(paletteFromColor(color, coordinator, t), state, t)
  const tick = Math.abs(Math.trunc(frame)) % 2
  const base = state === 'working' ? SPRITE_WORKING_FRAMES[tick]! : state === 'waiting' ? SPRITE_WAITING_GRID : state === 'done' ? SPRITE_DONE_GRID : SPRITE_FAILED_GRID
  const grid = coordinator && (state === 'working' || state === 'waiting') ? withCrown(base) : base
  const rows = compileQuadrantGrid(mapTokenGrid(grid, colors), state === 'waiting' ? { ch: 'z', col: 0, fg: t.ds.meta, row: 0 } : undefined)
  return <PixelSpriteRows rows={rows} width={12} />
}

// ── 3. ImmortalRosterStrip ───────────────────────────────────────────────
export interface ImmortalRosterItem {
  id: string; name: string; role?: string; state: ImmortalSpriteState; subtitle?: string; isCoordinator?: boolean; color?: string
}
export interface ImmortalRosterStripProps {
  compact?: boolean; frame?: number; items: readonly ImmortalRosterItem[]; onSelect?: (id: string) => void; selectedId?: string | null; t: Theme
}

const stateBadge = (state: ImmortalSpriteState, t: Theme) =>
  state === 'working' ? { color: t.color.accent, glyph: GLYPH.state, label: 'working' }
  : state === 'done' ? { color: t.color.ok, glyph: '✓', label: 'done' }
  : state === 'failed' ? { color: t.color.error, glyph: '✗', label: 'failed' }
  : { color: t.ds.meta, glyph: GLYPH.thinking, label: 'waiting' }

/** Wrapping visual roster strip pairing Simurgh sprites with jewel-tinted names and live states. */
export function ImmortalRosterStrip({ compact = false, frame = 0, items, onSelect, selectedId = null, t }: ImmortalRosterStripProps) {
  if (!items.length) return null
  return (
    <Box flexDirection="row" flexShrink={0} flexWrap="wrap" gap={2} width="100%">
      {items.map(item => {
        const accent = item.color ?? memberAccentColor(item.name, t, Boolean(item.isCoordinator))
        const badge = stateBadge(item.state, t)
        const selected = selectedId !== null && selectedId === item.id
        const detail = item.subtitle ?? item.role ?? ''
        return (
          <Box backgroundColor={selected ? t.ds.selected : undefined} flexDirection="row" flexShrink={0} gap={1} key={item.id} onMouseDown={onSelect ? () => onSelect(item.id) : undefined} paddingX={selected ? 1 : 0}>
            {compact ? null : <ImmortalSprite color={accent} coordinator={Boolean(item.isCoordinator)} frame={frame} state={item.state} t={t} />}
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
              {detail ? <Text color={t.ds.meta} wrap="truncate-end">{detail}</Text> : null}
            </Box>
          </Box>
        )
      })}
    </Box>
  )
}

// ── 4. SectionRuleHeader & MiniProgressBar ───────────────────────────────
export interface SectionRuleHeaderProps { label: string; meta?: string; t: Theme; width: number }

/** Full-width section header (`Overview · 2 of 6 tasks done ──────────`). */
export function SectionRuleHeader({ label, meta, t, width }: SectionRuleHeaderProps) {
  const headText = meta ? `${label} ${GLYPH.separator} ${meta}` : label
  const ruleWidth = Math.max(0, Math.floor(width) - stringWidth(headText) - 1)
  return (
    <Box flexShrink={0} height={1} width="100%">
      <Text wrap="truncate-end">
        <Span bold color={t.color.primary}>{label}</Span>
        {meta ? <><Span color={t.ds.separator}>{` ${GLYPH.separator} `}</Span><Span color={t.ds.meta}>{meta}</Span></> : null}
        {ruleWidth > 0 ? <Span color={t.ds.hairline}>{` ${'─'.repeat(ruleWidth)}`}</Span> : null}
      </Text>
    </Box>
  )
}

export interface MiniProgressBarProps { done: number; total: number; t: Theme; width?: number }

/** Compact `▓`/`░` progress meter (emerald when complete, lapis while active). */
export function MiniProgressBar({ done, total, t, width = 5 }: MiniProgressBarProps) {
  const cells = Math.max(1, Math.floor(width))
  const safeTotal = Math.max(0, total)
  const safeDone = Math.max(0, Math.min(safeTotal, done))
  let filled = safeTotal > 0 ? Math.round((safeDone / safeTotal) * cells) : 0
  if (safeDone > 0 && filled === 0) filled = 1
  filled = Math.min(cells, filled)
  const empty = cells - filled
  return (
    <Text wrap="truncate-end">
      {filled > 0 ? <Span color={safeTotal > 0 && safeDone >= safeTotal ? t.color.ok : t.color.accent}>{'▓'.repeat(filled)}</Span> : null}
      {empty > 0 ? <Span color={t.ds.separator}>{'░'.repeat(empty)}</Span> : null}
    </Text>
  )
}
