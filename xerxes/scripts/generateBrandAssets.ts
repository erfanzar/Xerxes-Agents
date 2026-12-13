// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Generates Xerxes Agents' standalone Brand SVG & GIF89a asset pack into `assets/brand/`. */

import { mkdir } from 'node:fs/promises'
import { join } from 'node:path'

import { encodeAnimatedGif, type GifFrame } from '../src/desktop/renderer/gifEncoder.js'
import {
  SIMURGH_ROLES,
  XERXES_PRISM_PRIMARY_PATHS,
  XERXES_PRISM_SECONDARY_PATHS,
  type SimurghSpriteRole,
  type SimurghSpriteState,
} from '../src/desktop/renderer/XerxesSprites.js'

const BRAND_DIR = join(import.meta.dir, '..', '..', 'assets', 'brand')
const SANS_FONT = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
const MONO_FONT = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace"

const UI = {
  bg: '#101010', card: '#141414', chip: '#1d1d1d', hairline: '#262626', sep: '#323232',
  title: '#ededed', secondary: '#a3a3a3', meta: '#737373', accent: '#5b8def',
  done: '#3fb950', failed: '#f14c4c',
} as const

const PRISM_PRIMARY: ReadonlyArray<ReadonlyArray<readonly [number, number]>> = [
  [[6.5, 8], [16.5, 8], [25.6, 19.65], [20.6, 26.05]],
  [[41.5, 40], [31.5, 40], [22.4, 28.35], [27.4, 21.95]],
]
const PRISM_SECONDARY: ReadonlyArray<ReadonlyArray<readonly [number, number]>> = [
  [[31.5, 8], [41.5, 8], [30.8, 21.7], [25.8, 15.3]],
  [[16.5, 40], [6.5, 40], [17.2, 26.3], [22.2, 32.7]],
]

const ROLE_SVG: Readonly<Record<SimurghSpriteRole, string>> = {
  coordinator: '<circle cx="12" cy="5.5" r="2.5" /><circle cx="6" cy="18.5" r="2.5" /><circle cx="18" cy="18.5" r="2.5" /><path d="M 12 8 V 12" /><path d="M 6 16 V 13.5 C 6 12.67 6.67 12 7.5 12 H 16.5 C 17.33 12 18 12.67 18 13.5 V 16" />',
  worker: '<path d="M 4.5 7 L 10.5 12 L 4.5 17" /><path d="M 12.5 17 H 19.5" />',
  verifier: '<circle cx="12" cy="12" r="8.5" /><path d="M 8.5 12.2 L 10.8 14.5 L 15.8 9.5" />',
  narrator: '<path d="M 4.5 7 H 19.5" /><path d="M 4.5 12 H 16.5" /><path d="M 4.5 17 H 12.5" />',
  monitor: '<path d="M 3 12 H 7 L 9.5 6 L 14.5 18 L 17 12 H 21" />',
}

function resolveRoleColor(role: SimurghSpriteRole, state: SimurghSpriteState): { readonly stroke: string; readonly opacity: number } {
  if (state === 'killed' || state === 'stopped') return { stroke: UI.meta, opacity: 0.62 }
  if (state === 'error') return { stroke: UI.failed, opacity: 1 }
  if (state === 'waiting') return role === 'coordinator' ? { stroke: UI.title, opacity: 0.86 } : { stroke: UI.meta, opacity: 0.92 }
  return { stroke: role === 'verifier' ? UI.done : UI.title, opacity: 1 }
}

function renderRoleIconSvg(role: SimurghSpriteRole, state: SimurghSpriteState, x: number, y: number, size: number): string {
  const c = resolveRoleColor(role, state)
  return `<g transform="translate(${x.toFixed(1)},${y.toFixed(1)}) scale(${(size / 24).toFixed(4)})" fill="none" stroke="${c.stroke}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" opacity="${c.opacity.toFixed(2)}">${ROLE_SVG[role]}</g>`
}

function buildBrandCardSvg(width: number, height: number, prismSize: number, offsetY: number, showCaption: boolean, ariaLabel: string): string {
  const paths = [
    ...XERXES_PRISM_SECONDARY_PATHS.map((d: string) => `<path d="${d}" fill="${UI.title}" fill-opacity="0.42" />`),
    ...XERXES_PRISM_PRIMARY_PATHS.map((d: string) => `<path d="${d}" fill="${UI.title}" />`),
  ].join('\n    ')
  const caption = showCaption
    ? `\n  <text x="${(width / 2).toFixed(1)}" y="${height - 32}" text-anchor="middle" fill="${UI.title}" font-family="${SANS_FONT}" font-size="13" font-weight="600" letter-spacing="4">XERXES</text>\n  <text x="${(width / 2).toFixed(1)}" y="${height - 16}" text-anchor="middle" fill="${UI.meta}" font-family="${MONO_FONT}" font-size="8.5" letter-spacing="1.6">MULTI-AGENT RUNTIME</text>`
    : ''
  return `<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-label="${ariaLabel}">\n  <rect x="1" y="1" width="${width - 2}" height="${height - 2}" rx="20" fill="${UI.bg}" stroke="${UI.hairline}" stroke-width="1" />\n  <g transform="translate(${((width - prismSize) / 2).toFixed(1)},${offsetY.toFixed(1)}) scale(${(prismSize / 48).toFixed(4)})">\n    ${paths}\n  </g>${caption}\n</svg>\n`
}

function buildSwarmConstellationSvg(): string {
  const nodes: ReadonlyArray<readonly [SimurghSpriteRole, string, string, number, number, number, number, string]> = [
    ['coordinator', 'Coordinator', '4 active · orchestrating', 380, 172, 176, 72, UI.title],
    ['worker', 'implementer', 'Active · building', 146, 112, 168, 64, UI.accent],
    ['narrator', 'narrator', 'Active · summarizing', 146, 232, 168, 64, UI.secondary],
    ['verifier', 'verifier', 'Completed · verified', 614, 112, 168, 64, UI.done],
    ['monitor', 'monitor', 'Waiting · idle', 614, 232, 168, 64, UI.meta],
  ]
  const connectors: ReadonlyArray<readonly [string, string, boolean?]> = [
    ['M 292 152 Q 262 126 230 118', UI.accent], ['M 230 100 Q 380 62 530 100', UI.sep],
    ['M 530 120 Q 498 134 468 152', UI.done], ['M 292 192 Q 262 218 230 226', UI.sep],
    ['M 530 226 Q 498 214 468 192', UI.meta, true],
  ]
  const edges = connectors.map(([d, s, dash]) => `\n    <path d="${d}" fill="none" stroke="${s}" stroke-width="1.3" stroke-opacity="0.7"${dash ? ' stroke-dasharray="4 4"' : ''} stroke-linecap="round" />`).join('')
  const boxes = nodes.map(([role, name, sub, cx, cy, w, h, dot]) => {
    const x = cx - w / 2, y = cy - h / 2
    return `\n    <g><rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w}" height="${h}" rx="10" fill="${UI.card}" stroke="${UI.hairline}" stroke-width="1" />${renderRoleIconSvg(role, 'working', x + 14, y + 16, 15)}<text x="${(x + 36).toFixed(1)}" y="${(y + 24).toFixed(1)}" fill="${UI.title}" font-family="${SANS_FONT}" font-size="12.5" font-weight="600" dominant-baseline="central">${name}</text><circle cx="${(x + w - 16).toFixed(1)}" cy="${(y + 24).toFixed(1)}" r="3" fill="${dot}" /><text x="${(x + 36).toFixed(1)}" y="${(y + 44).toFixed(1)}" fill="${UI.meta}" font-family="${SANS_FONT}" font-size="11" dominant-baseline="central">${sub}</text></g>`
  }).join('')
  const legend = ([['Coordinator', UI.title, 28], ['Active', UI.accent, 132], ['Completed', UI.done, 212], ['Waiting', UI.meta, 312]] as const)
    .map(([lbl, fill, x]) => `<circle cx="${x}" cy="321" r="3" fill="${fill}" /><text x="${x + 10}" y="324.5">${lbl}</text>`).join('')
  return `<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 340" width="760" height="340" role="img" aria-label="Xerxes Immortals Topology">\n  <rect x="1" y="1" width="758" height="338" rx="14" fill="${UI.bg}" stroke="${UI.hairline}" stroke-width="1" />\n  <g><text x="20" y="26" font-family="${SANS_FONT}"><tspan fill="${UI.title}" font-size="12" font-weight="600">XERXES IMMORTALS</tspan><tspan dx="10" fill="${UI.meta}" font-size="11" font-weight="400">· Multi-Agent Topology</tspan></text><circle cx="702" cy="22" r="3" fill="${UI.done}" /><text x="712" y="26" fill="${UI.meta}" font-family="${SANS_FONT}" font-size="11" font-weight="500">Live</text></g>\n  <line x1="1" y1="42" x2="759" y2="42" stroke="${UI.hairline}" stroke-width="1" />\n  <g>${edges}\n  </g>\n  <g>${boxes}\n  </g>\n  <line x1="1" y1="302" x2="759" y2="302" stroke="${UI.hairline}" stroke-width="1" />\n  <g font-family="${SANS_FONT}" font-size="11" fill="${UI.meta}">${legend}</g>\n</svg>\n`
}

const buildThinkingHaloSvg = (): string => `<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120" width="120" height="120" role="img" aria-label="Xerxes Progress Spinner">\n  <rect x="1" y="1" width="118" height="118" rx="22" fill="${UI.bg}" stroke="${UI.hairline}" stroke-width="1" />\n  <circle cx="60" cy="60" r="28" fill="none" stroke="${UI.hairline}" stroke-width="5.5" />\n  <g><animateTransform attributeName="transform" type="rotate" from="0 60 60" to="360 60 60" dur="1.4s" repeatCount="indefinite" /><path d="M 60 32 A 28 28 0 0 1 88 60" fill="none" stroke="${UI.title}" stroke-width="5.5" stroke-linecap="round" /></g>\n</svg>\n`

function buildSpritesSheetSvg(): string {
  const cols: ReadonlyArray<readonly [SimurghSpriteRole, string, string, number]> = [
    ['coordinator', 'Coordinator', 'Hub network', 176], ['worker', 'Worker', 'Terminal', 298],
    ['verifier', 'Verifier', 'Circle check', 420], ['narrator', 'Narrator', 'Summary', 542], ['monitor', 'Monitor', 'Activity', 664],
  ]
  const rows: ReadonlyArray<readonly [string, SimurghSpriteState, string, number]> = [
    ['Active', 'working', UI.title, 78], ['Waiting', 'waiting', UI.meta, 142], ['Completed', 'killed', UI.done, 206],
  ]
  const headers = cols.map(([, title, sub, cx]) => `<text x="${cx}" y="53" text-anchor="middle" fill="${UI.title}" font-family="${SANS_FONT}" font-size="11.5" font-weight="600">${title}</text><text x="${cx}" y="66" text-anchor="middle" fill="${UI.meta}" font-family="${SANS_FONT}" font-size="9.5">${sub}</text>`).join('')
  const cells = rows.flatMap(([label, state, dot, y]) => [
    `<circle cx="28" cy="${y + 26}" r="3" fill="${dot}" /><text x="40" y="${y + 30}" fill="${UI.secondary}" font-family="${SANS_FONT}" font-size="11.5" font-weight="500">${label}</text>`,
    ...cols.map(([role, , , cx]) => `<rect x="${cx - 50}" y="${y}" width="100" height="52" rx="10" fill="${UI.card}" stroke="${UI.hairline}" stroke-width="1" />${renderRoleIconSvg(role, state, cx - 11, y + 15, 22)}`),
  ]).join('')
  return `<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 280" width="760" height="280" role="img" aria-label="Xerxes Role Icons Sheet">\n  <rect x="1" y="1" width="758" height="278" rx="14" fill="${UI.bg}" stroke="${UI.hairline}" stroke-width="1" />\n  <text x="20" y="24"><tspan fill="${UI.title}" font-family="${SANS_FONT}" font-size="12" font-weight="600">Xerxes Role Icons</tspan><tspan dx="10" fill="${UI.meta}" font-family="${SANS_FONT}" font-size="11">· 24×24 · 1.5px stroke · 5 roles × 3 states</tspan></text>\n  <line x1="1" y1="36" x2="759" y2="36" stroke="${UI.hairline}" stroke-width="1" />\n  <g>${headers}</g>\n  <g>${cells}</g>\n</svg>\n`
}

// Packed 5×7 bitmap font: 7 base-32 digits per glyph (each digit = 5-bit row).
const FONT_PACKED: Readonly<Record<string, readonly number[]>> = {
  A: [14, 17, 17, 31, 17, 17, 17], B: [30, 17, 17, 30, 17, 17, 30], C: [15, 16, 16, 16, 16, 16, 15],
  D: [30, 17, 17, 17, 17, 17, 30], E: [31, 16, 16, 30, 16, 16, 31], F: [31, 16, 16, 30, 16, 16, 16],
  G: [15, 16, 16, 23, 17, 17, 15], H: [17, 17, 17, 31, 17, 17, 17], I: [14, 4, 4, 4, 4, 4, 14],
  J: [7, 2, 2, 2, 18, 18, 12], K: [17, 18, 20, 24, 20, 18, 17], L: [16, 16, 16, 16, 16, 16, 31],
  M: [17, 27, 21, 21, 17, 17, 17], N: [17, 25, 21, 19, 17, 17, 17], O: [14, 17, 17, 17, 17, 17, 14],
  P: [30, 17, 17, 30, 16, 16, 16], Q: [14, 17, 17, 17, 21, 18, 13], R: [30, 17, 17, 30, 20, 18, 17],
  S: [15, 16, 16, 14, 1, 1, 30], T: [31, 4, 4, 4, 4, 4, 4], U: [17, 17, 17, 17, 17, 17, 14],
  V: [17, 17, 17, 17, 17, 10, 4], W: [17, 17, 17, 21, 21, 27, 17], X: [17, 17, 10, 4, 10, 17, 17],
  Y: [17, 17, 10, 4, 4, 4, 4], Z: [31, 1, 2, 4, 8, 16, 31],
  '0': [14, 17, 19, 21, 25, 17, 14], '1': [4, 12, 4, 4, 4, 4, 14], '2': [14, 17, 1, 6, 8, 16, 31],
  '3': [30, 1, 1, 14, 1, 1, 30], '4': [2, 6, 10, 18, 31, 2, 2], '5': [31, 16, 30, 1, 1, 17, 14],
  '6': [14, 16, 30, 17, 17, 17, 14], '7': [31, 1, 2, 4, 8, 8, 8], '8': [14, 17, 17, 14, 17, 17, 14],
  '9': [14, 17, 17, 15, 1, 1, 14], '+': [0, 4, 4, 31, 4, 4, 0], '-': [0, 0, 0, 31, 0, 0, 0],
  '.': [0, 0, 0, 0, 0, 12, 12], '·': [0, 0, 4, 14, 4, 0, 0], ' ': [0, 0, 0, 0, 0, 0, 0],
}

const hexToRgb = (hex: string): readonly [number, number, number] => {
  const v = Number.parseInt(hex.startsWith('#') ? hex.slice(1) : hex, 16)
  return [(v >> 16) & 0xff, (v >> 8) & 0xff, v & 0xff]
}

class RgbaSurface {
  readonly rgba: Uint8ClampedArray
  constructor(readonly width: number, readonly height: number, bgHex: string = UI.bg) {
    this.rgba = new Uint8ClampedArray(width * height * 4)
    const [r, g, b] = hexToRgb(bgHex)
    for (let i = 0; i < this.rgba.length; i += 4) { this.rgba[i] = r; this.rgba[i + 1] = g; this.rgba[i + 2] = b; this.rgba[i + 3] = 255 }
  }

  blend(x: number, y: number, r: number, g: number, b: number, alpha: number): void {
    const ix = Math.round(x), iy = Math.round(y)
    if (ix < 0 || iy < 0 || ix >= this.width || iy >= this.height || alpha <= 0) return
    const idx = (iy * this.width + ix) * 4, a = alpha >= 1 ? 1 : alpha
    if (a >= 0.999) { this.rgba[idx] = r; this.rgba[idx + 1] = g; this.rgba[idx + 2] = b; this.rgba[idx + 3] = 255; return }
    const inv = 1 - a
    this.rgba[idx] = Math.round((this.rgba[idx] ?? 0) * inv + r * a)
    this.rgba[idx + 1] = Math.round((this.rgba[idx + 1] ?? 0) * inv + g * a)
    this.rgba[idx + 2] = Math.round((this.rgba[idx + 2] ?? 0) * inv + b * a)
    this.rgba[idx + 3] = 255
  }

  circle(cx: number, cy: number, radius: number, hex: string, alpha = 1): void {
    const [r, g, b] = hexToRgb(hex)
    const x0 = Math.max(0, Math.floor(cx - radius - 1)), x1 = Math.min(this.width - 1, Math.ceil(cx + radius + 1))
    const y0 = Math.max(0, Math.floor(cy - radius - 1)), y1 = Math.min(this.height - 1, Math.ceil(cy + radius + 1))
    for (let y = y0; y <= y1; y += 1) for (let x = x0; x <= x1; x += 1) {
      const dist = Math.hypot(x - cx, y - cy)
      if (dist <= radius - 0.45) this.blend(x, y, r, g, b, alpha)
      else if (dist < radius + 0.65) this.blend(x, y, r, g, b, alpha * Math.max(0, Math.min(1, radius + 0.65 - dist)))
    }
  }

  ring(cx: number, cy: number, radius: number, thickness: number, hex: string, alpha = 1): void {
    const [r, g, b] = hexToRgb(hex), half = thickness / 2
    const x0 = Math.max(0, Math.floor(cx - radius - half - 1)), x1 = Math.min(this.width - 1, Math.ceil(cx + radius + half + 1))
    const y0 = Math.max(0, Math.floor(cy - radius - half - 1)), y1 = Math.min(this.height - 1, Math.ceil(cy + radius + half + 1))
    for (let y = y0; y <= y1; y += 1) for (let x = x0; x <= x1; x += 1) {
      const delta = Math.abs(Math.hypot(x - cx, y - cy) - radius)
      if (delta <= half + 0.75) this.blend(x, y, r, g, b, alpha * (delta <= half ? 1 : Math.max(0, 1 - (delta - half) / 0.75)))
    }
  }

  arc(cx: number, cy: number, radius: number, startRad: number, spanRad: number, thickness: number, hex: string, alpha = 1): void {
    const segs = Math.max(18, Math.ceil(radius * spanRad * 0.7))
    for (let i = 0; i < segs; i += 1) {
      const a0 = startRad + (spanRad * i) / segs, a1 = startRad + (spanRad * (i + 1)) / segs
      this.line(cx + radius * Math.cos(a0), cy + radius * Math.sin(a0), cx + radius * Math.cos(a1), cy + radius * Math.sin(a1), hex, alpha, thickness)
    }
  }

  line(x0: number, y0: number, x1: number, y1: number, hex: string, alpha = 1, thickness = 1.4, dashed = false): void {
    if (dashed) {
      const dx = x1 - x0, dy = y1 - y0, len = Math.hypot(dx, dy)
      if (len < 0.01) return
      for (let pos = 0; pos < len; pos += 8) {
        const end = Math.min(len, pos + 4)
        this.line(x0 + (dx * pos) / len, y0 + (dy * pos) / len, x0 + (dx * end) / len, y0 + (dy * end) / len, hex, alpha, thickness)
      }
      return
    }
    const [r, g, b] = hexToRgb(hex), half = Math.max(0.35, thickness / 2), pad = Math.ceil(half + 1.5)
    const minX = Math.max(0, Math.floor(Math.min(x0, x1) - pad)), maxX = Math.min(this.width - 1, Math.ceil(Math.max(x0, x1) + pad))
    const minY = Math.max(0, Math.floor(Math.min(y0, y1) - pad)), maxY = Math.min(this.height - 1, Math.ceil(Math.max(y0, y1) + pad))
    const vx = x1 - x0, vy = y1 - y0, vLen2 = vx * vx + vy * vy
    for (let py = minY; py <= maxY; py += 1) for (let px = minX; px <= maxX; px += 1) {
      const t = vLen2 > 1e-6 ? Math.max(0, Math.min(1, ((px - x0) * vx + (py - y0) * vy) / vLen2)) : 0
      const dist = Math.hypot(px - (x0 + vx * t), py - (y0 + vy * t))
      if (dist <= half - 0.4) this.blend(px, py, r, g, b, alpha)
      else if (dist < half + 0.7) this.blend(px, py, r, g, b, alpha * Math.max(0, Math.min(1, (half + 0.7 - dist) / 1.1)))
    }
  }

  polyline(pts: ReadonlyArray<readonly [number, number]>, hex: string, alpha: number, thickness: number): void {
    for (let i = 0; i < pts.length - 1; i += 1) this.line(pts[i]![0], pts[i]![1], pts[i + 1]![0], pts[i + 1]![1], hex, alpha, thickness)
  }

  quadBezier(x0: number, y0: number, cx: number, cy: number, x1: number, y1: number, hex: string, alpha = 1, thickness = 1.4, dashed = false): void {
    const approxLen = Math.hypot(cx - x0, cy - y0) + Math.hypot(x1 - cx, y1 - cy)
    const segs = Math.max(18, Math.ceil(approxLen / 3))
    const pts = Array.from({ length: segs + 1 }, (_, i) => {
      const t = i / segs, inv = 1 - t
      return [inv * inv * x0 + 2 * inv * t * cx + t * t * x1, inv * inv * y0 + 2 * inv * t * cy + t * t * y1] as const
    })
    for (let i = 0; i < segs; i += 1) {
      if (dashed && Math.floor((i / segs) * (approxLen / 7)) % 2 === 1) continue
      this.line(pts[i]![0], pts[i]![1], pts[i + 1]![0], pts[i + 1]![1], hex, alpha, thickness)
    }
  }

  roundedRect(x: number, y: number, w: number, h: number, radius: number, fillHex: string | null, fillAlpha = 1, strokeHex: string | null = null, strokeW = 1, strokeAlpha = 1): void {
    const cx = x + w / 2, cy = y + h / 2, hw = w / 2 - radius, hh = h / 2 - radius, pad = Math.ceil(strokeW + 2)
    const minX = Math.max(0, Math.floor(x - pad)), maxX = Math.min(this.width - 1, Math.ceil(x + w + pad))
    const minY = Math.max(0, Math.floor(y - pad)), maxY = Math.min(this.height - 1, Math.ceil(y + h + pad))
    const fill = fillHex !== null ? hexToRgb(fillHex) : null, stroke = strokeHex !== null ? hexToRgb(strokeHex) : null, halfS = strokeW / 2
    for (let py = minY; py <= maxY; py += 1) {
      const qy = Math.abs(py - cy) - hh
      for (let px = minX; px <= maxX; px += 1) {
        const qx = Math.abs(px - cx) - hw
        const sdf = Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0) - radius
        if (fill && sdf < 0.7) this.blend(px, py, fill[0], fill[1], fill[2], fillAlpha * Math.max(0, Math.min(1, 0.7 - sdf)))
        if (stroke) {
          const edge = Math.abs(sdf) - halfS
          if (edge < 0.7) this.blend(px, py, stroke[0], stroke[1], stroke[2], strokeAlpha * Math.max(0, Math.min(1, 0.7 - edge)))
        }
      }
    }
  }

  fillPolygonAA(points: ReadonlyArray<readonly [number, number]>, hex: string, alpha = 1): void {
    if (points.length < 3 || alpha <= 0) return
    const [r, g, b] = hexToRgb(hex)
    const xs = points.map(p => p[0]), ys = points.map(p => p[1])
    const ix0 = Math.max(0, Math.floor(Math.min(...xs) - 1)), ix1 = Math.min(this.width - 1, Math.ceil(Math.max(...xs) + 1))
    const iy0 = Math.max(0, Math.floor(Math.min(...ys) - 1)), iy1 = Math.min(this.height - 1, Math.ceil(Math.max(...ys) + 1))
    const inside = (sx: number, sy: number): boolean => {
      let hit = false
      for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
        const pi = points[i]!, pj = points[j]!
        if ((pi[1] > sy) !== (pj[1] > sy) && sx < ((pj[0] - pi[0]) * (sy - pi[1])) / (pj[1] - pi[1]) + pi[0]) hit = !hit
      }
      return hit
    }
    for (let py = iy0; py <= iy1; py += 1) for (let px = ix0; px <= ix1; px += 1) {
      let hits = 0
      for (const oy of [-0.25, 0.25]) for (const ox of [-0.25, 0.25]) if (inside(px + ox, py + oy)) hits += 1
      if (hits > 0) this.blend(px, py, r, g, b, alpha * (hits / 4))
    }
  }

  prism(cx: number, cy: number, size: number, pulseAlpha = 1): void {
    const scale = size / 48, ox = cx - size / 2, oy = cy - size / 2
    const map = (poly: ReadonlyArray<readonly [number, number]>) => poly.map(([u, v]) => [ox + u * scale, oy + v * scale] as const)
    for (const p of PRISM_SECONDARY) this.fillPolygonAA(map(p), UI.title, 0.42 * pulseAlpha)
    for (const p of PRISM_PRIMARY) this.fillPolygonAA(map(p), UI.title, pulseAlpha)
  }

  roleIcon(role: SimurghSpriteRole, state: SimurghSpriteState, cx: number, cy: number, size: number): void {
    const c = resolveRoleColor(role, state), scale = size / 24, lw = Math.max(1.1, 1.5 * scale)
    const tx = (u: number) => cx + (u - 12) * scale, ty = (v: number) => cy + (v - 12) * scale
    if (role === 'coordinator') {
      for (const [u, v] of [[12, 5.5], [6, 18.5], [18, 18.5]] as const) this.ring(tx(u), ty(v), 2.5 * scale, lw, c.stroke, c.opacity)
      this.line(tx(12), ty(8), tx(12), ty(12), c.stroke, c.opacity, lw)
      this.polyline([[tx(6), ty(16)], [tx(6), ty(12)], [tx(18), ty(12)], [tx(18), ty(16)]], c.stroke, c.opacity, lw)
    } else if (role === 'worker') {
      this.polyline([[tx(4.5), ty(7)], [tx(10.5), ty(12)], [tx(4.5), ty(17)]], c.stroke, c.opacity, lw)
      this.line(tx(12.5), ty(17), tx(19.5), ty(17), c.stroke, c.opacity, lw)
    } else if (role === 'verifier') {
      this.ring(cx, cy, 8.5 * scale, lw, c.stroke, c.opacity)
      this.polyline([[tx(8.5), ty(12.2)], [tx(10.8), ty(14.5)], [tx(15.8), ty(9.5)]], c.stroke, c.opacity, lw)
    } else if (role === 'narrator') {
      for (const [u, v] of [[19.5, 7], [16.5, 12], [12.5, 17]] as const) this.line(tx(4.5), ty(v), tx(u), ty(v), c.stroke, c.opacity, lw)
    } else {
      this.polyline([[tx(3), ty(12)], [tx(7), ty(12)], [tx(9.5), ty(6)], [tx(14.5), ty(18)], [tx(17), ty(12)], [tx(21), ty(12)]], c.stroke, c.opacity, lw)
    }
  }

  text(text: string, x: number, y: number, hex: string, scale = 1, align: 'left' | 'center' | 'right' = 'left'): void {
    const upper = text.toUpperCase(), charW = 5 * scale
    const totalW = upper.length > 0 ? upper.length * charW + (upper.length - 1) * scale : 0
    let cursorX = align === 'center' ? Math.round(x - totalW / 2) : align === 'right' ? Math.round(x - totalW) : x
    const [r, g, b] = hexToRgb(hex)
    for (const ch of upper) {
      const glyph = FONT_PACKED[ch] ?? FONT_PACKED[' ']!
      for (let gy = 0; gy < glyph.length; gy += 1) {
        const bits = glyph[gy] ?? 0
        for (let gx = 0; gx < 5; gx += 1) {
          if (((bits >> (4 - gx)) & 1) === 0) continue
          for (let sy = 0; sy < scale; sy += 1) for (let sx = 0; sx < scale; sx += 1) this.blend(cursorX + gx * scale + sx, y + gy * scale + sy, r, g, b, 1)
        }
      }
      cursorX += charW + scale
    }
  }
}

function renderGif(width: number, height: number, count: number, delayMs: number, draw: (s: RgbaSurface, f: number) => void): Uint8Array {
  const frames: GifFrame[] = Array.from({ length: count }, (_, f) => {
    const s = new RgbaSurface(width, height, UI.bg)
    draw(s, f)
    return { width, height, rgba: s.rgba, delayMs }
  })
  return encodeAnimatedGif(frames, { loop: 0, defaultDelayMs: delayMs })
}

const buildRoleIconGif = (role: 'coordinator' | 'worker', subtitle: string): Uint8Array =>
  renderGif(160, 160, 12, 110, s => { s.roundedRect(4, 4, 152, 152, 16, UI.card, 1, UI.hairline, 1, 1); s.roleIcon(role, 'working', 80, 72, 60); s.text(subtitle, 80, 134, UI.meta, 1, 'center') })

const buildBrandGif = (w: number, h: number, count: number, prismSize: number, prismCy: number, footer: string): Uint8Array =>
  renderGif(w, h, count, 110, (s, f) => {
    const pulse = 0.92 + 0.08 * (0.5 + 0.5 * Math.cos((f / count) * Math.PI * 2))
    s.roundedRect(3, 3, w - 6, h - 6, 20, UI.bg, 1, UI.hairline, 1, 1)
    s.prism(w / 2, prismCy, prismSize, pulse)
    s.text(footer, w / 2, h - 24, UI.meta, 1, 'center')
  })

function buildImmortalsMapGif(): Uint8Array {
  const vectors: ReadonlyArray<readonly [number, number, number, number, number, number, string, number, boolean?]> = [
    [320, 132, 320, 202, 320, 270, UI.done, 0.1], [214, 272, 182, 264, 168, 248, UI.accent, 0],
    [392, 202, 320, 194, 248, 202, UI.meta, 0.35, true], [168, 154, 182, 124, 202, 108, UI.done, 0.65],
  ]
  const cards: ReadonlyArray<{
    readonly x: number; readonly y: number; readonly w: number; readonly h: number; readonly dot: string; readonly title: string; readonly count: string
    readonly rows: ReadonlyArray<readonly [SimurghSpriteRole, SimurghSpriteState, string, string, string, number]>
  }> = [
    { x: 204, y: 58, w: 232, h: 72, dot: UI.done, title: 'COMPLETED', count: '3 DONE', rows: [['worker', 'killed', 'SWARM-GRAPH', UI.secondary, UI.done, 49]] },
    { x: 32, y: 158, w: 212, h: 88, dot: UI.title, title: 'ACTIVE', count: '2 ACTIVE', rows: [['worker', 'working', 'MINIMAL-UI', UI.title, UI.accent, 46], ['narrator', 'working', 'NARRATOR', UI.title, UI.accent, 70]] },
    { x: 396, y: 158, w: 212, h: 88, dot: UI.meta, title: 'WAITING', count: '2 WAITING', rows: [['verifier', 'waiting', 'VERIFIER', UI.title, UI.meta, 46], ['monitor', 'waiting', 'MONITOR', UI.title, UI.meta, 70]] },
  ]
  const coord = { x: 184, y: 274, w: 272, h: 78 }
  return renderGif(640, 400, 24, 100, (s, f) => {
    const t = f / 24, phase = t * Math.PI * 2
    s.text('XERXES IMMORTALS · MAP', 20, 16, UI.title, 1, 'left')
    s.circle(570, 19, 3, UI.done, 1)
    s.text('LIVE', 580, 16, UI.meta, 1, 'left')
    s.line(0, 38, 640, 38, UI.hairline, 1, 1)
    for (const [x0, y0, cx, cy, x1, y1, stroke, offset, dashed] of vectors) {
      s.quadBezier(x0, y0, cx, cy, x1, y1, stroke, 0.65, 1.4, dashed ?? false)
      const u = (t + offset) % 1, inv = 1 - u
      s.circle(inv * inv * x0 + 2 * inv * u * cx + u * u * x1, inv * inv * y0 + 2 * inv * u * cy + u * u * y1, 2.2, stroke, 0.92)
    }
    for (const c of cards) {
      s.roundedRect(c.x, c.y, c.w, c.h, 10, UI.card, 1, UI.hairline, 1, 1)
      s.circle(c.x + 14, c.y + 15, 3, c.dot, 1)
      s.text(c.title, c.x + 24, c.y + 12, UI.meta, 1, 'left')
      s.text(c.count, c.x + c.w - 14, c.y + 12, UI.meta, 1, 'right')
      s.line(c.x, c.y + 28, c.x + c.w, c.y + 28, UI.hairline, 1, 1)
      for (const [role, st, lbl, txtCol, dotCol, dy] of c.rows) {
        s.roleIcon(role, st, c.x + 22, c.y + dy, 14)
        s.text(lbl, c.x + 36, c.y + dy - 3, txtCol, 1, 'left')
        s.circle(c.x + c.w - 14, c.y + dy, 3, dotCol, 1)
      }
    }
    s.roundedRect(coord.x, coord.y, coord.w, coord.h, 10, UI.card, 1, UI.hairline, 1, 1)
    s.roleIcon('coordinator', 'working', coord.x + 22, coord.y + 22, 14)
    s.text('COORDINATOR', coord.x + 36, coord.y + 19, UI.title, 1, 'left')
    s.circle(coord.x + coord.w - 14, coord.y + 22, 3, UI.accent, 1)
    s.text('3 OF 7 COMPLETED', coord.x + 36, coord.y + 39, UI.meta, 1, 'left')
    const barX = coord.x + 14, barY = coord.y + 60, barW = coord.w - 28, doneFill = Math.round(barW * 0.43)
    s.roundedRect(barX, barY, barW, 4, 2, UI.chip, 1)
    s.roundedRect(barX, barY, doneFill, 4, 2, UI.done, 1)
    s.roundedRect(barX + doneFill, barY, Math.round(barW * (0.24 + 0.03 * Math.sin(phase))), 4, 1, UI.accent, 0.72)
    s.line(0, 368, 640, 368, UI.hairline, 1, 1)
    for (const [x0, x1, col, dash, lx, lbl] of [[24, 38, UI.done, false, 46, 'COMPLETED'], [156, 170, UI.accent, false, 178, 'DISPATCH SENT'], [316, 334, UI.meta, true, 342, 'AWAITING HANDOFF']] as const) {
      s.line(x0, 384, x1, 384, col, 1, 1.5, dash)
      s.text(lbl, lx, 381, UI.meta, 1, 'left')
    }
  })
}

const buildWorkingBadgeGif = (): Uint8Array =>
  renderGif(96, 96, 12, 80, (s, f) => {
    s.roundedRect(2, 2, 92, 92, 18, UI.bg, 1, UI.hairline, 1, 1)
    s.ring(48, 48, 24, 4.2, UI.hairline, 1)
    s.arc(48, 48, 24, (f / 12) * Math.PI * 2 - Math.PI / 2, Math.PI * 0.55, 4.2, UI.title, 1)
  })

const buildCelebrateGif = (): Uint8Array =>
  renderGif(128, 128, 16, 95, (s, f) => {
    const t = f / 16
    s.roundedRect(4, 4, 120, 120, 18, UI.card, 1, UI.hairline, 1, 1)
    s.ring(64, 64, 26 + t * 22, 1.2, UI.done, Math.sin(t * Math.PI) * 0.35)
    s.roleIcon('verifier', 'working', 64, 64, 48)
  })

async function main(): Promise<void> {
  await mkdir(BRAND_DIR, { recursive: true })
  if (SIMURGH_ROLES.length !== 5) throw new Error(`Expected 5 canonical roles, found ${SIMURGH_ROLES.length}.`)
  const mapGif = buildImmortalsMapGif()
  const assets: ReadonlyArray<readonly [string, string | Uint8Array]> = [
    ['xerxes-derafsh-kaviani.svg', buildBrandCardSvg(260, 300, 148, 46, true, 'Xerxes Agents Architectural X-Prism Mark')],
    ['xerxes-simurgh-emblem.svg', buildBrandCardSvg(256, 256, 144, 56, false, 'Xerxes Agents Brand Emblem')],
    ['xerxes-swarm-constellation.svg', buildSwarmConstellationSvg()],
    ['xerxes-thinking-halo.svg', buildThinkingHaloSvg()],
    ['xerxes-sprites-sheet.svg', buildSpritesSheetSvg()],
    ['xerxes-derafsh-kaviani.gif', buildBrandGif(280, 320, 20, 152, 134, 'XERXES AGENTS')],
    ['xerxes-simurgh-coordinator.gif', buildRoleIconGif('coordinator', 'COORDINATOR')],
    ['xerxes-simurgh-worker.gif', buildRoleIconGif('worker', 'WORKER')],
    ['xerxes-simurgh-emblem.gif', buildBrandGif(280, 280, 16, 146, 128, 'XERXES')],
    ['xerxes-immortals-battlefield.gif', mapGif],
    ['xerxes-swarm-hive.gif', mapGif],
    ['xerxes-working.gif', buildWorkingBadgeGif()],
    ['xerxes-celebrate.gif', buildCelebrateGif()],
  ]
  for (const [filename, content] of assets) {
    await Bun.write(join(BRAND_DIR, filename), content)
    const size = typeof content === 'string' ? Buffer.byteLength(content, 'utf8') : content.byteLength
    console.log(`wrote ${filename} (${size} bytes)`)
  }
}

await main()
