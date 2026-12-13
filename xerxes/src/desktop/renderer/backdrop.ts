// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Seeded window backdrop palette derivation and DOM application (gradient, image, transparent, none). */

import { trackBackdropImage } from './backdropLayers.js'
import { loadPalette, paletteTokens, paletteVariant, type Palette } from './palettes.js'

export const BACKDROP_KEY = 'xerxes.desktop.backdrop.v1'
export interface BackdropOpacity { readonly chat?: number; readonly panels?: number; readonly blur?: number }
export const DEFAULT_CHAT_OPACITY = 70
export const DEFAULT_PANEL_OPACITY = 75
export const DEFAULT_BLUR = 75

export const transparencySupported = (): boolean => typeof navigator !== 'undefined' && /Mac/i.test(navigator.platform || navigator.userAgent)

export type Backdrop =
  | { readonly kind: 'none' }
  | ({ readonly kind: 'gradient'; readonly from: string; readonly to: string; readonly angle: number } & BackdropOpacity)
  | ({ readonly kind: 'image'; readonly src: string; readonly from: string; readonly to: string; readonly accent?: string } & BackdropOpacity)
  | ({ readonly kind: 'transparent'; readonly systemBlur?: boolean } & BackdropOpacity)

export const BUNDLED_BACKGROUNDS: ReadonlyArray<{ readonly name: string; readonly backdrop: Extract<Backdrop, { kind: 'image' }> }> = [
  { name: 'Persepolis Ablaze', backdrop: { kind: 'image', src: 'backgrounds/background-1.jpg', from: '#461e19', to: '#2b201b', accent: '#611c17' } },
  { name: 'Guardian of Pasargadae', backdrop: { kind: 'image', src: 'backgrounds/background-2.jpg', from: '#1b1b1b', to: '#1c1c1c', accent: '#1c1b1c' } },
  { name: 'Faravahar', backdrop: { kind: 'image', src: 'backgrounds/background-3.jpg', from: '#2b110d', to: '#20120e', accent: '#3f130f' } },
  { name: 'The Immortals', backdrop: { kind: 'image', src: 'backgrounds/background-4.jpg', from: '#322055', to: '#2c1d49', accent: '#1f0f40' } },
  { name: 'Artemisia', backdrop: { kind: 'image', src: 'backgrounds/background-5.jpg', from: '#691ede', to: '#5217b1', accent: '#7220ef' } },
  { name: 'Immortals by Moonlight', backdrop: { kind: 'image', src: 'backgrounds/background-6.jpg', from: '#302765', to: '#181244', accent: '#100b3a' } },
]

const BUNDLED_SRC = /^backgrounds\/background-\d+\.jpg$/

export const BACKDROP_PRESETS: ReadonlyArray<{ readonly name: string; readonly backdrop: Backdrop }> = [
  { name: 'Lapis', backdrop: { kind: 'gradient', from: '#0b1f4d', to: '#3b1a5a', angle: 135 } },
  { name: 'Dusk', backdrop: { kind: 'gradient', from: '#2b1055', to: '#d4418e', angle: 160 } },
  { name: 'Forest', backdrop: { kind: 'gradient', from: '#0f2027', to: '#2c5364', angle: 145 } },
  { name: 'Ember', backdrop: { kind: 'gradient', from: '#1f0b0b', to: '#8a3b12', angle: 150 } },
  { name: 'Dawn', backdrop: { kind: 'gradient', from: '#fdfbfb', to: '#e2d1f9', angle: 160 } },
  { name: 'Sea glass', backdrop: { kind: 'gradient', from: '#e0f7f4', to: '#b8d8f5', angle: 140 } },
]

type Rgb = readonly [number, number, number]

export function parseHex(hex: string): Rgb | undefined {
  const m = /^#?([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(hex.trim())
  if (!m) return undefined
  const v = m[1]!.length === 3 ? m[1]!.split('').map(c => c + c).join('') : m[1]!
  return [parseInt(v.slice(0, 2), 16), parseInt(v.slice(2, 4), 16), parseInt(v.slice(4, 6), 16)]
}

export const toHex = ([r, g, b]: Rgb): string =>
  '#' + [r, g, b].map(v => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0')).join('')

const mixRgb = (a: Rgb, b: Rgb, t: number): Rgb => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
const avgRgb = (list: readonly Rgb[]): Rgb => list.reduce<Rgb>((s, p) => [s[0] + p[0] / list.length, s[1] + p[1] / list.length, s[2] + p[2] / list.length], [0, 0, 0])

export function luminance([r, g, b]: Rgb): number {
  const lin = (v: number) => { const c = v / 255; return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4 }
  return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
}

export function contrast(a: Rgb, b: Rgb): number {
  const la = luminance(a), lb = luminance(b)
  return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05)
}

function toHsl([r, g, b]: Rgb): [number, number, number] {
  const rn = r / 255, gn = g / 255, bn = b / 255
  const max = Math.max(rn, gn, bn), min = Math.min(rn, gn, bn), l = (max + min) / 2
  if (max === min) return [0, 0, l]
  const d = max - min, s = l > 0.5 ? d / (2 - max - min) : d / (max + min)
  const h = max === rn ? (gn - bn) / d + (gn < bn ? 6 : 0) : max === gn ? (bn - rn) / d + 2 : (rn - gn) / d + 4
  return [h / 6, s, l]
}

function fromHsl([h, s, l]: [number, number, number]): Rgb {
  if (s === 0) return [l * 255, l * 255, l * 255]
  const q = l < 0.5 ? l * (1 + s) : l + s - l * s, p = 2 * l - q
  const ch = (t: number) => {
    const u = t < 0 ? t + 1 : t > 1 ? t - 1 : t
    return 255 * (u < 1 / 6 ? p + (q - p) * 6 * u : u < 1 / 2 ? q : u < 2 / 3 ? p + (q - p) * (2 / 3 - u) * 6 : p)
  }
  return [ch(h + 1 / 3), ch(h), ch(h - 1 / 3)]
}

const colourfulness = (c: Rgb): number => { const [, s, l] = toHsl(c); return s * (1 - Math.abs(2 * l - 1) * 0.5) }

export function ensureContrast(color: Rgb, surface: Rgb, ratio: number): Rgb {
  const [h, s, l] = toHsl(color)
  const sat = s < 0.12 ? s : Math.max(s, 0.55)
  const lighter = luminance(surface) < 0.5
  for (let step = 0; step <= 40; step += 1) {
    const cand = fromHsl([h, sat, lighter ? l + (0.95 - l) * step / 40 : l - l * step / 40])
    if (contrast(cand, surface) >= ratio) return cand
  }
  return lighter ? [255, 255, 255] : [0, 0, 0]
}

export interface DerivedTheme { readonly mode: 'light' | 'dark'; readonly paint: string; readonly tokens: Readonly<Record<string, string>> }

const alpha = (c: Rgb, opacity: number): string => toHex(c) + Math.round(opacity * 255).toString(16).padStart(2, '0')
const opacityOf = (value: number | undefined, fallback: number): number => Math.max(0, Math.min(100, value ?? fallback)) / 100

export function deriveTheme(backdrop: Exclude<Backdrop, { kind: 'none' } | { kind: 'transparent' }>): DerivedTheme | undefined {
  const from = parseHex(backdrop.from), to = parseHex(backdrop.to)
  if (!from || !to) return undefined
  const mean = mixRgb(from, to, 0.5), mode = luminance(mean) > 0.4 ? 'light' : 'dark', dark = mode === 'dark'
  const ink: Rgb = dark ? [0, 0, 0] : [255, 255, 255]
  const surface = (depth: number) => mixRgb(mean, ink, depth)
  const screen = surface(dark ? 0.72 : 0.82)
  const accentSeed = backdrop.kind === 'image' && backdrop.accent ? parseHex(backdrop.accent) : undefined
  const vivid = [from, to, ...(accentSeed ? [accentSeed] : [])].reduce((best, s) => (colourfulness(s) > colourfulness(best) ? s : best))
  const accent = ensureContrast(vivid, screen, 4.5)
  const paint = backdrop.kind === 'image'
    ? `center / cover no-repeat url("${backdrop.src.replace(/"/g, '%22')}"), linear-gradient(160deg, ${backdrop.from}, ${backdrop.to})`
    : `linear-gradient(${backdrop.angle}deg, ${backdrop.from}, ${backdrop.to})`
  const chat = opacityOf(backdrop.chat, DEFAULT_CHAT_OPACITY)
  const panels = opacityOf(backdrop.panels, DEFAULT_PANEL_OPACITY)
  const r = Math.round(opacityOf(backdrop.blur, DEFAULT_BLUR) * 40)
  const blurVal = r > 0 ? `blur(${r}px) saturate(180%)` : 'none'
  const cards = Math.min(1, panels + 0.08)
  const accentHex = toHex(accent), screenHex = toHex(screen)
  return {
    mode, paint,
    tokens: {
      '--x-backdrop': alpha(surface(dark ? 0.82 : 0.7), panels),
      '--x-sunken': alpha(surface(dark ? 0.8 : 0.75), Math.max(panels, 0.6)),
      '--x-screen': alpha(screen, chat),
      '--x-chrome': alpha(surface(dark ? 0.78 : 0.86), cards),
      '--x-card': alpha(surface(dark ? 0.62 : 0.92), cards),
      '--x-selected': alpha(mixRgb(screen, dark ? [255, 255, 255] : [0, 0, 0], 0.08), Math.max(cards, 0.9)),
      '--x-chip': alpha(surface(dark ? 0.66 : 0.9), cards),
      '--mac-toolbar': alpha(surface(dark ? 0.78 : 0.86), panels),
      '--glass-navigation': alpha(surface(dark ? 0.76 : 0.86), panels),
      '--glass-overlay': alpha(surface(dark ? 0.68 : 0.94), 0.94),
      '--glass-blur': blurVal, '--x-chat-blur': blurVal, '--x-chat-r': `${r}px`, '--x-panel-r': `${r}px`,
      '--glass-edge': dark ? '#ffffff1f' : '#ffffffcc',
      '--x-seam': toHex(surface(dark ? 0.7 : 0.8)),
      '--x-popover': toHex(surface(dark ? 0.7 : 0.9)),
      '--x-dialog': toHex(surface(dark ? 0.74 : 0.9)),
      '--x-accent': accentHex, '--x-focus': accentHex, '--x-working': accentHex,
      '--x-accent-soft': alpha(accent, 0.12), '--x-on-accent': screenHex, '--x-inverse': screenHex,
    },
  }
}

export function parseBackdrop(value: unknown): Backdrop {
  const rec = value && typeof value === 'object' ? value as Record<string, unknown> : {}
  const hex = (v: unknown) => (typeof v === 'string' && parseHex(v) ? v : undefined)
  const lvl = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? Math.max(0, Math.min(100, Math.round(v))) : undefined)
  const from = hex(rec.from), to = hex(rec.to)
  const chat = lvl(rec.chat), panels = lvl(rec.panels), blur = lvl(rec.blur)
  const opacity = { ...(chat === undefined ? {} : { chat }), ...(panels === undefined ? {} : { panels }), ...(blur === undefined ? {} : { blur }) }
  if (rec.kind === 'transparent') return { kind: 'transparent', ...(rec.systemBlur === false ? { systemBlur: false } : {}), ...opacity }
  if (rec.kind === 'gradient' && from && to) return { kind: 'gradient', from, to, angle: typeof rec.angle === 'number' && Number.isFinite(rec.angle) ? rec.angle % 360 : 160, ...opacity }
  if (rec.kind === 'image' && from && to && typeof rec.src === 'string' && (BUNDLED_SRC.test(rec.src) || /^data:image\/(png|jpeg|webp);base64,/.test(rec.src))) {
    const accent = hex(rec.accent)
    return { kind: 'image', src: rec.src, from, to, ...(accent ? { accent } : {}), ...opacity }
  }
  return { kind: 'none' }
}

const PAINTED = new Set<string>()

export function applyBackdrop(backdrop: Backdrop, root: HTMLElement = document.documentElement, ...explicitPalette: [palette?: Palette | undefined]): void {
  const palette = explicitPalette.length > 0 ? explicitPalette[0] : loadPalette()
  for (const name of PAINTED) root.style.removeProperty(name)
  PAINTED.clear()
  root.style.removeProperty('--x-backdrop-paint')
  root.removeAttribute('data-backdrop-colors')
  if (typeof window !== 'undefined') window.xerxes?.setWindowBlur?.(!(backdrop.kind === 'transparent' && backdrop.systemBlur === false))
  const paint = (tokens: Readonly<Record<string, string>>): void => { for (const [k, v] of Object.entries(tokens)) { root.style.setProperty(k, v); PAINTED.add(k) } }

  if (root.getAttribute?.('data-host') === 'vscode' && root.hasAttribute?.('data-high-contrast')) {
    root.removeAttribute('data-palette'); root.removeAttribute('data-backdrop'); trackBackdropImage(undefined)
    const cls = typeof document !== 'undefined' ? document.body?.classList : undefined
    root.setAttribute('data-theme', cls?.contains('vscode-high-contrast-light') || cls?.contains('vscode-light') ? 'light' : 'dark')
    return
  }
  const chosen = root.getAttribute?.('data-user-theme')
  const wanted: 'light' | 'dark' = chosen === 'light' || chosen === 'dark' ? chosen : (
    root.getAttribute?.('data-host') === 'vscode' && typeof document !== 'undefined' && document.body?.classList
      ? (document.body.classList.contains('vscode-light') || document.body.classList.contains('vscode-high-contrast-light') ? 'light' : 'dark')
      : (typeof window !== 'undefined' && typeof window.matchMedia === 'function' && window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark')
  )
  const variant = palette ? paletteVariant(palette, wanted) : undefined
  if (palette) root.setAttribute('data-palette', palette.name)
  else root.removeAttribute('data-palette')

  if (backdrop.kind === 'none') {
    root.removeAttribute('data-backdrop'); trackBackdropImage(undefined)
    root.setAttribute('data-theme', variant?.mode ?? wanted)
    if (variant) paint(paletteTokens(variant.colors))
    return
  }
  if (backdrop.kind === 'transparent') {
    if (!transparencySupported()) { applyBackdrop(BUNDLED_BACKGROUNDS[1]!.backdrop, root, palette); return }
    const mode = variant?.mode ?? wanted, base = mode === 'light' ? '#f4f5f7' : '#15171c'
    const neutral = deriveTheme({ kind: 'gradient', from: base, to: base, angle: 0, ...(backdrop.chat === undefined ? {} : { chat: backdrop.chat }), ...(backdrop.panels === undefined ? {} : { panels: backdrop.panels }) })
    if (!neutral) return
    root.setAttribute('data-backdrop', 'transparent'); root.setAttribute('data-theme', mode)
    root.style.setProperty('--x-backdrop-paint', 'transparent'); trackBackdropImage(undefined)
    const { '--x-accent': _a, '--x-focus': _f, '--x-working': _w, '--x-accent-soft': _s, '--x-on-accent': _o, ...tokens } = neutral.tokens
    paint({ ...tokens, '--x-backdrop-image': 'none', '--x-backdrop-gradient': 'none', '--glass-blur': 'none', '--x-chat-blur': 'none', '--x-chat-r': '0px', '--x-panel-r': '0px' })
    if (variant) paint(paletteTokens(variant.colors, { chat: opacityOf(backdrop.chat, DEFAULT_CHAT_OPACITY), panels: opacityOf(backdrop.panels, DEFAULT_PANEL_OPACITY) }))
    return
  }
  const derived = deriveTheme(backdrop)
  if (!derived) return
  root.setAttribute('data-backdrop', backdrop.kind); root.setAttribute('data-theme', variant?.mode ?? derived.mode)
  root.style.setProperty('--x-backdrop-paint', derived.paint)
  paint({
    '--x-backdrop-image': backdrop.kind === 'image' ? `url("${backdrop.src.replace(/"/g, '%22')}")` : 'none',
    '--x-backdrop-gradient': backdrop.kind === 'image' ? `linear-gradient(160deg, ${backdrop.from}, ${backdrop.to})` : `linear-gradient(${backdrop.angle}deg, ${backdrop.from}, ${backdrop.to})`,
    ...derived.tokens,
  })
  trackBackdropImage(backdrop.kind === 'image' ? backdrop.src : undefined)
  if (variant) paint(paletteTokens(variant.colors, { chat: opacityOf(backdrop.chat, DEFAULT_CHAT_OPACITY), panels: opacityOf(backdrop.panels, DEFAULT_PANEL_OPACITY) }))
}

export const defaultBackdrop = (): Backdrop => ({ kind: 'none' })

export function loadBackdrop(): Backdrop {
  try { const raw = localStorage.getItem(BACKDROP_KEY); return raw === null ? defaultBackdrop() : parseBackdrop(JSON.parse(raw)) }
  catch { return defaultBackdrop() }
}

export function saveBackdrop(backdrop: Backdrop): boolean {
  try { localStorage.setItem(BACKDROP_KEY, JSON.stringify(backdrop)); return true }
  catch { return false }
}

export function dominantVivid(pixels: readonly Rgb[]): Rgb {
  const bins = new Map<number, { weight: number; members: Rgb[] }>()
  for (const p of pixels) {
    const w = colourfulness(p)
    if (w < 0.15) continue
    const bin = Math.floor(toHsl(p)[0] * 12) % 12
    const e = bins.get(bin) ?? { weight: 0, members: [] }
    e.weight += w; e.members.push(p); bins.set(bin, e)
  }
  const best = [...bins.values()].sort((a, b) => b.weight - a.weight)[0]
  const members = best ? [...best.members].sort((a, b) => colourfulness(b) - colourfulness(a)).slice(0, Math.max(1, Math.ceil(best.members.length / 4))) : [...pixels]
  return avgRgb(members)
}

export async function backdropFromImage(file: Blob): Promise<Extract<Backdrop, { kind: 'image' }>> {
  const bitmap = await createImageBitmap(file)
  try {
    const scale = Math.min(1, 1920 / Math.max(bitmap.width, bitmap.height))
    const canvas = document.createElement('canvas')
    canvas.width = Math.max(1, Math.round(bitmap.width * scale)); canvas.height = Math.max(1, Math.round(bitmap.height * scale))
    const ctx = canvas.getContext('2d')
    if (!ctx) throw new Error('This window cannot read images.')
    ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height)
    const src = canvas.toDataURL('image/jpeg', 0.82)
    const sample = document.createElement('canvas'); sample.width = 24; sample.height = 24
    const sctx = sample.getContext('2d')!
    sctx.drawImage(bitmap, 0, 0, 24, 24)
    const data = sctx.getImageData(0, 0, 24, 24).data
    const pixels: Rgb[] = []
    for (let i = 0; i < data.length; i += 4) pixels.push([data[i]!, data[i + 1]!, data[i + 2]!])
    const half = pixels.length / 2
    return { kind: 'image', src, from: toHex(avgRgb(pixels.slice(0, half))), to: toHex(avgRgb(pixels.slice(half))), accent: toHex(dominantVivid(pixels)) }
  } finally { bitmap.close?.() }
}
