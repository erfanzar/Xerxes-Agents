// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { BACKDROP_KEY, BACKDROP_PRESETS, BUNDLED_BACKGROUNDS, DEFAULT_CHAT_OPACITY, DEFAULT_PANEL_OPACITY, contrast, deriveTheme, dominantVivid, ensureContrast, loadBackdrop, parseBackdrop, parseHex, saveBackdrop } from '../src/desktop/renderer/backdrop.js'
import { coverRect } from '../src/desktop/renderer/backdropLayers.js'
import { PALETTES, paletteTokens } from '../src/desktop/renderer/palettes.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const readRenderer = (f: string) => Bun.file(new URL(`../src/desktop/renderer/${f}`, import.meta.url)).text()

test('light or dark follows the background itself, and the accent always clears AA on the conversation', () => {
  for (const { name, backdrop } of BACKDROP_PRESETS) {
    if (backdrop.kind === 'none' || backdrop.kind === 'transparent') continue
    const derived = deriveTheme(backdrop)!
    expect(derived.mode).toBe(['Dawn', 'Sea glass'].includes(name) ? 'light' : 'dark')
    expect(contrast(parseHex(derived.tokens['--x-accent']!)!, parseHex(derived.tokens['--x-screen']!.slice(0, 7))!)).toBeGreaterThanOrEqual(4.5)
    expect(derived.tokens['--x-screen']!).toMatch(/^#[0-9a-f]{8}$/)
  }
})

test('the accent keeps its hue: a deep blue stays blue rather than washing to grey', () => {
  const lifted = ensureContrast([11, 31, 77], [20, 20, 30], 4.5)
  expect(lifted[2]).toBeGreaterThan(lifted[0] + 60)
  expect(contrast(lifted, [20, 20, 30])).toBeGreaterThanOrEqual(4.5)
})

test('an image accent is its dominant vivid hue, never a blend of two hues', () => {
  const [r, g, b] = dominantVivid([...Array.from({ length: 400 }, () => [60, 60, 62] as const), ...Array.from({ length: 40 }, () => [255, 176, 0] as const)])
  expect([Math.round(r), Math.round(g), Math.round(b)]).toEqual([255, 176, 0])
})

test('stored backgrounds are validated: bad colours or non-image data fall back to none', () => {
  expect(parseBackdrop({ kind: 'gradient', from: '#123', to: '#abcdef', angle: 90 })).toEqual({ kind: 'gradient', from: '#123', to: '#abcdef', angle: 90 })
  expect(parseBackdrop({ kind: 'gradient', from: 'red', to: '#abcdef' })).toEqual({ kind: 'none' })
  expect(parseBackdrop({ kind: 'image', src: 'https://evil.example/x.png', from: '#000', to: '#fff' })).toEqual({ kind: 'none' })
  expect(parseBackdrop({ kind: 'image', src: 'data:image/jpeg;base64,AAAA', from: '#000000', to: '#ffffff', accent: '#ff0000' })).toMatchObject({ kind: 'image', accent: '#ff0000' })
  expect(parseBackdrop(null)).toEqual({ kind: 'none' })
})

test('the conversation is more see-through than the side panels by default, and each level is tunable', () => {
  const alphaOf = (hex: string) => parseInt(hex.slice(7, 9), 16) / 255
  const base = { kind: 'gradient' as const, from: '#0b1f4d', to: '#3b1a5a', angle: 135 }, stock = deriveTheme(base)!.tokens
  expect(DEFAULT_CHAT_OPACITY).toBeLessThan(DEFAULT_PANEL_OPACITY)
  expect(alphaOf(stock['--x-screen']!)).toBeLessThan(alphaOf(stock['--glass-navigation']!))
  const tuned = deriveTheme({ ...base, chat: 10, panels: 95 })!.tokens
  expect(alphaOf(tuned['--x-screen']!)).toBeCloseTo(0.1, 1)
  expect(alphaOf(tuned['--glass-navigation']!)).toBeCloseTo(0.95, 1)
  expect(tuned['--x-chat-blur']).toBe(stock['--x-chat-blur'])
  expect(deriveTheme({ ...base, blur: 0 })!.tokens['--x-chat-blur']).toBe('none')
  expect(deriveTheme({ ...base, blur: 0 })!.tokens['--glass-blur']).toBe('none')
  expect(stock['--glass-blur']).toBe('blur(30px) saturate(180%)')
  expect(deriveTheme({ ...base, blur: 100 })!.tokens['--x-chat-blur']).toBe('blur(40px) saturate(180%)')
  expect(deriveTheme({ ...base, chat: 0 })!.tokens['--x-screen']!.slice(7)).toBe('00')
  expect(parseBackdrop({ ...base, chat: 250, panels: -5, blur: 140 })).toMatchObject({ chat: 100, panels: 0, blur: 100 })
})

test('every bundled background ships in the repo, is stored by path, and derives a readable theme', async () => {
  expect(BUNDLED_BACKGROUNDS).toHaveLength(6)
  for (const { backdrop } of BUNDLED_BACKGROUNDS) {
    expect(await Bun.file(new URL(`../src/desktop/renderer/${backdrop.src}`, import.meta.url)).exists()).toBe(true)
    expect(parseBackdrop(backdrop)).toEqual(backdrop)
    const derived = deriveTheme(backdrop)!
    expect(contrast(parseHex(derived.tokens['--x-accent']!)!, parseHex(derived.tokens['--x-screen']!.slice(0, 7))!)).toBeGreaterThanOrEqual(4.5)
  }
  expect(parseBackdrop({ kind: 'image', src: '../../etc/passwd', from: '#000', to: '#fff' })).toEqual({ kind: 'none' })
})

test('a fresh install opens with no background on every platform; choosing None is remembered', () => {
  const store = new Map<string, string>(), original = globalThis.localStorage, originalNavigator = Object.getOwnPropertyDescriptor(globalThis, 'navigator')
  const platform = (v: string) => Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { platform: v, userAgent: v } })
  globalThis.localStorage = { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => { store.set(k, v) }, removeItem: (k: string) => { store.delete(k) } } as unknown as Storage
  try {
    expect([DEFAULT_CHAT_OPACITY, DEFAULT_PANEL_OPACITY]).toEqual([70, 75])
    platform('MacIntel'); expect(loadBackdrop()).toEqual({ kind: 'none' })
    platform('Win32'); expect(loadBackdrop()).toEqual({ kind: 'none' })
    saveBackdrop({ kind: 'none' })
    expect(store.get(BACKDROP_KEY)).toBe('{"kind":"none"}')
    expect(loadBackdrop()).toEqual({ kind: 'none' })
  } finally {
    globalThis.localStorage = original
    if (originalNavigator) Object.defineProperty(globalThis, 'navigator', originalNavigator)
  }
})

test("a surface's static blur layer lines up with the window background under cover", () => {
  expect(coverRect({ width: 2000, height: 1000 }, { width: 800, height: 600 })).toEqual({ x: -200, y: 0, width: 1200, height: 600 })
  expect(coverRect({ width: 1000, height: 2000 }, { width: 1000, height: 500 })).toEqual({ x: 0, y: -750, width: 1000, height: 2000 })
})

test('persistent surfaces never use a live backdrop-filter over a background', async () => {
  const [css, layers] = await Promise.all([readRenderer('atelier.css'), readRenderer('backdropLayers.ts')])
  expectMarkupContainsAll(css, [':root[data-backdrop] .atelier :is(.top,.side,.chat,.desktop-rail,.app__body){backdrop-filter:none;', ':root[data-backdrop] .atelier :is(.chat,.app__body){--bd-tint:var(--x-screen);', ':root[data-backdrop] .atelier .chat::before{content:none}'])
  expect(layers).toContain('.atelier .app__body')
  expect(css).not.toContain(':root[data-backdrop] .atelier .chat{backdrop-filter:var(')
  const tokens = deriveTheme({ kind: 'gradient', from: '#101820', to: '#203040', angle: 160, chat: 80, panels: 85, blur: 80 })!.tokens
  expect(tokens['--x-chat-r']).toBe('32px')
  expect(tokens['--x-panel-r']).toBe('32px')
})

test('a transparent background round-trips through storage with its levels', () => {
  expect(parseBackdrop({ kind: 'transparent', chat: 40, panels: 90 })).toEqual({ kind: 'transparent', chat: 40, panels: 90 })
  expect(parseBackdrop({ kind: 'transparent', chat: 400 })).toEqual({ kind: 'transparent', chat: 100 })
  expect(parseBackdrop({ kind: 'transparent', systemBlur: false, panels: 20 })).toEqual({ kind: 'transparent', systemBlur: false, panels: 20 })
  expect(parseBackdrop({ kind: 'transparent', systemBlur: 'no' })).toEqual({ kind: 'transparent' })
})

test('the blurred background is baked as an image the renderer CSP allows', async () => {
  const [html, source] = await Promise.all([readRenderer('index.html'), readRenderer('backdropLayers.ts')])
  expect(source).toContain("toDataURL('image/jpeg'")
  expect(source).not.toContain('createObjectURL')
  expect((/img-src ([^;]*);/.exec(html)?.[1] ?? '').split(/\s+/)).toContain('data:')
})

test('in transparent mode nothing sits behind the see-through panels; the rail gutter is a chat-tinted frame', async () => {
  const css = await readRenderer('atelier.css')
  expectMarkupContainsAll(css, [":root[data-backdrop='transparent'] .atelier .app__body::before{content:none}", ':root[data-backdrop=\'transparent\'] .atelier .chat::before{content:""}'])
  expect(css).toMatch(/:root\[data-backdrop='transparent'\]\[data-layout='claude'\] \.atelier \.desktop-rail::after\{[^}]*border:solid var\(--x-screen\)/)
})

test('an unfocused or covered window pauses looping indicators but lets one-shot entrances finish, and spinner icons turn', async () => {
  const css = await readRenderer('atelier.css')
  expectMarkupContainsAll(css, [':root[data-window-unfocused] .atelier *:not(.live-phrase__item):not(.studio-sheet),', ':root[data-occluded] .atelier *:not(.live-phrase__item):not(.studio-sheet),'])
  expect(css).not.toContain(':root[data-window-unfocused] .atelier *,\n')
  expect(css).toMatch(/\.filetool\[data-state='working'\] \.filetool__verb svg\{animation:studio-spin/)
})

test('menus and suggestion lists stay opaque over a see-through window', async () => {
  expect(await readRenderer('atelier.css')).toContain(':root[data-backdrop] .atelier :is(.hints,.menu,.modelpop,.ctxpop,.runtime-popover,.fleetpop,.palette){background:var(--x-popover)')
  const tokens = deriveTheme({ kind: 'gradient', from: '#15171c', to: '#15171c', angle: 0, chat: 100, panels: 0 })!.tokens
  expect(tokens['--x-popover']).toMatch(/^#[0-9a-f]{6}$/i)
  expect(tokens['--x-card']).not.toMatch(/^#[0-9a-f]{6}$/i)
})

test('background and theme card descriptions wrap instead of being cut off', async () => {
  const rule = /\.atelier \.palette-card__desc\{([^}]*)\}/.exec(await readRenderer('atelier.css'))?.[1] ?? ''
  expect(rule).toContain('overflow-wrap:anywhere')
  expect(rule).not.toContain('nowrap')
  expect(rule).not.toContain('ellipsis')
})

test('Vibes uses semantic tokens (any fixed-hex override gated off backgrounds and palettes), and dialogs follow either', async () => {
  const css = await readRenderer('vibes.css')
  const fixed = [...css.matchAll(/([^{}]+)\{([^}]*)\}/g)].map(m => ({ selector: m[1]!.trim(), body: m[2]! })).filter(r => /^:root\[data-style='vibes'\]/.test(r.selector) && /(^|;)\s*(background|border-color|border-left-color|border-right-color):#[0-9a-f]{3,8}/i.test(r.body))
  expect(fixed.length).toBeLessThanOrEqual(4)
  for (const r of fixed) for (const part of r.selector.split(/,\s*(?=:root)/)) expect(part).toContain(':not([data-backdrop]):not([data-palette])')
  const tokens = deriveTheme({ kind: 'image', src: 'backgrounds/background-5.jpg', from: '#691ede', to: '#5217b1', accent: '#7220ef' })!.tokens
  expect(tokens['--x-dialog']).toMatch(/^#[0-9a-f]{6}$/i)
  const [r, g, b] = parseHex(tokens['--x-dialog']!)!
  expect(b - g).toBeGreaterThan(10)
  expect(r - g).toBeGreaterThan(5)
  const palette = PALETTES.find(e => e.name === 'catppuccin')!, colors = 'dark' in palette ? palette.dark : palette.only
  expect(paletteTokens(colors)['--x-dialog']).toBe(colors.popover)
})
