// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { contrast, parseHex } from '../src/desktop/renderer/backdrop.js'
import { parseTerminalFont, UI_SCALES } from '../src/desktop/renderer/displayPrefs.js'
import { inkOn, loadPalette, PALETTE_KEY, PALETTES, paletteTokens, paletteVariant, savePalette } from '../src/desktop/renderer/palettes.js'

const on = (fg: string, bg: string) => contrast(parseHex(fg)!, parseHex(bg)!)

test('every theme has the colours the app paints, in both variants it offers', () => {
  expect(PALETTES.map(p => p.name)).toEqual(['xerxes', 'bottle', 'paseo', 'zinc', 'rose', 'grove', 'ocean', 'copper', 'iris', 'claude', 'nous', 'github', 'catppuccin', 'everforest', 'solarized', 'nous-alt', 'midnight', 'ember', 'mono', 'slate', 'cyberpunk', 'toxic-forest', 'electric-night', 'afterglow', 'mahogany'])
  for (const palette of PALETTES) {
    for (const wanted of ['light', 'dark'] as const) {
      const { colors } = paletteVariant(palette, wanted)
      for (const key of ['background', 'foreground', 'card', 'muted', 'mutedForeground', 'popover', 'primary', 'accent', 'border', 'destructive'] as const) expect(colors[key]).toBeTruthy()
    }
  }
})

test('the palette-card themes are dark and readable: body text AAA, meta text and accent AA', () => {
  for (const name of ['toxic-forest', 'electric-night', 'afterglow', 'mahogany']) {
    const { colors, mode } = paletteVariant(PALETTES.find(e => e.name === name)!, 'light')
    expect(mode).toBe('dark')
    for (const surface of [colors.background, colors.card, colors.popover, colors.userBubble!, colors.sidebarBackground!]) expect(on(colors.foreground, surface)).toBeGreaterThanOrEqual(7)
    expect(on(colors.mutedForeground, colors.background)).toBeGreaterThanOrEqual(4.5)
    expect(on(colors.primary, colors.background)).toBeGreaterThanOrEqual(4.5)
    expect(on(colors.primaryForeground, colors.primary)).toBeGreaterThanOrEqual(4.5)
  }
})

test('a single-mode theme keeps its own mode; a two-mode theme follows Light / Dark', () => {
  expect(paletteVariant(PALETTES.find(p => p.name === 'cyberpunk')!, 'light').mode).toBe('dark')
  const github = PALETTES.find(p => p.name === 'github')!
  expect(paletteVariant(github, 'light')).toMatchObject({ mode: 'light', colors: { background: '#ffffff' } })
  expect(paletteVariant(github, 'dark')).toMatchObject({ mode: 'dark', colors: { background: '#0d1117' } })
})

test('without a background a theme is solid; with one it tints the glass at the slider opacities', () => {
  const { colors } = paletteVariant(PALETTES.find(p => p.name === 'catppuccin')!, 'dark'), solid = paletteTokens(colors), glass = paletteTokens(colors, { chat: 0.8, panels: 0.85 })
  expect(solid['--x-screen']).toBe('#1e1e2e')
  expect(solid['--x-accent']).toBe(colors.primary)
  expect(glass['--x-screen']).toBe('color-mix(in srgb, #1e1e2e 80%, transparent)')
  expect(glass['--glass-navigation']).toBe(`color-mix(in srgb, ${colors.sidebarBackground} 85%, transparent)`)
  expect(glass['--x-popover']).toBe(colors.popover)
})

test('the terminal font accepts font lists and refuses anything that could escape the declaration', () => {
  expect(parseTerminalFont('  MesloLGS NF, monospace ')).toBe('MesloLGS NF, monospace')
  expect(parseTerminalFont('"JetBrainsMono Nerd Font"')).toBe('"JetBrainsMono Nerd Font"')
  expect(parseTerminalFont('')).toBeUndefined()
  for (const hostile of ['x; color: red', 'x } body { display:none', 'x\ny', 'x\\', 'a'.repeat(201)]) expect(() => parseTerminalFont(hostile)).toThrow()
  expect(UI_SCALES).toEqual([90, 100, 110, 125, 150, 175])
})

test('a fresh install uses the Xerxes theme; Obsidian is the built-in colours; a picked theme is remembered', () => {
  const store = new Map<string, string>(), original = globalThis.localStorage
  globalThis.localStorage = { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => { store.set(k, v) }, removeItem: (k: string) => { store.delete(k) } } as unknown as Storage
  try {
    expect(loadPalette()?.name).toBe('xerxes'); expect(loadPalette()?.label).toBe('Xerxes')
    expect(paletteVariant(loadPalette()!, 'dark').colors.background).toBe('#000000')
    for (const [k, v, exp] of [['xerxes.desktop.palette.v1', 'obsidian', 'xerxes'], ['xerxes.desktop.palette.v1', 'xerxes', 'xerxes'], ['xerxes.desktop.palette.v1', 'nous', 'nous'], [PALETTE_KEY, 'long-gone', 'xerxes'], [PALETTE_KEY, 't3-code', 'xerxes'], [PALETTE_KEY, 't3-chat', 'rose'], [PALETTE_KEY, 't3-ember', 'copper']] as const) {
      store.set(k, v); expect(loadPalette()?.name).toBe(exp)
    }
    store.delete('xerxes.desktop.palette.v1')
    savePalette('nous'); expect(loadPalette()?.name).toBe('nous')
    savePalette(undefined); expect(store.get(PALETTE_KEY)).toBe('obsidian'); expect(loadPalette()).toBeUndefined()
    savePalette('cyberpunk'); expect(loadPalette()?.name).toBe('cyberpunk')
  } finally { globalThis.localStorage = original }
})

test('button ink is chosen for contrast on the theme accent, and is always opaque', () => {
  expect(inkOn('#cba6f7', '#ffffff')).toBe('#0b0d11')
  expect(inkOn('#196d31', '#ffffff')).toBe('#ffffff')
  expect(inkOn('color-mix(in srgb, red 50%, blue)', '#fcfcfc')).toBe('#fcfcfc')
  for (const palette of PALETTES) {
    for (const wanted of ['light', 'dark'] as const) {
      const tokens = paletteTokens(paletteVariant(palette, wanted).colors, { chat: 0.3, panels: 0.3 })
      expect(tokens['--x-on-accent']).not.toContain('transparent')
      expect(tokens['--x-inverse']).not.toContain('transparent')
    }
  }
})

test('muted text reads at AA on every surface of every theme, and stays as written where it already does', () => {
  for (const palette of PALETTES) for (const wanted of ['light', 'dark'] as const) {
    const { colors } = paletteVariant(palette, wanted), meta = paletteTokens(colors)['--x-meta']!
    for (const surface of [colors.background, colors.card, colors.muted, colors.accent, colors.popover].filter(surface => parseHex(surface))) expect(on(meta, surface)).toBeGreaterThanOrEqual(4.5)
  }
  const bottle = paletteVariant(PALETTES.find(e => e.name === 'bottle')!, 'light').colors
  expect(paletteTokens(bottle)['--x-meta']).toBe(bottle.mutedForeground)
})

test('the Bottle green theme reads at AA on every surface it paints text on, in both variants', () => {
  const bottle = PALETTES.find(e => e.name === 'bottle')!
  for (const wanted of ['light', 'dark'] as const) {
    const { colors, mode } = paletteVariant(bottle, wanted)
    expect(mode).toBe(wanted)
    for (const surface of [colors.background, colors.card, colors.muted, colors.accent, colors.popover, colors.userBubble!, colors.sidebarBackground!]) {
      expect(on(colors.mutedForeground, surface)).toBeGreaterThanOrEqual(4.5)
      expect(on(colors.primaryText!, surface)).toBeGreaterThanOrEqual(4.5)
      expect(on(colors.destructiveText!, surface)).toBeGreaterThanOrEqual(4.5)
      expect(on(colors.working!, surface)).toBeGreaterThanOrEqual(4.5)
    }
    const tokens = paletteTokens(colors)
    expect(tokens['--x-accent-text']).toBe(colors.primaryText!); expect(tokens['--x-working']).toBe(colors.working!)
    expect(tokens['--x-failed-text']).toBe(colors.destructiveText!); expect(tokens['--x-accent']).toBe(colors.primary); expect(tokens['--x-failed']).toBe(colors.destructive)
  }
  const paseo = paletteTokens(paletteVariant(PALETTES.find(e => e.name === 'paseo')!, 'dark').colors)
  expect(paseo['--x-accent-text']).toBeUndefined(); expect(paseo['--x-failed-text']).toBeUndefined()
})
