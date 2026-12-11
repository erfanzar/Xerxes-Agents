// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { parseTerminalFont, UI_SCALES } from '../src/desktop/renderer/displayPrefs.js'
import { PALETTES, paletteTokens, paletteVariant } from '../src/desktop/renderer/palettes.js'

test('every theme has the colours the app paints, in both variants it offers', () => {
  expect(PALETTES.map(palette => palette.name)).toEqual(['xerxes', 'paseo', 'zinc', 'rose', 'grove', 'ocean', 'copper', 'iris', 'claude', 'nous', 'github', 'catppuccin', 'everforest', 'solarized', 'nous-alt', 'midnight', 'ember', 'mono', 'slate', 'cyberpunk', 'toxic-forest', 'electric-night', 'afterglow', 'mahogany'])
  for (const palette of PALETTES) {
    for (const wanted of ['light', 'dark'] as const) {
      const { colors } = paletteVariant(palette, wanted)
      for (const key of ['background', 'foreground', 'card', 'muted', 'mutedForeground', 'popover', 'primary', 'accent', 'border', 'destructive'] as const) {
        expect(colors[key]).toBeTruthy()
      }
    }
  }
})

test('the palette-card themes are dark and readable: body text AAA, meta text and accent AA', async () => {
  const { contrast, parseHex } = await import('../src/desktop/renderer/backdrop.js')
  for (const name of ['toxic-forest', 'electric-night', 'afterglow', 'mahogany']) {
    const palette = PALETTES.find(entry => entry.name === name)!
    const { colors, mode } = paletteVariant(palette, 'light')
    expect(mode).toBe('dark')
    const on = (fg: string, bg: string) => contrast(parseHex(fg)!, parseHex(bg)!)
    for (const surface of [colors.background, colors.card, colors.popover, colors.userBubble!, colors.sidebarBackground!]) {
      expect(on(colors.foreground, surface)).toBeGreaterThanOrEqual(7)
    }
    expect(on(colors.mutedForeground, colors.background)).toBeGreaterThanOrEqual(4.5)
    expect(on(colors.primary, colors.background)).toBeGreaterThanOrEqual(4.5)
    expect(on(colors.primaryForeground, colors.primary)).toBeGreaterThanOrEqual(4.5)
  }
})

test('a single-mode theme keeps its own mode; a two-mode theme follows Light / Dark', () => {
  const cyberpunk = PALETTES.find(palette => palette.name === 'cyberpunk')!
  expect(paletteVariant(cyberpunk, 'light').mode).toBe('dark')
  const github = PALETTES.find(palette => palette.name === 'github')!
  expect(paletteVariant(github, 'light')).toMatchObject({ mode: 'light', colors: { background: '#ffffff' } })
  expect(paletteVariant(github, 'dark')).toMatchObject({ mode: 'dark', colors: { background: '#0d1117' } })
})

test('without a background a theme is solid; with one it tints the glass at the slider opacities', () => {
  const { colors } = paletteVariant(PALETTES.find(palette => palette.name === 'catppuccin')!, 'dark')
  const solid = paletteTokens(colors)
  expect(solid['--x-screen']).toBe('#1e1e2e')
  expect(solid['--x-accent']).toBe(colors.primary)
  const glass = paletteTokens(colors, { chat: 0.8, panels: 0.85 })
  expect(glass['--x-screen']).toBe('color-mix(in srgb, #1e1e2e 80%, transparent)')
  expect(glass['--glass-navigation']).toBe(`color-mix(in srgb, ${colors.sidebarBackground} 85%, transparent)`)
  // Popovers stay opaque over the conversation either way.
  expect(glass['--x-popover']).toBe(colors.popover)
})

test('the terminal font accepts font lists and refuses anything that could escape the declaration', () => {
  expect(parseTerminalFont('  MesloLGS NF, monospace ')).toBe('MesloLGS NF, monospace')
  expect(parseTerminalFont('"JetBrainsMono Nerd Font"')).toBe('"JetBrainsMono Nerd Font"')
  expect(parseTerminalFont('')).toBeUndefined()
  for (const hostile of ['x; color: red', 'x } body { display:none', 'x\ny', 'x\\', 'a'.repeat(201)]) {
    expect(() => parseTerminalFont(hostile)).toThrow()
  }
  expect(UI_SCALES).toEqual([90, 100, 110, 125, 150, 175])
})

test('a fresh install uses the Xerxes theme; Obsidian is the built-in colours; a picked theme is remembered', async () => {
  const { loadPalette, savePalette, PALETTE_KEY } = await import('../src/desktop/renderer/palettes.js')
  const store = new Map<string, string>()
  const original = globalThis.localStorage
  globalThis.localStorage = { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => { store.set(k, v) }, removeItem: (k: string) => { store.delete(k) } } as unknown as Storage
  try {
    // Fresh install: the default theme is the pure-black palette, named Xerxes.
    expect(loadPalette()?.name).toBe('xerxes')
    expect(loadPalette()?.label).toBe('Xerxes')
    expect(paletteVariant(loadPalette()!, 'dark').colors.background).toBe('#000000')
    // Choices made while the names were the other way round carry over: the old
    // Obsidian (pure black) and the old default both land on today's Xerxes.
    store.set('xerxes.desktop.palette.v1', 'obsidian')
    expect(loadPalette()?.name).toBe('xerxes')
    store.set('xerxes.desktop.palette.v1', 'xerxes')
    expect(loadPalette()?.name).toBe('xerxes')
    store.set('xerxes.desktop.palette.v1', 'nous')
    expect(loadPalette()?.name).toBe('nous')
    store.delete('xerxes.desktop.palette.v1')
    savePalette('nous')
    expect(loadPalette()?.name).toBe('nous')
    // Obsidian is the built-in stylesheet colours: stored by name, no palette object.
    savePalette(undefined)
    expect(store.get(PALETTE_KEY)).toBe('obsidian')
    expect(loadPalette()).toBeUndefined()
    // A stored name that is no longer shipped falls back to the default theme.
    store.set(PALETTE_KEY, 'long-gone')
    expect(loadPalette()?.name).toBe('xerxes')
    savePalette('cyberpunk')
    expect(loadPalette()?.name).toBe('cyberpunk')
    // Legacy saved palette IDs resolve cleanly to their renamed equivalents.
    store.set(PALETTE_KEY, 't3-code')
    expect(loadPalette()?.name).toBe('xerxes')
    store.set(PALETTE_KEY, 't3-chat')
    expect(loadPalette()?.name).toBe('rose')
    store.set(PALETTE_KEY, 't3-ember')
    expect(loadPalette()?.name).toBe('copper')
  } finally { globalThis.localStorage = original }
})

test('button ink is chosen for contrast on the theme accent, and is always opaque', async () => {
  const { inkOn } = await import('../src/desktop/renderer/palettes.js')
  expect(inkOn('#cba6f7', '#ffffff')).toBe('#0b0d11')   // Mocha lavender: dark ink
  expect(inkOn('#196d31', '#ffffff')).toBe('#ffffff')   // GitHub green: white ink
  expect(inkOn('color-mix(in srgb, red 50%, blue)', '#fcfcfc')).toBe('#fcfcfc')
  for (const palette of PALETTES) {
    for (const wanted of ['light', 'dark'] as const) {
      const tokens = paletteTokens(paletteVariant(palette, wanted).colors, { chat: 0.3, panels: 0.3 })
      expect(tokens['--x-on-accent']).not.toContain('transparent')
      expect(tokens['--x-inverse']).not.toContain('transparent')
    }
  }
})

test('the default Xerxes theme reads at AA on every surface it paints text on, in both variants', async () => {
  const { contrast, parseHex } = await import('../src/desktop/renderer/backdrop.js')
  const xerxes = PALETTES[0]!
  // The default leads the list: the theme picker shows it first.
  expect(xerxes.name).toBe('xerxes')
  const on = (fg: string, bg: string) => contrast(parseHex(fg)!, parseHex(bg)!)
  for (const wanted of ['light', 'dark'] as const) {
    const { colors, mode } = paletteVariant(xerxes, wanted)
    expect(mode).toBe(wanted)
    for (const surface of [colors.background, colors.card, colors.muted, colors.accent, colors.popover, colors.userBubble!, colors.sidebarBackground!]) {
      // Small grey labels, links and the "working" voice, and failure text.
      expect(on(colors.mutedForeground, surface)).toBeGreaterThanOrEqual(4.5)
      expect(on(colors.primaryText!, surface)).toBeGreaterThanOrEqual(4.5)
      expect(on(colors.destructiveText!, surface)).toBeGreaterThanOrEqual(4.5)
    }
    const tokens = paletteTokens(colors)
    expect(tokens['--x-accent-text']).toBe(colors.primaryText!)
    expect(tokens['--x-working']).toBe(colors.primaryText!)
    expect(tokens['--x-failed-text']).toBe(colors.destructiveText!)
    // Fills keep the swatch itself.
    expect(tokens['--x-accent']).toBe(colors.primary)
    expect(tokens['--x-failed']).toBe(colors.destructive)
  }
  // A theme without text forms leaves the stylesheet's own in place.
  const paseo = paletteTokens(paletteVariant(PALETTES.find(entry => entry.name === 'paseo')!, 'dark').colors)
  expect(paseo['--x-accent-text']).toBeUndefined()
  expect(paseo['--x-failed-text']).toBeUndefined()
})
