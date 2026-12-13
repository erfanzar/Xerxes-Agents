// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { describe, expect, it } from 'vitest'

import { DARK_THEME, detectLightMode, fromSkin, LIGHT_THEME, NOCTURNE_DARK, NOCTURNE_LIGHT, themeForMode } from '../theme.js'

const env = (e: Record<string, string>) => e as NodeJS.ProcessEnv

describe('detectLightMode', () => {
  it('honors XERXES_TUI_LIGHT boolean first', () => {
    expect(detectLightMode(env({ XERXES_TUI_LIGHT: 'true' }))).toBe(true)
    expect(detectLightMode(env({ XERXES_TUI_LIGHT: 'off', XERXES_TUI_THEME: 'light' }))).toBe(false)
  })
  it('honors named XERXES_TUI_THEME', () => {
    expect(detectLightMode(env({ XERXES_TUI_THEME: 'light' }))).toBe(true)
    expect(detectLightMode(env({ XERXES_TUI_THEME: 'dark' }))).toBe(false)
  })
  it('reads COLORFGBG light slots 7/15', () => {
    expect(detectLightMode(env({ COLORFGBG: '0;15' }))).toBe(true)
    expect(detectLightMode(env({ COLORFGBG: '15;0' }))).toBe(false)
  })
  it('defaults to dark', () => { expect(detectLightMode(env({}))).toBe(false) })
})

describe('Nocturne palette', () => {
  it('derives every TUI product role from NOCTURNE_DARK and NOCTURNE_LIGHT tokens', () => {
    expect(DARK_THEME.color).toMatchObject({
      primary: NOCTURNE_DARK.strong, text: NOCTURNE_DARK.title, muted: NOCTURNE_DARK.meta, toolName: NOCTURNE_DARK.strong,
      accent: '#6ea8fe', brandGold: '#6ea8fe', userBar: '#6ea8fe', prompt: '#6ea8fe', border: '#434c5c',
      statusBg: NOCTURNE_DARK.screen, overlayBg: NOCTURNE_DARK.card, completionBg: NOCTURNE_DARK.chrome,
      completionCurrentBg: NOCTURNE_DARK.selected, userBandBg: NOCTURNE_DARK.workingCardBg
    })
    expect(DARK_THEME.ds.hairline).toBe('#434c5c'); expect(NOCTURNE_DARK.hairline).toBe('#2c333f')
    expect(LIGHT_THEME.color.border).toBe('#aeb8c6'); expect(NOCTURNE_LIGHT.hairline).toBe('#c8d1dc')
    expect(LIGHT_THEME.color.userBandBg).toBe(NOCTURNE_LIGHT.workingCardBg)
    expect(DARK_THEME.brand).toMatchObject({ name: 'XERXES', prompt: '>', welcome: 'Many agents, one terminal.' })
  })

  it('gives each of the six voices exactly one meaning', () => {
    expect(DARK_THEME.color).toMatchObject({ accent: NOCTURNE_DARK.working, ok: '#57ca85', error: '#f47067', warn: '#d8ae58', system: '#b39cf0', diffHunk: '#56c8d8' })
    const dark = DARK_THEME.color as Record<string, string>
    expect(Object.keys(dark).filter(k => dark[k] === NOCTURNE_DARK.needsInput).sort()).toEqual(['statusWarn', 'warn'])
    expect(Object.keys(dark).filter(k => dark[k] === NOCTURNE_DARK.structure)).toEqual(['diffHunk'])
  })

  it('light theme keeps the same role shape with an inverted ramp', () => {
    expect(Object.keys(LIGHT_THEME.color).sort()).toEqual(Object.keys(DARK_THEME.color).sort())
    expect(Object.keys(NOCTURNE_LIGHT).sort()).toEqual(Object.keys(NOCTURNE_DARK).sort())
    expect(LIGHT_THEME.color).toMatchObject({ primary: NOCTURNE_LIGHT.strong, toolName: NOCTURNE_LIGHT.strong, text: NOCTURNE_LIGHT.title, accent: '#1f64b5', ok: '#17754b', error: '#b4233f', warn: '#8a5b00', system: '#7047b5', diffHunk: '#0e7490' })
  })

  it('passes WCAG AA (>= 4.5:1) contrast across all foreground/background pairs in dark and light themes', () => {
    const ch = (v: number) => { const n = v / 255; return n <= 0.03928 ? n / 12.92 : ((n + 0.055) / 1.055) ** 2.4 }
    const lum = (hex: string) => { const n = Number.parseInt(hex.slice(1), 16); return 0.2126 * ch((n >> 16) & 0xff) + 0.7152 * ch((n >> 8) & 0xff) + 0.0722 * ch(n & 0xff) }
    const contrast = (a: string, b: string) => { const la = lum(a), lb = lum(b); return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05) }
    for (const t of [DARK_THEME, LIGHT_THEME]) {
      const fgs = [t.color.primary, t.color.accent, t.color.text, t.color.muted, t.color.toolName, t.color.system, t.color.userText, t.color.label, t.color.ok, t.color.error, t.color.warn, t.color.prompt, t.color.statusFg, t.ds.prose, t.ds.needsInputText, t.ds.failedText]
      const bgs = [t.color.statusBg, t.color.overlayBg, t.color.userBandBg, t.color.completionBg, t.color.completionCurrentBg, t.color.selectionBg, t.ds.needsInputCardBg, t.ds.doneCardBg, t.ds.failedCardBg, t.ds.diffAddRow, t.ds.diffDelRow]
      for (const fg of fgs) for (const bg of bgs) expect(contrast(fg, bg)).toBeGreaterThanOrEqual(4.5)
      for (const bg of [t.color.statusBg, t.color.overlayBg, t.ds.diffHunkBg]) expect(contrast(t.color.diffHunk, bg)).toBeGreaterThanOrEqual(4.5)
      expect(contrast(t.color.diffAddedWord, t.color.diffAddedWordBg)).toBeGreaterThanOrEqual(4.5)
      expect(contrast(t.color.diffRemovedWord, t.color.diffRemovedWordBg)).toBeGreaterThanOrEqual(4.5)
    }
    expect(contrast(DARK_THEME.ds.hairline, '#000000')).toBeGreaterThanOrEqual(2.2)
    expect(contrast(DARK_THEME.ds.hairline, '#0b0e14')).toBeGreaterThanOrEqual(2.2)
    expect(contrast(LIGHT_THEME.ds.hairline, '#ffffff')).toBeGreaterThanOrEqual(2.0)
  })
})

describe('interaction mode palettes', () => {
  it('keeps lapis accent and crisp hairline border in code mode while shifting plan/objective', () => {
    expect(themeForMode(DARK_THEME, 'code').color).toMatchObject({ accent: NOCTURNE_DARK.working, border: DARK_THEME.ds.hairline, statusBg: NOCTURNE_DARK.screen, completionBg: NOCTURNE_DARK.chrome, completionCurrentBg: NOCTURNE_DARK.selected })
    expect(themeForMode(DARK_THEME, 'researcher').color.accent).toBe(NOCTURNE_DARK.working)
    expect(themeForMode(DARK_THEME, 'plan').color.accent).toBe(NOCTURNE_DARK.structure)
    expect(themeForMode(DARK_THEME, 'objective').color.accent).toBe(NOCTURNE_DARK.activity)
  })
  it('preserves semantic colors, branding, and the semantic warn signal', () => {
    const o = themeForMode(DARK_THEME, 'objective')
    expect(o.color).toMatchObject({ ok: DARK_THEME.color.ok, warn: DARK_THEME.color.warn, error: DARK_THEME.color.error })
    expect(o.brand).toBe(DARK_THEME.brand)
  })
  it('never lets an interaction mode repaint the voice or brand roles', () => {
    for (const mode of ['code', 'researcher', 'plan', 'objective'] as const) {
      expect(themeForMode(DARK_THEME, mode).color).toMatchObject({
        userBar: DARK_THEME.color.userBar, userText: DARK_THEME.color.userText, toolName: DARK_THEME.color.toolName,
        system: DARK_THEME.color.system, thinking: DARK_THEME.color.thinking, brandGold: DARK_THEME.color.brandGold, brandLapis: DARK_THEME.color.brandLapis
      })
    }
  })
  it('keeps markdown heading hierarchy and panel labels out of the mode accent', () => {
    const code = themeForMode(DARK_THEME, 'code')
    expect(code.color.primary).toBe(DARK_THEME.color.primary); expect(code.color.label).toBe(DARK_THEME.color.label)
    expect(code.color.primary).not.toBe(code.color.accent)
  })
})

describe('fromSkin', () => {
  it('merges skin_engine roles over the default theme', () => {
    const t = fromSkin({ primary: '#ff0000', accent: '#00ff00', tool_name: '#0000ff', diff_add: '#123456' }, { agent_name: 'Ares', prompt_symbol: '›' })
    expect(t.color).toMatchObject({ primary: '#ff0000', accent: '#00ff00', toolName: '#0000ff', ok: '#123456' })
    expect(t.brand).toMatchObject({ name: 'Ares', prompt: '›' })
  })
  it('falls back to defaults for missing roles', () => {
    const t = fromSkin({})
    expect(t.color.primary).toBe(DARK_THEME.color.primary); expect(t.brand.name).toBe('XERXES')
  })
  it('keeps custom mark and hero skin payloads intact', () => {
    const t = fromSkin({}, {}, '[#ffffff]mark[/]', '[#ffffff]hero[/]')
    expect(t.bannerLogo).toBe('[#ffffff]mark[/]'); expect(t.bannerHero).toBe('[#ffffff]hero[/]')
  })
})
