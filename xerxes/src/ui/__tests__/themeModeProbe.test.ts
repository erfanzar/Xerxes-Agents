// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import {
  currentBaseTheme, currentLightMode, DARK_THEME, explicitLightMode, fromSkin, LIGHT_THEME,
  resetTerminalThemeMode, subscribeTerminalThemeMode, type TerminalThemeMode, type TerminalThemeModeSource, type Theme
} from '../theme.js'

function fakeRenderer({ probed = null, pending = null }: { pending?: null | TerminalThemeMode; probed?: null | TerminalThemeMode } = {}) {
  let themeMode = probed, listeners: ((mode: TerminalThemeMode) => void)[] = []
  const source: TerminalThemeModeSource & { emit: (mode: TerminalThemeMode) => void; readonly listenerCount: number } = {
    get themeMode() { return themeMode }, get listenerCount() { return listeners.length },
    on(_e, fn) { listeners.push(fn) }, off(_e, fn) { listeners = listeners.filter(x => x !== fn) },
    waitForThemeMode: () => Promise.resolve(pending),
    emit(mode) { themeMode = mode; for (const fn of [...listeners]) fn(mode) }
  }
  return source
}

const darkEnv = {} as NodeJS.ProcessEnv
beforeEach(() => resetTerminalThemeMode(darkEnv))
afterEach(() => resetTerminalThemeMode(darkEnv))

describe('explicitLightMode', () => {
  it('reports only deliberate overrides', () => {
    expect([
      explicitLightMode({ XERXES_TUI_THEME: 'light' } as NodeJS.ProcessEnv),
      explicitLightMode({ XERXES_TUI_LIGHT: 'off' } as NodeJS.ProcessEnv),
      explicitLightMode({ XERXES_TUI_BACKGROUND: '#ffffff' } as NodeJS.ProcessEnv),
      explicitLightMode({ COLORFGBG: '0;15' } as NodeJS.ProcessEnv),
      explicitLightMode(darkEnv)
    ]).toEqual([true, false, true, null, null])
  })
})

describe('subscribeTerminalThemeMode', () => {
  it('adopts the already probed answer', () => {
    const applied: Theme[] = []
    subscribeTerminalThemeMode(fakeRenderer({ probed: 'light' }), t => applied.push(t), { env: darkEnv })
    expect(applied).toHaveLength(1); expect(currentLightMode()).toBe(true)
    expect(currentBaseTheme().color.text).toBe(LIGHT_THEME.color.text)
  })
  it('adopts a probe that is still in flight', async () => {
    const applied: Theme[] = []
    subscribeTerminalThemeMode(fakeRenderer({ pending: 'light' }), t => applied.push(t), { env: darkEnv })
    expect(applied).toHaveLength(0)
    await Promise.resolve(); await Promise.resolve()
    expect(applied).toHaveLength(1); expect(currentLightMode()).toBe(true)
  })
  it('follows a mid-session switch and back again', () => {
    const renderer = fakeRenderer(), applied: Theme[] = []
    subscribeTerminalThemeMode(renderer, t => applied.push(t), { env: darkEnv })
    renderer.emit('light'); renderer.emit('light'); renderer.emit('dark')
    expect(applied.map(t => t.color.text)).toEqual([LIGHT_THEME.color.text, DARK_THEME.color.text])
  })
  it('never overrules a pinned palette', () => {
    const renderer = fakeRenderer({ probed: 'light' }), applied: Theme[] = []
    const stop = subscribeTerminalThemeMode(renderer, t => applied.push(t), { env: { XERXES_TUI_THEME: 'dark' } as NodeJS.ProcessEnv })
    renderer.emit('light'); stop()
    expect(applied).toHaveLength(0); expect(currentLightMode()).toBe(false); expect(renderer.listenerCount).toBe(0)
  })
  it('stops following after unsubscribe', () => {
    const renderer = fakeRenderer(), applied: Theme[] = []
    subscribeTerminalThemeMode(renderer, t => applied.push(t), { env: darkEnv })()
    renderer.emit('light')
    expect(applied).toHaveLength(0); expect(renderer.listenerCount).toBe(0)
  })
  it('merges daemon skins over the live palette, not the boot seed', () => {
    const renderer = fakeRenderer()
    subscribeTerminalThemeMode(renderer, () => void 0, { env: darkEnv })
    renderer.emit('light')
    expect(fromSkin({ accent: '#006f94' }).color.text).toBe(LIGHT_THEME.color.text)
  })
})
