// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { $appearance, DEFAULT_APPEARANCE, loadAppearance, saveAppearance } from '../app/appearance.js'
import { $uiTheme, getUiState, patchUiState, resetUiState } from '../app/uiStore.js'
import { DARK_THEME, LIGHT_THEME, themeForAppearance, themeForMode } from '../theme.js'
import { tuiSlashCompletions } from '../hooks/useCompletion.js'

describe('local TUI appearance', () => {
  afterEach(() => { $appearance.set(DEFAULT_APPEARANCE); resetUiState() })
  it('defaults to transparent so the canvas blends into the host terminal out of the box', () => {
    expect(DEFAULT_APPEARANCE).toBe('transparent')
    expect($appearance.get()).toBe('transparent')
    expect($uiTheme.get().color.statusBg).toBe('transparent')
    expect($uiTheme.get().ds.screen).toBe('transparent')
    expect($uiTheme.get().ds.chrome).toBe('transparent')
  })
  it('uses the terminal canvas without losing readable foregrounds, user band, popups or selections', () => {
    for (const base of [DARK_THEME, LIGHT_THEME]) for (const mode of ['code', 'plan', 'objective', 'researcher']) {
      const chrome = themeForMode(base, mode)
      const transparent = themeForAppearance(chrome, 'transparent')
      expect(transparent.color.statusBg).toBe('transparent')
      expect(transparent.ds.screen).toBe('transparent')
      expect(transparent.ds.chrome).toBe('transparent')
      expect(transparent.color.text).toBe(chrome.color.text)
      expect(transparent.color.completionBg).toBe(chrome.color.completionBg)
      // Floating panels (Agent View, settings) and user prompt band stay filled for contrast.
      expect(transparent.color.overlayBg).toBe(chrome.color.overlayBg)
      expect(chrome.color.overlayBg).not.toBe(chrome.color.statusBg)
      expect(transparent.color.overlayBg).not.toBe('transparent')
      expect(transparent.color.userBandBg).toBe(chrome.color.userBandBg)
      expect(transparent.color.userBandBg).not.toBe('transparent')
      expect(transparent.color.selectionBg).toBe(chrome.color.selectionBg)
      expect(transparent.color.diffAddedBg).toBe(chrome.color.diffAddedBg)
      expect(themeForAppearance(chrome, 'chrome')).toBe(chrome)
    }
  })
  it('switches live without changing session, working status or base skin; restores Transparent and Chrome exactly', () => {
    patchUiState({ sid: 'running-session', busy: true, theme: LIGHT_THEME })
    const state = getUiState()
    const transparent = $uiTheme.get()
    expect(transparent.color.statusBg).toBe('transparent')
    $appearance.set('chrome')
    const chrome = $uiTheme.get()
    expect(chrome.color.statusBg).toBe(LIGHT_THEME.color.statusBg)
    expect(getUiState()).toBe(state)
    patchUiState({ theme: DARK_THEME })
    expect($uiTheme.get().color.statusBg).toBe(DARK_THEME.color.statusBg)
    $appearance.set('transparent')
    expect($uiTheme.get().color.statusBg).toBe('transparent')
    patchUiState({ theme: LIGHT_THEME })
    expect($uiTheme.get()).toEqual(transparent)
  })
  it('persists both choices, defaults missing/corrupt files to transparent, and leaves appearance unchanged on write failure', async () => {
    const home = await mkdtemp(join(tmpdir(), 'xr-appearance-'))
    try {
      const path = join(home, 'nested', 'appearance.json')
      expect(await loadAppearance(path)).toBe('transparent')
      await saveAppearance('chrome', path)
      expect(await loadAppearance(path)).toBe('chrome')
      await expect(saveAppearance('transparent', join(path, 'impossible'))).rejects.toThrow()
      expect($appearance.get()).toBe('chrome')
      expect(await loadAppearance(path)).toBe('chrome')
      await saveAppearance('transparent', path)
      expect(await loadAppearance(path)).toBe('transparent')
      await Bun.write(path, '{broken')
      expect(await loadAppearance(path)).toBe('transparent')
    } finally { await rm(home, { recursive: true, force: true }) }
  })
  it('is discoverable even when the remote daemon catalog is unavailable', () => {
    expect(JSON.stringify(tuiSlashCompletions('/appe', null))).toContain('/appearance')
  })
})
