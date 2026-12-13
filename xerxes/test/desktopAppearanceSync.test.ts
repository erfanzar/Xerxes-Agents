// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { APPEARANCE_KEY, applyAppearance, applyStyle, loadAppearance, saveAppearance } from '../src/desktop/renderer/appearance.js'
import { SHARED_APPEARANCE_KEYS, followAppearanceChanges } from '../src/desktop/renderer/appearanceSync.js'
import { BACKDROP_KEY } from '../src/desktop/renderer/backdrop.js'
import { PALETTE_KEY } from '../src/desktop/renderer/palettes.js'

function withStorage<T>(run: (store: Map<string, string>) => T): T {
  const store = new Map<string, string>(), orig = globalThis.localStorage
  globalThis.localStorage = { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => { store.set(k, v) }, removeItem: (k: string) => { store.delete(k) } } as unknown as Storage
  try { return run(store) } finally { globalThis.localStorage = orig }
}

test('changing the text size in one view never puts back the theme another view chose', () => withStorage(() => {
  saveAppearance({ theme: 'light' }); saveAppearance({ font: '15' })
  expect(loadAppearance()).toEqual({ theme: 'light', font: '15', style: 'vibes' })
  saveAppearance({ theme: 'system' }); expect(loadAppearance()).toEqual({ theme: 'system', font: '15', style: 'vibes' })
  saveAppearance({ style: 'neo' }); expect(loadAppearance()).toEqual({ theme: 'system', font: '15', style: 'neo' })
}))

test('Vibes is the default, and a saved Classic or Shading opens as Vibes without changing theme or font', () => withStorage(s => {
  expect(loadAppearance().style).toBe('vibes')
  for (const style of ['classic', 'shading']) { s.set(APPEARANCE_KEY, JSON.stringify({ theme: 'light', font: '15', style })); expect(loadAppearance()).toEqual({ theme: 'light', font: '15', style: 'vibes' }) }
  s.set(APPEARANCE_KEY, JSON.stringify({ theme: 'light', font: '15', style: 'neo' }))
  expect(loadAppearance()).toEqual({ theme: 'light', font: '15', style: 'neo' })
  saveAppearance({ font: '17' }); expect(loadAppearance()).toEqual({ theme: 'light', font: '17', style: 'neo' })
}))

test('applying a stored choice sets the page attributes, and system hands the theme back', () => {
  const attrs = new Map<string, string>()
  const root = { setAttribute: (k: string, v: string) => { attrs.set(k, v) }, removeAttribute: (k: string) => { attrs.delete(k) } }
  applyAppearance({ theme: 'dark', font: '13', style: 'vibes' }, root)
  expect(Object.fromEntries(attrs)).toEqual({ 'data-style': 'vibes', 'data-font': '13', 'data-user-theme': 'dark', 'data-theme': 'dark' })
  applyAppearance({ theme: 'dark', font: '13', style: 'neo' }, root); expect(attrs.get('data-style')).toBe('neo')
  applyStyle(null, root); expect(attrs.has('data-style')).toBe(false)
  applyAppearance({ theme: 'system', font: '11', style: 'vibes' }, root)
  expect(attrs.get('data-style')).toBe('vibes'); expect(attrs.has('data-user-theme')).toBe(false); expect(attrs.get('data-font')).toBe('11')
})

test('an open view re-applies the look when any other view changes theme, background or palette', () => {
  const listeners = new Set<(e: StorageEvent) => void>()
  let applied = 0
  const stop = followAppearanceChanges({ addEventListener: (_, l) => { listeners.add(l) }, removeEventListener: (_, l) => { listeners.delete(l) } }, () => { applied++ })
  const fire = (key: string | null) => { for (const l of listeners) l({ key } as StorageEvent) }
  expect([...SHARED_APPEARANCE_KEYS].sort()).toEqual([APPEARANCE_KEY, BACKDROP_KEY, PALETTE_KEY].sort())
  for (const key of [APPEARANCE_KEY, BACKDROP_KEY, PALETTE_KEY]) fire(key)
  expect(applied).toBe(3)
  fire('xerxes.desktop.session.something-else'); expect(applied).toBe(3)
  fire(null); expect(applied).toBe(4)
  stop(); fire(APPEARANCE_KEY); expect(applied).toBe(4)
})
