// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { APPEARANCE_KEY, applyAppearance, applyStyle, loadAppearance, saveAppearance, type StyleChoice } from './appearance.js'
import { applyBackdrop, BACKDROP_KEY, loadBackdrop } from './backdrop.js'
import { PALETTE_KEY } from './palettes.js'

export function chooseStyle(style: StyleChoice, root: HTMLElement = document.documentElement): void {
  if (root.getAttribute('data-host') === 'vscode') {
    if (typeof window !== 'undefined' && window.xerxes?.setStyle) void window.xerxes.setStyle(style)
    return
  }
  saveAppearance({ style })
  applyStyle(style, root)
  applyBackdrop(loadBackdrop(), root)
}

export const SHARED_APPEARANCE_KEYS: ReadonlySet<string> = new Set([APPEARANCE_KEY, BACKDROP_KEY, PALETTE_KEY])

export function applyStoredAppearance(): void {
  applyAppearance(loadAppearance())
  applyBackdrop(loadBackdrop())
}

type StorageTarget = { addEventListener(type: 'storage', listener: (event: StorageEvent) => void): void; removeEventListener(type: 'storage', listener: (event: StorageEvent) => void): void }

export function followAppearanceChanges(target: StorageTarget = window, apply: () => void = applyStoredAppearance): () => void {
  const listener = (e: StorageEvent): void => { if (e.key === null || SHARED_APPEARANCE_KEYS.has(e.key)) apply() }
  target.addEventListener('storage', listener)
  return () => target.removeEventListener('storage', listener)
}
