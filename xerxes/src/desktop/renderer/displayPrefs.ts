// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Per-machine display preferences (UI scale, terminal font, session density) synced via localStorage. */

export const UI_SCALES = [90, 100, 110, 125, 150, 175] as const
export type SessionDensity = 'compact' | 'comfortable' | 'detailed'
export const SESSION_DENSITIES: readonly SessionDensity[] = ['compact', 'comfortable', 'detailed']
export const DEFAULT_UI_SCALE = 90

const SCALE_KEY = 'xerxes.desktop.ui-scale.v1'
const TERMINAL_FONT_KEY = 'xerxes.desktop.terminal-font.v1'
const DENSITY_KEY = 'xerxes.desktop.session-density.v1'

const read = (k: string): string | null => { try { return localStorage.getItem(k) } catch { return null } }
const write = (k: string, v: string | null): void => { try { if (v === null) localStorage.removeItem(k); else localStorage.setItem(k, v) } catch { /* ignore */ } }

export function loadUiScale(): number {
  const v = Number(read(SCALE_KEY))
  return (UI_SCALES as readonly number[]).includes(v) ? v : DEFAULT_UI_SCALE
}

export function applyUiScale(percent: number, save = true): void {
  if (!(UI_SCALES as readonly number[]).includes(percent)) throw new Error(`Unsupported UI scale ${percent}%`)
  window.xerxes?.setZoomFactor?.(percent / 100)
  document.documentElement.style.setProperty('--ui-zoom', String(percent / 100))
  if (save) write(SCALE_KEY, String(percent))
}

export function parseTerminalFont(value: string): string | undefined {
  const t = value.trim()
  if (!t) return undefined
  if (t.length > 200 || /[;{}<>\\\n\r]/.test(t)) throw new Error('Use font names separated by commas, e.g. MesloLGS NF, monospace')
  return t
}

export function loadTerminalFont(): string | undefined {
  try { return parseTerminalFont(read(TERMINAL_FONT_KEY) ?? '') } catch { return undefined }
}

export function applyTerminalFont(font: string | undefined, save = true): void {
  const root = document.documentElement
  if (font) root.style.setProperty('--x-terminal-font', font)
  else root.style.removeProperty('--x-terminal-font')
  root.setAttribute('data-terminal-font', font ? `${font.length}:${font.slice(0, 24)}` : 'default')
  if (save) write(TERMINAL_FONT_KEY, font ?? null)
}

const validDensity = (v: string | null): SessionDensity => (SESSION_DENSITIES.includes(v as SessionDensity) ? v as SessionDensity : 'comfortable')
export const loadSessionDensity = (): SessionDensity => validDensity(read(DENSITY_KEY))

export function applySessionDensity(density: SessionDensity, save = true): void {
  document.documentElement.setAttribute('data-session-density', density)
  if (save) write(DENSITY_KEY, density)
}

export function subscribeSessionDensity(listener: () => void): () => void {
  if (typeof MutationObserver === 'undefined' || typeof document === 'undefined') return () => {}
  const obs = new MutationObserver(listener)
  obs.observe(document.documentElement, { attributes: true, attributeFilter: ['data-session-density'] })
  return () => obs.disconnect()
}

export const currentSessionDensity = (): SessionDensity =>
  (typeof document === 'undefined' ? 'comfortable' : validDensity(document.documentElement.getAttribute('data-session-density')))

export function restoreDisplayPrefs(): void {
  applyUiScale(loadUiScale(), false)
  applyTerminalFont(loadTerminalFont(), false)
  applySessionDensity(loadSessionDensity(), false)
  window.addEventListener('storage', e => {
    if (e.key === SCALE_KEY) applyUiScale(loadUiScale(), false)
    else if (e.key === TERMINAL_FONT_KEY) applyTerminalFont(loadTerminalFont(), false)
    else if (e.key === DENSITY_KEY) applySessionDensity(loadSessionDensity(), false)
  })
}
