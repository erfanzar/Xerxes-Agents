// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const APPEARANCE_KEY = 'xerxes.desktop.appearance.v1'
export const FONT_SIZES = ['11', '12', '13', '15', '17'] as const
export type FontSize = typeof FONT_SIZES[number]
export type ThemeChoice = 'system' | 'dark' | 'light'
export const STYLES = ['vibes', 'neo'] as const
export type StyleChoice = typeof STYLES[number]
export const STYLE_LABELS: Record<StyleChoice, string> = { vibes: 'Vibes', neo: 'Neo' }
export const DEFAULT_STYLE: StyleChoice = 'vibes'
export const RETIRED_STYLES = ['classic', 'shading'] as const
export const DEFAULT_THEME: ThemeChoice = 'dark'
export interface Appearance { readonly theme: ThemeChoice; readonly font: FontSize; readonly style: StyleChoice }
export const FONT_LABELS: Record<FontSize, string> = { '11': 'XS', '12': 'S', '13': 'M', '15': 'L', '17': 'XL' }
export const DEFAULT_FONT_SIZE: FontSize = '13'

export const isStyleChoice = (v: unknown): v is StyleChoice => STYLES.some(s => s === v)
export const styleFromSaved = (v: unknown): StyleChoice | undefined =>
  (isStyleChoice(v) ? v : RETIRED_STYLES.some(s => s === v) ? 'vibes' : undefined)

export function parseAppearance(value: unknown): Appearance {
  const rec = value && typeof value === 'object' ? value as Record<string, unknown> : {}
  return {
    theme: rec.theme === 'system' || rec.theme === 'light' ? rec.theme : DEFAULT_THEME,
    font: FONT_SIZES.find(s => s === rec.font) ?? DEFAULT_FONT_SIZE,
    style: styleFromSaved(rec.style) ?? DEFAULT_STYLE,
  }
}

export function loadAppearance(): Appearance {
  try { return parseAppearance(JSON.parse(localStorage.getItem(APPEARANCE_KEY) || '{}')) }
  catch { return parseAppearance(undefined) }
}

export function saveAppearance(change: Partial<Appearance>): void {
  try { localStorage.setItem(APPEARANCE_KEY, JSON.stringify({ ...loadAppearance(), ...change })) } catch { /* ignore */ }
}

export function applyStyle(style: StyleChoice | null, root: Pick<HTMLElement, 'setAttribute' | 'removeAttribute'> = document.documentElement): void {
  if (style === null) root.removeAttribute('data-style')
  else root.setAttribute('data-style', style)
}

export function applyAppearance(value: Appearance, root: Pick<HTMLElement, 'setAttribute' | 'removeAttribute'> = document.documentElement): void {
  applyStyle(value.style, root)
  root.setAttribute('data-font', value.font)
  if (value.theme === 'system') root.removeAttribute('data-user-theme')
  else { root.setAttribute('data-user-theme', value.theme); root.setAttribute('data-theme', value.theme) }
}

export function restoreAppearance(): void {
  try { applyAppearance(loadAppearance()) } catch { /* ignore */ }
}

export function withAppearanceTransition(run: () => void): void {
  const doc = typeof document === 'undefined' ? undefined : (document as Document & { startViewTransition?: (cb: () => void) => unknown })
  const reduced = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches === true
  if (!doc || typeof doc.startViewTransition !== 'function' || reduced) { run(); return }
  doc.startViewTransition(run)
}
