// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Shared validation and wire contract for VS Code extension appearance settings. */

export const SET_APPEARANCE_CHANNEL = 'host:set-appearance'
export const APPEARANCE_PUSH_CHANNEL = 'desktop:appearance'

export const VSCODE_STYLES = ['vibes', 'neo'] as const
export type VscodeStyleChoice = typeof VSCODE_STYLES[number]
export const VSCODE_THEMES = ['system', 'dark', 'light'] as const
export type VscodeThemeChoice = typeof VSCODE_THEMES[number]
export const VSCODE_FONT_SIZES = ['11', '12', '13', '15', '17'] as const
export type VscodeFontSize = typeof VSCODE_FONT_SIZES[number]
export const VSCODE_SIDEBAR_LAYOUTS = ['folders', 'inbox'] as const
export type VscodeSidebarLayout = typeof VSCODE_SIDEBAR_LAYOUTS[number]
export const VSCODE_UI_SCALES = [90, 100, 110, 125, 150, 175] as const
export type VscodeUiScale = typeof VSCODE_UI_SCALES[number]
export const VSCODE_SESSION_DENSITIES = ['compact', 'comfortable', 'detailed'] as const
export type VscodeSessionDensity = typeof VSCODE_SESSION_DENSITIES[number]
export const VSCODE_PALETTE_NAMES = [
  'xerxes', 'obsidian', 'bottle', 'paseo', 'zinc', 'rose', 'grove', 'ocean', 'copper', 'iris', 'claude',
  'nous', 'github', 'catppuccin', 'everforest', 'solarized', 'nous-alt', 'midnight', 'ember',
  'mono', 'slate', 'cyberpunk', 'toxic-forest', 'electric-night', 'afterglow', 'mahogany',
] as const
export type VscodePaletteName = typeof VSCODE_PALETTE_NAMES[number]

const LEGACY_PALETTE_ALIASES: Readonly<Record<string, VscodePaletteName>> = {
  't3-code': 'xerxes', 't3-chat': 'rose', 't3-ember': 'copper',
}

export interface VscodeAppearance {
  readonly style: VscodeStyleChoice
  readonly theme: VscodeThemeChoice
  readonly font: VscodeFontSize
  readonly sidebarLayout: VscodeSidebarLayout
  readonly uiScale: VscodeUiScale
  readonly sessionDensity: VscodeSessionDensity
  readonly terminalFont: string
  readonly palette: VscodePaletteName
}

export interface VscodeAppearancePatch {
  readonly style?: VscodeStyleChoice
  readonly theme?: VscodeThemeChoice
  readonly font?: VscodeFontSize
  readonly sidebarLayout?: VscodeSidebarLayout
  readonly uiScale?: VscodeUiScale
  readonly sessionDensity?: VscodeSessionDensity
  readonly terminalFont?: string
  readonly palette?: VscodePaletteName
}

export const VSCODE_APPEARANCE_DEFAULTS: VscodeAppearance = {
  style: 'vibes', theme: 'system', font: '12', sidebarLayout: 'inbox',
  uiScale: 100, sessionDensity: 'comfortable', terminalFont: '', palette: 'xerxes',
}

export const normalizeVscodeStyle = (v: unknown): VscodeStyleChoice | undefined =>
  v === 'vibes' || v === 'neo' ? v : (v === 'classic' || v === 'shading' ? 'vibes' : undefined)

export const normalizeVscodeTheme = (v: unknown): VscodeThemeChoice | undefined =>
  v === 'system' || v === 'dark' || v === 'light' ? v : undefined

export const normalizeVscodeFontSize = (v: unknown): VscodeFontSize | undefined =>
  VSCODE_FONT_SIZES.find(s => s === (typeof v === 'number' && Number.isFinite(v) ? String(v) : v))

export const normalizeVscodeSidebarLayout = (v: unknown): VscodeSidebarLayout | undefined =>
  v === 'folders' || v === 'inbox' ? v : undefined

export const normalizeVscodeUiScale = (v: unknown): VscodeUiScale | undefined =>
  VSCODE_UI_SCALES.find(s => s === (typeof v === 'string' && v.trim() ? Number(v) : v))

export const normalizeVscodeSessionDensity = (v: unknown): VscodeSessionDensity | undefined =>
  v === 'compact' || v === 'comfortable' || v === 'detailed' ? v : undefined

export function normalizeVscodeTerminalFont(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined
  const trimmed = value.trim()
  return !trimmed ? '' : (trimmed.length > 200 || /[;{}<>\\\n\r]/.test(trimmed) ? undefined : trimmed)
}

export function normalizeVscodePalette(value: unknown): VscodePaletteName | undefined {
  if (typeof value !== 'string') return undefined
  const trimmed = value.trim().toLowerCase()
  if (!trimmed || trimmed === 'xerxes') return 'xerxes'
  const resolved = LEGACY_PALETTE_ALIASES[trimmed] ?? trimmed
  return VSCODE_PALETTE_NAMES.find(n => n === resolved)
}

export function normalizeVscodeAppearance(value: unknown): VscodeAppearance {
  const raw = value && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, unknown>) : {}
  return {
    style: normalizeVscodeStyle(raw.style) ?? VSCODE_APPEARANCE_DEFAULTS.style,
    theme: normalizeVscodeTheme(raw.theme) ?? VSCODE_APPEARANCE_DEFAULTS.theme,
    font: normalizeVscodeFontSize(raw.font) ?? VSCODE_APPEARANCE_DEFAULTS.font,
    sidebarLayout: normalizeVscodeSidebarLayout(raw.sidebarLayout) ?? VSCODE_APPEARANCE_DEFAULTS.sidebarLayout,
    uiScale: normalizeVscodeUiScale(raw.uiScale) ?? VSCODE_APPEARANCE_DEFAULTS.uiScale,
    sessionDensity: normalizeVscodeSessionDensity(raw.sessionDensity) ?? VSCODE_APPEARANCE_DEFAULTS.sessionDensity,
    terminalFont: normalizeVscodeTerminalFont(raw.terminalFont) ?? VSCODE_APPEARANCE_DEFAULTS.terminalFont,
    palette: normalizeVscodePalette(raw.palette) ?? VSCODE_APPEARANCE_DEFAULTS.palette,
  }
}

const PATCH_VALIDATORS: Readonly<Record<keyof VscodeAppearance, readonly [(v: unknown) => unknown, string]>> = {
  style: [normalizeVscodeStyle, 'invalid style'],
  theme: [normalizeVscodeTheme, 'invalid theme'],
  font: [normalizeVscodeFontSize, 'invalid font size'],
  sidebarLayout: [normalizeVscodeSidebarLayout, 'invalid sidebar layout'],
  uiScale: [normalizeVscodeUiScale, 'invalid UI scale'],
  sessionDensity: [normalizeVscodeSessionDensity, 'invalid session density'],
  terminalFont: [normalizeVscodeTerminalFont, 'invalid terminal font'],
  palette: [normalizeVscodePalette, 'invalid colour theme'],
}

/** Strictly validates a partial appearance update crossing the webview bridge. */
export function validateVscodeAppearancePatch(value: unknown): VscodeAppearancePatch {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new TypeError('invalid appearance patch')
  const patch: Record<string, unknown> = {}
  for (const [key, entry] of Object.entries(value as Record<string, unknown>)) {
    if (entry === undefined) continue
    const rule = Object.prototype.hasOwnProperty.call(PATCH_VALIDATORS, key) ? PATCH_VALIDATORS[key as keyof VscodeAppearance] : undefined
    if (!rule) throw new TypeError(`unknown appearance setting: ${key}`)
    const normalized = rule[0](entry)
    if (normalized === undefined) throw new TypeError(rule[1])
    patch[key] = normalized
  }
  return patch as VscodeAppearancePatch
}
