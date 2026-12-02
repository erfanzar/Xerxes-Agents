// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Shared validation and wire contract for VS Code extension appearance
 * settings. Pure TypeScript with zero DOM or VS Code imports so the extension
 * host, bridge, and renderer all enforce the exact same allow-lists.
 */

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
  'xerxes',
  'paseo',
  'zinc',
  'obsidian',
  'rose',
  'grove',
  'ocean',
  'copper',
  'iris',
  'claude',
  'nous',
  'github',
  'catppuccin',
  'everforest',
  'solarized',
  'nous-alt',
  'midnight',
  'ember',
  'mono',
  'slate',
  'cyberpunk',
  'toxic-forest',
  'electric-night',
  'afterglow',
  'mahogany',
] as const
export type VscodePaletteName = typeof VSCODE_PALETTE_NAMES[number]

const LEGACY_PALETTE_ALIASES: Readonly<Record<string, VscodePaletteName>> = {
  't3-code': 'obsidian',
  't3-chat': 'rose',
  't3-ember': 'copper',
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
  style: 'vibes',
  theme: 'system',
  font: '12',
  sidebarLayout: 'inbox',
  uiScale: 100,
  sessionDensity: 'comfortable',
  terminalFont: '',
  palette: 'obsidian',
}

export function normalizeVscodeStyle(value: unknown): VscodeStyleChoice | undefined {
  if (value === 'vibes' || value === 'neo') return value
  if (value === 'classic' || value === 'shading') return 'vibes'
  return undefined
}

export function normalizeVscodeTheme(value: unknown): VscodeThemeChoice | undefined {
  return value === 'system' || value === 'dark' || value === 'light' ? value : undefined
}

export function normalizeVscodeFontSize(value: unknown): VscodeFontSize | undefined {
  const str = typeof value === 'number' && Number.isFinite(value) ? String(value) : value
  return VSCODE_FONT_SIZES.find(size => size === str)
}

export function normalizeVscodeSidebarLayout(value: unknown): VscodeSidebarLayout | undefined {
  return value === 'folders' || value === 'inbox' ? value : undefined
}

export function normalizeVscodeUiScale(value: unknown): VscodeUiScale | undefined {
  const num = typeof value === 'string' && value.trim() ? Number(value) : value
  return VSCODE_UI_SCALES.find(scale => scale === num)
}

export function normalizeVscodeSessionDensity(value: unknown): VscodeSessionDensity | undefined {
  return value === 'compact' || value === 'comfortable' || value === 'detailed' ? value : undefined
}

export function normalizeVscodeTerminalFont(value: unknown): string | undefined {
  if (value === undefined || value === null) return undefined
  if (typeof value !== 'string') return undefined
  const trimmed = value.trim()
  if (!trimmed) return ''
  if (trimmed.length > 200 || /[;{}<>\\\n\r]/.test(trimmed)) return undefined
  return trimmed
}

export function normalizeVscodePalette(value: unknown): VscodePaletteName | undefined {
  if (typeof value !== 'string') return undefined
  const trimmed = value.trim().toLowerCase()
  if (!trimmed || trimmed === 'xerxes') return 'xerxes'
  const resolved = LEGACY_PALETTE_ALIASES[trimmed] ?? trimmed
  return VSCODE_PALETTE_NAMES.find(name => name === resolved)
}

export function normalizeVscodeAppearance(value: unknown): VscodeAppearance {
  const raw = value && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {}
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

/**
 * Strictly validates a partial appearance update crossing the webview bridge.
 * Rejects unknown keys or invalid field values rather than silently coercing.
 */
export function validateVscodeAppearancePatch(value: unknown): VscodeAppearancePatch {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw new TypeError('invalid appearance patch')
  }
  const raw = value as Record<string, unknown>
  const patch: {
    style?: VscodeStyleChoice
    theme?: VscodeThemeChoice
    font?: VscodeFontSize
    sidebarLayout?: VscodeSidebarLayout
    uiScale?: VscodeUiScale
    sessionDensity?: VscodeSessionDensity
    terminalFont?: string
    palette?: VscodePaletteName
  } = {}
  for (const [key, entry] of Object.entries(raw)) {
    if (entry === undefined) continue
    switch (key) {
      case 'style': {
        const style = normalizeVscodeStyle(entry)
        if (!style) throw new TypeError('invalid style')
        patch.style = style
        break
      }
      case 'theme': {
        const theme = normalizeVscodeTheme(entry)
        if (!theme) throw new TypeError('invalid theme')
        patch.theme = theme
        break
      }
      case 'font': {
        const font = normalizeVscodeFontSize(entry)
        if (!font) throw new TypeError('invalid font size')
        patch.font = font
        break
      }
      case 'sidebarLayout': {
        const sidebarLayout = normalizeVscodeSidebarLayout(entry)
        if (!sidebarLayout) throw new TypeError('invalid sidebar layout')
        patch.sidebarLayout = sidebarLayout
        break
      }
      case 'uiScale': {
        const uiScale = normalizeVscodeUiScale(entry)
        if (uiScale === undefined) throw new TypeError('invalid UI scale')
        patch.uiScale = uiScale
        break
      }
      case 'sessionDensity': {
        const sessionDensity = normalizeVscodeSessionDensity(entry)
        if (!sessionDensity) throw new TypeError('invalid session density')
        patch.sessionDensity = sessionDensity
        break
      }
      case 'terminalFont': {
        const terminalFont = normalizeVscodeTerminalFont(entry)
        if (terminalFont === undefined) throw new TypeError('invalid terminal font')
        patch.terminalFont = terminalFont
        break
      }
      case 'palette': {
        const palette = normalizeVscodePalette(entry)
        if (!palette) throw new TypeError('invalid colour theme')
        patch.palette = palette
        break
      }
      default:
        throw new TypeError(`unknown appearance setting: ${key}`)
    }
  }
  return patch
}
