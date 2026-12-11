// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Entry for the VS Code chat view. Light/dark and colour tokens follow the
 * VS Code theme by default (vscode.css loads last with host precedence),
 * while Xerxes Appearance preferences (Style, Theme, Interface text size,
 * Sidebar layout, UI scale, Session list density, Terminal font, and Colour
 * theme) persist in VS Code user settings and apply live across open views.
 * High-contrast themes always keep VS Code's own contrast colours.
 */

import { createRoot } from 'react-dom/client'

import { applyStyle, styleFromSaved } from '../../desktop/renderer/appearance.js'
import { applyBackdrop } from '../../desktop/renderer/backdrop.js'
import { applySessionDensity, applyTerminalFont, applyUiScale } from '../../desktop/renderer/displayPrefs.js'
import { ErrorBoundary } from '../../desktop/renderer/ErrorBoundary.js'
import { installPerfPauseListeners } from '../../desktop/renderer/pageVisibility.js'
import { BUILT_IN_PALETTE_NAME, PALETTES } from '../../desktop/renderer/palettes.js'
import { setSidebarViewMode } from '../../desktop/renderer/threadInbox.js'
import {
  normalizeVscodeAppearance,
  type VscodeAppearance,
} from '../../desktop/vscodeAppearanceShared.js'
import { VscodeApp } from './VscodeApp.js'

const root = document.documentElement

function readStampedAppearance(): VscodeAppearance {
  return normalizeVscodeAppearance({
    style: root.getAttribute('data-style-choice'),
    theme: root.getAttribute('data-theme-choice'),
    font: root.getAttribute('data-font'),
    sidebarLayout: root.getAttribute('data-sidebar-layout'),
    uiScale: root.getAttribute('data-ui-scale'),
    sessionDensity: root.getAttribute('data-session-density'),
    terminalFont: root.getAttribute('data-terminal-font-choice') ?? '',
    palette: root.getAttribute('data-palette-choice'),
  })
}

let currentAppearance: VscodeAppearance = readStampedAppearance()

/** Apply VS Code appearance preferences while letting High Contrast themes keep VS Code's own colours. */
const applyVscodeAppearance = (next: VscodeAppearance): void => {
  currentAppearance = next
  const classes = document.body.classList
  const hostLight = classes.contains('vscode-light') || classes.contains('vscode-high-contrast-light')
  const highContrast = classes.contains('vscode-high-contrast') || classes.contains('vscode-high-contrast-light')

  root.toggleAttribute('data-high-contrast', highContrast)
  root.setAttribute('data-style-choice', next.style)
  root.setAttribute('data-theme-choice', next.theme)
  root.setAttribute('data-font', next.font)
  root.setAttribute('data-sidebar-layout', next.sidebarLayout)
  root.setAttribute('data-ui-scale', String(next.uiScale))
  root.setAttribute('data-palette-choice', next.palette)
  if (next.terminalFont) root.setAttribute('data-terminal-font-choice', next.terminalFont)
  else root.removeAttribute('data-terminal-font-choice')

  // High contrast stamps no style or palette: VS Code's own contrast colours win.
  applyStyle(highContrast ? null : next.style, root)

  if (highContrast || next.theme === 'system') {
    root.removeAttribute('data-user-theme')
    root.setAttribute('data-theme', hostLight ? 'light' : 'dark')
  } else {
    root.setAttribute('data-user-theme', next.theme)
    root.setAttribute('data-theme', next.theme)
  }

  const palette = highContrast || next.palette === BUILT_IN_PALETTE_NAME
    ? undefined
    : PALETTES.find(entry => entry.name === next.palette)
  applyBackdrop({ kind: 'none' }, root, palette)

  applyUiScale(next.uiScale, false)
  applySessionDensity(next.sessionDensity, false)
  applyTerminalFont(next.terminalFont || undefined, false)
  setSidebarViewMode(next.sidebarLayout)
}

applyVscodeAppearance(currentAppearance)

// Follow live VS Code theme / High Contrast switches on document.body.
new MutationObserver(() => applyVscodeAppearance(currentAppearance)).observe(document.body, {
  attributes: true,
  attributeFilter: ['class'],
})

window.xerxes?.onStyle?.(value => {
  const style = styleFromSaved(value)
  if (!style) return
  applyVscodeAppearance({ ...currentAppearance, style })
})

window.xerxes?.onAppearance?.(next => {
  applyVscodeAppearance(next)
})

// Visibility-only perf pause in VS Code (pageVisibility skips focus/blur pause
// when data-host="vscode" so spinners and clocks stay live while editing code,
// pausing cleanly when the sidebar is hidden and resuming immediately on reveal).
installPerfPauseListeners(window, document)

const container = document.getElementById('root')
if (container) {
  try {
    createRoot(container).render(<ErrorBoundary><VscodeApp /></ErrorBoundary>)
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    const fallback = document.createElement('div')
    fallback.className = 'render-error'
    fallback.setAttribute('role', 'alert')
    fallback.textContent = `Xerxes failed to start: ${message}`
    container.replaceChildren(fallback)
  }
}
