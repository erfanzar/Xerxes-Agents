// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createRoot } from 'react-dom/client'

import { applyStyle, styleFromSaved } from '../../desktop/renderer/appearance.js'
import { applyBackdrop } from '../../desktop/renderer/backdrop.js'
import { applySessionDensity, applyTerminalFont, applyUiScale } from '../../desktop/renderer/displayPrefs.js'
import { ErrorBoundary } from '../../desktop/renderer/ErrorBoundary.js'
import { installMotionBeat } from '../../desktop/renderer/motionBeat.js'
import { installPerfPauseListeners } from '../../desktop/renderer/pageVisibility.js'
import { BUILT_IN_PALETTE_NAME, PALETTES } from '../../desktop/renderer/palettes.js'
import { setSidebarViewMode } from '../../desktop/renderer/threadInbox.js'
import { normalizeVscodeAppearance, type VscodeAppearance } from '../../desktop/vscodeAppearanceShared.js'
import { VscodeApp } from './VscodeApp.js'

const root = document.documentElement

let currentAppearance: VscodeAppearance = normalizeVscodeAppearance({
  style: root.getAttribute('data-style-choice'),
  theme: root.getAttribute('data-theme-choice'),
  font: root.getAttribute('data-font'),
  sidebarLayout: root.getAttribute('data-sidebar-layout'),
  uiScale: root.getAttribute('data-ui-scale'),
  sessionDensity: root.getAttribute('data-session-density'),
  terminalFont: root.getAttribute('data-terminal-font-choice') ?? '',
  palette: root.getAttribute('data-palette-choice'),
})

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
  applyStyle(highContrast ? null : next.style, root)
  if (highContrast || next.theme === 'system') {
    root.removeAttribute('data-user-theme')
    root.setAttribute('data-theme', hostLight ? 'light' : 'dark')
  } else {
    root.setAttribute('data-user-theme', next.theme)
    root.setAttribute('data-theme', next.theme)
  }
  applyBackdrop({ kind: 'none' }, root, highContrast || next.palette === BUILT_IN_PALETTE_NAME ? undefined : PALETTES.find(e => e.name === next.palette))
  applyUiScale(next.uiScale, false)
  applySessionDensity(next.sessionDensity, false)
  applyTerminalFont(next.terminalFont || undefined, false)
  setSidebarViewMode(next.sidebarLayout)
}

applyVscodeAppearance(currentAppearance)
new MutationObserver(() => applyVscodeAppearance(currentAppearance)).observe(document.body, { attributes: true, attributeFilter: ['class'] })
window.xerxes?.onStyle?.(v => { const style = styleFromSaved(v); if (style) applyVscodeAppearance({ ...currentAppearance, style }) })
window.xerxes?.onAppearance?.(applyVscodeAppearance)
installPerfPauseListeners(window, document)
installMotionBeat()

const container = document.getElementById('root')
if (container) {
  try {
    createRoot(container).render(<ErrorBoundary><VscodeApp /></ErrorBoundary>)
  } catch (error) {
    const fallback = document.createElement('div')
    fallback.className = 'render-error'
    fallback.setAttribute('role', 'alert')
    fallback.textContent = `Xerxes failed to start: ${error instanceof Error ? error.message : String(error)}`
    container.replaceChildren(fallback)
  }
}
