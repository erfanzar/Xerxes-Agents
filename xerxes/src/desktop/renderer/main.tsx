// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createRoot } from 'react-dom/client'

import { restoreAppearance } from './appearance.js'
import { followAppearanceChanges } from './appearanceSync.js'
import { applyBackdrop, loadBackdrop } from './backdrop.js'
import { restoreDisplayPrefs } from './displayPrefs.js'
import { ErrorBoundary } from './ErrorBoundary.js'
import { installMotionBeat } from './motionBeat.js'
import { installPerfPauseListeners, syncPerfPaused } from './pageVisibility.js'
import { App } from './App.js'
import { restoreUpdateDrafts, stashDraftsForUpdate } from './drafts.js'

restoreAppearance()
restoreUpdateDrafts()
// Owner-confirmed update: the main process waits briefly after this event before quitting.
window.xerxes?.onSuperagentEvent?.(e => { if (e.payload.kind === 'app_update' && e.payload.phase === 'quitting') stashDraftsForUpdate() })
const root = document.documentElement
applyBackdrop(loadBackdrop())
restoreDisplayPrefs()
followAppearanceChanges()

const setAttr = (name: string, on: boolean): void => {
  if (on) root.setAttribute(name, '')
  else root.removeAttribute(name)
  syncPerfPaused(document)
}
setAttr('data-window-unfocused', !document.hasFocus())
installPerfPauseListeners(window, document)
installMotionBeat()

let pushed = false
window.xerxes?.onOccluded?.(o => { pushed = true; setAttr('data-occluded', o) })
void window.xerxes?.isOccluded?.().then(o => { if (!pushed) setAttr('data-occluded', o) }).catch(() => {})
window.matchMedia('(prefers-color-scheme: light)').addEventListener('change', () => { if (!root.hasAttribute('data-user-theme')) applyBackdrop(loadBackdrop()) })

const container = document.getElementById('root')
if (container) createRoot(container).render(<ErrorBoundary><App /></ErrorBoundary>)
