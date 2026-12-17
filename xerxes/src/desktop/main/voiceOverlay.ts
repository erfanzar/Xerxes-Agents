// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { BrowserWindow, BrowserWindowConstructorOptions, Rectangle } from 'electron'
import type { VoiceCaption, VoiceView } from '../voiceView.js'

export function overlayBounds(area: Rectangle, captions = false): Rectangle {
  const width = captions ? 440 : 112, height = 112
  return { x: Math.round(area.x + (area.width - width) / 2), y: area.y + area.height - height - 24, width, height }
}

type Panel = Pick<BrowserWindow, 'setAlwaysOnTop' | 'setVisibleOnAllWorkspaces' | 'setIgnoreMouseEvents' | 'setBounds' |
  'showInactive' | 'destroy' | 'isDestroyed' | 'loadFile'> & Partial<Pick<BrowserWindow, 'setContentProtection'>> & {
  once(event: 'closed', listener: () => void): void
  webContents: Pick<BrowserWindow['webContents'], 'send' | 'setWindowOpenHandler'> & {
    once(event: 'render-process-gone', listener: () => void): void
    on(event: 'will-navigate', listener: (event: { preventDefault(): void }) => void): void
  }
}

/** No parent, workspace routing, shared preload, or focus API. A late load
 * must not resurrect a call after the mic gate has closed. */
export function createVoiceOverlay(create: (options: BrowserWindowConstructorOptions) => Panel,
  area: () => Rectangle, preload: string, html: string, lost: () => void) {
  let panel: Panel | undefined, loaded = false, latest: VoiceView | undefined, captions = false
  let latestCaption: VoiceCaption | undefined
  let fade: ReturnType<typeof setTimeout> | undefined
  function destroy() {
    clearTimeout(fade)
    const old = panel; panel = undefined; loaded = false; latest = undefined; latestCaption = undefined
    if (old && !old.isDestroyed()) old.destroy()
  }
  function position() { if (panel && !panel.isDestroyed()) panel.setBounds(overlayBounds(area(), captions)) }
  function paint(view: VoiceView, caption?: VoiceCaption | null) {
    latest = view
    if (caption) latestCaption = caption
    const text = captions ? latestCaption ?? { heard: '', reply: '', activity: '' } : undefined
    if (loaded && panel && !panel.isDestroyed()) panel.webContents.send('desktop:orb', { state: view.state, level: view.level, ...(text ? { caption: text } : {}) })
  }
  return {
    paint, position, destroy,
    async open(view: VoiceView, withCaptions = false) {
      destroy()
      latest = view; captions = withCaptions
      const win = panel = create({ ...overlayBounds(area(), captions), type: 'panel', frame: false, transparent: true,
        backgroundColor: '#00000000', show: false, focusable: false, hasShadow: false, resizable: false, movable: false,
        fullscreenable: false, minimizable: false, maximizable: false, skipTaskbar: true, hiddenInMissionControl: true,
        webPreferences: { preload, contextIsolation: true, sandbox: true, nodeIntegration: false, backgroundThrottling: false,
          partition: 'xerxes-voice-orb', devTools: false },
      })
      const fail = () => { if (win === panel) { destroy(); lost() } }
      win.once('closed', fail); win.webContents.once('render-process-gone', fail)
      win.webContents.setWindowOpenHandler(() => ({ action: 'deny' }))
      win.webContents.on('will-navigate', event => event.preventDefault())
      win.setIgnoreMouseEvents(true)
      // Keep the orb itself out of screen captures Artemis takes.
      win.setContentProtection?.(true)
      win.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true, skipTransformProcessType: true })
      win.setAlwaysOnTop(true, 'screen-saver')
      try { await win.loadFile(html) } catch { fail(); return false }
      if (panel !== win || win.isDestroyed() || !latest) return false
      loaded = true; position(); paint(latest); win.showInactive()
      return true
    },
    dismiss() {
      if (!loaded || !panel || panel.isDestroyed()) { destroy(); return }
      loaded = false; latest = undefined
      panel.webContents.send('desktop:orb', null)
      fade = setTimeout(destroy, 220); fade.unref?.()
    },
  }
}
