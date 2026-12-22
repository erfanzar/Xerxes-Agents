// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { BrowserWindow, globalShortcut, ipcMain, screen } from 'electron'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { PANEL_CHANNEL, parsePanelRequest, type PanelReply } from '../artemis.js'
import { installShortcut } from './artemis.js'
import { createLookReader } from './artemisLook.js'
import { createArtemisSession, type ArtemisPorts } from './artemisSession.js'
import { readCachedSync, writeAtomicSync } from './jsonStore.js'

/** One non-persistent launcher per application, never a workspace or a second microphone owner. */
export function installArtemisPanel(directory: string, home: string, blocked: () => boolean, ports: (dismiss: () => void) => ArtemisPorts, readLook: () => Promise<unknown> | undefined) {
  const file = join(home, 'desktop-artemis.json'), html = join(directory, 'renderer', 'artemis.html')
  // The panel has its own storage partition, so it cannot read the appearance settings itself.
  const look = createLookReader(readLook)
  let panel: { win: BrowserWindow; session: ReturnType<typeof createArtemisSession> } | undefined
  function dismiss() {
    const previous = panel
    panel = undefined
    previous?.session.close()
    if (previous && !previous.win.isDestroyed()) previous.win.destroy()
  }
  function toggle() {
    if (panel) { dismiss(); return }
    if (blocked()) return
    const area = screen.getDisplayNearestPoint(screen.getCursorScreenPoint()).workArea
    const width = Math.min(640, area.width), height = Math.min(372, area.height)
    const win = new BrowserWindow({
      title: 'Ask Artemis', show: false, frame: false, resizable: false, minimizable: false, maximizable: false,
      fullscreenable: false, skipTaskbar: true, alwaysOnTop: true, width, height,
      x: area.x + Math.round((area.width - width) / 2), y: area.y + Math.round((area.height - height) / 3),
      webPreferences: { preload: join(directory, 'artemisPreload.js'), sandbox: true, contextIsolation: true, nodeIntegration: false,
        webviewTag: false, spellcheck: false, devTools: false, partition: 'xerxes-artemis' },
    })
    const close = () => { if (panel?.win === win) dismiss() }
    const host = ports(close)
    panel = { win, session: createArtemisSession({ ...host, async capture(scope, signal) {
      // Neither occlude the picker nor include the prompt in a display screenshot.
      win.hide()
      try { return await host.capture(scope, signal) }
      finally { if (panel?.win === win && !blocked()) { win.show(); win.focus() } }
    } }) }
    win.setContentProtection(true); win.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true, skipTransformProcessType: true })
    win.webContents.session.setPermissionRequestHandler((_contents, _permission, callback) => callback(false))
    win.webContents.session.setPermissionCheckHandler(() => false)
    win.webContents.setWindowOpenHandler(() => ({ action: 'deny' }))
    win.webContents.on('will-navigate', event => event.preventDefault())
    win.webContents.on('will-frame-navigate', event => event.preventDefault())
    win.webContents.once('render-process-gone', close); win.once('closed', close)
    void Promise.all([look(), win.loadFile(html)]).then(async ([css]) => {
      if (css && panel?.win === win) await win.webContents.insertCSS(css)
      if (panel?.win !== win || blocked()) { close(); return }
      win.show(); win.focus()
    }).catch((error: unknown) => { close(); console.error('Could not open Artemis:', error) })
  }
  const shortcut = installShortcut(globalShortcut, toggle, key => writeAtomicSync(file, JSON.stringify(key), { dirMode: 0o700, fileMode: 0o600 }))
  const saved = readCachedSync<unknown>(file, JSON.parse)
  if (saved.ok) shortcut.change(saved.value, false)
  ipcMain.handle(PANEL_CHANNEL, async (event, raw: unknown): Promise<PanelReply> => {
    const active = panel, request = parsePanelRequest(raw)
    if (!active || !request || blocked() || event.sender !== active.win.webContents || event.senderFrame !== event.sender.mainFrame ||
      event.sender.getURL() !== pathToFileURL(html).href) throw new Error('Artemis is unavailable')
    if (request.kind === 'close') { dismiss(); return { message: '' } }
    if (request.kind !== 'refresh' && !active.win.isFocused()) throw new Error('Focus Artemis first')
    try { return await active.session.run(request) }
    catch (error) { return { error: true, message: error instanceof Error ? error.message : 'Request failed. Check Superagent.' } }
  })
  return { toggle, dismiss, shortcut, dispose() { dismiss(); ipcMain.removeHandler(PANEL_CHANNEL); shortcut.dispose() } }
}
