// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { BrowserWindow, ipcMain, screen, shell } from 'electron'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'

import { openPermissionSetupInbox, permissionSetupInbox } from '../../runtime/permissionSetupInbox.js'
import { MAC_PERMISSION_SETTINGS_URLS } from '../macPermissionsShared.js'
import { isSetupAction, SETUP_ACTION_CHANNEL, SETUP_STATE_EVENT } from '../permissionSetup.js'
import { createLookReader } from './artemisLook.js'
import type { MacPermissions } from './macPermissions.js'
import { createPermissionSetup } from './permissionSetup.js'

const WIDTH = 400, HEIGHT = 472, MARGIN = 32, LOOK_TIMEOUT_MS = 3_000

/** A small window beside System Settings that takes the place of CuaDriver's own guide while Desktop runs. */
export function installPermissionSetup(options: {
  readonly directory: string; readonly home: string; readonly driver: string; readonly permissions: MacPermissions
  readonly startDriver: (signal: AbortSignal) => Promise<void>; readonly readLook: () => Promise<unknown> | undefined
}) {
  const html = join(options.directory, 'renderer', 'permissionSetup.html')
  const look = createLookReader(options.readLook, LOOK_TIMEOUT_MS)
  let win: BrowserWindow | undefined
  let loading: Promise<void> | undefined

  async function show(focus: boolean, canPresent: () => boolean): Promise<void> {
    if (win) {
      const current = win
      await loading
      if (win === current && canPresent()) {
        if (focus) current.show()
        else if (!current.isVisible()) current.showInactive()
      }
      return
    }
    const area = screen.getDisplayNearestPoint(screen.getCursorScreenPoint()).workArea
    const width = Math.min(WIDTH, area.width), height = Math.min(HEIGHT, area.height)
    const next = new BrowserWindow({
      title: 'Set up screen control', show: false, frame: false, resizable: false, minimizable: false, maximizable: false,
      fullscreenable: false, skipTaskbar: true, alwaysOnTop: true, width, height,
      // System Settings opens near the middle of the screen, so this stays at the right edge.
      x: area.x + Math.max(0, area.width - width - MARGIN), y: area.y + Math.round((area.height - height) / 4),
      webPreferences: { preload: join(options.directory, 'permissionSetupPreload.js'), sandbox: true, contextIsolation: true, nodeIntegration: false,
        webviewTag: false, spellcheck: false, devTools: false, partition: 'xerxes-permission-setup' },
    })
    win = next
    next.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true, skipTransformProcessType: true })
    next.webContents.session.setPermissionRequestHandler((_contents, _permission, callback) => callback(false))
    next.webContents.session.setPermissionCheckHandler(() => false)
    next.webContents.setWindowOpenHandler(() => ({ action: 'deny' }))
    next.webContents.on('will-navigate', event => event.preventDefault())
    next.webContents.on('will-frame-navigate', event => event.preventDefault())
    next.webContents.once('render-process-gone', () => { if (!next.isDestroyed()) next.destroy() })
    next.once('closed', () => { if (win === next) { win = undefined; setup.closed() } })
    loading = Promise.all([look(), next.loadFile(html)]).then(async ([css]) => {
      if (css && win === next) await next.webContents.insertCSS(css)
      if (win !== next) throw new Error('Screen-control setup closed before it was ready')
      if (!canPresent()) return
      if (focus) next.show(); else next.showInactive() // never take the keyboard from what the user is doing
    })
    try { await loading }
    catch (error) { if (!next.isDestroyed()) next.destroy(); throw error }
    finally { if (win === next) loading = undefined }
  }

  const setup = createPermissionSetup({
    permissions: options.permissions, startDriver: options.startDriver, show,
    openPane: id => shell.openExternal(MAC_PERMISSION_SETTINGS_URLS[id]),
    send: state => { if (win && !win.isDestroyed()) win.webContents.send(SETUP_STATE_EVENT, state) },
    hide: () => { const previous = win; win = undefined; if (previous && !previous.isDestroyed()) previous.destroy() },
    schedule: (run, delayMs) => { const timer = setTimeout(run, delayMs); timer.unref(); return () => clearTimeout(timer) },
    now: () => Date.now(),
  })
  ipcMain.handle(SETUP_ACTION_CHANNEL, (event, action: unknown) => {
    if (!win || !isSetupAction(action) || event.sender !== win.webContents || event.senderFrame !== event.sender.mainFrame ||
      event.sender.getURL() !== pathToFileURL(html).href) throw new Error('Setup is unavailable')
    return setup.run(action)
  })
  let closeInbox: (() => void) | undefined
  try { closeInbox = openPermissionSetupInbox(permissionSetupInbox(options.home, options.driver), setup.request) }
  catch (error) { console.error('Could not listen for screen-control setup requests:', error) }
  return {
    request: setup.request,
    dispose(): void { closeInbox?.(); ipcMain.removeHandler(SETUP_ACTION_CHANNEL); setup.dispose() },
  }
}
