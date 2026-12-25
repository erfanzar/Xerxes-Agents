// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** App-wide GitHub release check + user-consented self-update controller. */

import { execFile, spawn } from 'node:child_process'
import { join } from 'node:path'

import { app, ipcMain, shell, webContents } from 'electron'

import { appBundleOf, checkForAppUpdate, installAppUpdate, NO_UPDATES_MESSAGE, UPDATE_REPOSITORY, type AvailableRelease } from './appUpdate.js'
import { readCached, writeAtomic } from './jsonStore.js'

export type AppUpdateState =
  | { readonly phase: 'idle' }
  | { readonly phase: 'checking' }
  | { readonly phase: 'current'; readonly version: string }
  | { readonly phase: 'available'; readonly release: AvailableRelease; readonly installable: boolean; readonly reason?: string }
  | { readonly phase: 'downloading'; readonly release: AvailableRelease; readonly received: number; readonly total: number }
  | { readonly phase: 'restarting'; readonly release: AvailableRelease }
  | { readonly phase: 'error'; readonly message: string; readonly release?: AvailableRelease }

const FIRST_CHECK_DELAY_MS = 20_000, CHECK_INTERVAL_MS = 30 * 60 * 1000

export interface AppUpdatesOptions {
  readonly settingsDirectory: string
  readonly version: string
  readonly shouldRunBackgroundCheck?: () => boolean
  readonly targets?: () => readonly Electron.WebContents[]
}

export function startAppUpdates(options: AppUpdatesOptions): { readonly check: () => Promise<AppUpdateState>; readonly dispose: () => void } {
  const settingsFile = join(options.settingsDirectory, 'desktop-update.json')
  let state: AppUpdateState = { phase: 'idle' }, installing = false, disposed = false, dismissed: string | undefined
  const set = (next: AppUpdateState) => {
    if (next.phase === 'idle' && state.phase === 'idle') return
    state = next
    for (const c of options.targets ? options.targets() : webContents.getAllWebContents()) {
      if (!c.isDestroyed()) c.send('desktop:app-update-state', state)
    }
  }
  const skipped = async (): Promise<string | undefined> => {
    const res = await readCached(settingsFile, raw => {
      const v: unknown = JSON.parse(raw)
      return v && typeof v === 'object' && typeof (v as Record<string, unknown>).skipped === 'string' ? (v as { skipped: string }).skipped : undefined
    }, 'app-update')
    return res.ok ? res.value : undefined
  }
  const installability = (release: AvailableRelease): { installable: boolean; reason?: string } => {
    if (!app.isPackaged) return { installable: false, reason: 'This is a development build; update it from source.' }
    if (!release.asset) return { installable: false, reason: 'This release has no installer for this computer.' }
    if (!appBundleOf(app.getPath('exe'))) return { installable: false, reason: 'The app is not running from an app bundle.' }
    return { installable: true }
  }
  const check = async (manual: boolean): Promise<AppUpdateState> => {
    if (installing) return state
    if (UPDATE_REPOSITORY === null) { if (manual) set({ phase: 'error', message: NO_UPDATES_MESSAGE }); return state }
    if (manual) set({ phase: 'checking' })
    try {
      const result = await checkForAppUpdate({ currentVersion: options.version, platform: process.platform, arch: process.arch, repository: UPDATE_REPOSITORY, fetch: (u, i) => fetch(u, i) })
      if (result.kind === 'current') { set(manual ? { phase: 'current', version: result.version } : { phase: 'idle' }); return state }
      if (!manual && dismissed === result.release.version) return state
      if (!manual && (await skipped()) === result.release.version) { set({ phase: 'idle' }); return state }
      set({ phase: 'available', release: result.release, ...installability(result.release) })
    } catch (error) {
      if (manual) set({ phase: 'error', message: error instanceof Error ? error.message : String(error) })
    }
    return state
  }
  const install = async (): Promise<AppUpdateState> => {
    if (state.phase !== 'available' || !state.installable || !state.release.asset || installing) return state
    const release = state.release, asset = release.asset!
    installing = true; set({ phase: 'downloading', release, received: 0, total: asset.size })
    let lastBroadcast = 0
    try {
      await installAppUpdate({
        asset, appBundle: appBundleOf(app.getPath('exe'))!, pid: process.pid,
        ports: {
          fetch: (u, i) => fetch(u, i),
          run: argv => new Promise((res, rej) => execFile(argv[0]!, argv.slice(1), { maxBuffer: 4 * 1024 * 1024 }, (err, out, serr) => err ? rej(new Error(String(serr || err.message).trim())) : res(String(out)))),
          spawnDetached: argv => spawn(argv[0]!, argv.slice(1), { detached: true, stdio: 'ignore' }).unref(),
        },
        onProgress: (received, total) => {
          const now = Date.now()
          if (now - lastBroadcast < 250 && received < total) return
          lastBroadcast = now; set({ phase: 'downloading', release, received, total })
        },
      })
      set({ phase: 'restarting', release }); setTimeout(() => app.quit(), 400)
    } catch (error) {
      installing = false; set({ phase: 'error', release, message: error instanceof Error ? error.message : String(error) })
    }
    return state
  }
  ipcMain.handle('desktop:app-update', async (_event, action: unknown) => {
    switch (action) {
      case 'state': return state
      case 'check': return check(true)
      case 'install': return install()
      case 'skip':
        if (state.phase === 'available') await writeAtomic(settingsFile, JSON.stringify({ skipped: state.release.version }), { tag: 'app-update', cacheValue: state.release.version })
        set({ phase: 'idle' }); return state
      case 'dismiss':
        if (state.phase === 'available') dismissed = state.release.version
        if (!installing) set({ phase: 'idle' }); return state
      case 'open-release': {
        const url = 'release' in state && state.release ? state.release.pageUrl : 'https://github.com/erfanzar/Xerxes-Agents/releases/latest'
        if (/^https:\/\/github\.com\//.test(url)) await shell.openExternal(url)
        return state
      }
      default: throw new Error('Unknown app update action')
    }
  })
  const runBg = () => { if (!disposed && (!options.shouldRunBackgroundCheck || options.shouldRunBackgroundCheck())) void check(false) }
  const initialTimer = setTimeout(runBg, FIRST_CHECK_DELAY_MS); initialTimer.unref?.()
  const intervalTimer = setInterval(runBg, CHECK_INTERVAL_MS); intervalTimer.unref?.()
  return { check: () => check(true), dispose() { disposed = true; clearTimeout(initialTimer); clearInterval(intervalTimer) } }
}
