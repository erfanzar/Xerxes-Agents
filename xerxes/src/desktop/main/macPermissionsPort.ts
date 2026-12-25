// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Production `MacPermissionsPort` over Electron (no background prompts). */

import { execFile, spawn, type ChildProcess } from 'node:child_process'
import { existsSync } from 'node:fs'
import { promisify } from 'node:util'

import { app, desktopCapturer, shell, systemPreferences } from 'electron'

import { checkedCuaDriverPath, CUA_DRIVER_QUIET_ENV, parseDriverGrants, resolveCuaDriverPath } from '../../runtime/cuaDriverConfig.js'
import { macPermissionsSettingsFile, readPermissionsDismissed, writePermissionsDismissed, type DriverAnswer, type MacPermissionsPort, type MediaAccessAnswer } from './macPermissions.js'

type Settings = Readonly<Record<string, unknown>>
const verifiedDriver = (settings: Settings): Promise<string> => checkedCuaDriverPath(settings, process.env, async args => {
  await promisify(execFile)('/usr/bin/codesign', args, { timeout: 10_000 })
})
const driverEnv = (): NodeJS.ProcessEnv => ({ ...process.env, ...CUA_DRIVER_QUIET_ENV })
let setup: ChildProcess | undefined

/** Has CuaDriver ask macOS for its permissions, one at a time. Its own window stays closed: Xerxes shows the steps. */
export async function startCuaDriverSetup(settings: Settings, signal: AbortSignal): Promise<void> {
  if (setup && !setup.killed && setup.exitCode === null && setup.signalCode === null) return
  const path = await verifiedDriver(settings)
  signal.throwIfAborted()
  const child = spawn(path, ['permissions', 'grant'], { signal, env: { ...driverEnv(), CUA_DRIVER_RS_PERMISSIONS_PANEL: '0' }, stdio: 'ignore' })
  await new Promise<void>((resolve, reject) => { child.once('spawn', resolve); child.once('error', reject) })
  child.unref()
  setup = child
}

export function electronMacPermissionsPort(options: {
  readonly settingsDirectory: string; readonly appName: string; readonly driverSettings: Settings; readonly openDriverSetup: () => Promise<void>
}): MacPermissionsPort {
  const file = macPermissionsSettingsFile(options.settingsDirectory)
  return {
    platform: process.platform,
    appLabel: app.isPackaged ? options.appName : 'Electron (development build)',
    readDriverGrants: async () => {
      if (!existsSync(resolveCuaDriverPath(options.driverSettings, process.env))) return 'missing'
      const path = await verifiedDriver(options.driverSettings)
      return new Promise<DriverAnswer>(resolve => {
        execFile(path, ['permissions', 'status', '--json'], { env: driverEnv(), timeout: 15_000 }, (error, stdout) => resolve(error ? 'unknown' : parseDriverGrants(stdout)))
      })
    },
    openDriverSetup: options.openDriverSetup,
    getMediaAccessStatus: (media): MediaAccessAnswer => systemPreferences.getMediaAccessStatus(media),
    askForMicrophone: () => systemPreferences.askForMediaAccess('microphone'),
    requestScreenCapture: async () => { await desktopCapturer.getSources({ types: ['screen'], thumbnailSize: { width: 1, height: 1 }, fetchWindowIcons: false }) },
    openExternal: url => shell.openExternal(url),
    relaunch: () => { app.relaunch(); app.quit() },
    readDismissed: () => readPermissionsDismissed(file),
    writeDismissed: dismissed => writePermissionsDismissed(file, dismissed),
    now: () => Date.now(),
  }
}
