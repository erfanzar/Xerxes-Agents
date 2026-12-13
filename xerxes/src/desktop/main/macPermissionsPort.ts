// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Production `MacPermissionsPort` over Electron (no background prompts). */

import { app, desktopCapturer, shell, systemPreferences } from 'electron'

import { macPermissionsSettingsFile, readPermissionsDismissed, writePermissionsDismissed, type MacPermissionsPort, type MediaAccessAnswer } from './macPermissions.js'

export function electronMacPermissionsPort(options: { readonly settingsDirectory: string; readonly appName: string }): MacPermissionsPort {
  const file = macPermissionsSettingsFile(options.settingsDirectory)
  return {
    platform: process.platform,
    appLabel: app.isPackaged ? options.appName : 'Electron (development build)',
    isTrustedAccessibilityClient: prompt => systemPreferences.isTrustedAccessibilityClient(prompt),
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
