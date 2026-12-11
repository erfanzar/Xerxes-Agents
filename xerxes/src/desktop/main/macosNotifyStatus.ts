// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Read-only macOS Notification Center permission check for Xerxes Agents.
 *
 * Electron's `new Notification().show()` succeeds silently on macOS even when
 * System Settings has "Allow Notifications" turned off or Alert Style set to
 * None for `dev.xerxes.agents`. Reading the user's `group.com.apple.usernoted`
 * preference plist (read-only via `plutil`) lets Settings surface an accurate
 * warning and direct link instead of pretending banners were shown.
 */

import { execFile } from 'node:child_process'
import { existsSync } from 'node:fs'
import { homedir } from 'node:os'
import { join } from 'node:path'
import { promisify } from 'node:util'

const execFileAsync = promisify(execFile)

export type OsNotificationPermission = 'allowed' | 'disabled' | 'none_style' | 'not_determined' | 'unknown'

export interface OsNotificationStatus {
  readonly permission: OsNotificationPermission
  readonly bundleId: string
  readonly alertStyle?: 'banner' | 'alert' | 'none'
  readonly sound?: boolean
  readonly badge?: boolean
  readonly message?: string
}

const FLAG_ALLOW_NOTIFICATIONS = 1 << 25
const FLAG_BANNER_STYLE = 1 << 3
const FLAG_ALERT_STYLE = 1 << 4
const FLAG_SOUND = 1 << 2
const FLAG_BADGE = 1 << 1

/** Parse XML plist output from `plutil -convert xml1 -o -` for a bundle ID. */
export function parseMacOsNotificationPlistXml(xml: string, bundleId = 'dev.xerxes.agents'): OsNotificationStatus {
  const escapedId = bundleId.replaceAll(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const dictPattern = /<dict>[\s\S]*?<key>bundle-id<\/key>\s*<string>([^<]+)<\/string>[\s\S]*?<\/dict>/g
  let matchedBlock: string | null = null
  for (const match of xml.matchAll(dictPattern)) {
    if (match[1]?.trim() === bundleId) {
      matchedBlock = match[0]
      break
    }
  }
  if (!matchedBlock) {
    // Secondary match when keys appear in another order inside a nested dict.
    const fallback = new RegExp(`<key>bundle-id</key>\\s*<string>${escapedId}</string>[\\s\\S]{0,600}`, 'm').exec(xml)
    if (!fallback) {
      return {
        permission: 'not_determined',
        bundleId,
        message: 'macOS has not registered notification permissions for Xerxes Agents yet. Click Test to trigger the macOS prompt.',
      }
    }
    matchedBlock = fallback[0]
  }

  const flagsMatch = /<key>flags<\/key>\s*<integer>(\d+)<\/integer>/.exec(matchedBlock)
  if (!flagsMatch) {
    return { permission: 'unknown', bundleId }
  }
  const flags = Number(flagsMatch[1])
  if (!Number.isFinite(flags)) {
    return { permission: 'unknown', bundleId }
  }

  const allowed = (flags & FLAG_ALLOW_NOTIFICATIONS) !== 0
  const hasAlert = (flags & FLAG_ALERT_STYLE) !== 0
  const hasBanner = (flags & FLAG_BANNER_STYLE) !== 0
  const alertStyle: 'banner' | 'alert' | 'none' = hasAlert ? 'alert' : hasBanner ? 'banner' : 'none'
  const sound = (flags & FLAG_SOUND) !== 0
  const badge = (flags & FLAG_BADGE) !== 0

  if (!allowed) {
    return {
      permission: 'disabled',
      bundleId,
      alertStyle,
      sound,
      badge,
      message: 'macOS System Settings has Allow Notifications turned OFF for Xerxes Agents — top-right banners are blocked until you enable it.',
    }
  }
  if (alertStyle === 'none') {
    return {
      permission: 'none_style',
      bundleId,
      alertStyle,
      sound,
      badge,
      message: 'Xerxes Agents notifications are allowed in macOS, but Alert Style is set to None. Switch to Banners or Alerts in System Settings to see top-right pop-ups.',
    }
  }
  return {
    permission: 'allowed',
    bundleId,
    alertStyle,
    sound,
    badge,
  }
}

/** Read-only check of macOS Notification Center state for `bundleId`. */
export async function readMacOsNotificationStatus(
  bundleId = 'dev.xerxes.agents',
  homeDir = homedir(),
  platform: NodeJS.Platform = process.platform,
): Promise<OsNotificationStatus> {
  if (platform !== 'darwin') {
    return { permission: 'unknown', bundleId }
  }
  const candidates = [
    join(homeDir, 'Library', 'Group Containers', 'group.com.apple.usernoted', 'Library', 'Preferences', 'group.com.apple.usernoted.plist'),
    join(homeDir, 'Library', 'Preferences', 'com.apple.ncprefs.plist'),
  ]
  const plistPath = candidates.find(candidate => existsSync(candidate))
  if (!plistPath) {
    return { permission: 'unknown', bundleId }
  }
  try {
    const { stdout } = await execFileAsync('plutil', ['-convert', 'xml1', '-o', '-', plistPath], {
      maxBuffer: 4 * 1024 * 1024,
      timeout: 2_500,
    })
    return parseMacOsNotificationPlistXml(stdout, bundleId)
  } catch {
    return { permission: 'unknown', bundleId }
  }
}
