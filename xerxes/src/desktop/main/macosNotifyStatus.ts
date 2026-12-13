// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { execFile } from 'node:child_process'
import { access } from 'node:fs/promises'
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

const FLAG_ALLOW = 1 << 25, FLAG_ALERT = 1 << 4, FLAG_BANNER = 1 << 3, FLAG_SOUND = 1 << 2, FLAG_BADGE = 1 << 1

/** Parse XML plist output from `plutil -convert xml1 -o -` for a bundle ID. */
export function parseMacOsNotificationPlistXml(xml: string, bundleId = 'dev.xerxes.agents'): OsNotificationStatus {
  let matchedBlock: string | null = null
  for (const m of xml.matchAll(/<dict>[\s\S]*?<key>bundle-id<\/key>\s*<string>([^<]+)<\/string>[\s\S]*?<\/dict>/g)) {
    if (m[1]?.trim() === bundleId) { matchedBlock = m[0]; break }
  }
  if (!matchedBlock) {
    const escaped = bundleId.replaceAll(/[.*+?^${}()|[\]\\]/g, '\\$&')
    const fallback = new RegExp(`<key>bundle-id</key>\\s*<string>${escaped}</string>[\\s\\S]{0,600}`, 'm').exec(xml)
    if (!fallback) {
      return {
        permission: 'not_determined', bundleId,
        message: 'macOS has not registered notification permissions for Xerxes Agents yet. Click Test to trigger the macOS prompt.',
      }
    }
    matchedBlock = fallback[0]
  }
  const flags = Number(/<key>flags<\/key>\s*<integer>(\d+)<\/integer>/.exec(matchedBlock)?.[1])
  if (!Number.isFinite(flags)) return { permission: 'unknown', bundleId }
  const alertStyle: 'banner' | 'alert' | 'none' = (flags & FLAG_ALERT) ? 'alert' : (flags & FLAG_BANNER) ? 'banner' : 'none'
  const base = { bundleId, alertStyle, sound: (flags & FLAG_SOUND) !== 0, badge: (flags & FLAG_BADGE) !== 0 }
  if (!(flags & FLAG_ALLOW)) {
    return { ...base, permission: 'disabled', message: 'macOS System Settings has Allow Notifications turned OFF for Xerxes Agents — top-right banners are blocked until you enable it.' }
  }
  if (alertStyle === 'none') {
    return { ...base, permission: 'none_style', message: 'Xerxes Agents notifications are allowed in macOS, but Alert Style is set to None. Switch to Banners or Alerts in System Settings to see top-right pop-ups.' }
  }
  return { ...base, permission: 'allowed' }
}

/** Read-only check of macOS Notification Center state for `bundleId`. */
export async function readMacOsNotificationStatus(
  bundleId = 'dev.xerxes.agents', homeDir = homedir(), platform: NodeJS.Platform = process.platform,
): Promise<OsNotificationStatus> {
  if (platform !== 'darwin') return { permission: 'unknown', bundleId }
  const candidates = [
    join(homeDir, 'Library', 'Group Containers', 'group.com.apple.usernoted', 'Library', 'Preferences', 'group.com.apple.usernoted.plist'),
    join(homeDir, 'Library', 'Preferences', 'com.apple.ncprefs.plist'),
  ]
  let plistPath: string | undefined
  for (const candidate of candidates) {
    try { await access(candidate); plistPath = candidate; break } catch { /* absent */ }
  }
  if (!plistPath) return { permission: 'unknown', bundleId }
  try {
    const { stdout } = await execFileAsync('plutil', ['-convert', 'xml1', '-o', '-', plistPath], { maxBuffer: 4 * 1024 * 1024, timeout: 2_500 })
    return parseMacOsNotificationPlistXml(stdout, bundleId)
  } catch { return { permission: 'unknown', bundleId } }
}

/** Check only the notification we just posted. Never treat a previous alert as a successful test. */
export async function macNotificationDelivered(
  id: string, history: () => Promise<readonly { readonly id: string }[]>,
  wait: (ms: number) => Promise<void> = ms => new Promise(resolve => setTimeout(resolve, ms)),
): Promise<boolean> {
  if (!id) return false
  try {
    for (const delay of [200, 500, 1000]) {
      await wait(delay)
      if ((await history()).some(entry => entry.id === id)) return true
    }
  } catch { /* Older builds and denied permission may not expose history. */ }
  return false
}
