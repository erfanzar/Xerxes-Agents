// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join } from 'node:path'

import { errorMessage, isRecord } from '../../core/parse.js'
import type { CuaDriverGrants } from '../../runtime/cuaDriverConfig.js'
import {
  MAC_PERMISSION_ACTIONS, MAC_PERMISSION_IDS, MAC_PERMISSION_SETTINGS_URLS, MAC_PERMISSIONS_CHANNEL_PREFIX,
  MAC_REQUESTABLE_PERMISSIONS, isMacPermissionId, macPermissionNoticeNeeded,
  type MacPermissionAction, type MacPermissionId, type MacPermissionItem, type MacPermissionStatus,
  type MacPermissionsResult, type MacPermissionsState,
} from '../macPermissionsShared.js'
import { readCachedSync, writeAtomicSync } from './jsonStore.js'

export type MediaAccessAnswer = 'not-determined' | 'granted' | 'denied' | 'restricted' | 'unknown'
/** What CuaDriver reports about its own access. */
export type DriverAnswer = CuaDriverGrants | 'missing'
export interface MacPermissionsPort {
  readonly platform: string; readonly appLabel: string
  /** Never prompts, but may start CuaDriver briefly in the background, so it runs only when someone asks. */
  readDriverGrants(): Promise<DriverAnswer>
  /** The setup window that walks the user through both switches. */
  openDriverSetup(): Promise<void>
  getMediaAccessStatus(media: 'microphone' | 'screen'): MediaAccessAnswer
  askForMicrophone(): Promise<boolean>; requestScreenCapture(): Promise<void>
  openExternal(url: string): Promise<void>; relaunch(): void
  readDismissed(): boolean; writeDismissed(dismissed: boolean): void; now(): number
}
export interface MacPermissions {
  /** This app's own permissions plus the last answer from CuaDriver. */
  check(): MacPermissionsState
  /** Asks CuaDriver as well. */
  refresh(): Promise<MacPermissionsState>
  current(): MacPermissionsState; recheckOnFocus(): MacPermissionsState | null
  handle(action: unknown, params: unknown): Promise<MacPermissionsResult>
  onChange(listener: (state: MacPermissionsState) => void): () => void
}
export interface PermissionsIpcMain { handle(channel: string, listener: (event: unknown, ...args: unknown[]) => unknown): void }

const TAG = 'mac-permissions'
export const FOCUS_RECHECK_MS = 5_000
export const macPermissionsSettingsFile = (dir: string): string => join(dir, 'desktop-permissions.json')
export const macPermissionsChannels = (): readonly string[] => MAC_PERMISSION_ACTIONS.map(a => MAC_PERMISSIONS_CHANNEL_PREFIX + a)

export function readPermissionsDismissed(file: string): boolean {
  const res = readCachedSync(file, raw => { const v: unknown = JSON.parse(raw); return isRecord(v) && v.dismissed === true }, TAG)
  return res.ok ? res.value : false
}
export function writePermissionsDismissed(file: string, dismissed: boolean): void {
  writeAtomicSync(file, `${JSON.stringify({ dismissed })}\n`, { dirMode: 0o700, fileMode: 0o600, tag: TAG, cacheValue: dismissed })
}

const LABELS: Record<MacPermissionId, string> = {
  accessibility: 'Accessibility', screen: 'Screen Recording', app_screen: 'Screen Recording', automation: 'Automation',
  app_management: 'App Management', microphone: 'Microphone', full_disk: 'Full Disk Access',
}
const REQUIRED_FOR: Record<MacPermissionId, string> = {
  accessibility: 'Click, type and read controls in your apps',
  screen: 'See the app an agent is working in',
  app_screen: 'Share a screenshot you reviewed with Artemis',
  automation: 'Control other apps through AppleScript',
  app_management: 'Install or update apps, including Xerxes itself',
  microphone: 'Dictation and live voice',
  full_disk: 'Optional. Read protected folders such as Mail, Messages and Safari data',
}

const mediaStatus = (a: MediaAccessAnswer): MacPermissionStatus =>
  a === 'granted' ? 'granted' : a === 'denied' || a === 'restricted' ? 'denied' : a === 'not-determined' ? 'not_determined' : 'unknown'

const isDriverPermission = (id: MacPermissionId): id is 'accessibility' | 'screen' => id === 'accessibility' || id === 'screen'

function readStatus(port: MacPermissionsPort, id: MacPermissionId, driver: DriverAnswer): MacPermissionStatus {
  if (isDriverPermission(id)) return typeof driver === 'string' ? 'unknown' : driver[id] ? 'granted' : 'denied'
  try {
    if (id === 'app_screen') return mediaStatus(port.getMediaAccessStatus('screen'))
    if (id === 'microphone') return mediaStatus(port.getMediaAccessStatus('microphone'))
  } catch { return 'unknown' }
  return 'unknown'
}

const canRequest = (id: MacPermissionId, status: MacPermissionStatus, driver: DriverAnswer): boolean =>
  MAC_REQUESTABLE_PERMISSIONS.includes(id) && (isDriverPermission(id) ? driver !== 'missing' && status !== 'granted' : status === 'not_determined')

const DRIVER_MISSING = 'Cua Driver is not installed yet. Xerxes installs it in the background when its runtime starts; check again in a minute.'

function itemDetail(id: MacPermissionId, status: MacPermissionStatus, app: string, driver: DriverAnswer): string | null {
  if (isDriverPermission(id)) {
    if (driver === 'missing') return DRIVER_MISSING
    return status === 'unknown' ? 'Cua Driver did not report a status. Re-check, or choose Set up.' : null
  }
  if (id === 'automation') return `macOS cannot report this without asking another app. It asks you the first time ${app} controls each one.`
  if (id === 'app_management') return `macOS does not let apps read this. Turn on ${app} if an install or update is refused.`
  if (id === 'full_disk') return 'Checking would mean reading a protected file, which Xerxes does not do.'
  if (status === 'unknown') return 'macOS did not report a status. Open Settings to check it.'
  if (id === 'app_screen' && status !== 'granted') return `After turning it on, relaunch ${app}. macOS applies it only to a new launch.`
  return null
}

const sameState = (a: MacPermissionsState | null, b: MacPermissionsState): boolean =>
  Boolean(a) && a!.notice === b.notice && a!.dismissed === b.dismissed && a!.items.length === b.items.length
  && a!.items.every((item, i) => item.status === b.items[i]?.status && item.can_request === b.items[i]?.can_request && item.detail === b.items[i]?.detail)

export function createMacPermissions(port: MacPermissionsPort): MacPermissions {
  const darwin = port.platform === 'darwin', app = port.appLabel, listeners = new Set<(state: MacPermissionsState) => void>()
  let last: MacPermissionsState | null = null, lastCheckAt = Number.NEGATIVE_INFINITY
  let driver: DriverAnswer = 'unknown', driverAsked = false, returningFromDriverPane = false, refreshing: Promise<MacPermissionsState> | undefined

  const read = (): MacPermissionsState => {
    const items: MacPermissionItem[] = MAC_PERMISSION_IDS.map(id => {
      const status: MacPermissionStatus = darwin ? readStatus(port, id, driver) : 'not_applicable'
      return { id, label: LABELS[id], status, required_for: REQUIRED_FOR[id], settings_url: MAC_PERMISSION_SETTINGS_URLS[id], can_request: darwin && canRequest(id, status, driver), detail: darwin ? itemDetail(id, status, app, driver) : null }
    })
    let off = false
    if (darwin) { try { off = port.readDismissed() } catch { off = false } }
    return { platform: darwin ? 'darwin' : 'other', app_label: app, items, dismissed: off, notice: darwin && macPermissionNoticeNeeded(items, off), checked_at: new Date(port.now()).toISOString() }
  }
  const check = (): MacPermissionsState => {
    const next = read(); lastCheckAt = port.now()
    const changed = !sameState(last, next); last = next
    if (changed) for (const fn of listeners) { try { fn(next) } catch {} }
    return next
  }
  /** Concurrent callers share one read. */
  const refresh = (): Promise<MacPermissionsState> => {
    refreshing ??= (async () => {
      if (darwin) {
        driverAsked = true
        try { driver = await port.readDriverGrants() } catch { driver = 'unknown' }
      }
      return check()
    })().finally(() => { refreshing = undefined })
    return refreshing
  }
  const driverReady = (): boolean => typeof driver !== 'string' && driver.accessibility && driver.screen
  const ok = (state: MacPermissionsState, openedSettings?: boolean): MacPermissionsResult =>
    openedSettings === undefined ? { ok: true, state } : { ok: true, state, opened_settings: openedSettings }
  const fail = (code: 'unknown_action' | 'unknown_permission' | 'invalid_request' | 'unsupported' | 'failed', message: string): MacPermissionsResult => ({ ok: false, code, message })
  const openSettings = async (id: MacPermissionId): Promise<void> => {
    await port.openExternal(MAC_PERMISSION_SETTINGS_URLS[id])
    if (isDriverPermission(id)) returningFromDriverPane = true
  }
  const request = async (id: MacPermissionId): Promise<MacPermissionsResult> => {
    if (!MAC_REQUESTABLE_PERMISSIONS.includes(id)) return fail('unsupported', `${LABELS[id]} has no prompt an app can show. Use Open Settings instead.`)
    if (isDriverPermission(id)) {
      await refresh()
      if (driver === 'missing') return fail('failed', DRIVER_MISSING)
      if (readStatus(port, id, driver) !== 'granted') await port.openDriverSetup()
      return ok(check(), false)
    }
    const status = readStatus(port, id, driver)
    if (status === 'granted') return ok(check(), false)
    if (status !== 'not_determined') { await openSettings(id); return ok(check(), true) }
    if (id === 'microphone') { await port.askForMicrophone(); return ok(check(), false) }
    try { await port.requestScreenCapture() } catch { await openSettings(id); return ok(check(), true) }
    return ok(check(), false)
  }
  const idOf = (params: unknown): MacPermissionId | 'invalid' | 'unknown' => {
    if (!isRecord(params)) return 'invalid'
    const keys = Object.keys(params)
    return keys.length === 1 && keys[0] === 'id' ? (isMacPermissionId(params.id) ? params.id : 'unknown') : 'invalid'
  }
  const current = (): MacPermissionsState => last ?? check()
  return {
    check, refresh, current,
    recheckOnFocus: () => {
      if (!returningFromDriverPane && port.now() - lastCheckAt < FOCUS_RECHECK_MS) return null
      if (returningFromDriverPane || (driverAsked && !driverReady())) void refresh() // listeners hear about a change
      returningFromDriverPane = false
      return check()
    },
    async handle(action, params) {
      if (typeof action !== 'string' || !(MAC_PERMISSION_ACTIONS as readonly string[]).includes(action)) return fail('unknown_action', 'Unknown permissions action.')
      const verb = action as MacPermissionAction
      if (verb === 'status') return ok(await refresh())
      if (!darwin) return fail('unsupported', 'These permissions only exist on macOS.')
      try {
        if (verb === 'open' || verb === 'request') {
          const id = idOf(params)
          if (id === 'invalid') return fail('invalid_request', 'Name exactly one permission: { id }.')
          if (id === 'unknown') return fail('unknown_permission', 'Unknown permission.')
          return verb === 'open' ? (await openSettings(id), ok(check(), true)) : await request(id)
        }
        if (verb === 'dismiss' || verb === 'remind') { port.writeDismissed(verb === 'dismiss'); return ok(check()) }
        port.relaunch(); return ok(current())
      } catch (error) { return fail('failed', `The permissions action failed: ${errorMessage(error).replace(/\s+/g, ' ').slice(0, 200)}`) }
    },
    onChange(listener) { listeners.add(listener); return () => { listeners.delete(listener) } },
  }
}

export function registerMacPermissionsIpc(ipc: PermissionsIpcMain, permissions: MacPermissions): void {
  for (const action of MAC_PERMISSION_ACTIONS) {
    ipc.handle(MAC_PERMISSIONS_CHANNEL_PREFIX + action, async (_e, params) => {
      try { return await permissions.handle(action, params ?? {}) }
      catch (error) { return { ok: false, code: 'failed', message: errorMessage(error).slice(0, 200) } satisfies MacPermissionsResult }
    })
  }
}
