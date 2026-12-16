// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join } from 'node:path'

import { errorMessage, isRecord } from '../../core/parse.js'
import {
  MAC_PERMISSION_ACTIONS, MAC_PERMISSION_IDS, MAC_PERMISSION_SETTINGS_URLS, MAC_PERMISSIONS_CHANNEL_PREFIX,
  MAC_REQUESTABLE_PERMISSIONS, isMacPermissionId, macPermissionNoticeNeeded,
  type MacPermissionAction, type MacPermissionId, type MacPermissionItem, type MacPermissionStatus,
  type MacPermissionsResult, type MacPermissionsState,
} from '../macPermissionsShared.js'
import { readCachedSync, writeAtomicSync } from './jsonStore.js'

export type MediaAccessAnswer = 'not-determined' | 'granted' | 'denied' | 'restricted' | 'unknown'
export interface MacPermissionsPort {
  readonly platform: string; readonly appLabel: string
  isTrustedAccessibilityClient(prompt: boolean): boolean
  getMediaAccessStatus(media: 'microphone' | 'screen'): MediaAccessAnswer
  askForMicrophone(): Promise<boolean>; requestScreenCapture(): Promise<void>
  openExternal(url: string): Promise<void>; relaunch(): void
  readDismissed(): boolean; writeDismissed(dismissed: boolean): void; now(): number
}
export interface MacPermissions {
  check(): MacPermissionsState; current(): MacPermissionsState; recheckOnFocus(): MacPermissionsState | null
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
  accessibility: 'Accessibility', screen: 'Screen Recording', automation: 'Automation',
  app_management: 'App Management', microphone: 'Microphone', full_disk: 'Full Disk Access',
}
const REQUIRED_FOR: Record<MacPermissionId, string> = {
  accessibility: 'Computer use: clicking, typing, scrolling and dragging (Xerxes posts input events).',
  screen: 'Computer use: taking screenshots so the agent can see the screen.',
  automation: 'Computer use and AppleScript: controlling other apps and System Events.',
  app_management: 'Installing or updating apps in Applications, including Xerxes updating itself.',
  microphone: 'Composer dictation and live voice with XERXES.',
  full_disk: "Optional: tasks that read protected folders (Mail, Messages, Safari data, other apps' containers).",
}

const mediaStatus = (a: MediaAccessAnswer): MacPermissionStatus =>
  a === 'granted' ? 'granted' : a === 'denied' || a === 'restricted' ? 'denied' : a === 'not-determined' ? 'not_determined' : 'unknown'

function readStatus(port: MacPermissionsPort, id: MacPermissionId): MacPermissionStatus {
  try {
    if (id === 'accessibility') return port.isTrustedAccessibilityClient(false) ? 'granted' : 'denied'
    if (id === 'screen' || id === 'microphone') return mediaStatus(port.getMediaAccessStatus(id))
  } catch { return 'unknown' }
  return 'unknown'
}

const canRequest = (id: MacPermissionId, status: MacPermissionStatus): boolean =>
  MAC_REQUESTABLE_PERMISSIONS.includes(id) && (id === 'accessibility' ? status !== 'granted' && status !== 'not_applicable' : status === 'not_determined')

function itemDetail(id: MacPermissionId, status: MacPermissionStatus, app: string): string | null {
  if (id === 'automation') return `macOS cannot report this without asking another app. It asks once per app the first time ${app} controls it; review the switches under Automation.`
  if (id === 'app_management') return `macOS does not let apps read this. Turn on ${app} under App Management if an install or update is refused.`
  if (id === 'full_disk') return `Checking would mean reading a protected file, which Xerxes does not do. Turn on ${app} only if your tasks need those folders.`
  if (status === 'unknown') return 'macOS did not report a status. Open Settings to check it.'
  if (id === 'screen' && status !== 'granted') return `After turning it on, relaunch ${app}: macOS applies Screen Recording only to a new launch.`
  if (id === 'accessibility' && status !== 'granted') return `Turn on ${app} in the list. If it is already on but still reported off, remove it with − and add it again.`
  return null
}

const sameState = (a: MacPermissionsState | null, b: MacPermissionsState): boolean =>
  Boolean(a) && a!.notice === b.notice && a!.dismissed === b.dismissed && a!.items.length === b.items.length
  && a!.items.every((item, i) => item.status === b.items[i]?.status && item.can_request === b.items[i]?.can_request)

export function createMacPermissions(port: MacPermissionsPort): MacPermissions {
  const darwin = port.platform === 'darwin', app = port.appLabel, listeners = new Set<(state: MacPermissionsState) => void>()
  let last: MacPermissionsState | null = null, lastCheckAt = Number.NEGATIVE_INFINITY

  const read = (): MacPermissionsState => {
    const items: MacPermissionItem[] = MAC_PERMISSION_IDS.map(id => {
      const status: MacPermissionStatus = darwin ? readStatus(port, id) : 'not_applicable'
      return { id, label: LABELS[id], status, required_for: REQUIRED_FOR[id], settings_url: MAC_PERMISSION_SETTINGS_URLS[id], can_request: darwin && canRequest(id, status), detail: darwin ? itemDetail(id, status, app) : null }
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
  const ok = (state: MacPermissionsState, openedSettings?: boolean): MacPermissionsResult =>
    openedSettings === undefined ? { ok: true, state } : { ok: true, state, opened_settings: openedSettings }
  const fail = (code: 'unknown_action' | 'unknown_permission' | 'invalid_request' | 'unsupported' | 'failed', message: string): MacPermissionsResult => ({ ok: false, code, message })
  const openSettings = (id: MacPermissionId): Promise<void> => port.openExternal(MAC_PERMISSION_SETTINGS_URLS[id])
  const request = async (id: MacPermissionId): Promise<MacPermissionsResult> => {
    if (!MAC_REQUESTABLE_PERMISSIONS.includes(id)) return fail('unsupported', `${LABELS[id]} has no prompt an app can show. Use Open Settings instead.`)
    const status = readStatus(port, id)
    if (status === 'granted') return ok(check(), false)
    if (id === 'accessibility') { port.isTrustedAccessibilityClient(true); return ok(check(), false) }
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
    check, current, recheckOnFocus: () => (port.now() - lastCheckAt < FOCUS_RECHECK_MS ? null : check()),
    async handle(action, params) {
      if (typeof action !== 'string' || !(MAC_PERMISSION_ACTIONS as readonly string[]).includes(action)) return fail('unknown_action', 'Unknown permissions action.')
      const verb = action as MacPermissionAction
      if (verb === 'status') return ok(check())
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
