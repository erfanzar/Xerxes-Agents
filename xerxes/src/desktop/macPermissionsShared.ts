// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Shared macOS privacy permission allow-lists, types, and boundary validators. */

/** `accessibility` and `screen` belong to CuaDriver, which agents use to control apps; the rest belong to this app. */
export const MAC_PERMISSION_IDS = ['accessibility', 'screen', 'app_screen', 'automation', 'app_management', 'microphone', 'full_disk'] as const
export type MacPermissionId = typeof MAC_PERMISSION_IDS[number]
export const MAC_PERMISSION_STATUSES = ['granted', 'denied', 'not_determined', 'unknown', 'not_applicable'] as const
export type MacPermissionStatus = typeof MAC_PERMISSION_STATUSES[number]
export const MAC_PERMISSION_ACTIONS = ['status', 'open', 'request', 'dismiss', 'remind', 'relaunch'] as const
export type MacPermissionAction = typeof MAC_PERMISSION_ACTIONS[number]

export const MAC_PERMISSION_SETTINGS_URLS: Readonly<Record<MacPermissionId, string>> = {
  accessibility: 'x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility',
  screen: 'x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture',
  app_screen: 'x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture',
  automation: 'x-apple.systempreferences:com.apple.preference.security?Privacy_Automation',
  app_management: 'x-apple.systempreferences:com.apple.preference.security?Privacy_AppBundles',
  microphone: 'x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone',
  full_disk: 'x-apple.systempreferences:com.apple.preference.security?Privacy_AllFiles',
}
export const MAC_REQUESTABLE_PERMISSIONS: readonly MacPermissionId[] = ['accessibility', 'screen', 'app_screen', 'microphone']
export const MAC_NOTICE_PERMISSIONS: readonly MacPermissionId[] = ['accessibility', 'screen']
export const MAC_PERMISSIONS_CHANNEL_PREFIX = 'permissions:'
export const MAC_PERMISSIONS_STATE_EVENT = 'permissions:state'

export interface MacPermissionItem {
  readonly id: MacPermissionId; readonly label: string; readonly status: MacPermissionStatus
  readonly required_for: string; readonly settings_url: string; readonly can_request: boolean; readonly detail: string | null
}
export interface MacPermissionsState {
  readonly platform: 'darwin' | 'other'; readonly app_label: string; readonly items: readonly MacPermissionItem[]
  readonly dismissed: boolean; readonly notice: boolean; readonly checked_at: string
}
export type MacPermissionsFailureCode = 'unknown_action' | 'unknown_permission' | 'invalid_request' | 'unsupported' | 'failed'
export type MacPermissionsResult =
  | { readonly ok: true; readonly state: MacPermissionsState; readonly opened_settings?: boolean }
  | { readonly ok: false; readonly code: MacPermissionsFailureCode; readonly message: string }

export const isMacPermissionId = (v: unknown): v is MacPermissionId =>
  typeof v === 'string' && (MAC_PERMISSION_IDS as readonly string[]).includes(v)
export const isMacPermissionAction = (v: unknown): v is MacPermissionAction =>
  typeof v === 'string' && (MAC_PERMISSION_ACTIONS as readonly string[]).includes(v)
const isStatus = (v: unknown): v is MacPermissionStatus =>
  typeof v === 'string' && (MAC_PERMISSION_STATUSES as readonly string[]).includes(v)

export const missingNoticePermissions = (items: readonly MacPermissionItem[]): MacPermissionItem[] =>
  items.filter(i => MAC_NOTICE_PERMISSIONS.includes(i.id) && (i.status === 'denied' || i.status === 'not_determined'))
export const macPermissionNoticeNeeded = (items: readonly MacPermissionItem[], dismissed: boolean): boolean =>
  !dismissed && missingNoticePermissions(items).length > 0

const shortText = (v: unknown, max: number): string | undefined => (typeof v === 'string' && v.length <= max ? v : undefined)

export function asMacPermissionsState(value: unknown): MacPermissionsState | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined
  const raw = value as Record<string, unknown>
  if ((raw.platform !== 'darwin' && raw.platform !== 'other') || typeof raw.dismissed !== 'boolean' || typeof raw.notice !== 'boolean') return undefined
  const checkedAt = shortText(raw.checked_at, 64), appLabel = shortText(raw.app_label, 80)
  if (checkedAt === undefined || appLabel === undefined || !Array.isArray(raw.items) || raw.items.length > MAC_PERMISSION_IDS.length) return undefined
  const items: MacPermissionItem[] = []
  for (const entry of raw.items as unknown[]) {
    if (!entry || typeof entry !== 'object') return undefined
    const item = entry as Record<string, unknown>
    if (!isMacPermissionId(item.id) || !isStatus(item.status) || typeof item.can_request !== 'boolean') return undefined
    if (item.settings_url !== MAC_PERMISSION_SETTINGS_URLS[item.id]) return undefined
    const label = shortText(item.label, 80), requiredFor = shortText(item.required_for, 400)
    const detail = item.detail === null ? null : shortText(item.detail, 600)
    if (label === undefined || requiredFor === undefined || detail === undefined || items.some(e => e.id === item.id)) return undefined
    items.push({ id: item.id, label, status: item.status, required_for: requiredFor, settings_url: item.settings_url, can_request: item.can_request, detail })
  }
  return { platform: raw.platform, app_label: appLabel, items, dismissed: raw.dismissed, notice: raw.notice, checked_at: checkedAt }
}
