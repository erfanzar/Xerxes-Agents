// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { AUTOPILOT_ALL_ID, type AutopilotRow } from './hubTypes.js'

/** Shared Autopilot wording and expiry/mode helpers for Desktop and Mobile. Browser-safe. */

export type AutopilotExpiryChoice = 'keep' | 'none' | '1h' | '8h' | '24h' | '7d'
export interface AutopilotExpiryOption { readonly value: AutopilotExpiryChoice; readonly label: string }
export type AutopilotMode = AutopilotRow['mode']

const HOUR = 3_600_000
const DURATIONS: Readonly<Record<Exclude<AutopilotExpiryChoice, 'keep' | 'none'>, number>> = { '1h': HOUR, '8h': 8 * HOUR, '24h': 24 * HOUR, '7d': 7 * 24 * HOUR }

export const AUTOPILOT_EXPLANATION = 'Where it is on, XERXES wakes by itself, answers questions and permission requests and steers tasks for you. Everything it does is posted to the thread.'
export const AUTOPILOT_ALL_NOTE = 'Every workspace, including ones you link later. Stays on until you turn it off.'
export const AUTOPILOT_READ_ONLY_NOTE = 'Only the Hub owner can change Autopilot. This is how it is set now.'
export const AUTOPILOT_INSTRUCTION_PLACEHOLDER = 'Keep going until the goal is done; take the recommended option'
export const AUTOPILOT_COMPOSER_HINT = 'XERXES acts for you at once. If another person wrote in this thread recently, its actions wait for Confirm.'
export const AUTOPILOT_EXPIRY_LAPSED_NOTE = 'The previous expiry has passed. Choose a new one before you save.'
export const AUTOPILOT_THREAD_PREFIX = 'autopilot-'
export const AUTOPILOT_THREAD_NOTE = 'Private to you. Autopilot\u2019s wake-ups, its replies and the actions waiting for your Confirm appear here.'

export const AUTOPILOT_MODE_OPTIONS: readonly { readonly value: AutopilotMode; readonly label: string; readonly short: string }[] = [
  { value: 'observe', label: 'Watch only: propose actions as cards, record answers', short: 'Watch only' },
  { value: 'auto', label: 'Act: run actions and answer without a Confirm', short: 'Act' },
]

export const isExpiryLapsed = (expiresAt: string | null, nowMs: number): boolean => expiresAt !== null && Date.parse(expiresAt) <= nowMs

export function autopilotExpiryOptions(row: Pick<AutopilotRow, 'expiresAt'>, nowMs: number): readonly AutopilotExpiryOption[] {
  const canKeep = row.expiresAt !== null && !isExpiryLapsed(row.expiresAt, nowMs)
  return [
    ...(canKeep ? [{ value: 'keep' as const, label: 'Keep current expiry' }] : []),
    { value: 'none', label: 'No expiry' }, { value: '1h', label: '1 hour' },
    { value: '8h', label: '8 hours' }, { value: '24h', label: '24 hours' }, { value: '7d', label: '7 days' },
  ]
}

export const defaultAutopilotExpiry = (row: Pick<AutopilotRow, 'expiresAt'>, nowMs: number): AutopilotExpiryChoice =>
  row.expiresAt === null ? 'none' : isExpiryLapsed(row.expiresAt, nowMs) ? '24h' : 'keep'

export const effectiveExpiryChoice = (choice: AutopilotExpiryChoice, row: Pick<AutopilotRow, 'expiresAt'>, nowMs: number): AutopilotExpiryChoice =>
  choice === 'keep' && (row.expiresAt === null || isExpiryLapsed(row.expiresAt, nowMs)) ? defaultAutopilotExpiry(row, nowMs) : choice

export const autopilotExpiresAt = (choice: AutopilotExpiryChoice, nowMs: number): string | null | undefined =>
  choice === 'keep' ? undefined : choice === 'none' ? null : new Date(nowMs + DURATIONS[choice]).toISOString()

export function autopilotChipText(rows: readonly AutopilotRow[], all?: AutopilotRow): string | undefined {
  if (all?.active === true) return all.mode === 'observe' ? 'Autopilot on · all workspaces · watch only' : 'Autopilot on · all workspaces'
  const active = rows.filter(r => r.active).length
  return active === 0 ? undefined : `Autopilot on · ${active} workspace${active === 1 ? '' : 's'}`
}

export function autopilotToggleInput(row: Pick<AutopilotRow, 'workspaceId' | 'active' | 'expiresAt'>, nowMs: number): { readonly workspaceId: string; readonly enabled: boolean; readonly expiresAt?: null } {
  const enabled = !row.active
  const clear = enabled && (row.workspaceId === AUTOPILOT_ALL_ID || isExpiryLapsed(row.expiresAt, nowMs))
  return { workspaceId: row.workspaceId, enabled, ...(clear ? { expiresAt: null } : {}) }
}

export const autopilotSettingsEnabled = (row: Pick<AutopilotRow, 'enabled' | 'viaAll'>): boolean => row.enabled || row.viaAll === true
export const autopilotStateText = (row: Pick<AutopilotRow, 'active' | 'enabled' | 'mode' | 'viaAll'>): string =>
  row.active && row.viaAll === true ? 'On · all workspaces' : row.active ? (row.mode === 'observe' ? 'On · watch only' : 'On') : row.enabled ? 'Off (expired or the owner changed)' : 'Off'
export const autoCardNote = (confirmedBy: string | undefined): string =>
  confirmedBy === undefined ? 'Done automatically by Autopilot.' : `Done automatically on behalf of ${confirmedBy}.`
export const autopilotThreadId = (ownerUserId: string): string => `${AUTOPILOT_THREAD_PREFIX}${ownerUserId}`
export const pendingBadgeLabel = (count: number): string => `${count} waiting for you`
