// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { AUTOPILOT_ALL_ID, type AutopilotRow } from './hubTypes.js'

/** Shared Autopilot wording and expiry/mode helpers for Desktop and Mobile. Browser-safe. */

export type AutopilotExpiryChoice = 'keep' | 'none' | '1h' | '8h' | '24h' | '7d'
export interface AutopilotExpiryOption { readonly value: AutopilotExpiryChoice; readonly label: string }
export type AutopilotMode = AutopilotRow['mode']
/** What Autopilot really does now. A row's `mode` is only the saved choice, and stays 'auto' while Autopilot is off. */
export type AutopilotStatus = 'off' | AutopilotMode

const HOUR = 3_600_000
const DURATIONS: Readonly<Record<Exclude<AutopilotExpiryChoice, 'keep' | 'none'>, number>> = { '1h': HOUR, '8h': 8 * HOUR, '24h': 24 * HOUR, '7d': 7 * 24 * HOUR }

export const AUTOPILOT_EXPLANATION = 'In Auto, Superagent can start, steer or stop tasks, message subagents, run commands, and write or edit files for private voice requests, job reviews, schedules and events in the enabled workspace. It can change a model for one session without changing defaults or credentials. It can answer task questions and continue plans or send them back for revision. Only people can decide permission requests other than eligible Plan ready cards. Watch only proposes actions.'
export const AUTOPILOT_STILL_ASKS = 'Confirm is still required for risky actions, conversations with other people, and wakes involving Antigravity, swarms or another workspace. Job reviews, schedules and events still ask before setting or replacing a goal. World Watcher, Satrap, retried and unverified wakes also ask.'
export const AUTOPILOT_ALL_NOTE = 'Covers every workspace, including ones you link later. Individual settings take priority.'
export const AUTOPILOT_READ_ONLY_NOTE = 'Only the Hub owner can change Autopilot. This is how it is set now.'
export const AUTOPILOT_INSTRUCTION_PLACEHOLDER = 'Keep going until the goal is done; take the recommended option'
export const AUTOPILOT_COMPOSER_HINT = 'In Auto, Superagent acts for you at once on eligible work. If another person is in context, actions wait for Confirm.'
export const AUTOPILOT_EXPIRY_LAPSED_NOTE = 'The previous expiry has passed. Choose a new one before you save.'
export const AUTOPILOT_THREAD_PREFIX = 'autopilot-'
export const AUTOPILOT_THREAD_NOTE = 'Private to you. Autopilot\u2019s wake-ups, its replies and the actions waiting for your Confirm appear here.'

export const AUTOPILOT_MODE_OPTIONS: readonly { readonly value: AutopilotMode; readonly label: string; readonly short: string }[] = [
  { value: 'observe', label: 'Watch only · propose actions and record answers', short: 'Watch only' },
  { value: 'auto', label: 'Auto · run ordinary actions without Confirm', short: 'Auto' },
]

export const AUTOPILOT_STATUS_OPTIONS: readonly { readonly value: AutopilotStatus; readonly label: string; readonly short: string }[] = [
  { value: 'off', label: 'Off · voice and background work ask for Confirm', short: 'Off' }, ...AUTOPILOT_MODE_OPTIONS,
]
export const autopilotStatus = (row: Pick<AutopilotRow, 'active' | 'mode'>): AutopilotStatus => row.active ? row.mode : 'off'
export const autopilotStatusLabel = (status: AutopilotStatus): string => status === 'off' ? 'Off' : status === 'observe' ? 'Watch only' : 'Auto'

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

/** "Auto · 1 workspace", or undefined while Autopilot is off everywhere. Workspaces that override All are named too. */
export function autopilotSummary(rows: readonly AutopilotRow[], all?: AutopilotRow): string | undefined {
  const viaAll = all?.active === true ? all.mode : undefined
  const parts = (['auto', 'observe'] as const).flatMap(mode => {
    const count = rows.filter(r => r.active && r.mode === mode).length
    const scope = viaAll === mode ? 'all workspaces' : count ? `${count} workspace${count === 1 ? '' : 's'}` : undefined
    return scope === undefined ? [] : [{ mode, text: `${autopilotStatusLabel(mode)} · ${scope}` }]
  })
  if (viaAll !== undefined) parts.sort((a, b) => Number(b.mode === viaAll) - Number(a.mode === viaAll))
  return parts.length ? parts.map(p => p.text).join(', ') : undefined
}
export function autopilotChipText(rows: readonly AutopilotRow[], all?: AutopilotRow): string | undefined {
  const summary = autopilotSummary(rows, all)
  return summary === undefined ? undefined : `Autopilot: ${summary}`
}

export function autopilotToggleInput(row: Pick<AutopilotRow, 'workspaceId' | 'active' | 'expiresAt'>, nowMs: number): { readonly workspaceId: string; readonly enabled: boolean; readonly expiresAt?: null } {
  const enabled = !row.active
  const clear = enabled && (row.workspaceId === AUTOPILOT_ALL_ID || isExpiryLapsed(row.expiresAt, nowMs))
  return { workspaceId: row.workspaceId, enabled, ...(clear ? { expiresAt: null } : {}) }
}

/** Choosing a mode turns Autopilot on; choosing Off turns it off and keeps the saved mode. */
export function autopilotStatusInput(row: Pick<AutopilotRow, 'workspaceId' | 'active' | 'expiresAt'>, next: AutopilotStatus, nowMs: number): { readonly workspaceId: string; readonly enabled: boolean; readonly mode?: AutopilotMode; readonly expiresAt?: null } {
  if (next === 'off') return { workspaceId: row.workspaceId, enabled: false }
  return row.active ? { workspaceId: row.workspaceId, enabled: true, mode: next } : { ...autopilotToggleInput(row, nowMs), mode: next }
}
export const autopilotStateText = (row: Pick<AutopilotRow, 'active' | 'enabled' | 'mode' | 'viaAll'>): string => {
  const status = autopilotStatus(row)
  return status === 'off' ? (row.enabled ? 'Off (expired or the owner changed)' : 'Off') : autopilotStatusLabel(status) + (row.viaAll === true ? ' · all workspaces' : '')
}
export const autoCardNote = (confirmedBy: string | undefined): string =>
  confirmedBy === undefined ? 'Done automatically by Autopilot.' : `Done automatically on behalf of ${confirmedBy}.`
export const autopilotThreadId = (ownerUserId: string): string => `${AUTOPILOT_THREAD_PREFIX}${ownerUserId}`
export const pendingBadgeLabel = (count: number): string => `${count} waiting for you`
