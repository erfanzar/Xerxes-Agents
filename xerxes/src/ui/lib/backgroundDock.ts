// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { isActive, recentOutcomes, type ActivityRow } from '../opentui/useActivity.js'

export type BackgroundDockTone = 'active' | 'done' | 'failed'

export interface BackgroundDockItem {
  readonly id: string
  readonly clock: string
  readonly command: string
  readonly stateLabel: string
  readonly tone: BackgroundDockTone
  readonly row: ActivityRow
}

export interface BackgroundDockSelection {
  readonly visible: readonly BackgroundDockItem[]
  readonly activeCount: number
  readonly hiddenCount: number
}

/** Format a Unix millisecond timestamp as `[HH:MM:SS]` in local 24-hour time. */
export function formatClockTimestamp(timestampMs: number | null | undefined): string {
  if (typeof timestampMs !== 'number' || !Number.isFinite(timestampMs) || timestampMs <= 0) {
    return ''
  }
  const date = new Date(timestampMs)
  if (Number.isNaN(date.getTime())) {
    return ''
  }
  const hh = String(date.getHours()).padStart(2, '0')
  const mm = String(date.getMinutes()).padStart(2, '0')
  const ss = String(date.getSeconds()).padStart(2, '0')
  return `[${hh}:${mm}:${ss}]`
}

export function backgroundDockTone(row: ActivityRow): BackgroundDockTone {
  if (isActive(row)) return 'active'
  const effectiveState = row.kind === 'schedule' ? row.lastState ?? row.state : row.state
  if (effectiveState === 'failed' || effectiveState === 'interrupted') return 'failed'
  return 'done'
}

export function backgroundDockStateLabel(row: ActivityRow): string {
  if (row.state === 'running') return 'running'
  if (row.state === 'watching') return 'watching'
  if (row.state === 'cancelling') return 'stopping'
  const effectiveState = row.kind === 'schedule' ? row.lastState ?? row.state : row.state
  if (effectiveState === 'failed' || effectiveState === 'interrupted') return 'failed'
  if (effectiveState === 'cancelled') return 'stopped'
  return 'done'
}

export function backgroundDockSummary(row: ActivityRow): string {
  const primary = row.title.replace(/\s+/g, ' ').trim()
  if (primary) return primary
  return row.detail.replace(/\s+/g, ' ').trim() || row.kind
}

/**
 * Select live background tasks (running shells, watchers, scheduled runs, and
 * briefly-visible recent completions/failures) for the composer live dock.
 */
export function selectDockBackgroundTasks(
  rows: readonly ActivityRow[],
  now: number,
  maxRows: number
): BackgroundDockSelection {
  const active = rows
    .filter(isActive)
    .sort((a, b) => (b.startedAt ?? 0) - (a.startedAt ?? 0))

  const activeIds = new Set(active.map(row => row.id))
  const recent = recentOutcomes([...rows], now)
    .filter(row => !activeIds.has(row.id))
    .sort((a, b) => {
      const endA = a.kind === 'schedule' ? a.lastEndedAt ?? 0 : a.endedAt ?? 0
      const endB = b.kind === 'schedule' ? b.lastEndedAt ?? 0 : b.endedAt ?? 0
      return endB - endA
    })

  const combined = [...active, ...recent]
  const cap = Math.max(0, Math.floor(maxRows))
  const visible = combined.slice(0, cap).map(row => ({
    id: row.id,
    clock: formatClockTimestamp(row.startedAt ?? (row.kind === 'schedule' ? row.lastEndedAt : row.endedAt)),
    command: backgroundDockSummary(row),
    stateLabel: backgroundDockStateLabel(row),
    tone: backgroundDockTone(row),
    row
  }))

  return {
    visible,
    activeCount: active.length,
    hiddenCount: Math.max(0, combined.length - visible.length)
  }
}
