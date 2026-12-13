// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { isActive, recentOutcomes, type ActivityRow } from '../opentui/useActivity.js'

export type BackgroundDockTone = 'active' | 'done' | 'failed'
export interface BackgroundDockItem { readonly id: string; readonly clock: string; readonly command: string; readonly stateLabel: string; readonly tone: BackgroundDockTone; readonly row: ActivityRow }
export interface BackgroundDockSelection { readonly visible: readonly BackgroundDockItem[]; readonly activeCount: number; readonly hiddenCount: number }

export function formatClockTimestamp(timestampMs: number | null | undefined): string {
  if (typeof timestampMs !== 'number' || !Number.isFinite(timestampMs) || timestampMs <= 0) return ''
  const d = new Date(timestampMs)
  if (Number.isNaN(d.getTime())) return ''
  const p = (n: number) => String(n).padStart(2, '0')
  return `[${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}]`
}

const effectiveState = (row: ActivityRow) => (row.kind === 'schedule' ? row.lastState ?? row.state : row.state)

export function backgroundDockTone(row: ActivityRow): BackgroundDockTone {
  if (isActive(row)) return 'active'
  const st = effectiveState(row)
  return st === 'failed' || st === 'interrupted' ? 'failed' : 'done'
}

export function backgroundDockStateLabel(row: ActivityRow): string {
  if (row.state === 'running' || row.state === 'watching') return row.state
  if (row.state === 'cancelling') return 'stopping'
  const st = effectiveState(row)
  return st === 'failed' || st === 'interrupted' ? 'failed' : st === 'cancelled' ? 'stopped' : 'done'
}

export const backgroundDockSummary = (row: ActivityRow): string =>
  row.title.replace(/\s+/g, ' ').trim() || row.detail.replace(/\s+/g, ' ').trim() || row.kind

export function selectDockBackgroundTasks(rows: readonly ActivityRow[], now: number, maxRows: number): BackgroundDockSelection {
  const active = rows.filter(isActive).sort((a, b) => (b.startedAt ?? 0) - (a.startedAt ?? 0))
  const activeIds = new Set(active.map(r => r.id))
  const endOf = (r: ActivityRow) => (r.kind === 'schedule' ? r.lastEndedAt ?? 0 : r.endedAt ?? 0)
  const recent = recentOutcomes([...rows], now).filter(r => !activeIds.has(r.id)).sort((a, b) => endOf(b) - endOf(a))
  const combined = [...active, ...recent]
  const visible = combined.slice(0, Math.max(0, Math.floor(maxRows))).map(row => ({
    id: row.id,
    clock: formatClockTimestamp(row.startedAt ?? (row.kind === 'schedule' ? row.lastEndedAt : row.endedAt)),
    command: backgroundDockSummary(row),
    stateLabel: backgroundDockStateLabel(row),
    tone: backgroundDockTone(row),
    row,
  }))
  return { visible, activeCount: active.length, hiddenCount: Math.max(0, combined.length - visible.length) }
}
