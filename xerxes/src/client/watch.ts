// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { plural } from './format.js'
import type { WatchAnomalyKind, WatchRow, WatchStats } from './hubTypes.js'

/** Shared Watch wording, interval presets, and fact formatters for Desktop and Mobile. Browser-safe. */

export const WATCH_EXPLANATION = 'The Hub reads every step of a watched run at no model cost. XERXES wakes only when something looks wrong (a loop, a stall, repeated test failures, an error burst, a full context or a blocked goal), or at the review interval you pick.'
export const WATCH_STRIP_NOTE = 'Read live from every step of the run, at no model cost.'
export const WATCH_READ_ONLY_NOTE = 'Only the Hub owner can change Watch. This is how it is set now.'
export const WATCH_EMPTY_NOTE = 'No task is being watched. Pick a task below to start.'
export const WATCH_NO_TASKS_NOTE = 'No task to watch yet. Tasks from your workspaces show up here.'
export const WATCH_REVIEW_PRESETS: readonly number[] = [5, 15, 30, 60]

export interface WatchReviewOption { readonly value: string; readonly label: string }
export interface WatchFact { readonly key: string; readonly text: string; readonly tone: 'plain' | 'bad' }

export const reviewValueOf = (minutes: number | null): string => (minutes === null ? 'off' : String(minutes))
export const reviewMinutesOf = (value: string): number | null => {
  if (value === 'off') return null
  const m = Number(value)
  return Number.isInteger(m) ? m : null
}

export function watchReviewOptions(current: number | null): readonly WatchReviewOption[] {
  const minutes = current !== null && !WATCH_REVIEW_PRESETS.includes(current) ? [...WATCH_REVIEW_PRESETS, current].sort((a, b) => a - b) : [...WATCH_REVIEW_PRESETS]
  return [{ value: 'off', label: 'Off' }, ...minutes.map(m => ({ value: String(m), label: `${m} min` }))]
}

const ANOMALY_LABELS: Readonly<Record<WatchAnomalyKind, string>> = {
  loop: 'Looping', stall: 'Stalled', test_fail_repeat: 'Tests keep failing',
  error_burst: 'Many errors', context_high: 'Context almost full', goal_blocked: 'Goal blocked',
}

export const anomalyLabel = (kind: WatchAnomalyKind): string => ANOMALY_LABELS[kind]
export const watchStateText = (row: Pick<WatchRow, 'active' | 'enabled'>): string =>
  row.active ? 'Watching' : row.enabled ? 'Off (expired or the owner changed)' : 'Off'
export const watchChipText = (rows: readonly WatchRow[]): string | undefined => {
  const active = rows.filter(r => r.active).length
  return active === 0 ? undefined : `Watching · ${plural(active, 'task')}`
}
export const watchContextPercent = (stats: Pick<WatchStats, 'contextTokens' | 'maxContext'>): number | null =>
  stats.contextTokens === null || stats.maxContext === null || stats.maxContext <= 0 ? null : Math.min(100, Math.round((stats.contextTokens / stats.maxContext) * 100))

export function activityAgo(iso: string | null, nowMs: number): string {
  if (iso === null) return 'no activity yet'
  const then = Date.parse(iso)
  if (!Number.isFinite(then)) return 'unknown'
  const s = Math.max(0, Math.round((nowMs - then) / 1000))
  if (s < 5) return 'just now'
  if (s < 60) return `${s} s ago`
  const m = Math.floor(s / 60)
  if (m < 60) return `${m} min ago`
  const h = Math.floor(m / 60)
  return h < 24 ? `${h} h ago` : `${Math.floor(h / 24)} d ago`
}

export function watchFacts(stats: WatchStats): readonly WatchFact[] {
  const facts: WatchFact[] = [
    { key: 'edits', text: plural(stats.edits, 'edit'), tone: 'plain' },
    { key: 'tools', text: plural(stats.toolCalls, 'tool call'), tone: 'plain' },
  ]
  if (stats.toolFailures > 0) facts.push({ key: 'failures', text: `${stats.toolFailures} failed`, tone: 'bad' })
  if (stats.errors > 0) facts.push({ key: 'errors', text: plural(stats.errors, 'error'), tone: 'bad' })
  if (stats.tests.runs > 0) facts.push({ key: 'tests', text: `tests: ${plural(stats.tests.runs, 'run')}, ${stats.tests.passed} passed, ${stats.tests.failed} failed`, tone: stats.tests.last === 'fail' ? 'bad' : 'plain' })
  if (stats.agents.total > 0) facts.push({ key: 'agents', text: `${stats.agents.running}/${stats.agents.total} agents running`, tone: 'plain' })
  const ctx = watchContextPercent(stats)
  if (ctx !== null) facts.push({ key: 'context', text: `context ${ctx}%`, tone: ctx >= 90 ? 'bad' : 'plain' })
  if (stats.repeatedCall !== null) facts.push({ key: 'repeated', text: `repeated ${stats.repeatedCall.name} ×${stats.repeatedCall.count}`, tone: 'bad' })
  return facts
}

export const reviewText = (minutes: number | null): string => (minutes === null ? 'No reviews' : `Review every ${minutes} min`)

export function watchCardRows(rows: readonly WatchRow[]): readonly WatchRow[] {
  const rank = (r: WatchRow): number => ((r.stats?.anomalies.length ?? 0) > 0 ? 0 : r.active ? 1 : 2)
  return rows.filter(r => r.enabled).sort((a, b) => rank(a) - rank(b) || a.title.localeCompare(b.title) || a.taskId.localeCompare(b.taskId))
}
