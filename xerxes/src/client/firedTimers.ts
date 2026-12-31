// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** How long a one-shot timer may show as firing before it counts as done. */
export const TIMER_FIRING_GRACE_MS = 60_000

/** A one-shot timer whose length was never recorded counts as done after this long; agents set them in minutes. */
export const UNKNOWN_TIMER_MS = 3_600_000

/** Seconds in Antigravity's own description of a timer: "Timer: 1m 30s, Prompt: …". */
export function describedTimerSeconds(text: unknown): number | undefined {
  const m = typeof text === 'string' ? /^\s*"?Timer:\s*(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:(\d+)s)?\s*,/.exec(text) : null
  const seconds = m ? Number(m[1] ?? 0) * 3600 + Number(m[2] ?? 0) * 60 + Number(m[3] ?? 0) : 0
  return seconds > 0 ? seconds : undefined
}

/** When a one-shot timer is past due and nothing recorded its end, returns when it fired. Repeating schedules never settle. */
export function firedTimerEnd(task: {
  readonly kind?: unknown; readonly state?: unknown; readonly cronExpression?: unknown; readonly nextRunAt?: unknown
  readonly source?: unknown; readonly title?: unknown; readonly startedAt?: unknown
}, now: number): number | undefined {
  if (task.kind !== 'schedule' || task.state !== 'scheduled' || task.cronExpression) return undefined
  const due = typeof task.nextRunAt === 'string' ? Date.parse(task.nextRunAt) : undescribedEnd(task)
  return Number.isFinite(due) && now - due > TIMER_FIRING_GRACE_MS ? due : undefined
}

function undescribedEnd(task: { readonly source?: unknown; readonly title?: unknown; readonly startedAt?: unknown }): number {
  if (task.source !== 'antigravity' || typeof task.startedAt !== 'number') return NaN
  const seconds = describedTimerSeconds(task.title)
  return task.startedAt + (seconds === undefined ? UNKNOWN_TIMER_MS : seconds * 1000)
}
