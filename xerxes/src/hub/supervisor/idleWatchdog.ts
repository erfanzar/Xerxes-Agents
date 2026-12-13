// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const DEFAULT_TURN_IDLE_MS = 30 * 60_000
export const MIN_TURN_IDLE_MS = 60_000

export class IdleTimeoutError extends Error {
  constructor(readonly idleMs: number) {
    super(`no model or tool activity for ${Math.round(idleMs / 1000)} seconds`)
    this.name = 'IdleTimeoutError'
  }
}

export function normalizeIdleMs(value: number | undefined): number {
  if (value === undefined) return DEFAULT_TURN_IDLE_MS
  return !Number.isFinite(value) || value <= 0 ? Number.POSITIVE_INFINITY : value
}

export function idleMsFromEnvironment(raw: string | undefined): number | undefined {
  const value = raw?.trim().toLowerCase()
  if (!value) return undefined
  if (value === 'off' || value === '0') return Number.POSITIVE_INFINITY
  if (!/^\d+$/.test(value)) return undefined
  const parsed = Number(value)
  return Number.isSafeInteger(parsed) ? Math.max(MIN_TURN_IDLE_MS, parsed) : undefined
}

export interface IdleWatchdog { touch(): void; stop(): void }
export interface IdleTimers { set(run: () => void, ms: number): unknown; clear(handle: unknown): void }

const REAL_TIMERS: IdleTimers = {
  set: (run, ms) => setTimeout(run, ms),
  clear: handle => clearTimeout(handle as ReturnType<typeof setTimeout>),
}

export function startIdleWatchdog(controller: AbortController, idleMs: number, timers: IdleTimers = REAL_TIMERS): IdleWatchdog {
  if (!Number.isFinite(idleMs)) return { touch() {}, stop() {} }
  let handle: unknown
  let stopped = false
  const arm = (): void => {
    if (handle !== undefined) timers.clear(handle)
    handle = timers.set(() => {
      handle = undefined
      if (!stopped && !controller.signal.aborted) controller.abort(new IdleTimeoutError(idleMs))
    }, idleMs)
  }
  arm()
  return {
    touch() { if (!stopped && !controller.signal.aborted) arm() },
    stop() { stopped = true; if (handle !== undefined) timers.clear(handle); handle = undefined },
  }
}
