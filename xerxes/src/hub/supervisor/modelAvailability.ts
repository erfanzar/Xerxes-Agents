// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export class ModelUnavailableError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'ModelUnavailableError'
  }
}

export const DEFAULT_MODEL_RETRY_MS = 30_000

export interface ModelAvailabilityTimers { set(run: () => void, ms: number): unknown; clear(handle: unknown): void }

const REAL_TIMERS: ModelAvailabilityTimers = {
  set: (run, ms) => setTimeout(run, ms),
  clear: handle => clearTimeout(handle as ReturnType<typeof setTimeout>),
}

export class ModelAvailability {
  private readonly waiters = new Set<() => void>()
  private readonly retryMs: number
  private readonly timers: ModelAvailabilityTimers

  constructor(options: { readonly retryMs?: number; readonly timers?: ModelAvailabilityTimers } = {}) {
    this.retryMs = Math.max(1, options.retryMs ?? DEFAULT_MODEL_RETRY_MS)
    this.timers = options.timers ?? REAL_TIMERS
  }

  get waiting(): number { return this.waiters.size }

  notify(): void { for (const wake of [...this.waiters]) wake() }

  wait(signal?: AbortSignal): Promise<void> {
    if (signal?.aborted) return Promise.reject(signal.reason)
    return new Promise<void>((resolve, reject) => {
      let handle: unknown
      const finish = (): void => { this.waiters.delete(wake); this.timers.clear(handle); signal?.removeEventListener('abort', onAbort) }
      const wake = (): void => { finish(); resolve() }
      const onAbort = (): void => { finish(); reject(signal!.reason) }
      this.waiters.add(wake)
      handle = this.timers.set(wake, this.retryMs)
      signal?.addEventListener('abort', onAbort, { once: true })
    })
  }
}
