// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { pageIsInactive } from './pageVisibility.js'

export interface ListPoll { request(key: string, force?: boolean): boolean; resume(): boolean }
export interface ListPollOptions { readonly pauseWhenInactive?: boolean; readonly isPaused?: () => boolean }

export function createListPoll<T>(fetch: (key: string) => Promise<T>, apply: (value: T) => void, fail: (error: unknown) => void, options?: ListPollOptions): ListPoll {
  let inflight: string | null = null, current = '', deferredKey: string | null = null
  const paused = (): boolean => (options?.isPaused ? options.isPaused() : options?.pauseWhenInactive ? pageIsInactive() : false)
  const start = (key: string, force = false): boolean => {
    current = key
    if (!force && paused()) { deferredKey = key; return false }
    if (inflight === key) return false
    deferredKey = null; inflight = key
    void fetch(key)
      .then(v => { if (current === key) apply(v) }, e => { if (current === key) fail(e) })
      .finally(() => { if (inflight === key) inflight = null })
    return true
  }
  return { request: (key, force = false) => start(key, force), resume: () => (deferredKey === null || paused() ? false : start(deferredKey, false)) }
}
