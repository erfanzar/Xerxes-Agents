// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { wakeMatches, type WakeName } from '../wake.js'

export interface WakeScope { owner: number; background: boolean; name: WakeName }
export function wakeAllowed(scope: WakeScope, state: {
  blocked: boolean; permission: string; foreground: number | undefined; selected: boolean
}): boolean {
  if (state.blocked || !state.selected) return false
  // A background probe must never cause a permission prompt.
  if (scope.background) return state.permission === 'granted'
  return scope.owner === state.foreground && (state.permission === 'granted' || state.permission === 'not-determined')
}

/** A single capture owner, with a one-use match. Keep a revoked lease until
 * the renderer acknowledges closing the device, or its document goes away. */
export function createWakeGate(allowed: (scope: WakeScope) => boolean, reset: (owner: number) => void) {
  let generation = 0
  let lease: (WakeScope & { token: number; controller: AbortController; matchedUntil: number; busy: boolean }) | undefined
  function revoke() {
    if (!lease || lease.controller.signal.aborted) return
    lease.controller.abort(); reset(lease.owner)
  }
  function recheck() { if (lease && !allowed(lease)) revoke() }
  function current(owner: number, token: unknown) {
    recheck()
    return lease && !lease.controller.signal.aborted && lease.owner === owner && lease.token === token ? lease : undefined
  }
  return {
    revoke, recheck,
    release(owner: number, token?: unknown) {
      if (lease?.owner !== owner || (token !== undefined && token !== lease.token)) return
      lease.controller.abort(); lease = undefined
    },
    acquire(scope: WakeScope) {
      recheck()
      if (!allowed(scope)) return false
      if (lease && (lease.owner !== scope.owner || lease.controller.signal.aborted || lease.background !== scope.background || lease.name !== scope.name)) return false
      lease ??= { ...scope, token: ++generation, controller: new AbortController(), matchedUntil: 0, busy: false }
      return lease.token
    },
    async recognize(owner: number, token: unknown, transcribe: (signal: AbortSignal) => Promise<string | boolean>) {
      const active = current(owner, token)
      if (!active || active.busy || active.matchedUntil > Date.now()) return ''
      active.busy = true
      try {
        const signal = AbortSignal.any([active.controller.signal, AbortSignal.timeout(6000)])
        const words = await transcribe(signal)
        if (signal.aborted || current(owner, token) !== active || typeof words !== 'string' || !wakeMatches(words, active.name)) return ''
        active.matchedUntil = Date.now() + 3000
        return words
      } finally { active.busy = false }
    },
    claim(owner: number, token: unknown, background: boolean) {
      const active = current(owner, token)
      if (!active || active.matchedUntil <= Date.now() || active.background !== background) return false
      lease = undefined; active.controller.abort(); return true
    },
  }
}
