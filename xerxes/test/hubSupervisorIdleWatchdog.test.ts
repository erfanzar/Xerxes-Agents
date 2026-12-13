// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'

import { DEFAULT_TURN_IDLE_MS, IdleTimeoutError, MIN_TURN_IDLE_MS, idleMsFromEnvironment, normalizeIdleMs, startIdleWatchdog, type IdleTimers } from '../src/hub/supervisor/idleWatchdog.js'

function fakeTimers() {
  let now = 0, next = 1
  const pending = new Map<number, { due: number; run: () => void }>()
  const timers: IdleTimers = { set: (run, ms) => { const id = next++; pending.set(id, { due: now + ms, run }); return id }, clear: h => { pending.delete(h as number) } }
  const advance = (ms: number) => { now += ms; for (const [id, e] of [...pending]) if (e.due <= now) { pending.delete(id); e.run() } }
  return { timers, advance, pending }
}

describe('XERXES turn idle watchdog', () => {
  test('a turn with steady activity runs far past the idle window', () => {
    const clock = fakeTimers(), controller = new AbortController(), watchdog = startIdleWatchdog(controller, 1000, clock.timers)
    for (let i = 0; i < 100; i += 1) { clock.advance(900); watchdog.touch() }
    expect(controller.signal.aborted).toBe(false); watchdog.stop()
  })

  test('real silence ends the turn with an IdleTimeoutError', () => {
    const clock = fakeTimers(), controller = new AbortController()
    startIdleWatchdog(controller, 1000, clock.timers)
    clock.advance(999); expect(controller.signal.aborted).toBe(false)
    clock.advance(1); expect(controller.signal.reason).toBeInstanceOf(IdleTimeoutError)
    expect(String((controller.signal.reason as Error).message)).toContain('no model or tool activity for 1 seconds')
  })

  test('stop() leaves no timer behind, and an owner stop is never overwritten', () => {
    const clock = fakeTimers(), finished = new AbortController()
    startIdleWatchdog(finished, 1000, clock.timers).stop()
    expect(clock.pending.size).toBe(0); clock.advance(5000); expect(finished.signal.aborted).toBe(false)
    const stopped = new AbortController()
    startIdleWatchdog(stopped, 1000, clock.timers); stopped.abort(new Error('owner stopped')); clock.advance(5000)
    expect((stopped.signal.reason as Error).message).toBe('owner stopped')
  })

  test('an unbounded window sets no timer at all', () => {
    const clock = fakeTimers()
    startIdleWatchdog(new AbortController(), Number.POSITIVE_INFINITY, clock.timers).touch()
    expect(clock.pending.size).toBe(0)
  })

  test('configuration: default, off, floor, malformed', () => {
    for (const [val, want] of [[undefined, DEFAULT_TURN_IDLE_MS], [0, Number.POSITIVE_INFINITY], [Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY], [30, 30]] as const) expect(normalizeIdleMs(val)).toBe(want)
    for (const [val, want] of [[undefined, undefined], ['soon', undefined], ['off', Number.POSITIVE_INFINITY], ['0', Number.POSITIVE_INFINITY], ['5', MIN_TURN_IDLE_MS], ['3600000', 3_600_000]] as const) expect(idleMsFromEnvironment(val)).toBe(want)
  })
})
