// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, jest, test } from 'bun:test'
import { SIDEBAR_IDLE_MS, SIDEBAR_LEAVE_MS, loadSidebarAutoHide, saveSidebarAutoHide, watchSidebarIdle } from '../src/desktop/renderer/sidebarAutoHide.js'

afterEach(() => { jest.useRealTimers() })

function watch(inUse = () => false) {
  jest.useFakeTimers()
  const events = new EventTarget()
  let hidden = 0
  const stop = watchSidebarIdle({ events, isSidebarEvent: e => (e as CustomEvent).detail === 'side', inUse, onIdle: () => { hidden++ } })
  return { stop, count: () => hidden, use: (type: string, where = 'side') => events.dispatchEvent(new CustomEvent(type, { detail: where })) }
}

test('the panel hides once after a minute without use', () => {
  const w = watch()
  jest.advanceTimersByTime(SIDEBAR_IDLE_MS - 1); expect(w.count()).toBe(0)
  jest.advanceTimersByTime(1); expect(w.count()).toBe(1)
  w.use('pointermove'); jest.advanceTimersByTime(SIDEBAR_IDLE_MS * 3); expect(w.count()).toBe(1)
})

test('using the panel starts the minute again; working elsewhere does not', () => {
  const w = watch()
  for (const type of ['pointermove', 'pointerdown', 'wheel', 'keydown', 'input', 'focusin', 'dragover']) { jest.advanceTimersByTime(50_000); w.use(type) }
  expect(w.count()).toBe(0)
  jest.advanceTimersByTime(50_000); w.use('keydown', 'composer'); w.use('pointermove', 'composer')
  jest.advanceTimersByTime(9_999); expect(w.count()).toBe(0)
  jest.advanceTimersByTime(1); expect(w.count()).toBe(1)
})

test('an open menu or search keeps the panel, then it gets a full minute', () => {
  let busy = true
  const w = watch(() => busy)
  jest.advanceTimersByTime(SIDEBAR_IDLE_MS * 2); expect(w.count()).toBe(0)
  busy = false
  jest.advanceTimersByTime(SIDEBAR_IDLE_MS - 1); expect(w.count()).toBe(0)
  jest.advanceTimersByTime(1); expect(w.count()).toBe(1)
})

test('closing the panel or turning the option off cancels the wait', () => {
  const w = watch(); w.stop()
  jest.advanceTimersByTime(SIDEBAR_IDLE_MS * 2); expect(w.count()).toBe(0)
})

test('the slide out is over before the panel is taken away, and is left out with reduced motion', async () => {
  const css = await Bun.file(new URL('../src/desktop/renderer/atelier.css', import.meta.url)).text()
  const rule = css.split('\n').find(line => line.includes('#session-sidebar[data-leaving]')) ?? ''
  expect(rule).toStartWith('@media (prefers-reduced-motion:no-preference)')
  // It plays while the window counts as idle, which pauses every other animation.
  expect(rule).toContain('animation-play-state:running!important')
  const seconds = Number(/side-leave ([\d.]+)s/.exec(rule)?.[1])
  expect(seconds).toBeGreaterThan(0)
  expect(seconds * 1000).toBeLessThan(SIDEBAR_LEAVE_MS)
})

test('auto-hide is on until it is turned off, and the choice is kept', () => {
  const had = Object.getOwnPropertyDescriptor(globalThis, 'localStorage'), saved = new Map<string, string>()
  Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: { getItem: (k: string) => saved.get(k) ?? null, setItem: (k: string, v: string) => { saved.set(k, v) } } })
  try {
    expect(loadSidebarAutoHide()).toBe(true)
    saveSidebarAutoHide(false); expect(loadSidebarAutoHide()).toBe(false)
    saveSidebarAutoHide(true); expect(loadSidebarAutoHide()).toBe(true)
  } finally { if (had) Object.defineProperty(globalThis, 'localStorage', had); else Reflect.deleteProperty(globalThis, 'localStorage') }
})
