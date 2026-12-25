// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'
import { createArtemisGuide, dismissArtemisGuide, showArtemisGuide } from '../src/desktop/renderer/artemisGuide.js'
import { handleGuideEscape, visibleGuideBounds } from '../src/desktop/renderer/artemisGuideView.js'
import { SettingsModal } from '../src/desktop/renderer/Overlays.js'
import { store } from '../src/desktop/renderer/store.js'
import type { ArtemisGuideHost, GuideTarget, GuideTopic } from '../src/desktop/renderer/artemisGuide.js'

function fakeGuide() {
  const target: GuideTarget<string> = { control: 'original', bounds: { left: 10, top: 20, width: 100, height: 30 } }
  const candidates = new Map<GuideTopic, readonly GuideTarget<string>[]>()
  const frames = new Set<() => void>(), timers = new Map<() => void, number>(), dismissals = new Set<() => void>()
  const draws: GuideTarget<string>[] = [], opened: string[] = []
  let markers = 0, visible = true, canOpen = true
  const run = (callbacks: Iterable<() => void>): void => { for (const fn of [...callbacks]) fn() }
  const host: ArtemisGuideHost<string> = {
    available: () => visible,
    find: topic => candidates.get(topic) ?? [],
    canOpenSettings: () => canOpen,
    openSettings: tab => { opened.push(tab); canOpen = false },
    draw: target => {
      markers++
      draws.push(target)
      return { update: next => { draws.push(next) }, dismiss: () => { markers-- } }
    },
    onDismiss: cb => { dismissals.add(cb); return () => { dismissals.delete(cb) } },
    frame: cb => {
      const tick = (): void => { frames.delete(tick); cb() }
      frames.add(tick)
      return () => { frames.delete(tick) }
    },
    timeout: (ms, cb) => {
      const tick = (): void => { timers.delete(tick); cb() }
      timers.set(tick, ms)
      return () => { timers.delete(tick) }
    },
  }
  return {
    guide: createArtemisGuide(host), target, candidates, draws, opened,
    frame: () => run(frames), timeout: () => run(timers.keys()), escape: () => run(dismissals),
    hide: () => { visible = false; run(dismissals) }, blockSettings: () => { canOpen = false },
    active: () => markers, subscriptions: () => frames.size + timers.size + dismissals.size,
    delay: () => [...timers.values()][0],
  }
}

describe('Artemis guide', () => {
  test('matches only supported requests, does not echo input or navigate on ambiguity', async () => {
    const f = fakeGuide()
    f.candidates.set('model', [f.target])
    expect(await f.guide.show(' Change the model? ')).toContain('composer')
    expect(f.active()).toBe(1)
    expect(await f.guide.show('model; send secret command')).toMatch(/only (guide|show)/i)
    expect(f.active()).toBe(0)
    f.candidates.set('voice', [f.target, { ...f.target, control: 'other' }])
    expect(await f.guide.show('voice')).toMatch(/more than one/i)
    expect(f.opened).toEqual([])
    expect(f.subscriptions()).toBe(0)
  })

  test('switches to a known Settings section if needed, waits for render, then follows the same target', async () => {
    const f = fakeGuide()
    const promise = f.guide.show('voice settings')
    expect(f.opened).toEqual(['voice'])
    expect(f.active()).toBe(0)
    expect(f.delay()).toBeLessThan(1_000)
    f.frame()
    f.candidates.set('voice', [f.target])
    f.frame()
    expect(await promise).toContain('Voice')
    expect(f.active()).toBe(1)
    expect(f.delay()).toBeGreaterThan(1_000)
    const moved = { ...f.target, bounds: { ...f.target.bounds, top: 42 } }
    f.candidates.set('voice', [moved])
    f.frame()
    expect(f.draws.at(-1)).toEqual(moved)
    f.candidates.set('voice', [{ ...moved, control: 'replacement' }])
    f.frame()
    expect(f.active()).toBe(0)
    expect(f.subscriptions()).toBe(0)
  })

  test('does not navigate when a section is already visible or another panel blocks Settings', async () => {
    const f = fakeGuide()
    f.candidates.set('permissions', [f.target])
    expect(await f.guide.show('permissions')).toContain('Settings')
    expect(f.opened).toEqual([])
    f.blockSettings()
    f.candidates.delete('permissions')
    expect(await f.guide.show('permissions')).toMatch(/not visible/i)
    expect(f.active()).toBe(0)
    expect(f.opened).toEqual([])
  })

  test('times out a missing navigation target and resolves superseded or cancelled requests', async () => {
    const f = fakeGuide()
    const noTarget = f.guide.show('permissions')
    f.timeout()
    expect(await noTarget).toMatch(/not visible/i)
    expect(f.subscriptions()).toBe(0)

    const pending = fakeGuide()
    const old = pending.guide.show('voice')
    pending.candidates.set('settings', [pending.target])
    expect(await pending.guide.show('settings')).toContain('Settings')
    expect(await old).toMatch(/dismissed/i)
    pending.guide.dismiss()
    expect(pending.subscriptions()).toBe(0)

    const cancelled = fakeGuide()
    const next = cancelled.guide.show('voice')
    cancelled.hide()
    expect(await next).toMatch(/dismissed/i)
    expect(cancelled.subscriptions()).toBe(0)
  })

  test('clears markers and all subscriptions on timeout, Escape, visibility loss or ambiguity after display', async () => {
    for (const event of ['timeout', 'escape', 'hide', 'ambiguous'] as const) {
      const f = fakeGuide()
      f.candidates.set('new-thread', [f.target])
      expect(await f.guide.show('start a new thread')).toContain('sidebar')
      if (event === 'ambiguous') {
        f.candidates.set('new-thread', [f.target, { ...f.target, control: 'different' }])
        f.frame()
      } else f[event]()
      expect(f.active()).toBe(0)
      expect(f.subscriptions()).toBe(0)
    }
  })

  test('public entry points are safe without a renderer', async () => {
    expect(await showArtemisGuide('voice')).toMatch(/Desktop/i)
    dismissArtemisGuide()
  })

  test('Settings guide selectors identify real, uniquely named navigation buttons', () => {
    const html = renderToStaticMarkup(<SettingsModal snap={{ ...store.getSnapshot(), settingsOpen: true }} />)
    for (const [id, label] of [['voice', 'Voice'], ['permissions', 'Permissions'], ['models', 'Models &amp; providers']]) {
      expect(html.match(new RegExp(`data-artemis-guide="${id}"`, 'g'))).toHaveLength(1)
      expect(html).toMatch(new RegExp(`<button[^>]+data-artemis-guide="${id}"[^>]*>.*?<span class="mtab__label">${label}</span></button>`))
    }
  })

  test('hit testing recognizes rounded buttons but rejects clipped, covered, disabled and unrendered ones', () => {
    const rect = { x: 10, y: 20, left: 10, top: 20, width: 30, height: 30, right: 40, bottom: 50, toJSON: () => ({}) }
    const rects = Object.assign([rect], { item: (i: number) => i === 0 ? rect : null })
    let hit = false, clip = false
    const point = { elementFromPoint: (x: number, y: number) => {
      hit = Math.hypot(x - 25, y - 35) <= 15 && (!clip || y > 24)
      return null
    } }
    const button: Parameters<typeof visibleGuideBounds>[0] = {
      isConnected: true, closest: () => null, matches: () => false, checkVisibility: () => true,
      getClientRects: () => rects, getBoundingClientRect: () => rect, contains: () => hit,
    }
    const view = { innerWidth: 100, innerHeight: 100 }
    expect(visibleGuideBounds(button, view, point)).toEqual({ left: 10, top: 20, width: 30, height: 30 })
    expect(visibleGuideBounds(button, { ...view, innerWidth: 38 }, point)).toBeUndefined()
    expect(visibleGuideBounds({ ...button, contains: () => false }, view, point)).toBeUndefined()
    expect(visibleGuideBounds({ ...button, matches: () => true }, view, point)).toBeUndefined()
    expect(visibleGuideBounds({ ...button, checkVisibility: () => false }, view, point)).toBeUndefined()
    expect(visibleGuideBounds({ ...button, isConnected: false }, view, point)).toBeUndefined()
    clip = true
    expect(visibleGuideBounds(button, view, point)).toBeUndefined()
  })

  test('Escape dismisses without reaching app hotkeys; ordinary and composing keys are untouched', () => {
    const events: string[] = []
    const event = { key: 'Escape', isComposing: false, defaultPrevented: false,
      preventDefault: () => { events.push('prevent') }, stopImmediatePropagation: () => { events.push('stop') } }
    const dismiss = (): void => { events.push('dismiss') }
    handleGuideEscape({ ...event, key: 'Tab' }, dismiss)
    handleGuideEscape({ ...event, isComposing: true }, dismiss)
    handleGuideEscape({ ...event, defaultPrevented: true }, dismiss)
    expect(events).toEqual([])
    handleGuideEscape(event, dismiss)
    expect(events).toEqual(['prevent', 'stop', 'dismiss'])
  })
})
