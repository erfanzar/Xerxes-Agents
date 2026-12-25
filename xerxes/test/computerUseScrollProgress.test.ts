// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import type { CaptureResult, ScrollRequest } from '../src/tools/computerUse/backend.js'
import { InputRefused } from '../src/tools/computerUse/inputSafety.js'
import { ScrollProgress } from '../src/tools/computerUse/scrollProgress.js'

const down: ScrollRequest = { dx: 0, dy: 400, x: 400, y: 310, captureAfter: false }
const up = { ...down, dy: -400 }
const image = (pngB64: string): CaptureResult => ({
  mode: 'som', width: 900, height: 600, app: 'Reader', windowTitle: 'Private title', pngB64,
  elements: [{ index: 1, role: 'AXButton', label: 'Private label' }],
})
const bar = (value: string | number, pixels: string): CaptureResult => ({
  ...image(pixels), elements: [{ index: 1, role: 'AXScrollBar', attributes: { value, frame: [882, 0, 18, 600] } }],
})
function step(progress: ScrollProgress, request: ScrollRequest, capture: CaptureResult) {
  progress.before(request)
  progress.sent(request)
  return progress.observe(capture)
}

test('only acknowledged attempts count; recaptures neither accumulate nor clear a stationary refusal', () => {
  const p = new ScrollProgress(), a = image('cGl4ZWxz')
  p.observe(a)
  for (let i = 0; i < 4; i++) { p.before(down); expect(p.observe(a)).toBeUndefined() }
  expect(step(p, down, a)).toMatch(/unchanged|no .*change/i)
  p.observe(a)
  expect(step(p, { ...down, dy: 455, x: 407, captureAfter: true }, a)).toMatch(/find|search/i)
  for (let i = 0; i < 4; i++) {
    p.observe(a)
    expect(() => p.before({ ...down, y: 300 })).toThrow(InputRefused)
  }
  expect(JSON.stringify(p)).not.toMatch(/Private|cGl4ZWxz/)
  p.observe(image('bmV3')) // delayed progress without another dispatch
  expect(() => p.before(down)).not.toThrow()
})

test('an endpoint allows reversing, changing pane, element or axis, or resetting', () => {
  const p = new ScrollProgress(), end = bar('1.0', 'AAAA')
  p.observe(end)
  step(p, down, end)
  expect(step(p, down, end)).toMatch(/100%|bottom/i)
  expect(() => p.before(down)).toThrow(InputRefused)
  p.before({ ...down, x: 120 })
  p.before({ dx: 0, dy: 400, element: 2, captureAfter: true })
  p.before({ ...down, dx: 300, dy: 0 })
  expect(step(p, up, bar(0.7, 'BBBB'))).toBeUndefined()
  p.before(down)
  step(p, up, bar(0.7, 'BBBB'))
  step(p, up, bar(0.7, 'BBBB'))
  expect(() => p.before(up)).toThrow(InputRefused)
  p.reset()
  p.observe(bar(0.7, 'BBBB'))
  p.before(up)
})

test('alternating signs cannot retry a stationary view forever', () => {
  const p = new ScrollProgress(), a = image('AAAA')
  p.observe(a)
  step(p, down, a)
  step(p, up, a)
  expect(() => p.before(down)).toThrow(InputRefused)
  expect(() => p.before(up)).toThrow(InputRefused)
})

test('A-B-A is a backtrack; A-B-A-B at reliable AX positions catches the next return even with noisy images', () => {
  const p = new ScrollProgress()
  p.observe(bar('0.2', 'AAAA'))
  expect(step(p, down, bar(0.5, 'BBBB'))).toBeUndefined()
  p.observe(bar('0.5', 'BBCD')) // a fresh screenshot, still at the same observed position
  expect(step(p, { ...up, x: 408 }, bar(0.202, 'CCCC'))).toBeUndefined()
  const b = bar('0.497', 'DDDD')
  expect(step(p, { ...down, dy: 420, y: 304 }, b)).toMatch(/cycle|alternat|back and forth/i)
  p.observe(bar(0.497, 'DDDE'))
  expect(() => p.before({ ...up, dy: -430, x: 402 })).toThrow(InputRefused)
  expect(step(p, down, bar(0.6, 'EEEE'))).toBeUndefined()
})

test('small forward steps and changing images under a static sidebar are not cycles', () => {
  const p = new ScrollProgress()
  p.observe(bar(0.5, 'AAAA'))
  for (const n of [0.501, 0.502, 0.503, 0.504]) expect(step(p, down, bar(n, 'AAAA'))).toBeUndefined()
  for (const pixels of ['BBBB', 'CCCC', 'DDDD', 'EEEE']) expect(step(p, down, bar(0.504, pixels))).toBeUndefined()
})

test('scrolling up at the top of a long static document stops despite screenshot noise, not on other panes', () => {
  const p = new ScrollProgress()
  const page = (pixels: string): CaptureResult => {
    const capture = bar('0', pixels)
    return { ...capture, elements: [{ role: 'AXStaticText', index: 13, label: 'README'.repeat(90) }, ...capture.elements ?? []] }
  }
  p.observe(page('AAAA'))
  expect(step(p, up, page('BBBB'))).toMatch(/top|0%/)
  step(p, up, page('CCCC'))
  p.observe(page('DDDD'))
  expect(() => p.before({ ...up, dy: -160 })).toThrow(InputRefused)
  p.before(down)
  p.before({ ...up, x: 600 })
  p.observe({ ...page('EEEE'), elements: [{ role: 'AXStaticText', index: 13, label: 'New content'.repeat(50) }, ...bar(0, 'EEEE').elements ?? []] })
  p.before(up)
})

test('changing images beat static AX chrome; repeated images still expose a loop', () => {
  const p = new ScrollProgress()
  p.observe(image('AAAA'))
  for (const pixels of ['BBBB', 'CCCC', 'DDDD', 'EEEE', 'FFFF', 'GGGG']) {
    expect(step(p, down, image(pixels))).toBeUndefined()
  }
  expect(step(p, up, image('FFFF'))).toBeUndefined()
  expect(step(p, down, image('GGGG'))).toBeDefined()
  expect(() => p.before(up)).toThrow(InputRefused)
})

test('AX-only content and frame changes count, empty observations are not proof of a stuck view', () => {
  const p = new ScrollProgress()
  const ax = (label: string, y: number): CaptureResult => ({ mode: 'ax', width: 0, height: 0,
    elements: [{ index: 2, role: 'AXStaticText', label, attributes: { frame: [20, y, 150, 40] } }] })
  p.observe(ax('one', 100))
  expect(step(p, down, ax('one', 70))).toBeUndefined()
  expect(step(p, down, ax('two', 70))).toBeUndefined()
  step(p, down, ax('two', 70))
  step(p, down, ax('two', 70))
  expect(() => p.before(down)).toThrow(InputRefused)
  p.observe({ mode: 'ax', width: 0, height: 0 })
  for (let i = 0; i < 4; i++) expect(step(p, down, { mode: 'ax', width: 0, height: 0 })).toBeUndefined()
})

test('a different window or process with identical content and title starts a fresh history', () => {
  const p = new ScrollProgress()
  for (const [pid, windowId] of [[20, 1], [20, 2], [21, 2]] as const) {
    const a = { ...image('AAAA'), pid, windowId }
    p.observe(a)
    step(p, down, a)
    step(p, down, a)
    expect(() => p.before(down)).toThrow(InputRefused)
  }
})
