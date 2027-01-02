// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'
import { alignLoops, MOTION_BEAT_MS } from '../src/desktop/renderer/motionBeat.js'

const renderer = join(import.meta.dir, '../src/desktop/renderer')
const css = (await Promise.all(['atelier', 'layout', 'vibes', 'desk'].map(f => Bun.file(join(renderer, `${f}.css`)).text()))).join('\n')

// Share of the cycle that one steps() run covers: steps apply between each pair of keyframes, not to the whole cycle.
const LOOPS: Record<string, number> = {
  'live-text-shine': 0.75, 't3-live-shine': 0.75, 'x-ping': 0.8, 'xerxes-dot-pulse': 0.25, 'studio-dot-grid': 0.25,
  'desk-turn': 1, 'desk-stop-ring': 1, 'x-stop-ring': 1, 'x-shine': 1, 'x-aurora': 1,
}

test('every loop that runs for a whole turn steps on the shared beat', () => {
  for (const [name, share] of Object.entries(LOOPS)) {
    const uses = [...css.matchAll(new RegExp(`animation:${name} ([^;}]*infinite)`, 'g'))].map(m => m[1]!)
    expect(uses.length, name).toBeGreaterThan(0)
    for (const use of uses) {
      const parts = /^([\d.]+)s steps\((\d+),end\) infinite$/.exec(use)
      expect(parts, `${name}: ${use}`).not.toBeNull()
      expect(Number(parts![1]) * 1000 * share / Number(parts![2]), name).toBeCloseTo(MOTION_BEAT_MS, 6)
    }
  }
})

test('loops move onto the beat; one-off, cancelled and paused animations are left alone', async () => {
  const fake = (startTime: number | null, iterations = Infinity, ready: Promise<unknown> = Promise.resolve()) =>
    ({ startTime, ready, effect: { getTiming: () => ({ iterations }) } }) as unknown as Animation
  const loop = fake(1234), late = fake(1271), once = fake(1234, 1), paused = fake(null), cancelled = fake(1234, Infinity, Promise.reject(new Error('cancelled')))
  await alignLoops([loop, late, once, paused, cancelled])
  expect([loop, late, once, paused, cancelled].map(a => a.startTime)).toEqual([1200, 1300, 1234, null, 1234])
})
