// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'
import { VoiceOrb } from '../src/client/VoiceOrb.js'
import { CANVAS_TO_BALL, displayMeter, lensLattice, lensLight, lensMood, micLevel, orbAnimating, orbMotion, smoothMeter, waveBars } from '../src/client/voiceOrbMotion.js'

test('desktop lens: dots stay inside the glass, light is bounded, and each state reads differently', () => {
  const small = lensLattice(60), big = lensLattice(500)
  expect(big.dots.length).toBeGreaterThan(small.dots.length)
  for (const lens of [small, big]) for (const d of lens.dots) {
    expect(d.r).toBeLessThan(1); expect(d.mask).toBeGreaterThanOrEqual(0); expect(d.mask).toBeLessThanOrEqual(1)
  }
  const states = ['idle', 'hearing', 'working', 'speaking', 'error'] as const
  const total = (state: typeof states[number], level: number, phase = 1.3) => {
    const mood = lensMood(state, orbMotion(state, level).energy)
    return big.dots.reduce((n, d) => { const p = lensLight(d, phase, mood, 0.7); expect(p).toBeGreaterThanOrEqual(0); expect(p).toBeLessThanOrEqual(1); return n + p }, 0)
  }
  for (const state of states) for (const level of [0, 0.5, 1]) total(state, level)
  // Quiet is dim, the voice lights it, louder is brighter, and working sweeps its bands.
  expect(total('idle', 0)).toBeLessThan(total('hearing', 0.5))
  expect(total('hearing', 1)).toBeGreaterThan(total('hearing', 0))
  expect(total('working', 0)).toBeGreaterThan(total('idle', 0))
  // The light moves as the phase advances.
  const mood = lensMood('hearing', 0.8), d = big.dots[Math.floor(big.dots.length / 3)]!
  expect(lensLight(d, 0, mood, 0)).not.toEqual(lensLight(d, 1, mood, 0))
})

test('raw RMS: room floor gated, normal speech spans the upper meter without hard clipping', () => {
  const atDb = (db: number) => Float32Array.of(10 ** (db / 20), -(10 ** (db / 20)))
  expect(micLevel(new Float32Array(128))).toBe(0)
  expect(micLevel(atDb(-50))).toBeLessThan(0.05)
  expect(micLevel(atDb(-24))).toBeGreaterThan(0.6)
  expect(micLevel(atDb(-12))).toBeLessThan(0.9)
  expect(micLevel(atDb(-12))).toBeGreaterThan(micLevel(atDb(-24)))
  expect(micLevel(atDb(0))).toBe(1)
  expect(micLevel(Float32Array.of(NaN))).toBe(0)
})

test('meter attack and release time constants are independent of frame rate', () => {
  expect(smoothMeter(0, 1, 0.04)).toBeCloseTo(1 - 1 / Math.E, 5)
  expect(smoothMeter(1, 0, 0.25)).toBeCloseTo(1 / Math.E, 5)
  expect(smoothMeter(smoothMeter(1, 0, 0.05), 0, 0.2)).toBeCloseTo(smoothMeter(1, 0, 0.25), 6)
})

test('waveform retains angular peaks from the actual PCM instead of repeating an RMS pattern', () => {
  expect(waveBars(Float32Array.of(-0.2, 0.4, 0, 0, -0.8, 0), 3)).toEqual([0.5, 0, 1])
  expect(waveBars(Float32Array.of(-0.8, 0, 0.4, -0.2, 0, 0), 3)).toEqual([1, 0.5, 0])
  expect(waveBars(new Float32Array(6), 3)).toEqual([0, 0, 0])
})

test('level-only and Reduce Motion both keep quiet and loud visibly distinct; idle and reduced motion freeze drift', () => {
  for (const reduced of [true, false]) {
    for (const state of ['hearing', 'working', 'idle', 'speaking'] as const) {
      const soft = orbMotion(state, displayMeter(.14, reduced)), loud = orbMotion(state, displayMeter(.83, reduced))
      expect(loud.energy - soft.energy).toBeGreaterThan(.25)
      expect(orbAnimating(state, true, reduced)).toBe(false)
      if (reduced || state === 'idle') expect(orbAnimating(state, false, reduced)).toBe(false)
    }
  }
  expect(displayMeter(.82, true)).toEqual(displayMeter(.86, true))
  expect(displayMeter(.82, false)).not.toEqual(displayMeter(.86, false))
  expect(CANVAS_TO_BALL).toBe(1.4)
  expect(renderToStaticMarkup(<VoiceOrb state="working" level={.7}/>).match(/<canvas\b/g)).toHaveLength(1)
})
