// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type VoiceOrbState = 'idle' | 'hearing' | 'working' | 'speaking' | 'error'
export const ORB_FRAME_MS = 1000 / 30
export const CANVAS_TO_BALL = 1.4
export const ORB_BACKGROUND = 'rgb(19 19 19)'
const clamp = (x: number) => Math.min(1, Math.max(0, x))
const smooth = (x: number) => clamp(x) ** 2 * (3 - 2 * clamp(x))

export function orbGrid(diameter: number) {
  const pitch = diameter < 120 ? 0.095 : 0.055
  const dots = []
  for (let i = -20; i <= 20; i++) for (let j = -20; j <= 20; j++) {
    const u = i * pitch, v = j * pitch, a = Math.hypot(u, v)
    const r = Math.sin(a)
    if (a > Math.asin(0.88)) continue
    const scale = a === 0 ? 1 : r / a
    dots.push({ u, v, x: u * scale, y: v * scale, radius: pitch * 0.3 * Math.sqrt(scale * Math.cos(a)), edge: 1 - smooth((r - 0.75) / 0.13) })
  }
  return dots
}

export function orbMotion(state: VoiceOrbState, level: number) {
  const amplitude = clamp(level)
  switch (state) {
    case 'idle': return { energy: 0.05 + amplitude * 0.7, speed: 0 }
    case 'hearing': return { energy: 0.25 + 0.75 * amplitude, speed: 12 + 16 * amplitude }
    case 'speaking': return { energy: 0.44 + 0.56 * amplitude, speed: 24 + 21 * amplitude }
    case 'working': return { energy: 0.48 + amplitude * 0.5, speed: 14 }
    case 'error': return { energy: 0.1, speed: 0 }
  }
}

export function easeEnergy(current: number, target: number, seconds: number): number {
  return target + (current - target) * Math.exp(-3 * seconds / (target > current ? 0.25 : 0.5))
}

export const orbAnimating = (state: VoiceOrbState, hidden: boolean, reduced: boolean) => !hidden && !reduced && state !== 'error' && state !== 'idle'

/** Worklet PCM is raw float audio, not the normalized fallback UI level. */
export function micLevel(samples: Float32Array): number {
  let power = 0
  for (const sample of samples) power += sample * sample
  if (!samples.length || !Number.isFinite(power)) return 0
  const rms = Math.sqrt(power / samples.length)
  return clamp((20 * Math.log10(Math.max(rms, 1e-8)) + 52) / 45)
}

export function smoothMeter(current: number, target: number, seconds: number): number {
  return target + (current - target) * Math.exp(-seconds / (target > current ? 0.04 : 0.25))
}

export const displayMeter = (level: number, reduced: boolean) => reduced ? Math.round(clamp(level) * 5) / 5 : clamp(level)

/** Peak envelope of one angular sector, normalized against this frame's peak. */
export function waveBars(samples: Float32Array, count: number): number[] {
  const bars = Array<number>(count).fill(0)
  let peak = 0
  for (let i = 0; i < samples.length; i++) {
    const index = Math.floor(i * count / samples.length), value = Math.abs(samples[i] ?? 0)
    bars[index] = Math.max(bars[index] ?? 0, value); peak = Math.max(peak, value)
  }
  return bars.map(value => peak > 0 ? value / peak : 0)
}

// Move four overlapping pools of light through angular coordinates. Only
// brightness changes. The projected grid and the glass stay fixed.
export function orbLights(t: number, speaking: number, rotation: number) {
  const band = speaking * (0.75 + 0.25 * Math.cos(t * 2.5))
  const patches = [
    [-0.56 + 0.38 * Math.sin(1.3 * t), -0.37 + 0.5 * Math.sin(1.05 * t), 0.24 + band * 0.16, 0.38, 1],
    [0.18 + 0.43 * Math.sin(t), -0.72 + 0.45 * band + 0.34 * Math.sin(1.25 * t), 0.28 + band * 0.18, 0.22, 1],
    [0.52 * Math.cos(t * 1.65), 0.16 - band * 0.44 + 0.44 * Math.sin(0.9 * t), 0.27, 0.34, 0.4 + band * 0.48 + 0.35 * Math.sin(1.7 * t)],
    [-0.22 + 0.54 * Math.sin(1.7 * t), 0.6 * Math.cos(t * 1.1), 0.33, 0.25, 0.51 + 0.36 * Math.sin(t * 1.4)],
  ] as const
  const angle = -0.4 + rotation, c = Math.cos(angle), s = Math.sin(angle)
  return (u: number, v: number) => {
    let light = 0
    for (const [x, y, width, height, strength] of patches) {
      const dx = u - x, dy = v - y
      light += strength * Math.exp(-(((dx * c - dy * s) / width) ** 2 + ((dy * c + dx * s) / height) ** 2))
    }
    return smooth(light * 1.23)
  }
}

/** One LED of the desktop lens, in unit-disc coordinates; `z` is the sphere depth, `mask` fades the rim, `size` shrinks dots towards the limb. */
export interface LensDot { readonly x: number; readonly y: number; readonly z: number; readonly r: number; readonly mask: number; readonly size: number }
export interface Lens { readonly dots: readonly LensDot[]; readonly pitch: number }
export interface LensMood { readonly amp: number; readonly floor: number; readonly band: number }

/** A square lattice wrapped onto a sphere: dots bunch and shrink towards the limb. Denser on bigger lenses. */
export function lensLattice(diameterPx: number): Lens {
  const cols = Math.round(Math.min(56, Math.max(26, diameterPx / 9))), pitch = 2 / cols, off = (cols - 1) / 2
  const dots: LensDot[] = []
  for (let gy = 0; gy < cols; gy++) for (let gx = 0; gx < cols; gx++) {
    const lx = (gx - off) * pitch, ly = (gy - off) * pitch, lr = Math.hypot(lx, ly)
    if (lr >= 1 - pitch * 0.5) continue
    const theta = lr * Math.PI / 2, warp = lr > 1e-6 ? Math.sin(theta) / lr : 1
    const r = lr * warp, z = Math.cos(theta)
    dots.push({ x: lx * warp, y: ly * warp, r, z, mask: smooth((1 - r) / (3 * pitch)), size: Math.sqrt(Math.max(0.05, z * warp)) })
  }
  return { dots, pitch }
}

/** How much light each state pours into the lens. Working adds slow latitude bands. */
export function lensMood(state: VoiceOrbState, energy: number): LensMood {
  const e = clamp(energy)
  switch (state) {
    case 'idle': return { amp: 0, floor: 0.1, band: 0 }
    case 'hearing': return { amp: 0.55 * e, floor: 0.14, band: 0 }
    case 'speaking': return { amp: 0.6 * e, floor: 0.16, band: 0 }
    case 'working': return { amp: 0.1, floor: 0.12, band: 0.55 }
    case 'error': return { amp: 0.04, floor: 0.1, band: 0 }
  }
}

/** Brightness 0–1 of one dot: two crossed waves drifting over the sphere, sharpened into ribbons of light. */
export function lensLight(d: LensDot, phase: number, mood: LensMood, bandPhase: number): number {
  const su = Math.sin(phase * 0.41), cu = Math.cos(phase * 0.41), sv = Math.sin(phase * 0.31), cv = Math.cos(phase * 0.31)
  const u = d.x * cu + d.z * su, v = d.y * cv - d.z * sv
  const wave = Math.sin(5.1 * (u + v * 0.46) + phase * 1.12) * Math.cos(5.1 * (v - u * 0.34) - phase * 0.82)
  const body = (0.5 + 0.5 * wave) ** 2.6
  const band = mood.band > 0 ? mood.band * Math.max(0, Math.sin(5 * Math.asin(clamp(d.y * 0.5 + 0.5) * 2 - 1) + bandPhase)) ** 2 * (0.76 + 0.24 * d.z) : 0
  return clamp(mood.floor * (0.35 + 0.65 * body) + body * mood.amp * 1.9 + band * (0.08 + 0.92 * body))
}
