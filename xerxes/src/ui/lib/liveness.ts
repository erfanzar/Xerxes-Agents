// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { compactStatusNumber, formatStatusDuration } from './statusSnapshot.js'
import { estimateTokensRough } from './text.js'

export const LIVENESS_STALL_MS = 3_000
export const LIVENESS_PULSE_MS = 1_200
export const LIVENESS_VERB_MS = 4_000
export const LIVENESS_TOKENS_AFTER_MS = 30_000
export const SPINNER_FRAMES = ['·', '✢', '✳', '✶', '✻', '✽'] as const
export const BRAILLE_SPINNER_FRAMES = ['⣿', '⣷', '⣯', '⣟', '⡿', '⢿', '⣻', '⣽'] as const
export const SHIMMER_TICK_MS = 90
export const SHIMMER_HALF_WIDTH = 4.5

export type LivenessPhase = 'stalled' | 'streaming' | 'tool'
export interface LivenessInput { lastDeltaAt: number; now: number; startedAt: number; toolCount: number }
export interface Liveness { elapsedMs: number; intensity: number; phase: LivenessPhase; stallMs: number }
export interface LivenessLabelInput { tokens: number; verbs: readonly string[] }
export interface ShimmerPalette { readonly base: string; readonly beam: string; readonly peak: string }
export interface ShimmerRun { readonly color: string; readonly text: string }

const cosWave = (value: number, period: number): number =>
  (1 - Math.cos((2 * Math.PI * (((value % period) + period) % period)) / period)) / 2

export const describeLiveness = ({ lastDeltaAt, now, startedAt, toolCount }: LivenessInput): Liveness => {
  const elapsedMs = startedAt > 0 ? Math.max(0, now - startedAt) : 0
  const since = lastDeltaAt > 0 ? lastDeltaAt : startedAt
  const stallMs = since > 0 ? Math.max(0, now - since) : 0
  const phase: LivenessPhase = toolCount > 0 ? 'tool' : stallMs >= LIVENESS_STALL_MS ? 'stalled' : 'streaming'
  const triangle = 1 - Math.abs(1 - 2 * ((Math.max(0, elapsedMs) % LIVENESS_PULSE_MS) / LIVENESS_PULSE_MS))
  return { elapsedMs, intensity: phase === 'stalled' ? triangle * 0.35 : triangle, phase, stallMs }
}

export const livenessVerb = (verbs: readonly string[], elapsedMs: number): string => {
  const usable = verbs.map(v => v.trim()).filter(Boolean)
  return usable.length ? usable[Math.floor(Math.max(0, elapsedMs) / LIVENESS_VERB_MS) % usable.length]! : 'working'
}

export const spinnerFrame = (elapsedMs: number, frameMs = 120): string =>
  SPINNER_FRAMES[Math.floor(Math.max(0, elapsedMs) / Math.max(1, frameMs)) % SPINNER_FRAMES.length]!

export const brailleSpinnerFrame = (elapsedMs: number, frameMs = 100): string =>
  BRAILLE_SPINNER_FRAMES[Math.floor(Math.max(0, elapsedMs) / Math.max(1, frameMs)) % BRAILLE_SPINNER_FRAMES.length]!

export const livenessGlyph = (phase: LivenessPhase, intensity: number): string =>
  phase === 'stalled' ? '◌' : SPINNER_FRAMES[Math.min(SPINNER_FRAMES.length - 1, Math.floor(Math.max(0, Math.min(1, intensity)) * SPINNER_FRAMES.length))]!

const parseHexRgb = (hex: string): [number, number, number] | null => {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex.trim())
  if (!m) return null
  const v = Number.parseInt(m[1]!, 16)
  return [(v >> 16) & 0xff, (v >> 8) & 0xff, v & 0xff]
}

const fmtByte = (n: number) => Math.max(0, Math.min(255, Math.round(n))).toString(16).padStart(2, '0')
const lerpHex = (fromHex: string, toHex: string, t: number): string => {
  const a = parseHexRgb(fromHex), b = parseHexRgb(toHex)
  if (!a || !b) return t >= 0.5 ? toHex : fromHex
  const k = Math.max(0, Math.min(1, t))
  return `#${fmtByte(a[0] + (b[0] - a[0]) * k)}${fmtByte(a[1] + (b[1] - a[1]) * k)}${fmtByte(a[2] + (b[2] - a[2]) * k)}`
}

export const pulsingAccentColor = (elapsedMs: number): string => lerpHex('#22d3ee', '#a78bfa', cosWave(elapsedMs, 2_400))

export const livenessTokens = (turn: { reasoningTokens: number; streaming: string; toolTokens: number }): number =>
  turn.reasoningTokens + turn.toolTokens + estimateTokensRough(turn.streaming)

export const livenessLabel = (liveness: Liveness, { tokens, verbs }: LivenessLabelInput): string => [
  `${livenessVerb(verbs, liveness.elapsedMs)}… ${formatStatusDuration(liveness.elapsedMs / 1000)}`,
  ...(liveness.elapsedMs >= LIVENESS_TOKENS_AFTER_MS && tokens > 0 ? [`${compactStatusNumber(tokens)} tokens`] : []),
  ...(liveness.phase === 'stalled' ? ['Esc to interrupt'] : []),
].join(' · ')

export const isLightHex = (hex?: string): boolean => {
  const rgb = hex ? parseHexRgb(hex) : null
  return rgb !== null && (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255 >= 0.55
}

export const shimmerPalette = (isLight: boolean, baseHex?: string): ShimmerPalette =>
  isLight
    ? { base: baseHex && parseHexRgb(baseHex) ? baseHex : '#64748b', beam: '#2563eb', peak: '#1d4ed8' }
    : { base: baseHex && parseHexRgb(baseHex) ? baseHex : '#6e7681', beam: '#3b82f6', peak: '#6ea8fe' }

export const shimmerPingPongCenter = (length: number, tick: number): number =>
  length <= 1 ? 0 : cosWave(tick, Math.max(10, Math.round(length * 1.15)) * 2) * (length - 1)

export const shimmerWaveColor = (index: number, length: number, tick: number, baseHex: string, beamHex: string, peakHex: string): string => {
  if (length <= 0) return baseHex
  const dist = Math.abs(index - shimmerPingPongCenter(length, tick))
  if (dist >= SHIMMER_HALF_WIDTH) return baseHex
  const cos = Math.cos((dist / SHIMMER_HALF_WIDTH) * (Math.PI / 2)), intensity = Math.pow(cos * cos, 0.75)
  return intensity <= 0.45 ? lerpHex(baseHex, beamHex, intensity / 0.45) : lerpHex(beamHex, peakHex, (intensity - 0.45) / 0.55)
}

export const shimmerSpinnerColor = (tick: number, isLight = false): string =>
  isLight ? lerpHex('#1f64b5', '#2563eb', cosWave(tick, 24)) : lerpHex('#3b82f6', '#6ea8fe', cosWave(tick, 24))

export const shimmerTextRuns = (text: string, tick: number, baseHex: string, beamHex: string, peakHex: string): ShimmerRun[] => {
  const chars = Array.from(text)
  if (!chars.length) return []
  const runs: ShimmerRun[] = []
  let color = shimmerWaveColor(0, chars.length, tick, baseHex, beamHex, peakHex), acc = chars[0]!
  for (let i = 1; i < chars.length; i += 1) {
    const next = shimmerWaveColor(i, chars.length, tick, baseHex, beamHex, peakHex)
    if (next === color) acc += chars[i]!
    else { runs.push({ color, text: acc }); color = next; acc = chars[i]! }
  }
  runs.push({ color, text: acc })
  return runs
}
