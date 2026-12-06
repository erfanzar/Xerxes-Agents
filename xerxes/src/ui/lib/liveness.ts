// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/**
 * Pure liveness model behind the TUI's live turn indicator.
 *
 * Everything here is a function of wall-clock stamps, so the indicator can be
 * exercised in a unit test with no terminal, no renderer, and no timers.
 */

import { compactStatusNumber, formatStatusDuration } from './statusSnapshot.js'
import { estimateTokensRough } from './text.js'

/** Silence this long with nothing running means the turn looks wedged. */
export const LIVENESS_STALL_MS = 3_000
/** One full dim → bright → dim breath of the indicator glyph. */
export const LIVENESS_PULSE_MS = 1_200
/** How long a spinner verb holds before the next one takes over. */
export const LIVENESS_VERB_MS = 4_000
/** Token counts are noise on a short turn; they only earn their space later. */
export const LIVENESS_TOKENS_AFTER_MS = 30_000

/** A stalled turn keeps a faint heartbeat, so it reads as waiting, not dead. */
const STALLED_INTENSITY_CEILING = 0.35
/** 6-frame asterisk spinner cycle. */
export const SPINNER_FRAMES = ['·', '✢', '✳', '✶', '✻', '✽'] as const
/** 8-frame quiet Braille shimmer spinner cycle (`Generating…`). */
export const BRAILLE_SPINNER_FRAMES = ['⣿', '⣷', '⣯', '⣟', '⡿', '⢿', '⣻', '⣽'] as const
const STALLED_GLYPH = '◌'
const FALLBACK_VERB = 'working'

export type LivenessPhase = 'stalled' | 'streaming' | 'tool'

export interface LivenessInput {
  /** Wall clock of the most recent streaming delta; 0 before the first one. */
  lastDeltaAt: number
  now: number
  /** Wall clock the current busy stretch began; 0 while idle. */
  startedAt: number
  /** Tools the runtime is executing right now. */
  toolCount: number
}

export interface Liveness {
  elapsedMs: number
  intensity: number
  phase: LivenessPhase
  stallMs: number
}

/**
 * Ramped from the clock rather than from a frame counter: when the terminal
 * drops frames — a huge paste, a laggy SSH link — a counter-driven ramp slows
 * to a crawl and the indicator ends up looking as stuck as the turn it is
 * supposed to vouch for. Sampling the clock just skips ahead instead.
 */
const pulseIntensity = (elapsedMs: number, phase: LivenessPhase): number => {
  const fraction = (Math.max(0, elapsedMs) % LIVENESS_PULSE_MS) / LIVENESS_PULSE_MS
  const triangle = 1 - Math.abs(1 - 2 * fraction)

  return phase === 'stalled' ? triangle * STALLED_INTENSITY_CEILING : triangle
}

/** Classify what the current turn is doing and how hard the glyph should beat. */
export const describeLiveness = ({ lastDeltaAt, now, startedAt, toolCount }: LivenessInput): Liveness => {
  const elapsedMs = startedAt > 0 ? Math.max(0, now - startedAt) : 0
  // Before the first delta the turn start is the baseline: a long pre-token
  // wait is exactly when the user needs to hear that Esc still works, so it
  // must not masquerade as healthy streaming.
  const since = lastDeltaAt > 0 ? lastDeltaAt : startedAt
  const stallMs = since > 0 ? Math.max(0, now - since) : 0
  const phase: LivenessPhase = toolCount > 0 ? 'tool' : stallMs >= LIVENESS_STALL_MS ? 'stalled' : 'streaming'

  return { elapsedMs, intensity: pulseIntensity(elapsedMs, phase), phase, stallMs }
}

/** Pick the verb on screen, rotating on the clock so dropped frames don't stick. */
export const livenessVerb = (verbs: readonly string[], elapsedMs: number): string => {
  const usable = verbs.map(verb => verb.trim()).filter(Boolean)

  if (!usable.length) {
    return FALLBACK_VERB
  }

  return usable[Math.floor(Math.max(0, elapsedMs) / LIVENESS_VERB_MS) % usable.length]!
}

/** Smoothly cycle the 6-frame asterisk spinner on the wall clock. */
export const spinnerFrame = (elapsedMs: number, frameMs = 120): string => {
  const step = Math.floor(Math.max(0, elapsedMs) / Math.max(1, frameMs))

  return SPINNER_FRAMES[step % SPINNER_FRAMES.length]!
}

/** Smoothly cycle the 8-frame Braille shimmer spinner on the wall clock. */
export const brailleSpinnerFrame = (elapsedMs: number, frameMs = 100): string => {
  const step = Math.floor(Math.max(0, elapsedMs) / Math.max(1, frameMs))

  return BRAILLE_SPINNER_FRAMES[step % BRAILLE_SPINNER_FRAMES.length]!
}

/** The one-character pulse; a stalled turn freezes on a hollow ring. */
export const livenessGlyph = (phase: LivenessPhase, intensity: number): string => {
  if (phase === 'stalled') {
    return STALLED_GLYPH
  }

  const index = Math.floor(Math.max(0, Math.min(1, intensity)) * SPINNER_FRAMES.length)

  return SPINNER_FRAMES[Math.min(SPINNER_FRAMES.length - 1, index)]!
}

// Cyan → purple → cyan sweep for Xerxes's live working indicator: a
// cosine loop so the hue eases at both ends instead of snapping.
const PULSE_CYAN = { b: 0xee, g: 0xd3, r: 0x22 } as const
const PULSE_PURPLE = { b: 0xfa, g: 0x8b, r: 0xa7 } as const
const PULSE_COLOR_PERIOD_MS = 2_400

/** The working glyph's color at this moment; stalled turns never call this. */
export const pulsingAccentColor = (elapsedMs: number): string => {
  const phase = ((elapsedMs % PULSE_COLOR_PERIOD_MS) + PULSE_COLOR_PERIOD_MS) % PULSE_COLOR_PERIOD_MS
  const t = (1 - Math.cos((2 * Math.PI * phase) / PULSE_COLOR_PERIOD_MS)) / 2
  const channel = (from: number, to: number) => Math.round(from + (to - from) * t)
  const hex = (value: number) => value.toString(16).padStart(2, '0')
  return `#${hex(channel(PULSE_CYAN.r, PULSE_PURPLE.r))}${hex(channel(PULSE_CYAN.g, PULSE_PURPLE.g))}${hex(channel(PULSE_CYAN.b, PULSE_PURPLE.b))}`
}

/** Rough assistant-side token volume for the turn so far. */
export const livenessTokens = (turn: { reasoningTokens: number; streaming: string; toolTokens: number }): number =>
  turn.reasoningTokens + turn.toolTokens + estimateTokensRough(turn.streaming)

export interface LivenessLabelInput {
  tokens: number
  verbs: readonly string[]
}

/** Render the indicator's text: verb, elapsed clock, and the earned extras. */
export const livenessLabel = (liveness: Liveness, { tokens, verbs }: LivenessLabelInput): string => {
  const parts = [`${livenessVerb(verbs, liveness.elapsedMs)}… ${formatStatusDuration(liveness.elapsedMs / 1000)}`]

  if (liveness.elapsedMs >= LIVENESS_TOKENS_AFTER_MS && tokens > 0) {
    parts.push(`${compactStatusNumber(tokens)} tokens`)
  }

  if (liveness.phase === 'stalled') {
    parts.push('Esc to interrupt')
  }

  return parts.join(' · ')
}

// ── Ping-pong blue light beam shimmer ───────────────────────────────────────

/** Cadence for the unified Braille spinner and ping-pong blue shimmer beam. */
export const SHIMMER_TICK_MS = 90
/** Half-width (in characters) of the glowing beam falloff on each side of center. */
export const SHIMMER_HALF_WIDTH = 4.5

const parseHexRgb = (hex: string): [number, number, number] | null => {
  const match = /^#?([0-9a-f]{6})$/i.exec(hex.trim())
  if (!match) {
    return null
  }
  const value = Number.parseInt(match[1]!, 16)
  return [(value >> 16) & 0xff, (value >> 8) & 0xff, value & 0xff]
}

const formatHexRgb = (r: number, g: number, b: number): string => {
  const clamp = (n: number) => Math.max(0, Math.min(255, Math.round(n))).toString(16).padStart(2, '0')
  return `#${clamp(r)}${clamp(g)}${clamp(b)}`
}

const lerpHex = (fromHex: string, toHex: string, t: number): string => {
  const a = parseHexRgb(fromHex)
  const b = parseHexRgb(toHex)
  if (!a || !b) {
    return t >= 0.5 ? toHex : fromHex
  }
  const k = Math.max(0, Math.min(1, t))
  return formatHexRgb(
    a[0] + (b[0] - a[0]) * k,
    a[1] + (b[1] - a[1]) * k,
    a[2] + (b[2] - a[2]) * k
  )
}

/** True when a 6-digit hex color is perceptually light (used to choose light-theme blue stops). */
export const isLightHex = (hex?: string): boolean => {
  if (!hex) {
    return false
  }
  const rgb = parseHexRgb(hex)
  if (!rgb) {
    return false
  }
  const luminance = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255
  return luminance >= 0.55
}

export interface ShimmerPalette {
  readonly base: string
  readonly beam: string
  readonly peak: string
}

/** Nocturne blue shimmer palette: calm grey base with saturated sapphire → sky-blue light beam. */
export const shimmerPalette = (isLight: boolean, baseHex?: string): ShimmerPalette =>
  isLight
    ? {
        base: baseHex && parseHexRgb(baseHex) ? baseHex : '#64748b',
        beam: '#2563eb',
        peak: '#1d4ed8'
      }
    : {
        base: baseHex && parseHexRgb(baseHex) ? baseHex : '#6e7681',
        beam: '#3b82f6',
        peak: '#7cc4ff'
      }

/**
 * Smooth cosine ping-pong beam center across `[0, length - 1]`:
 * sweeps forward left → right on the first half-cycle, then seamlessly back
 * right → left on the second half-cycle.
 */
export const shimmerPingPongCenter = (length: number, tick: number): number => {
  if (length <= 1) {
    return 0
  }
  const halfCycle = Math.max(10, Math.round(length * 1.15))
  const fullCycle = halfCycle * 2
  const wrapped = ((tick % fullCycle) + fullCycle) % fullCycle
  const progress = (1 - Math.cos((2 * Math.PI * wrapped) / fullCycle)) / 2
  return progress * (length - 1)
}

/**
 * Character color for index `index` in a `length`-char label at animation `tick`:
 * characters outside the beam stay calm `baseHex`, while characters inside the
 * smooth cosine beam glow through `beamHex` up to `peakHex`.
 */
export const shimmerWaveColor = (
  index: number,
  length: number,
  tick: number,
  baseHex: string,
  beamHex: string,
  peakHex: string
): string => {
  if (length <= 0) {
    return baseHex
  }
  const center = shimmerPingPongCenter(length, tick)
  const dist = Math.abs(index - center)
  if (dist >= SHIMMER_HALF_WIDTH) {
    return baseHex
  }
  const cos = Math.cos((dist / SHIMMER_HALF_WIDTH) * (Math.PI / 2))
  const intensity = Math.pow(cos * cos, 0.75)
  if (intensity <= 0.45) {
    return lerpHex(baseHex, beamHex, intensity / 0.45)
  }
  return lerpHex(beamHex, peakHex, (intensity - 0.45) / 0.55)
}

/** Crisp silver-white → sky-blue tint for the unified Braille spinner glyph. */
export const shimmerSpinnerColor = (tick: number, isLight = false): string => {
  const period = 24
  const phase = ((tick % period) + period) % period
  const t = (1 - Math.cos((2 * Math.PI * phase) / period)) / 2
  return isLight ? lerpHex('#1e293b', '#2563eb', t) : lerpHex('#dbe4ee', '#93c5fd', t)
}

export interface ShimmerRun {
  readonly color: string
  readonly text: string
}

/** Split `text` into minimal coalesced color runs for the ping-pong shimmer wave. */
export const shimmerTextRuns = (
  text: string,
  tick: number,
  baseHex: string,
  beamHex: string,
  peakHex: string
): ShimmerRun[] => {
  const chars = Array.from(text)
  const len = chars.length
  if (len === 0) {
    return []
  }
  const runs: ShimmerRun[] = []
  let currentColor = shimmerWaveColor(0, len, tick, baseHex, beamHex, peakHex)
  let currentText = chars[0]!
  for (let i = 1; i < len; i += 1) {
    const color = shimmerWaveColor(i, len, tick, baseHex, beamHex, peakHex)
    if (color === currentColor) {
      currentText += chars[i]!
    } else {
      runs.push({ color: currentColor, text: currentText })
      currentColor = color
      currentText = chars[i]!
    }
  }
  runs.push({ color: currentColor, text: currentText })
  return runs
}
