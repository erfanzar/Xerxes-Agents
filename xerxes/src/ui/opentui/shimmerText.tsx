// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
// Shared ping-pong blue light beam shimmer text & unified Braille spinner.
// A single module-level interval drives every active shimmer and spinner in
// lockstep and tears down automatically when zero components are animating.
import { useEffect, useState } from 'react'

import {
  brailleSpinnerFrame,
  isLightHex,
  SHIMMER_TICK_MS,
  shimmerPalette,
  shimmerSpinnerColor,
  shimmerTextRuns
} from '../lib/liveness.js'
import type { Theme } from '../theme.js'
import { Span } from './primitives.js'

type TickListener = (tick: number) => void

let sharedTick = 0
let sharedTimer: ReturnType<typeof setInterval> | null = null
const listeners = new Set<TickListener>()

function startSharedClock(): void {
  if (sharedTimer !== null) {
    return
  }
  sharedTimer = setInterval(() => {
    sharedTick += 1
    for (const listener of listeners) {
      listener(sharedTick)
    }
  }, SHIMMER_TICK_MS)
  sharedTimer.unref?.()
}

function stopSharedClockIfIdle(): void {
  if (listeners.size === 0 && sharedTimer !== null) {
    clearInterval(sharedTimer)
    sharedTimer = null
  }
}

/** Reset the shared shimmer clock in unit tests for deterministic snapshots. */
export function resetShimmerClockForTests(): void {
  sharedTick = 0
  if (sharedTimer !== null) {
    clearInterval(sharedTimer)
    sharedTimer = null
  }
  listeners.clear()
}

/** Honor explicit reduced-motion or no-color environment flags. */
export function shimmerMotionReduced(env: Readonly<Record<string, string | undefined>> = process.env): boolean {
  const flag = (env.XERXES_REDUCE_MOTION ?? env.REDUCE_MOTION ?? '').trim().toLowerCase()
  return flag === '1' || flag === 'true' || flag === 'yes' || Boolean(env.NO_COLOR)
}

/** Subscribe to the shared lockstep shimmer clock while `active` is true. */
export function useShimmerTick(active: boolean): number {
  const reduced = shimmerMotionReduced()
  const running = active && !reduced
  const [tick, setTick] = useState(() => (running ? sharedTick : 0))

  useEffect(() => {
    if (!running) {
      return
    }
    setTick(sharedTick)
    const listener: TickListener = next => setTick(next)
    listeners.add(listener)
    startSharedClock()
    return () => {
      listeners.delete(listener)
      stopSharedClockIfIdle()
    }
  }, [running])

  return running ? tick : 0
}

/** Resolve the calm grey base and Nocturne blue light-beam stops for a theme. */
export function shimmerPaletteForTheme(t: Theme): {
  readonly base: string
  readonly beam: string
  readonly isLight: boolean
  readonly peak: string
} {
  const isLight = isLightHex(t.ds.screen)
  const palette = shimmerPalette(isLight)
  return { ...palette, isLight }
}

/**
 * Unified 8-frame Braille spinner tinted in breathing Nocturne blue.
 * Renders as a `<Span>` so it composes cleanly inside any `<Text>`.
 */
export function BrailleSpinner({
  active = true,
  suffix = ' ',
  t,
  tick
}: {
  active?: boolean
  suffix?: string
  t: Theme
  tick?: number
}) {
  const liveTick = useShimmerTick(active && tick === undefined)
  const effectiveTick = tick ?? liveTick
  const isLight = isLightHex(t.ds.screen)
  const glyph = brailleSpinnerFrame(effectiveTick * SHIMMER_TICK_MS, SHIMMER_TICK_MS)
  const color = active ? shimmerSpinnerColor(effectiveTick, isLight) : t.ds.meta
  return <Span color={color}>{`${glyph}${suffix}`}</Span>
}

/**
 * Calm muted grey text illuminated by a smooth ping-pong Nocturne blue light
 * beam sweeping left → right → left across the characters. Renders minimal
 * coalesced `<Span>` runs so it composes directly inside `<Text>`.
 */
export function ShimmerText({
  active = true,
  baseColor,
  beamColor,
  bold,
  peakColor,
  t,
  text,
  tick
}: {
  active?: boolean
  baseColor?: string
  beamColor?: string
  bold?: boolean
  peakColor?: string
  t: Theme
  text: string
  tick?: number
}) {
  const liveTick = useShimmerTick(active && tick === undefined)
  const effectiveTick = tick ?? liveTick
  const palette = shimmerPaletteForTheme(t)
  const base = baseColor ?? palette.base
  const beam = beamColor ?? palette.beam
  const peak = peakColor ?? palette.peak

  if (!text) {
    return null
  }

  if (!active || shimmerMotionReduced()) {
    return (
      <Span {...(bold ? { bold } : {})} color={base}>
        {text}
      </Span>
    )
  }

  const runs = shimmerTextRuns(text, effectiveTick, base, beam, peak)
  return (
    <>
      {runs.map((run, index) => (
        <Span {...(bold ? { bold } : {})} color={run.color} key={index}>
          {run.text}
        </Span>
      ))}
    </>
  )
}
