// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
// Shared ping-pong blue shimmer text & Braille spinner driven by one lockstep clock.
import { useEffect, useState } from 'react'

import {
  brailleSpinnerFrame, isLightHex, SHIMMER_TICK_MS, shimmerPalette, shimmerSpinnerColor, shimmerTextRuns
} from '../lib/liveness.js'
import type { Theme } from '../theme.js'
import { Span } from './primitives.js'

type TickListener = (tick: number) => void
let sharedTick = 0
let sharedTimer: ReturnType<typeof setInterval> | null = null
const listeners = new Set<TickListener>()

function startSharedClock(): void {
  if (sharedTimer !== null) return
  sharedTimer = setInterval(() => { sharedTick += 1; for (const listener of listeners) listener(sharedTick) }, SHIMMER_TICK_MS)
  sharedTimer.unref?.()
}

function stopSharedClockIfIdle(): void {
  if (listeners.size === 0 && sharedTimer !== null) { clearInterval(sharedTimer); sharedTimer = null }
}

/** Reset the shared shimmer clock in unit tests for deterministic snapshots. */
export function resetShimmerClockForTests(): void {
  sharedTick = 0
  if (sharedTimer !== null) { clearInterval(sharedTimer); sharedTimer = null }
  listeners.clear()
}

/** Honor explicit reduced-motion or no-color environment flags. */
export function shimmerMotionReduced(env: Readonly<Record<string, string | undefined>> = process.env): boolean {
  const flag = (env.XERXES_REDUCE_MOTION ?? env.REDUCE_MOTION ?? '').trim().toLowerCase()
  return flag === '1' || flag === 'true' || flag === 'yes' || Boolean(env.NO_COLOR)
}

/** Subscribe to the shared lockstep shimmer clock while `active` is true. */
export function useShimmerTick(active: boolean): number {
  return useSharedProgressTick(active && !shimmerMotionReduced())
}

/** A functional countdown still needs the shared clock when animation is disabled. */
export function useSharedProgressTick(running: boolean): number {
  const [tick, setTick] = useState(() => (running ? sharedTick : 0))
  useEffect(() => {
    if (!running) return
    setTick(sharedTick)
    const listener: TickListener = next => setTick(next)
    listeners.add(listener); startSharedClock()
    return () => { listeners.delete(listener); stopSharedClockIfIdle() }
  }, [running])
  return running ? tick : 0
}

/** Resolve the calm grey base and Nocturne blue light-beam stops for a theme. */
export function shimmerPaletteForTheme(t: Theme): { readonly base: string; readonly beam: string; readonly isLight: boolean; readonly peak: string } {
  const isLight = isLightHex(t.ds.screen)
  return { ...shimmerPalette(isLight), isLight }
}

/** Unified 8-frame Braille spinner tinted in breathing Nocturne blue. */
export function BrailleSpinner({ active = true, suffix = ' ', t, tick }: { active?: boolean; suffix?: string; t: Theme; tick?: number }) {
  const liveTick = useShimmerTick(active && tick === undefined), effectiveTick = tick ?? liveTick
  const glyph = brailleSpinnerFrame(effectiveTick * SHIMMER_TICK_MS, SHIMMER_TICK_MS)
  return <Span color={active ? shimmerSpinnerColor(effectiveTick, isLightHex(t.ds.screen)) : t.ds.meta}>{`${glyph}${suffix}`}</Span>
}

/** Calm muted grey text swept by a ping-pong Nocturne blue shimmer beam. */
export function ShimmerText({ active = true, baseColor, beamColor, bold, peakColor, t, text, tick }: {
  active?: boolean; baseColor?: string; beamColor?: string; bold?: boolean; peakColor?: string; t: Theme; text: string; tick?: number
}) {
  const liveTick = useShimmerTick(active && tick === undefined), effectiveTick = tick ?? liveTick
  const palette = shimmerPaletteForTheme(t), base = baseColor ?? palette.base, boldProp = bold ? { bold } : {}
  if (!text) return null
  if (!active || shimmerMotionReduced()) return <Span {...boldProp} color={base}>{text}</Span>
  const runs = shimmerTextRuns(text, effectiveTick, base, beamColor ?? palette.beam, peakColor ?? palette.peak)
  return <>{runs.map((run, i) => <Span {...boldProp} color={run.color} key={i}>{run.text}</Span>)}</>
}
