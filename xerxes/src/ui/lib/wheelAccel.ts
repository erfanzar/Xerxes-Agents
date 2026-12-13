// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { isXtermJs } from './terminalRuntime.opentui.js'

const ACCEL_WINDOW_MS = 40, ACCEL_STEP = 0.3, ACCEL_MAX = 6
const BOUNCE_GAP_MAX_MS = 200, WHEEL_MODE_STEP = 15, WHEEL_MODE_CAP = 15, WHEEL_MODE_RAMP = 3, IDLE_DISENGAGE_MS = 1500
const DECAY_HALFLIFE_MS = 150, DECAY_STEP = 5, BURST_MS = 5, DECAY_GAP_MS = 80, CAP_SLOW = 3, CAP_FAST = 6, DECAY_IDLE_MS = 500

export type WheelAccelState = {
  time: number; mult: number; dir: 0 | 1 | -1; xtermJs: boolean; frac: number
  base: number; pendingFlip: boolean; wheelMode: boolean; burstCount: number
}

export const initWheelAccel = (xtermJs = false, base = 1): WheelAccelState =>
  ({ burstCount: 0, base, dir: 0, frac: 0, mult: base, pendingFlip: false, time: 0, wheelMode: false, xtermJs })

export function readScrollSpeedBase(): number {
  const n = parseFloat(process.env.XERXES_TUI_SCROLL_SPEED ?? process.env.CLAUDE_CODE_SCROLL_SPEED ?? '')
  return Number.isFinite(n) && n > 0 ? Math.min(n, 20) : 1
}

export const initWheelAccelForHost = (): WheelAccelState => initWheelAccel(isXtermJs(), readScrollSpeedBase())

export const computeWheelStep = (state: WheelAccelState, dir: -1 | 1, now: number): number =>
  state.xtermJs ? xtermJsStep(state, dir, now) : nativeStep(state, dir, now)

function nativeStep(state: WheelAccelState, dir: -1 | 1, now: number): number {
  if (state.wheelMode && now - state.time > IDLE_DISENGAGE_MS) { state.wheelMode = false; state.burstCount = 0; state.mult = state.base }
  if (state.pendingFlip) {
    state.pendingFlip = false
    if (dir !== state.dir || now - state.time > BOUNCE_GAP_MAX_MS) {
      state.dir = dir; state.time = now; state.mult = state.base
      return Math.floor(state.mult)
    }
    state.wheelMode = true
  }
  const gap = now - state.time
  if (dir !== state.dir && state.dir !== 0) { state.pendingFlip = true; state.time = now; return 0 }
  state.dir = dir; state.time = now
  if (state.wheelMode) {
    if (gap < BURST_MS) {
      if (++state.burstCount >= 5) { state.wheelMode = false; state.burstCount = 0; state.mult = state.base }
      else return 1
    } else state.burstCount = 0
  }
  if (state.wheelMode) {
    const m = Math.pow(0.5, gap / DECAY_HALFLIFE_MS)
    state.mult = Math.min(Math.max(WHEEL_MODE_CAP, state.base * 2), 1 + (state.mult - 1) * m + WHEEL_MODE_STEP * m, state.mult + WHEEL_MODE_RAMP)
    return Math.floor(state.mult)
  }
  state.mult = gap > ACCEL_WINDOW_MS ? state.base : Math.min(Math.max(ACCEL_MAX, state.base * 2), state.mult + ACCEL_STEP)
  return Math.floor(state.mult)
}

function xtermJsStep(state: WheelAccelState, dir: -1 | 1, now: number): number {
  const gap = now - state.time, sameDir = dir === state.dir
  state.time = now; state.dir = dir
  if (sameDir && gap < BURST_MS) return 1
  if (!sameDir || gap > DECAY_IDLE_MS) { state.mult = 2; state.frac = 0 }
  else {
    const m = Math.pow(0.5, gap / DECAY_HALFLIFE_MS)
    state.mult = Math.min(gap >= DECAY_GAP_MS ? CAP_SLOW : CAP_FAST, 1 + (state.mult - 1) * m + DECAY_STEP * m)
  }
  const total = state.mult + state.frac, rows = Math.floor(total)
  state.frac = total - rows
  return rows
}
