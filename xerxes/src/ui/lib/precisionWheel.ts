// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
export type PrecisionWheelState = { active: boolean; dir: 0 | -1 | 1; lastEventAtMs: number; lastScrollAtMs: number }
export type PrecisionWheelStep = { active: boolean; entered: boolean; rows: 0 | 1 }

export const initPrecisionWheel = (): PrecisionWheelState => ({ active: false, dir: 0, lastEventAtMs: 0, lastScrollAtMs: 0 })

export function computePrecisionWheelStep(state: PrecisionWheelState, dir: -1 | 1, hasModifier: boolean, now: number): PrecisionWheelStep {
  if (!hasModifier && now - state.lastEventAtMs >= 80) { state.active = false; return { active: false, entered: false, rows: 0 } }
  const entered = !state.active
  state.active = true; state.lastEventAtMs = now
  if (dir === state.dir && now - state.lastScrollAtMs < 16) return { active: true, entered, rows: 0 }
  state.dir = dir; state.lastScrollAtMs = now
  return { active: true, entered, rows: 1 }
}
