// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const RESUME_MIN_INTERVAL_MS = 4_000
export interface ResumeGate { trigger(): boolean; force(): void }

export function createResumeGate(now: () => number, run: () => void, intervalMs = RESUME_MIN_INTERVAL_MS): ResumeGate {
  let last = Number.NEGATIVE_INFINITY
  const fire = (): void => { last = now(); run() }
  return {
    trigger: () => { if (now() - last < intervalMs) return false; fire(); return true },
    force: fire,
  }
}
