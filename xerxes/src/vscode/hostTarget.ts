// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Target host selection for VS Code commands (active > visible > sidebar view > most recent). */

export interface TargetHostCandidate {
  readonly surface: 'view' | 'panel'
  readonly isVisible: () => boolean
  readonly isActive: () => boolean
  readonly lastActiveAt: number
}

function mostRecent<T extends TargetHostCandidate>(candidates: readonly T[]): T | undefined {
  let best: T | undefined
  for (const c of candidates) if (!best || c.lastActiveAt >= best.lastActiveAt) best = c
  return best
}

export function pickTargetHost<T extends TargetHostCandidate>(entries: Iterable<T>): T | undefined {
  const all = [...entries]
  if (all.length === 0) return undefined
  for (const pred of [(e: T) => e.isActive(), (e: T) => e.isVisible(), (e: T) => e.surface === 'view']) {
    const match = all.filter(pred)
    if (match.length > 0) return mostRecent(match)
  }
  return mostRecent(all)
}
