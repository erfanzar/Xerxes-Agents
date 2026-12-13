// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

const UNITS: readonly [string, number][] = [['d', 86_400], ['h', 3_600], ['m', 60], ['s', 1]]

export function elapsedOf(totalSeconds: number, compact = false): string {
  const seconds = Math.max(0, Math.floor(Number.isFinite(totalSeconds) ? totalSeconds : 0))
  for (let i = 0; i < UNITS.length; i += 1) {
    const [label, size] = UNITS[i]!
    if (seconds < size && label !== 's') continue
    const whole = Math.floor(seconds / size), next = UNITS[i + 1], rest = next ? Math.floor((seconds % size) / next[1]) : 0
    return compact || !next || rest === 0 ? `${whole}${label}` : `${whole}${label} ${rest}${next[0]}`
  }
  return '0s'
}

export const durationOf = (ms: number): string => elapsedOf(Math.round(ms / 1_000))
