// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { SubagentProgress } from '../types.js'

export function subagentElapsedSeconds(agent: SubagentProgress, now = Date.now()): number | null {
  if (typeof agent.durationSeconds === 'number') return Math.max(0, agent.durationSeconds)
  return (agent.status === 'running' || agent.status === 'queued') && agent.startedAt ? Math.max(0, (now - agent.startedAt) / 1000) : null
}

export const fmtTokens = (n: number): string =>
  !Number.isFinite(n) || n <= 0 ? '0' : n < 1000 ? String(Math.round(n)) : n < 10_000 ? `${(n / 1000).toFixed(1)}k` : `${Math.round(n / 1000)}k`

export function fmtDuration(seconds: number): string {
  if (seconds < 60) return `${Math.max(0, Math.round(seconds))}s`
  const total = Math.max(0, Math.round(seconds)), days = Math.floor(total / 86_400)
  const hours = Math.floor((total % 86_400) / 3_600), mins = Math.floor((total % 3_600) / 60), secs = total % 60
  if (days > 0) return `${days}d ${hours}h`
  if (hours > 0) return mins === 0 ? `${hours}h` : `${hours}h ${mins}m`
  return secs === 0 ? `${mins}m` : `${mins}m ${secs}s`
}
