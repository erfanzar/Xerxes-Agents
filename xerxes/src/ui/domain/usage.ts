// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { Usage } from '../types.js'

export const ZERO: Usage = { cache_read: 0, cache_write: 0, calls: 0, input: 0, output: 0, total: 0 }
export interface UsageTelemetryDelta { llm_ms?: number; ttft_ms?: number }

export function mergeLiveUsage(base: Usage, incoming: Usage | undefined, delta: UsageTelemetryDelta | undefined): Usage {
  const next: Usage = incoming ? { ...base, ...incoming } : { ...base }
  if (!delta) return next
  if (delta.llm_ms !== undefined && Number.isFinite(delta.llm_ms)) {
    next.llm_ms = (base.llm_ms ?? 0) + Math.max(0, delta.llm_ms)
    next.llm_steps = (base.llm_steps ?? 0) + 1
  }
  if (delta.ttft_ms !== undefined && Number.isFinite(delta.ttft_ms)) {
    const samples = base.ttft_samples ?? (base.ttft_avg_ms ? Math.max(1, base.llm_steps ?? 1) : 0)
    const total = base.ttft_total_ms ?? (base.ttft_avg_ms ?? 0) * samples
    next.ttft_samples = samples + 1
    next.ttft_total_ms = total + Math.max(0, delta.ttft_ms)
    next.ttft_avg_ms = next.ttft_total_ms / next.ttft_samples
  }
  return next
}
