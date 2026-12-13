// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type FailoverFamily = 'claude' | 'codex'
export interface FailoverSettings { readonly enabled: boolean; readonly threshold: number }
export const DEFAULT_FAILOVER_SETTINGS: FailoverSettings = { enabled: true, threshold: 95 }
export interface FailoverCandidate { readonly name: string; readonly provider: string; readonly peakUsed: number | undefined }
export interface FailoverChoice { readonly to: string; readonly peakUsed: number }

export function failoverFamily(provider: string): FailoverFamily | undefined {
  const name = provider.trim().toLowerCase()
  return name === 'claude-code' ? 'claude' : name === 'openai-codex' ? 'codex' : undefined
}

export function chooseFailover(
  current: { readonly name: string; readonly provider: string },
  candidates: readonly FailoverCandidate[],
  threshold: number,
): FailoverChoice | undefined {
  const family = failoverFamily(current.provider)
  if (!family) return undefined
  let best: FailoverChoice | undefined
  for (const c of candidates) {
    if (c.name === current.name || failoverFamily(c.provider) !== family) continue
    if (c.peakUsed === undefined || !Number.isFinite(c.peakUsed) || c.peakUsed >= threshold) continue
    if (!best || c.peakUsed < best.peakUsed) best = { to: c.name, peakUsed: c.peakUsed }
  }
  return best
}

export function parseFailoverSettings(runtime: Readonly<Record<string, unknown>>): FailoverSettings {
  const mode = runtime.account_failover, raw = runtime.account_failover_threshold
  return {
    enabled: mode === undefined ? DEFAULT_FAILOVER_SETTINGS.enabled : mode === true || mode === 'on',
    threshold: typeof raw === 'number' && Number.isFinite(raw) && raw >= 1 && raw <= 100 ? raw : DEFAULT_FAILOVER_SETTINGS.threshold,
  }
}
