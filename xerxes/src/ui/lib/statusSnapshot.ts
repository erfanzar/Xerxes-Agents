// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
export interface StatusSnapshot {
  activeSkill: string; cacheReadTokens: number; cacheWriteTokens: number; contextWindow: number
  costUsd: number; durationSeconds: number; inputTokens: number; model: string
  outputTokens: number; permissionMode: string; queueDepth: number
}
export interface StatusSnapshotRecord extends StatusSnapshot { cacheHitRate: number; contextPercent: number; contextUsed: number }

export const DEFAULT_STATUS_SNAPSHOT: Readonly<StatusSnapshot> = {
  activeSkill: '', cacheReadTokens: 0, cacheWriteTokens: 0, contextWindow: 0, costUsd: 0,
  durationSeconds: 0, inputTokens: 0, model: '', outputTokens: 0, permissionMode: 'accept-all', queueDepth: 0,
}

export const createStatusSnapshot = (values: Partial<StatusSnapshot> = {}): StatusSnapshot => ({
  activeSkill: values.activeSkill ?? DEFAULT_STATUS_SNAPSHOT.activeSkill,
  cacheReadTokens: values.cacheReadTokens ?? DEFAULT_STATUS_SNAPSHOT.cacheReadTokens,
  cacheWriteTokens: values.cacheWriteTokens ?? DEFAULT_STATUS_SNAPSHOT.cacheWriteTokens,
  contextWindow: values.contextWindow ?? DEFAULT_STATUS_SNAPSHOT.contextWindow,
  costUsd: values.costUsd ?? DEFAULT_STATUS_SNAPSHOT.costUsd,
  durationSeconds: values.durationSeconds ?? DEFAULT_STATUS_SNAPSHOT.durationSeconds,
  inputTokens: values.inputTokens ?? DEFAULT_STATUS_SNAPSHOT.inputTokens,
  model: values.model ?? DEFAULT_STATUS_SNAPSHOT.model,
  outputTokens: values.outputTokens ?? DEFAULT_STATUS_SNAPSHOT.outputTokens,
  permissionMode: values.permissionMode ?? DEFAULT_STATUS_SNAPSHOT.permissionMode,
  queueDepth: values.queueDepth ?? DEFAULT_STATUS_SNAPSHOT.queueDepth,
})

export const isYoloEnabled = (permissionMode?: string): boolean => (permissionMode || 'accept-all') === 'accept-all'
export const statusContextUsed = (s: StatusSnapshot): number => s.inputTokens + s.cacheReadTokens
export const statusContextPercent = (s: StatusSnapshot): number => (s.contextWindow <= 0 ? 0 : Math.min(100, (100 * statusContextUsed(s)) / s.contextWindow))

export const statusCacheHitRate = (s: StatusSnapshot): number => {
  const total = s.inputTokens + s.cacheReadTokens + s.cacheWriteTokens
  return total <= 0 ? 0 : s.cacheReadTokens / total
}

export const statusSnapshotRecord = (s: StatusSnapshot): StatusSnapshotRecord =>
  ({ ...s, cacheHitRate: statusCacheHitRate(s), contextPercent: statusContextPercent(s), contextUsed: statusContextUsed(s) })

export const compactStatusNumber = (v: number): string =>
  v >= 1_000_000 ? `${(v / 1_000_000).toFixed(1)}M` : v >= 1_000 ? `${(v / 1_000).toFixed(1)}K` : String(v)

export const formatStatusDuration = (seconds: number): string => {
  const total = Math.max(0, Math.trunc(seconds)), days = Math.trunc(total / 86_400)
  const hours = Math.trunc((total % 86_400) / 3_600), mins = Math.trunc((total % 3_600) / 60), secs = total % 60
  if (days > 0) return `${days}d ${hours}h`
  const pad = (n: number) => String(n).padStart(2, '0')
  return hours > 0 ? `${hours}:${pad(mins)}:${pad(secs)}` : `${pad(mins)}:${pad(secs)}`
}

export const formatStatus = (s: StatusSnapshot): string => {
  const cache = s.cacheReadTokens || s.cacheWriteTokens ? `/${compactStatusNumber(s.cacheReadTokens)}c/${compactStatusNumber(s.cacheWriteTokens)}cw` : ''
  const extras = [
    ...(s.queueDepth ? [`queued=${s.queueDepth}`] : []),
    ...(s.activeSkill ? [`skill=${s.activeSkill}`] : []),
    ...(isYoloEnabled(s.permissionMode) ? ['YOLO ON'] : s.permissionMode && s.permissionMode !== 'auto' ? [s.permissionMode] : []),
  ]
  const ctx = s.contextWindow > 0 ? `${statusContextPercent(s).toFixed(0)}% ctx` : 'ctx unknown'
  return `${s.model || '(no model)'} | ${compactStatusNumber(s.inputTokens)}in/${compactStatusNumber(s.outputTokens)}out${cache} | $${s.costUsd.toFixed(4)} | ${ctx} | ${formatStatusDuration(s.durationSeconds)}${extras.length ? ` | ${extras.join(' ')}` : ''}`
}
