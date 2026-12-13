// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { describe, expect, it } from 'vitest'
import {
  compactStatusNumber, createStatusSnapshot, formatStatus, formatStatusDuration,
  isYoloEnabled, statusCacheHitRate, statusContextPercent, statusContextUsed, statusSnapshotRecord
} from './statusSnapshot.js'

describe('status snapshots', () => {
  it('supplies complete defaults with zero derived utilization', () => {
    const snapshot = createStatusSnapshot()
    expect([statusContextUsed(snapshot), statusContextPercent(snapshot), statusCacheHitRate(snapshot)]).toEqual([0, 0, 0])
    expect([isYoloEnabled(), isYoloEnabled(snapshot.permissionMode), isYoloEnabled('auto')]).toEqual([true, true, false])
  })
  it('includes cache reads in context and cache hit calculations', () => {
    const snapshot = createStatusSnapshot({ cacheReadTokens: 80_000, contextWindow: 200_000, inputTokens: 20_000 })
    expect([statusContextUsed(snapshot), statusContextPercent(snapshot), statusCacheHitRate(snapshot)]).toEqual([100_000, 50, 0.8])
    expect(statusSnapshotRecord(snapshot)).toMatchObject({ cacheHitRate: 0.8, contextPercent: 50, contextUsed: 100_000 })
  })
  it('caps context percentage and handles an unavailable context window', () => {
    expect(statusContextPercent(createStatusSnapshot({ contextWindow: 100, inputTokens: 200 }))).toBe(100)
    const unknown = createStatusSnapshot({ contextWindow: 0, inputTokens: 200 })
    expect(statusContextPercent(unknown)).toBe(0); expect(formatStatus(unknown)).toContain('ctx unknown')
  })
})

describe('formatStatus', () => {
  it('renders model, token totals, cost, context, and duration', () => {
    const line = formatStatus(createStatusSnapshot({ contextWindow: 200_000, costUsd: 0.05, durationSeconds: 42, inputTokens: 1_000, model: 'claude-opus-4-7', outputTokens: 500 }))
    for (const part of ['claude-opus-4-7', '1.0Kin/500out', '$0.0500', '00:42', 'YOLO ON']) expect(line).toContain(part)
  })
  it('includes cache, skill, queue, and non-auto permission extras', () => {
    const line = formatStatus(createStatusSnapshot({ activeSkill: 'plan', cacheReadTokens: 500, cacheWriteTokens: 10, model: 'm', permissionMode: 'manual', queueDepth: 2 }))
    for (const part of ['/500c/10cw', 'skill=plan', 'queued=2', 'manual']) expect(line).toContain(part)
  })
  it('uses stable compact count and duration formats', () => {
    expect([compactStatusNumber(1_250), compactStatusNumber(1_250_000), formatStatusDuration(-3), formatStatusDuration(3_661.9)])
      .toEqual(['1.3K', '1.3M', '00:00', '1:01:01'])
  })
})
