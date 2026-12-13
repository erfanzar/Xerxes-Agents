// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { CostEvent, CostTracker, UNSCOPED_COST_SCOPE } from '../src/runtime/costTracker.js'
import { seedModelsDev } from './fixtures/modelsDev.js'

seedModelsDev()
const FIXED_NOW = () => new Date('2026-07-13T10:00:00.000Z')

test('a turn is priced from published rates only: no invented service-tier or cache multipliers', () => {
  const t = new CostTracker({ now: FIXED_NOW })
  const full = t.recordTurn('openai/gpt-4o', 1_000, 500, 'full', { cacheReadTokens: 100 })
  const flex = t.recordTurn('openai/gpt-4o', 1_000, 500, 'flex', { cacheReadTokens: 100, serviceTier: 'flex' })
  expect(full.costUsd).toBeCloseTo((1_000 * 2.5 + 500 * 10 + 100 * 1.25) / 1_000_000, 12)
  expect(flex.costUsd).toBeCloseTo(full.costUsd, 12)
  expect(t.recordTurn('unpriced-model', 1_000, 500).costUsd).toBe(0)
})

test('cost tracker uses published provider pricing, cache included', () => {
  const t = new CostTracker({ agentId: 'planner', sessionId: 'session-a', now: FIXED_NOW })
  const ev = t.recordTurn('openai/gpt-4o', 1_000, 500, 'turn_1', { cacheReadTokens: 100, cacheCreationTokens: 20 })
  expect(ev).toMatchObject({
    model: 'openai/gpt-4o', inputTokens: 1_000, outputTokens: 500, label: 'turn_1',
    timestamp: '2026-07-13T10:00:00.000Z', cacheReadTokens: 100, cacheCreationTokens: 20, sessionId: 'session-a', agentId: 'planner',
  })
  expect(ev.costUsd).toBeCloseTo(0.007625, 12)
  expect(t.totalCostUsd).toBeCloseTo(0.007625, 12)
  expect(t.totalInputTokens).toBe(1_000)
  expect(t.totalOutputTokens).toBe(500)
  expect(t.totalTokens).toBe(1_500)
  expect(t.totalCacheReadTokens).toBe(100)
  expect(t.totalCacheCreationTokens).toBe(20)
  expect(t.cacheHitRate()).toBeCloseTo(100 / 1_120, 12)
  expect(t.summary()).toContain('Total cost: $0.0076')
  expect(t.summary()).toContain('**openai/gpt-4o**: $0.0076 (1 turns, 1,500 tokens)')
  expect(t.asDicts()).toEqual([{
    model: 'openai/gpt-4o', in_tokens: 1_000, out_tokens: 500, cost_usd: ev.costUsd, label: 'turn_1', timestamp: '2026-07-13T10:00:00.000Z',
  }])
  expect(t.asRecords()[0]).toMatchObject({ cache_read_tokens: 100, cache_creation_tokens: 20, session_id: 'session-a', agent_id: 'planner' })
})

test('cost tracker groups a shared ledger by model, session, and agent without losing raw costs', () => {
  const t = new CostTracker({ costCalculator: (m, i, o) => (m === 'priced' ? (i + o * 2) / 1_000 : 0) })
  t.recordTurn('priced', 100, 50, 's1-a1', { sessionId: 'session-1', agentId: 'agent-1' })
  t.recordTurn('priced', 40, 10, 's1-a2', { sessionId: 'session-1', agentId: 'agent-2' })
  t.recordRaw('image', 0.03, 'image-model', { sessionId: 'session-2', agentId: 'agent-1' })
  t.recordRaw('unattributed', 0.01)
  expect(t.byModel()).toMatchObject({ priced: { turns: 2, inputTokens: 140, outputTokens: 60, costUsd: 0.26 }, 'image-model': { turns: 1, costUsd: 0.03 } })
  expect(t.bySession()).toMatchObject({
    'session-1': { turns: 2, inputTokens: 140, outputTokens: 60, costUsd: 0.26 }, 'session-2': { turns: 1, costUsd: 0.03 }, [UNSCOPED_COST_SCOPE]: { turns: 1, costUsd: 0.01 },
  })
  expect(t.byAgent()).toMatchObject({ 'agent-1': { turns: 2, costUsd: 0.23 }, 'agent-2': { turns: 1, costUsd: 0.06 }, [UNSCOPED_COST_SCOPE]: { turns: 1, costUsd: 0.01 } })
  expect(t.forSession('session-1')).toMatchObject({ turns: 2, tokens: 200, costUsd: 0.26 })
  expect(t.forAgent('agent-1')).toMatchObject({ turns: 2, costUsd: 0.23 })
  expect(t.events).toHaveLength(4)
  expect(t.eventCount).toBe(4)
  expect(t.forSession('missing')).toMatchObject({ turns: 0, costUsd: 0, cacheHitRate: 0 })
})

test('cost events are immutable, unknown models cost zero, and invalid accounting values fail fast', () => {
  const t = new CostTracker({ now: FIXED_NOW })
  const unknown = t.recordTurn('unknown-model', 200, 100, 'unknown', { cacheReadTokens: 50 })
  expect(unknown.costUsd).toBe(0)
  expect(Object.isFrozen(unknown)).toBe(true)
  expect(() => t.recordTurn('gpt-4o', -1, 0)).toThrow('inputTokens')
  expect(() => t.recordRaw('bad', Number.NaN)).toThrow('costUsd')
  expect(() => new CostEvent({ model: 'gpt-4o', inputTokens: 0, outputTokens: 0, costUsd: 0, timestamp: 'not-a-date' })).toThrow('timestamp')
  const calls: unknown[] = []
  const probe = new CostTracker({ costCalculator: (_m, i, o, s) => { calls.push([i, o, s?.cacheReadTokens ?? 0]); return 1 } })
  probe.recordTurn('fixture', 1, 2)
  expect(calls).toEqual([[1, 2, 0]])
  probe.recordTurn('fixture', 1, 2, '', { cacheReadTokens: 1 })
  expect(calls).toEqual([[1, 2, 0], [1, 2, 1]])
  t.clear()
  expect(t.eventCount).toBe(0)
  expect(t.totalCost).toBe(0)
})

test('source breakdown separates housekeeping spend from the user turn within one session', () => {
  const t = new CostTracker({ costCalculator: (_m, i, o) => (i + o) / 1_000 })
  t.recordTurn('big', 4_000, 1_000, 'turn_1', { sessionId: 's1', source: 'main' })
  t.recordTurn('small', 2_000, 500, 'compact', { sessionId: 's1', source: 'compaction' })
  t.recordTurn('small', 400, 100, 'title', { sessionId: 's1', source: 'session_title' })
  t.recordTurn('small', 9_000, 1_000, 'compact', { sessionId: 's2', source: 'compaction' })
  t.recordTurn('big', 1_000, 0, 'legacy', { sessionId: 's1' })
  const bd = t.sourceBreakdown({ sessionId: 's1' })
  expect(bd.total.costUsd).toBeCloseTo(9, 12)
  expect(bd.main.costUsd).toBeCloseTo(5, 12)
  expect(bd.housekeeping.costUsd).toBeCloseTo(3, 12)
  expect(bd.housekeeping.turns).toBe(2)
  expect(bd.untagged.costUsd).toBeCloseTo(1, 12)
  expect(bd.housekeepingCostShare).toBeCloseTo(3 / 9, 12)
  expect(bd.bySource).toMatchObject({
    main: { turns: 1, costUsd: 5 }, compaction: { turns: 1, costUsd: 2.5 }, session_title: { turns: 1, costUsd: 0.5 }, [UNSCOPED_COST_SCOPE]: { turns: 1, costUsd: 1 },
  })
  expect(t.bySource()).toMatchObject({ compaction: { turns: 2, costUsd: 12.5 } })
  expect(t.forSource('session_title')).toMatchObject({ turns: 1, costUsd: 0.5 })
  expect(t.forSource('speculation')).toMatchObject({ turns: 0, costUsd: 0 })
  expect(t.sourceBreakdown().total.costUsd).toBeCloseTo(19, 12)
  expect(t.asRecords()[1]).toMatchObject({ source: 'compaction' })
  expect(t.summary()).toContain('Housekeeping share: 68.4%')
})

test('an untagged ledger keeps its existing totals, records, and summary shape', () => {
  const t = new CostTracker({ now: FIXED_NOW })
  t.recordTurn('openai/gpt-4o', 1_000, 500, 'turn_1')
  expect(t.asRecords()[0]).toMatchObject({ source: null })
  expect(t.summary()).not.toContain('By Source')
  const bd = t.sourceBreakdown()
  expect(bd.untagged.turns).toBe(1)
  expect(bd.housekeeping.turns).toBe(0)
  expect(bd.housekeepingCostShare).toBe(0)
  const scoped = new CostTracker({ sessionId: 'compactor', source: 'compaction' })
  scoped.recordRaw('embedding', 0.02)
  expect(scoped.events[0]?.source).toBe('compaction')
  expect(scoped.sourceBreakdown({ sessionId: 'compactor' }).housekeepingCostShare).toBe(1)
})
