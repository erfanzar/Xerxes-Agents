// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { executeExecutionPlan, PlanExecutionAbortedError } from '../src/cortex/planner.js'

test('execution plans propagate cancellation and cap parallel step concurrency', async () => {
  const plan = {
    id: 'bounded-plan', objective: 'bounded cancellable work', complexity: 'low' as const, estimatedMinutes: 0,
    steps: Array.from({ length: 8 }, (_, i) => ({ id: String(i), action: 'run', description: `Step ${i}`, arguments: {}, dependencies: [] })),
  }
  let active = 0, maxActive = 0
  await executeExecutionPlan(plan, async () => {
    active++; maxActive = Math.max(maxActive, active); await Bun.sleep(5); active--; return 'ok'
  }, { parallel: true, maxParallel: 2 })
  expect(maxActive).toBe(2)

  const controller = new AbortController()
  let started = 0
  const pending = executeExecutionPlan(plan, async () => {
    started++; controller.abort(new Error('stop plan')); await Bun.sleep(2); return 'late'
  }, { parallel: true, maxParallel: 1, signal: controller.signal })
  await expect(pending).rejects.toBeInstanceOf(PlanExecutionAbortedError)
  expect(started).toBe(1)
})
