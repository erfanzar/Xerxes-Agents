// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createCpuMeter, machineStats } from '../src/runtime/machineStats.js'

test('CPU load covers the time since the last call, and a first or stale call samples again', async () => {
  const samples = [
    { at: 0, busy: 0, total: 0 }, { at: 250, busy: 50, total: 100 }, // first call: own short sample
    { at: 5000, busy: 60, total: 200 }, // 10 busy of 100
    { at: 5100, busy: 199, total: 300 }, // too soon: keep the last value
    { at: 900_000, busy: 500, total: 1000 }, { at: 900_250, busy: 575, total: 1100 }, // stale: sample again
  ]
  let waits = 0
  const cpu = createCpuMeter(() => samples.shift()!, async () => { waits++ })
  expect(await cpu()).toBe(50)
  expect(await cpu()).toBe(10)
  expect(await cpu()).toBe(10)
  expect(await cpu()).toBe(75)
  expect(waits).toBe(2)
})

test('memory and disk stay within their totals, and an unreadable folder only drops the disk', async () => {
  const stats = await machineStats(import.meta.dir)
  expect(stats.memory.used).toBeGreaterThan(0)
  expect(stats.memory.used).toBeLessThanOrEqual(stats.memory.total)
  expect(stats.disk!.used).toBeLessThanOrEqual(stats.disk!.total)
  expect((await machineStats('/definitely/not/here')).disk).toBeNull()
})
