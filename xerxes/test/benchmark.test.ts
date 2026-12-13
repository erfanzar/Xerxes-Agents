// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { Benchmark } from '../src/runtime/benchmark.js'

test('benchmark records success distribution and percentile statistics', async () => {
  let now = 0
  const summary = await new Benchmark({ name: 'identity', iterations: 10, now: () => now }).run(async () => { now += 5 })
  expect(summary).toMatchObject({ name: 'identity', iterations: 10, successes: 10, failures: 0, meanMs: 5, p50Ms: 5, p95Ms: 5 })
})

test('benchmark records failures without throwing', async () => {
  let now = 0, counter = 0
  const summary = await new Benchmark({ name: 'failing', iterations: 4, now: () => now }).run(async () => {
    if (++counter % 2 === 0) throw new Error('boom')
    now += 1
  })
  expect(summary).toMatchObject({ successes: 2, failures: 2, meanMs: 0.5 })
})
