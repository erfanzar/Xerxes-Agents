// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { FailureInjector } from '../src/runtime/failureInjector.js'

test('failure injector throws when a matching rule fires', async () => {
  await expect(new FailureInjector({ rules: [{ mode: 'error', probability: 1, errorMessage: 'injected' }] }).inject('write', async () => 'ok')).rejects.toThrow('injected')
})

test('failure injector passes when probability misses', async () => {
  expect(await new FailureInjector({ rules: [{ mode: 'error', probability: 0 }], random: () => 0.5 }).inject('read', async () => 'ok')).toBe('ok')
})

test('failure injector matches operations and adds latency', async () => {
  let ran = false
  const res = await new FailureInjector({ rules: [{ mode: 'latency', probability: 1, latencyMs: 2, match: op => op === 'slow' }] }).inject('slow', async () => { ran = true; return 'done' })
  expect(ran).toBeTrue()
  expect(res).toBe('done')
})
