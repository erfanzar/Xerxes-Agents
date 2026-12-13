// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'

import { DEFAULT_RETRY_POLICY, PROVIDERS, retryPolicyForModel } from '../src/llms/providerRegistry.js'
import { DEFAULT_RETRY_DELAYS } from '../src/streaming/loop.js'

describe('per-provider retry policies', () => {
  test('unrouted providers inherit the shared default policy', () => {
    expect(retryPolicyForModel('anthropic/claude-sonnet-4')).toEqual(DEFAULT_RETRY_POLICY)
    expect(DEFAULT_RETRY_POLICY.delaysMs).toEqual([...DEFAULT_RETRY_DELAYS])
    expect(DEFAULT_RETRY_POLICY.delaysMs).toEqual([10_000, 10_000, 10_000, 10_000])
    expect(DEFAULT_RETRY_POLICY.maxSuggestedDelayMs).toBe(60_000)
  })

  test('local routes retry fast and cap server hints low', () => {
    const ollama = retryPolicyForModel('ollama/llama3')
    expect(ollama.delaysMs).toEqual([250, 500])
    expect(ollama.maxSuggestedDelayMs).toBeLessThan(DEFAULT_RETRY_POLICY.maxSuggestedDelayMs)
    expect(retryPolicyForModel('lmstudio/x')).toEqual(ollama)
  })

  test('the subscription codex route shares the default 5x10s recovery cadence', () => {
    expect(retryPolicyForModel('openai-codex/gpt-5.2')).toEqual(DEFAULT_RETRY_POLICY)
  })

  test('every declared policy is internally consistent', () => {
    for (const [name, cfg] of Object.entries(PROVIDERS)) {
      if (cfg.retry === undefined) continue
      expect(cfg.retry.delaysMs.length, name).toBeGreaterThan(0)
      for (const d of cfg.retry.delaysMs) expect(Number.isFinite(d) && d >= 0, `${name} delay ${d}`).toBe(true)
      expect(cfg.retry.maxSuggestedDelayMs, name).toBeGreaterThanOrEqual(0)
    }
  })
})
