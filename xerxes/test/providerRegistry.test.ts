// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { ConfigurationError } from '../src/core/errors.js'
import { calcCost, detectProvider, effectiveContextLimit, PROVIDERS, providerDefaultHeaders, providerModel, resolveProvider } from '../src/llms/providerRegistry.js'
import { seedModelsDev } from './fixtures/modelsDev.js'

seedModelsDev()

test('provider routing preserves explicit prefixes and Kimi Code overrides', () => {
  expect(detectProvider('anthropic/claude-sonnet-4-6')).toBe('anthropic')
  expect(detectProvider('claude-haiku-4-5')).toBe('anthropic')
  expect(detectProvider('kimi-for-coding')).toBe('openai')
  expect(resolveProvider('kimi-code/kimi-for-coding')).toBe('kimi-code')
  expect(resolveProvider('gpt-4o', { base_url: 'https://api.kimi.com/coding/v1' })).toBe('kimi-code')
  const cases: readonly [string, Parameters<typeof providerModel>[1], string][] = [
    ['openrouter/anthropic/claude-sonnet-4.5', 'openrouter', 'anthropic/claude-sonnet-4.5'],
    ['nvidia/nemotron-3.5-super-vl-120b-a12b', 'nvidia', 'nvidia/nemotron-3.5-super-vl-120b-a12b'],
    ['nvidia/nemotron-3.5-super-vl-120b-a12b', 'openai', 'nvidia/nemotron-3.5-super-vl-120b-a12b'],
    ['nvidia/nemotron-3.5-super-vl-120b-a12b', 'custom', 'nvidia/nemotron-3.5-super-vl-120b-a12b'],
    ['nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b', 'nvidia', 'nvidia/nemotron-3.5-super-vl-120b-a12b'],
    ['nvidia/meta/llama-3.1-405b', 'nvidia', 'meta/llama-3.1-405b'],
    ['openai/gpt-oss-120b', 'nvidia', 'openai/gpt-oss-120b'],
    ['openai/gpt-oss-120b', 'groq', 'openai/gpt-oss-120b'],
    ['Qwen/Qwen2.5-7B-Instruct-Turbo', 'together', 'Qwen/Qwen2.5-7B-Instruct-Turbo'],
    ['accounts/fireworks/models/deepseek-v4-flash', 'fireworks', 'accounts/fireworks/models/deepseek-v4-flash'],
    ['huggingface/Qwen/Qwen3', 'huggingface', 'Qwen/Qwen3'],
    ['openai/gpt-4o', 'openai', 'gpt-4o'],
    ['codex/gpt-5.3-codex', 'openai-codex', 'gpt-5.3-codex'],
    ['kimi/kimi-latest', 'kimi-code', 'kimi-latest'],
  ]
  for (const [m, p, expected] of cases) expect(providerModel(m, p)).toBe(expected)
})

test('unrecognized explicit prefixes are rejected instead of silently routed to OpenAI', () => {
  expect(() => detectProvider('missing-provider/gpt-4o')).toThrow(ConfigurationError)
  expect(() => detectProvider('missing-provider/gpt-4o')).toThrow("unknown provider prefix 'missing-provider'")
  expect(() => resolveProvider('missing-provider/gpt-4o')).toThrow(ConfigurationError)
  expect(resolveProvider('missing-provider/gpt-4o', { provider: 'openrouter' })).toBe('openrouter')
  expect(detectProvider('claude_code/sonnet')).toBe('claude-code')
  expect(detectProvider('unprefixed-model')).toBe('openai')
})

test('explicit provider overrides win over model-prefix routing for every known provider', () => {
  expect(resolveProvider('anthropic/claude-sonnet-4.5', { provider: 'openrouter' })).toBe('openrouter')
  expect(resolveProvider('gpt-4o', { provider: 'anthropic' })).toBe('anthropic')
  expect(resolveProvider('claude-sonnet-4-6', { provider: 'openai' })).toBe('openai')
  expect(resolveProvider('llama3.3', { provider_type: 'openrouter' })).toBe('openrouter')
  expect(resolveProvider('sonnet', { provider: 'claude_code' })).toBe('claude-code')
})

test('unknown explicit provider overrides are rejected instead of enabling automatic routing', () => {
  expect(() => resolveProvider('gpt-4o', { provider: 'not-a-provider' })).toThrow(ConfigurationError)
  expect(() => resolveProvider('gpt-4o', { provider: 'not-a-provider' })).toThrow("Configuration provider: unknown provider 'not-a-provider'; omit provider/provider_type to enable automatic model routing")
  expect(() => resolveProvider('claude-sonnet-4-6', { provider_type: 'legacy-missing' })).toThrow("Configuration provider_type: unknown provider 'legacy-missing'; omit provider/provider_type to enable automatic model routing")
  expect(() => resolveProvider('gpt-4o', { provider: 'not-a-provider', provider_type: 'openrouter' })).toThrow("Configuration provider: unknown provider 'not-a-provider'")
})

test('the registry contains no invented context or output-capacity defaults', () => {
  expect(calcCost('gpt-4o', 1_000_000, 1_000_000)).toBe(12.5)
  for (const p of Object.values(PROVIDERS)) { expect(p).not.toHaveProperty('contextLimit'); expect(p).not.toHaveProperty('maxOutput') }
  expect(effectiveContextLimit()).toBe(0)
  expect(effectiveContextLimit({ contextLimit: 262_144 })).toBe(262_144)
  expect(effectiveContextLimit({ contextLimit: 262_144, requestedOutputTokens: 32_000 })).toBe(230_144)
  expect(effectiveContextLimit({ contextLimit: 262_144, requestedOutputTokens: 300_000 })).toBe(0)
  expect(providerDefaultHeaders('kimi-code')).toMatchObject({ 'User-Agent': 'claude-code/1.0.0' })
})

test('GOOGLE_API_KEY also selects Gemini when several providers list the same bare id', () => {
  seedModelsDev({ google: { id: 'google', models: { 'shared-gemini': { id: 'shared-gemini' } } }, openrouter: { id: 'openrouter', models: { 'shared-gemini': { id: 'shared-gemini' } } } })
  try {
    expect(detectProvider('shared-gemini', { GOOGLE_API_KEY: 'fake-google' })).toBe('gemini')
    expect(detectProvider('shared-gemini', { GEMINI_API_KEY: 'fake-gemini' })).toBe('gemini')
    expect(detectProvider('shared-gemini', { GOOGLE_API_KEY: 'fake-google', OPENROUTER_API_KEY: 'fake-router' })).toBe('openai')
  } finally { seedModelsDev() }
})

test('a bare id several providers list goes to the one this environment holds a key for', () => {
  seedModelsDev({ anthropic: { id: 'anthropic', models: { 'shared-model': { id: 'shared-model' } } }, openrouter: { id: 'openrouter', models: { 'shared-model': { id: 'shared-model' } } } })
  try {
    expect(detectProvider('shared-model', { ANTHROPIC_API_KEY: 'k' })).toBe('anthropic')
    expect(detectProvider('shared-model', {})).toBe('openai')
    expect(detectProvider('shared-model', { ANTHROPIC_API_KEY: 'k', OPENROUTER_API_KEY: 'k' })).toBe('openai')
  } finally { seedModelsDev() }
})
