// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { afterEach, describe, expect, it } from 'vitest'

import { getOverlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { formatUsageError, normalizeModelUsageRows, UsageOverlay } from '../opentui/usageOverlay.js'
import { DARK_THEME } from '../theme.js'
import { expectFrame, pressEscape, pressKey, waitForCond, waitForFrame, withGateway } from './support/overlayRenderHarness.js'

const now = 1_800_000_000_000
const rawTokenErr = 'ChatGPT token refresh failed (401): {\n  "error": {\n    "message": "Your refresh token has already been used to generate a new access token. Please try signing in again.",\n    "type": "invalid_request_error",\n    "param": null,\n    "code": "refresh_token_reused"\n  }\n}'

const realisticReport = {
  ok: true, fetched_at: now,
  session: {
    model: 'claude-code/opus', turn_count: 41, llm_steps: 1_200, tool_steps: 1_556,
    llm_duration_ms: 7_267_000, tool_duration_ms: 18_146_000, ttft_avg_ms: 5_000, tokens_per_second: 128.4,
    cache_hit_rate: 0.99, input: 2_100, output: 606_000, calls: 1_031, context_used: 277_000, context_max: 1_000_000, cost_basis: 'subscription',
  },
  profiles: [
    {
      profile: 'claude-code', label: 'Claude Code', provider: 'claude', model: 'claude-opus-4.6', active: true, source: 'claude', status: 'ok', plan: 'team', fetchedAt: now,
      windows: [{ label: '5-hour', usedPercent: 33, resetAfterSeconds: 10_140 }, { label: 'weekly', usedPercent: 12, resetAfterSeconds: 1_140 }],
    },
    {
      profile: 'openrouter', label: 'openrouter', provider: 'openrouter', model: 'qwen4-max', active: false, source: 'openrouter', status: 'ok', balance: '$22.86 left', windows: [],
      facts: [
        { label: 'Credit left', value: '$22.86 of $115.00' }, { label: 'Spent today', value: '$0.00' },
        { label: 'This week', value: '$0.00' }, { label: 'This month', value: '$0.00' }, { label: 'All time (this key)', value: '$92.14' },
      ],
    },
    { profile: 'codex-Erfan', label: 'codex-Erfan', provider: 'openai-codex', model: 'gpt-6.2-sol', active: false, source: 'codex', status: 'error', windows: [], message: rawTokenErr },
  ],
  models: [
    { model: 'gemini-3.8-flash', profile: 'gemini', calls: 979, input_tokens: 3_800_000, output_tokens: 401_000, cache_read_tokens: 128_800_000, cache_write_tokens: 0, cost_usd: 14.0 },
    { model: 'gpt-6.2-sol', profile: 'codex-Omid', calls: 859, input_tokens: 31_900_000, output_tokens: 162_000, cache_read_tokens: 125_300_000, cache_write_tokens: 0, cost_basis: 'subscription' },
    { model: 'gpt-6.2-sol', profile: 'codex-Erfan', calls: 931, input_tokens: 19_700_000, output_tokens: 187_000, cache_read_tokens: 58_300_000, cache_write_tokens: 0, cost_basis: 'subscription' },
  ],
}

afterEach(() => resetOverlayState())

describe('UsageOverlay redesign', () => {
  it('sanitizes multi-line raw JSON provider errors into a single human sentence', () => {
    const raw = 'ChatGPT token refresh failed (401): {\n  "error": {\n    "message": "Your refresh token has already been used to generate a new access token. Please try signing in again.",\n    "type": "invalid_request_error",\n    "code": "refresh_token_reused"\n  }\n}'
    expect(formatUsageError(raw)).toBe('Your refresh token has already been used to generate a new access token. Please try signing in again.')
    expect(formatUsageError('Plain single line error')).toBe('Plain single line error')
  })

  it('merges identical model entries and disambiguates duplicate model names across profiles', () => {
    const rows = normalizeModelUsageRows([
      { model: 'gpt-6.2-sol', profile: 'codex-Omid', calls: 10, input: 100, output: 20, cacheRead: 0, cacheWrite: 0, costBasis: 'subscription' },
      { model: 'gpt-6.2-sol', profile: 'codex-Omid', calls: 5, input: 50, output: 10, cacheRead: 0, cacheWrite: 0, costBasis: 'subscription' },
      { model: 'gpt-6.2-sol', profile: 'codex-Erfan', calls: 7, input: 70, output: 15, cacheRead: 0, cacheWrite: 0, costBasis: 'subscription' },
    ])
    expect(rows).toHaveLength(2)
    expect(rows[0]).toMatchObject({ model: 'gpt-6.2-sol', qualifier: 'codex-Omid', calls: 15 })
    expect(rows[1]).toMatchObject({ model: 'gpt-6.2-sol', qualifier: 'codex-Erfan', calls: 7 })
  })

  it('renders a wide 2-pane borderless Usage dashboard with zero dot leaders and sanitized errors', async () => {
    patchOverlayState({ usage: true })
    await withGateway(<UsageOverlay t={DARK_THEME} />, async ({ screen }) => {
      const frame = await waitForFrame(screen, 'Claude Code')
      expectFrame(frame, [
        'This session', 'claude-code/opus · Included in plan', '2,756', '1,031', 'First response  5.0s',
        '$22.86 left of $115.00 · today $0.00 · month $0.00 · all time $92.14',
        'Your refresh token has already been used', '│', 'MODEL', 'COST', 'CALLS', 'TOKENS', '$14.00',
        'gpt-6.2-sol (codex-Omid)', 'gpt-6.2-sol (codex-Erfan)', 'Keyboard:', 'Esc close',
      ], ['.....', 'invalid_request_error', 'refresh_token_reused'])

      await pressKey(screen, 'TAB')
      expectFrame(screen, ['By model · active'])

      await pressEscape(screen)
      await waitForCond(() => expect(getOverlayState().usage).toBe(false))
    }, { width: 180, height: 45, request: async () => realisticReport })
  })

  it('stacks cleanly without dot leaders on narrower 80x24 viewports', async () => {
    await withGateway(<UsageOverlay t={DARK_THEME} />, async ({ screen }) => {
      const frame = await waitForFrame(screen, 'This session')
      expectFrame(frame, ['Keyboard:', 'Esc close'], ['.....'])
    }, { width: 80, height: 24, request: async () => realisticReport })
  })
})
