// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { ProfileStore } from '../src/bridge/profiles.js'
import { createAccountFailover } from '../src/daemon/accountFailoverWiring.js'
import { chooseFailover, parseFailoverSettings } from '../src/runtime/accountFailover.js'
import { withTempDir } from './support/tempWorkspace.js'

const fixture = (run: (store: ProfileStore) => Promise<void>) =>
  withTempDir(async dir => {
    const store = new ProfileStore(join(dir, 'profiles.json'))
    for (const name of ['codex-Work', 'codex-Spare']) store.save({ name, apiKey: '', model: 'gpt-6.1-sol', provider: 'openai-codex', baseUrl: 'https://chatgpt.com/backend-api/codex', setActive: false })
    store.save({ name: 'claude-ExampleA', apiKey: '', model: 'claude-code/sonnet', provider: 'claude-code', baseUrl: 'https://api.anthropic.com', setActive: false })
    await run(store)
  }, 'xerxes-failover-')

const usageOf = (peaks: Record<string, number | undefined>) => async (profiles: readonly { name: string }[]) =>
  profiles.map(p => (peaks[p.name] === undefined ? { profile: p.name, status: 'error', windows: [] } : { profile: p.name, status: 'ok', windows: [{ usedPercent: peaks[p.name]! }] }))

test('chooseFailover picks the same-family sibling with the most room, never across families or to unknown usage', () => {
  const cur = { name: 'codex-Work', provider: 'openai-codex' }
  expect(chooseFailover(cur, [
    { name: 'codex-Work', provider: 'openai-codex', peakUsed: 100 }, { name: 'codex-Spare', provider: 'openai-codex', peakUsed: 30 },
    { name: 'codex-Third', provider: 'openai-codex', peakUsed: 10 }, { name: 'claude-ExampleA', provider: 'claude-code', peakUsed: 0 },
  ], 95)).toEqual({ to: 'codex-Third', peakUsed: 10 })
  expect(chooseFailover(cur, [{ name: 'codex-Spare', provider: 'openai-codex', peakUsed: undefined }], 95)).toBeUndefined()
  expect(chooseFailover(cur, [{ name: 'codex-Spare', provider: 'openai-codex', peakUsed: 97 }], 95)).toBeUndefined()
  expect(chooseFailover({ name: 'kimi', provider: 'kimi-code' }, [{ name: 'other', provider: 'kimi-code', peakUsed: 0 }], 95)).toBeUndefined()
})

test('settings default on at 95% and parse off and a custom threshold', () => {
  expect(parseFailoverSettings({})).toEqual({ enabled: true, threshold: 95 })
  expect(parseFailoverSettings({ account_failover: 'off', account_failover_threshold: 80 })).toEqual({ enabled: false, threshold: 80 })
  expect(parseFailoverSettings({ account_failover_threshold: 500 }).threshold).toBe(95)
})

test('before a turn: switches only when the current account is near its limit', () => fixture(async store => {
  const s1 = { metadata: { provider_profile: 'codex-Work' } as Record<string, unknown> }
  expect(await createAccountFailover({ profiles: store, settings: () => ({ enabled: true, threshold: 95 }), usage: usageOf({ 'codex-Work': 97, 'codex-Spare': 4 }) })(s1, 'gpt-6.1-sol', 'preflight'))
    .toMatchObject({ from: 'codex-Work', to: 'codex-Spare' })
  expect(s1.metadata.provider_profile).toBe('codex-Spare')
  const s2 = { metadata: { provider_profile: 'codex-Work' } as Record<string, unknown> }
  expect(await createAccountFailover({ profiles: store, settings: () => ({ enabled: true, threshold: 95 }), usage: usageOf({ 'codex-Work': 40, 'codex-Spare': 4 }) })(s2, 'gpt-6.1-sol', 'preflight')).toBeUndefined()
  expect(s2.metadata.provider_profile).toBe('codex-Work')
}))

test('after a quota error: switches with a fresh read; no sibling with room or disabled means no switch', () => fixture(async store => {
  let refreshed = false
  const s1 = { metadata: { provider_profile: 'codex-Work' } as Record<string, unknown> }
  const fo = createAccountFailover({
    profiles: store, settings: () => ({ enabled: true, threshold: 95 }),
    usage: async (ps, refresh) => { refreshed = refresh; return usageOf({ 'codex-Work': 60, 'codex-Spare': 10 })(ps) },
  })
  expect(await fo(s1, 'gpt-6.1-sol', 'quota')).toMatchObject({ to: 'codex-Spare' })
  expect(refreshed).toBe(true)
  const stuck = { metadata: { provider_profile: 'codex-Work' } as Record<string, unknown> }
  expect(await createAccountFailover({ profiles: store, settings: () => ({ enabled: true, threshold: 95 }), usage: usageOf({ 'codex-Work': 100, 'codex-Spare': 99 }) })(stuck, 'gpt-6.1-sol', 'quota')).toBeUndefined()
  expect(stuck.metadata.provider_profile).toBe('codex-Work')
  expect(await createAccountFailover({ profiles: store, settings: () => ({ enabled: false, threshold: 95 }), usage: usageOf({ 'codex-Work': 100, 'codex-Spare': 0 }) })({ metadata: { provider_profile: 'codex-Work' } }, 'gpt-6.1-sol', 'quota')).toBeUndefined()
}))

test('a Claude account never fails over to a Codex account', () => fixture(async store => {
  const session = { metadata: { provider_profile: 'claude-ExampleA' } as Record<string, unknown> }
  expect(await createAccountFailover({ profiles: store, settings: () => ({ enabled: true, threshold: 95 }), usage: usageOf({ 'claude-ExampleA': 100, 'codex-Spare': 0 }) })(session, 'claude-code/sonnet', 'quota')).toBeUndefined()
  expect(session.metadata.provider_profile).toBe('claude-ExampleA')
}))
