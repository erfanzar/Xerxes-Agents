// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { profileSessionOptions } from '../src/auth/profileSessionOptions.js'
import { ProviderAccountRegistry } from '../src/auth/providerAccountRegistry.js'
import { ProfileStore } from '../src/bridge/profiles.js'
import { sessionProvider } from '../src/daemon/sessionProvider.js'
import { createLlmClient } from '../src/llms/client.js'
import { withEnv, withTempDir } from './support/tempWorkspace.js'

test('A to B to A preserves the selected account in turn, compaction, and fallback clients', () => withTempDir(async dir => {
  const root = join(dir, 'accounts'), profiles = new ProfileStore(join(dir, 'profiles.json'))
  const registry = new ProviderAccountRegistry(root, profiles.filePath)
  const a = await registry.create('codex', 'A'), b = await registry.create('codex', 'B')
  for (const account of [a, b]) {
    await Bun.write(join(root, account.id, '.codex', 'auth.json'), JSON.stringify({
      tokens: { access_token: `fixture-${account.label}`, refresh_token: `fixture-refresh-${account.label}`, expires_at: Date.now() / 1000 + 3600, scopes: [], token_type: 'Bearer' },
    }))
  }
  const chatA = { metadata: { provider_profile: a.profileName } }, chatB = { metadata: { provider_profile: b.profileName } }
  const observed: (string | null)[] = []
  for (const chat of [chatA, chatB, chatA]) {
    profiles.setActive(chat.metadata.provider_profile)
    for (const purpose of ['main', 'compaction', 'fallback']) {
      const profile = sessionProvider(profiles, chat, 'gpt-5.6-codex')
      if (!profile) throw new Error('Missing pinned provider')
      const client = createLlmClient('gpt-5.6-codex', { provider: profile.provider, base_url: profile.base_url, api_key: profile.api_key, codex_transport: 'sse' }, {
        ...profileSessionOptions(profile, registry),
        fetchImplementation: async (_u, init) => {
          observed.push(new Headers(init?.headers).get('Authorization'))
          return new Response('data: {"type":"response.completed","response":{"status":"completed"}}\n\ndata: [DONE]\n\n', { headers: { 'Content-Type': 'text/event-stream' } })
        },
      })
      for await (const _ of client.stream({ model: 'gpt-5.6-codex', messages: [{ role: 'user', content: purpose }] })) void _
    }
  }
  expect(observed).toEqual(['Bearer fixture-A', 'Bearer fixture-A', 'Bearer fixture-A', 'Bearer fixture-B', 'Bearer fixture-B', 'Bearer fixture-B', 'Bearer fixture-A', 'Bearer fixture-A', 'Bearer fixture-A'])
  expect(chatA.metadata.provider_profile).toBe(a.profileName)
}))

test('a missing isolated account fails instead of borrowing an ambient session', async () => {
  const registry = new ProviderAccountRegistry(join(tmpdir(), 'xr-account-missing-fixture'))
  await expect(profileSessionOptions({ oauth_account_id: '33333333-3333-4333-8333-333333333333' }, registry).codexSession?.credential()).rejects.toThrow()
  expect(profileSessionOptions({})).toEqual({})
})

test('a missing named Claude sign-in cannot fall back to an ambient API key', () => withTempDir(dir =>
  withEnv({ ANTHROPIC_API_KEY: 'fixture-ambient-key' }, async () => {
    const registry = new ProviderAccountRegistry(join(dir, 'accounts'), join(dir, 'profiles.json'))
    const account = await registry.create('claude', 'Empty')
    let fetched = false
    const client = createLlmClient('claude-sonnet-4-5', { provider: 'anthropic', api_key: '' }, {
      ...profileSessionOptions({ oauth_account_id: account.id }, registry),
      fetchImplementation: async () => { fetched = true; return new Response('data: {"type":"message_stop"}\n\n', { headers: { 'Content-Type': 'text/event-stream' } }) },
    })
    await expect((async () => { for await (const _ of client.stream({ model: 'claude-sonnet-4-5', messages: [{ role: 'user', content: 'fixture' }] })) void _ })()).rejects.toThrow()
    expect(fetched).toBe(false)
  }),
))

test('account profile edits retain privacy, sampling, and model overrides', () => withTempDir(async dir => {
  const profiles = new ProfileStore(join(dir, 'profiles.json'))
  const account = await new ProviderAccountRegistry(join(dir, 'accounts'), profiles.filePath).create('claude', 'Lead')
  const orig = profiles.get(account.profileName)
  if (!orig) throw new Error('Missing linked profile')
  profiles.save({ name: orig.name, baseUrl: orig.base_url, provider: orig.provider, apiKey: '', model: orig.model, dataTrust: 'cloud', promptProfile: 'lean', sampling: { temperature: 0.2 } })
  profiles.updateModelCapabilities(orig.name, orig.model, { contextLimit: 8192 })
  profiles.save({ name: orig.name, baseUrl: orig.base_url, provider: orig.provider, apiKey: '', model: orig.model })
  expect(profiles.get(orig.name)).toMatchObject({ oauth_account_id: account.id, data_trust: 'cloud', prompt_profile: 'lean', sampling: { temperature: 0.2 }, model_overrides: { [orig.model]: { context_limit: 8192 } } })
  profiles.save({ name: orig.name, baseUrl: 'https://other.example/v1', provider: orig.provider, apiKey: 'fixture-other', model: orig.model })
  expect(profiles.get(orig.name)?.oauth_account_id).toBeUndefined()
}))

test('named-account identity reaches auxiliary and SSH-relay client factories too', async () => {
  for (const name of ['advisorWiring', 'providerRelays', 'titleGenerator', 'server']) {
    expect(await Bun.file(new URL(`../src/daemon/${name}.ts`, import.meta.url)).text()).toContain('profileSessionOptions(profile)')
  }
  expect(await Bun.file(new URL('../src/daemon/server.ts', import.meta.url)).text()).toContain('profileSessionOptions(profile).codexSession')
})

test('all daemon profile rebuilds pass account sessions as factory options, not wire overrides', async () => {
  const source = await Bun.file(new URL('../src/cli.ts', import.meta.url)).text()
  const calls = source.split('\n').filter(l => l.includes('createLlmClient(') && l.includes('profile.api_key'))
  // Mid-turn compaction reuses the already gated client; it must not rebuild a session default.
  expect(calls.map(call => call.trim().split(':')[0]).sort()).toEqual(['fallback', 'planner', 'route', 'swarmWorker', 'turn'])
  for (const call of calls) expect(call).toContain('profileSessionOptions(profile)')
  expect(source).not.toContain('...oauthSessions,')
})
