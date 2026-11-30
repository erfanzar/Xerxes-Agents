// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { agentProviderResolver, agentProviderRouteResolver, providerRouteIdentity } from '../src/daemon/agentProvider.js'
import type { ProviderProfile } from '../src/bridge/profiles.js'

const ready = () => ({ async *stream() { yield { content: 'ready' } } })

test('missing child profiles suggest exact host names before routing or client creation', () => {
  const profile: ProviderProfile = { name: 'zai-glm', provider: 'zhipu', api_key: 'never-expose', base_url: 'https://private-endpoint.invalid', model: 'glm-5.3-flash', sampling: {} }
  const profiles = { get: (n: string) => n === profile.name ? profile : undefined, list: () => [{ ...profile, active: false }] }
  let clients = 0
  for (const resolve of [agentProviderResolver(profiles, () => { clients++; throw Error('Must not construct a client') }), agentProviderRouteResolver(profiles)]) {
    try { resolve('zai', 'glm-5.3-flash'); throw Error('Expected rejection') } catch (error) {
      const msg = error instanceof Error ? error.message : ''
      expect(msg).toContain('Configured profiles for this model on the execution host: "zai-glm"')
      expect(msg).toContain('No fallback provider was selected')
      expect(msg).not.toContain(profile.api_key)
      expect(msg).not.toContain(profile.base_url)
    }
  }
  expect(clients).toBe(0)
})

test('child provider resolver isolates credentials and limits for each selected profile', () => {
  const profile: ProviderProfile = { name: 'child', provider: 'openai', api_key: 'fixture-child-key', base_url: 'https://child.invalid/v1', model: 'fixture', sampling: {}, model_overrides: { fixture: { context_limit: 8192, max_output_tokens: 1024 } } }
  const calls: unknown[] = []
  const resolver = agentProviderResolver({ get: n => n === 'child' ? profile : undefined }, (model, overrides) => { calls.push({ model, overrides }); return ready() })
  const selected = resolver('child', 'fixture')
  expect(calls).toEqual([{ model: 'fixture', overrides: { provider: 'openai', api_key: 'fixture-child-key', base_url: 'https://child.invalid/v1' } }])
  expect(selected.contextLimit?.('fixture')).toBe(8192)
  expect(selected.maxOutputTokens?.('fixture')).toBe(1024)
  expect(() => resolver('missing', 'fixture')).toThrow('unavailable')
  expect(calls).toHaveLength(1)
})

test('saved routes permit credential rotation but reject endpoint changes before client creation', () => {
  let profile: ProviderProfile = { name: 'child', provider: 'openai', api_key: 'old-key', base_url: 'https://one.invalid/v1', model: 'fixture', sampling: {} }
  const store = { get: () => profile }, route = agentProviderRouteResolver(store)('child', 'fixture'), credentials: unknown[] = []
  const resolver = agentProviderResolver(store, (_m, o) => { credentials.push(o?.api_key); return ready() })
  profile = { ...profile, api_key: 'rotated-key' }
  resolver('child', 'fixture', route)
  expect(credentials).toEqual(['rotated-key'])
  expect(route).toMatch(/^[a-f0-9]{64}$/)
  profile = { ...profile, base_url: 'https://two.invalid/v1' }
  expect(() => resolver('child', 'fixture', route)).toThrow('route changed')
  expect(credentials).toHaveLength(1)
})

test('named OAuth child profiles keep isolated sessions when the active workspace changes', () => {
  const first = '11111111-1111-4111-8111-111111111111', second = '22222222-2222-4222-8222-222222222222'
  let profile: ProviderProfile = { name: 'account-a', provider: 'openai-codex', api_key: '', base_url: 'https://chatgpt.com/backend-api/codex', model: 'gpt-5.6-codex', sampling: {}, oauth_account_id: first }
  const paths: (string | undefined)[] = []
  const resolver = agentProviderResolver({ get: () => profile }, (_m, _o, opts) => { paths.push(opts?.anthropicOAuthSession?.storedPath()); return ready() })
  resolver('account-a', profile.model)
  profile = { ...profile, name: 'account-b', oauth_account_id: second }; resolver('account-b', profile.model)
  profile = { ...profile, name: 'account-a', oauth_account_id: first }; resolver('account-a', profile.model)
  expect(paths[0]).toContain(first)
  expect(paths[1]).toContain(second)
  expect(paths[2]).toBe(paths[0])
})

test('routing identity distinguishes providers and transport while honoring inline connections', () => {
  const original = providerRouteIdentity('fixture', { provider: 'openai', baseUrl: 'https://inline.invalid/v1' })
  expect(providerRouteIdentity('fixture', { provider: 'openai', baseUrl: 'https://inline.invalid/v1' })).toBe(original)
  for (const opts of [
    { provider: 'openai', baseUrl: 'https://profile.invalid/v1' },
    { provider: 'openai-codex', baseUrl: 'https://inline.invalid/v1' },
    { provider: 'openai', baseUrl: 'https://inline.invalid/v1', responsesApi: true },
  ]) expect(providerRouteIdentity('fixture', opts)).not.toBe(original)
})

test('a child profile on a local engine carries that engine\'s recovery hook, and only then', () => {
  const local: ProviderProfile = { name: 'bonsai-local', provider: 'openai', api_key: 'local', base_url: 'http://127.0.0.1:11581/v1', model: 'ternary-bonsai-2.5-27b', sampling: {} }
  const cloud: ProviderProfile = { name: 'cloud', provider: 'openai', api_key: 'fixture-key', base_url: 'https://cloud.invalid/v1', model: 'fixture', sampling: {} }
  const asked: unknown[] = []
  const hook = async () => 'restarted'
  const resolver = agentProviderResolver(
    { get: name => name === local.name ? local : name === cloud.name ? cloud : undefined },
    () => ({ async *stream() { yield { content: 'ready' } } }),
    route => {
      asked.push(route)
      return route.baseUrl?.startsWith('http://127.0.0.1') ? hook : undefined
    },
  )
  expect(resolver('bonsai-local', 'ternary-bonsai-2.5-27b').recoverEngine).toBe(hook)
  expect('recoverEngine' in resolver('cloud', 'fixture')).toBe(false)
  expect(asked).toEqual([
    { baseUrl: 'http://127.0.0.1:11581/v1', model: 'ternary-bonsai-2.5-27b' },
    { baseUrl: 'https://cloud.invalid/v1', model: 'fixture' },
  ])
})
