// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, readFile, readdir, stat, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { ProfileStore, profileContextLimit, resolvedProfileContextLimit, resolvedProfileMaxOutputTokens, type ProviderProfile } from '../src/bridge/profiles.js'
import { daemonConfigPath, loadSystemDaemonConfig, resolveEnvironmentReferences } from '../src/daemon/config.js'
import { runtimeConnection } from '../src/daemon/runtimeConnection.js'
import { clearModelsDev, seedModelsDev } from './fixtures/modelsDev.js'
import { withTempDir } from './support/tempWorkspace.js'

const baseDaemon = (runtime: Record<string, unknown>) => ({ runtime, control: {}, workspace: {}, channels: {}, projectDirectory: '/project', maxConcurrentTurns: 8 })

test('daemon config merges legacy/nested records and applies environment priority', () => withTempDir(async home => {
  await mkdir(join(home, 'daemon'), { recursive: true })
  await writeFile(daemonConfigPath(home), JSON.stringify({ runtime: { model: 'saved-model', api_key_env: 'SAVED_KEY' }, control: { websocket_port: 3333 }, ws_host: '0.0.0.0', model: 'legacy-model' }), 'utf8')
  const config = loadSystemDaemonConfig({ home, projectDirectory: '/project', environment: { XERXES_MODEL: 'environment-model', SAVED_KEY: 'secret-from-env' } })
  expect(config.runtime.model).toBe('environment-model'); expect(config.control.websocket_host).toBe('0.0.0.0'); expect(config.control.websocket_port).toBe(3333)
  expect(resolveEnvironmentReferences(config.runtime, { SAVED_KEY: 'secret-from-env' })).toMatchObject({ api_key: 'secret-from-env' })
}, 'xerxes-config-'))

test('profile store preserves active selection and filters sampling keys', () => withTempDir(async home => {
  const store = new ProfileStore(join(home, 'profiles.json'))
  store.save({ name: 'local', baseUrl: 'http://localhost:11434/v1/', apiKey: '', model: 'llama3.3' })
  expect(store.active()).toMatchObject({ name: 'local', provider: 'ollama', base_url: 'http://localhost:11434/v1' })
  expect(store.updateSampling('local', { temperature: 0.2, not_supported: true })).toMatchObject({ sampling: { temperature: 0.2 } })
  expect(store.setActive('missing')).toBe(false)
  expect(store.list().find(p => p.name === 'local')).toMatchObject({ active: true })
  expect(store.get('local')).toMatchObject({ name: 'local', model: 'llama3.3' })
  for (const key of ['missing', '__proto__', 'constructor']) expect(store.get(key)).toBeUndefined()
  for (const key of ['__proto__', 'constructor']) { expect(store.updateSampling(key, { temperature: 0.2 })).toBeUndefined(); expect(store.get(key)).toBeUndefined() }
  expect((await stat(store.filePath)).mode & 0o777).toBe(0o600)
}, 'xerxes-profiles-'))

test('resolved profile capacity layers provider metadata over models.dev', () => {
  seedModelsDev({ 'zai-coding-plan': { id: 'zai-coding-plan', api: 'https://api.z.ai/api/coding/paas/v4', models: { 'glm-5.2': { id: 'glm-5.2', name: 'GLM-5.2', reasoning: true, reasoning_options: [{ type: 'toggle' }], limit: { context: 1_000_000, output: 131_072 } } } } })
  try {
    const profile: ProviderProfile = { api_key: '', base_url: 'https://api.z.ai/api/coding/paas/v4', model: 'glm-5.2', name: 'zai', provider: 'zhipu', sampling: {} }
    expect(resolvedProfileContextLimit(profile, 'glm-5.2')).toBe(1_000_000)
    expect(resolvedProfileContextLimit({ ...profile, model_capabilities: { 'glm-5.2': { context_limit: 262_144 } } }, 'glm-5.2')).toBe(262_144)
    expect(resolvedProfileContextLimit({ ...profile, provider: 'custom' }, 'glm-5.2')).toBe(1_000_000)
    expect(resolvedProfileContextLimit({ ...profile, provider: 'custom', base_url: 'http://localhost:8080/v1' }, 'glm-5.2')).toBeUndefined()
  } finally { clearModelsDev() }
})

test('profile store writes atomically and leaves no temporary files behind', () => withTempDir(async home => {
  const store = new ProfileStore(join(home, 'profiles.json'))
  store.save({ name: 'one', baseUrl: 'https://api.openai.com/v1', apiKey: 'sk-one', model: 'gpt-4o' })
  store.save({ name: 'two', baseUrl: 'https://api.anthropic.com', apiKey: 'sk-two', model: 'claude' })
  const doc = JSON.parse(await readFile(store.filePath, 'utf8')) as { profiles: Record<string, { api_key: string }> }
  expect(doc.profiles.one?.api_key).toBe('sk-one'); expect(doc.profiles.two?.api_key).toBe('sk-two')
  expect((await readdir(home)).filter(e => e.includes('.tmp'))).toEqual([])
  expect((await stat(store.filePath)).mode & 0o777).toBe(0o600)
}, 'xerxes-profiles-atomic-'))

test('profile capabilities persist provider metadata, migrate old documents, and clear on connection changes', () => withTempDir(async home => {
  const path = join(home, 'profiles.json')
  await writeFile(path, JSON.stringify({ active: 'zai', profiles: { zai: { name: 'zai', base_url: 'https://api.z.ai/api/coding/paas/v4', api_key: 'secret', model: 'glm-5.3-flash', provider: 'zhipu', sampling: {} } } }), 'utf8')
  const store = new ProfileStore(path)
  expect(store.get('zai')?.model_capabilities).toEqual({}); expect(profileContextLimit(store.get('zai'), 'glm-5.3-flash')).toBeUndefined()

  store.replaceModelCapabilities('zai', { 'glm-5.3-flash': { context_limit: 262_144 }, malformed: { context_limit: Number.NaN }, zero: { context_limit: 0 } })
  expect(profileContextLimit(store.get('zai'), 'glm-5.3-flash')).toBe(262_144)
  expect(profileContextLimit(store.get('zai'), 'zhipu/glm-5.3-flash')).toBe(262_144)
  expect(new ProfileStore(path).get('zai')?.model_capabilities).toEqual({ 'glm-5.3-flash': { context_limit: 262_144 } })

  store.updateModelCapabilities('zai', 'glm-5.3-flash', { contextLimit: 1_000_000, maxOutputTokens: 131_072 })
  expect(resolvedProfileContextLimit(store.get('zai'), 'glm-5.3-flash')).toBe(1_000_000)
  expect(resolvedProfileMaxOutputTokens(store.get('zai'), 'glm-5.3-flash')).toBe(131_072)
  store.replaceModelCapabilities('zai', { 'glm-5.3-flash': { context_limit: 300_000, max_output_tokens: 64_000 }, 'id-only-model': {} })
  expect(store.get('zai')?.model_capabilities).toEqual({ 'glm-5.3-flash': { context_limit: 300_000, max_output_tokens: 64_000 }, 'id-only-model': {} })
  expect(store.get('zai')?.model_overrides).toEqual({ 'glm-5.3-flash': { context_limit: 1_000_000, max_output_tokens: 131_072 } })
  expect(resolvedProfileContextLimit(store.get('zai'), 'glm-5.3-flash')).toBe(1_000_000)

  store.replaceModelCapabilities('zai', { 'glm-5.3-flash': { image_input: false } })
  expect(new ProfileStore(path).get('zai')?.model_capabilities).toEqual({ 'glm-5.3-flash': { image_input: false } })

  store.save({ name: 'zai', baseUrl: 'https://api.z.ai/api/coding/paas/v4', apiKey: 'new-secret', model: 'glm-5.3-flash', provider: 'zhipu' })
  expect(profileContextLimit(store.get('zai'), 'glm-5.3-flash')).toBe(1_000_000)
  store.save({ name: 'zai', baseUrl: 'https://other.example/v1', apiKey: 'new-secret', model: 'glm-5.3-flash', provider: 'custom' })
  expect(store.get('zai')?.model_capabilities).toEqual({}); expect(store.get('zai')?.model_overrides).toEqual({})
}, 'xerxes-profile-capabilities-'))

test('runtime connection prefers explicit daemon settings over a saved provider profile', () => {
  expect(runtimeConnection(baseDaemon({ model: 'gpt-4o', api_key: 'daemon-key', max_tokens: 1234, temperature: 0.2, top_p: 0.7, permission_mode: 'plan', responses_api: 'true' }), {
    name: 'saved', base_url: 'https://api.openai.com/v1', api_key: 'profile-key', model: 'gpt-4.1', provider: 'openai',
    sampling: { temperature: 0.9, top_k: 77, max_tokens: 9_999, top_p: 0.95 },
  })).toEqual({ model: 'gpt-4o', apiKey: 'daemon-key', baseUrl: 'https://api.openai.com/v1', provider: 'openai', maxTokens: 1234, temperature: 0.2, topK: 77, topP: 0.7, permissionMode: 'plan', responsesApi: true })
})

test('runtime connection restores every persisted profile sampling value', () => withTempDir(home => {
  const store = new ProfileStore(join(home, 'profiles.json'))
  store.save({ name: 'persisted', baseUrl: 'https://openrouter.ai/api/v1', apiKey: 'profile-key', model: 'anthropic/claude-sonnet-4.6', sampling: { temperature: 0.45, top_k: 32, max_tokens: 8_192, top_p: 0.86 } })
  expect(runtimeConnection(baseDaemon({}), store.active())).toMatchObject({ model: 'anthropic/claude-sonnet-4.6', provider: 'openrouter', maxTokens: 8_192, temperature: 0.45, topK: 32, topP: 0.86 })
}, 'xerxes-profile-runtime-'))

test('runtime connection defaults to accept-all while preserving an explicit mode', () => {
  const base = baseDaemon({ model: 'gpt-4o' })
  expect(runtimeConnection(base, undefined)?.permissionMode).toBe('accept-all')
  // A hosted model with nothing set leaves sampling to the vendor default.
  expect(runtimeConnection(base, undefined)?.temperature).toBeUndefined()
  expect(runtimeConnection(base, undefined)?.topK).toBeUndefined()
  expect(runtimeConnection(baseDaemon({ model: 'gpt-4o', permission_mode: 'manual' }), undefined)?.permissionMode).toBe('manual')
})

test('runtime connection resolves thinking settings from daemon runtime then profile sampling', () => {
  expect(runtimeConnection(baseDaemon({ model: 'glm-5.2', thinking: true, thinking_budget: 32_000, reasoning_effort: 'high' }), undefined))
    .toMatchObject({ thinking: true, thinkingBudget: 32_000, reasoningEffort: 'high' })
  expect(runtimeConnection(baseDaemon({ model: 'glm-5.2' }), { name: 'zai', base_url: 'https://api.z.ai/api/coding/paas/v4', api_key: 'profile-key', model: 'glm-5.2', provider: 'zhipu', sampling: { thinking: true, thinking_budget: 24_576, reasoning_effort: 'high' } }))
    .toMatchObject({ thinking: true, thinkingBudget: 24_576, reasoningEffort: 'high' })
  const bare = runtimeConnection(baseDaemon({ model: 'glm-5.2' }), undefined)
  expect(bare?.thinking).toBeUndefined(); expect(bare?.thinkingBudget).toBeUndefined(); expect(bare?.reasoningEffort).toBeUndefined()
})
