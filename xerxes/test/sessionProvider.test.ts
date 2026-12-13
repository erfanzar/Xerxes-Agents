// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

import { ProfileStore } from '../src/bridge/profiles.js'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { agentProvider, profileAcceptsModel, sessionProvider } from '../src/daemon/sessionProvider.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { httpErrorBody } from '../src/llms/httpErrorBody.js'
import { withTempDir } from './support/tempWorkspace.js'

test('a resumed GPT chat resolves Codex even with a polluted active Kimi model', () => withTempDir(async root => {
  const profiles = new ProfileStore(join(root, 'profiles.json'))
  profiles.save({ name: 'codex', provider: 'openai-codex', model: 'gpt-6-astra', apiKey: '', baseUrl: '' })
  profiles.save({ name: 'kimi', provider: 'kimi-code', model: 'gpt-6-astra', apiKey: 'fixture', baseUrl: 'https://example.invalid' })
  profiles.replaceModelCapabilities('kimi', { 'kimi-for-coding': { context_limit: 262144 } })
  profiles.setActive('kimi')
  const calls: string[] = []
  const runner = new AgentTurnRunner({
    model: 'gpt-6-astra', llm: { async *stream() { throw new Error('Wrong global Kimi transport'); yield { content: '' } } },
    resolveSessionProvider: (s, m) => { const p = sessionProvider(profiles, s, m)!; return { llm: { async *stream() { calls.push(p.name); yield { content: 'hello' } } }, providerOverrides: { provider: p.provider } } },
  })
  const runtime = new InMemoryDaemonRuntime(runner, { model: 'gpt-6-astra', currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
  const chat = await runtime.openSession('gpt-chat')
  await runtime.submitTurn(chat.sessionKey, 'hello', () => {})
  expect(calls).toEqual(['codex'])
  expect(chat.metadata.provider_profile).toBe('codex')
  profiles.setActive('kimi')
  await runtime.submitTurn(chat.sessionKey, 'again', () => {})
  expect(calls).toEqual(['codex', 'codex'])

  const resumedRt = new InMemoryDaemonRuntime(runner, { model: 'kimi-for-coding', currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
  const resumed = await resumedRt.openSession(chat.id, undefined, { resume: true })
  expect(resumed.metadata.provider_profile).toBe('codex')
  await resumedRt.submitTurn(resumed.sessionKey, 'after restart', () => {})
  expect(calls.at(-1)).toBe('codex')
  expect(() => sessionProvider(profiles, { metadata: { provider_profile: 'kimi' } }, 'gpt-6-astra')).toThrow('cannot serve')
  expect(profileAcceptsModel(profiles.get('kimi')!, 'kimi-for-coding')).toBe(true)
  expect(profileAcceptsModel(profiles.get('codex')!, 'codex/gpt-6-astra')).toBe(true)
}, 'xr-provider-pin-'))

test('a Gemini model routes to the Gemini profile, not an OpenAI-wire catch-all that 404s', () => withTempDir(root => {
  const profiles = new ProfileStore(join(root, 'profiles.json'))
  profiles.save({ name: 'QwenPlan', provider: 'openai', model: 'deepseek-v4.1-flash-1017', apiKey: 'fixture', baseUrl: 'https://token-plan.example.invalid/compatible-mode/v1' })
  profiles.save({ name: 'Gemini', provider: 'gemini', model: 'gemini-2.5-flash', apiKey: 'fixture', baseUrl: 'https://generativelanguage.googleapis.com/v1beta' })
  profiles.replaceModelCapabilities('Gemini', { 'gemini-2.5-flash': { context_limit: 1048576 }, 'gemini-4-carbon': { context_limit: 1048576 } })
  profiles.setActive('QwenPlan')
  for (const model of ['gemini-2.5-flash', 'gemini-4-carbon']) {
    const session = { metadata: {} as Record<string, unknown> }
    expect(sessionProvider(profiles, session, model)?.name).toBe('Gemini')
    expect(session.metadata.provider_profile).toBe('Gemini')
  }
  expect(sessionProvider(profiles, { metadata: {} }, 'deepseek-v4.1-flash-1017')?.name).toBe('QwenPlan')
}, 'xr-provider-gemini-'))

test('HTML provider errors are concise and do not echo challenge page IPs or scripts', () => {
  const msg = httpErrorBody('<!DOCTYPE html><html>Cloudflare <script>secret()</script>Your IP address: 10.0.0.1</html>')
  expect(msg).toContain('blocked by Cloudflare')
  expect(msg).not.toContain('<')
  expect(msg).not.toContain('10.0.0.1')
  expect(httpErrorBody('{"error":"quota"}')).toBe('{"error":"quota"}')
})

test('changing a profile during streaming survives the finishing turn and restart', () => withTempDir(async root => {
  const waiting = Promise.withResolvers<void>(), ready = Promise.withResolvers<void>()
  try {
    const calls: unknown[] = []
    const runner = new AgentTurnRunner({
      model: 'gpt-6-astra', llm: { async *stream() { throw new Error('Wrong default'); yield { content: '' } } },
      resolveSessionProvider: s => ({ llm: { async *stream() { calls.push(s.metadata.provider_profile); ready.resolve(); await waiting.promise; yield { content: 'done' } } } }),
    })
    const runtime = new InMemoryDaemonRuntime(runner, { model: 'gpt-6-astra', currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
    const chat = await runtime.openSession('chat')
    chat.metadata.provider_profile = 'first'
    const turn = runtime.submitTurn(chat.sessionKey, 'hello', () => {})
    await ready.promise
    await runtime.setSessionModel(chat.sessionKey, 'gpt-6-astra', 'second')
    waiting.resolve()
    await turn
    expect(chat.metadata.provider_profile).toBe('second')
    await runtime.submitTurn(chat.sessionKey, 'next', () => {})
    expect(calls).toEqual(['first', 'second'])
    const restarted = new InMemoryDaemonRuntime(runner, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
    expect((await restarted.openSession(chat.id, undefined, { resume: true })).metadata.provider_profile).toBe('second')
  } finally { waiting.resolve() }
}, 'xr-live-provider-'))

test('a persisted provider pin cannot fall back after the last API profile disappears', () => withTempDir(async root => {
  let calls = 0
  const fallback = { async *stream() { calls++; yield { content: 'wrong provider' } } }
  const profiles = { list: () => [], get: () => undefined, active: () => undefined }
  const runner = new AgentTurnRunner({ model: 'gpt-4o', llm: fallback, resolveSessionProvider: (s, m) => { sessionProvider(profiles, s, m); return { llm: fallback } } })
  const opts = { model: 'gpt-4o', currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') }
  const runtime = new InMemoryDaemonRuntime(runner, opts), original = await runtime.openSession('pinned')
  await runtime.submitTurn(original.sessionKey, 'first exchange', () => {})
  calls = 0
  await runtime.setSessionModel(original.sessionKey, 'gpt-4o', 'original-provider')
  const restarted = new InMemoryDaemonRuntime(runner, opts), resumed = await restarted.openSession(original.id, undefined, { resume: true })
  expect(resumed.metadata.provider_profile).toBe('original-provider')
  const events: unknown[] = []
  await restarted.submitTurn(resumed.sessionKey, 'continue', e => { events.push(e) })
  expect(calls).toBe(0)
  expect(JSON.stringify(events)).toContain('Use /model')
  expect(resumed.metadata.provider_profile).toBe('original-provider')
  expect(resumed.status).toBe('idle')
  expect(sessionProvider(profiles, { metadata: {} }, 'gpt-4o')).toBeUndefined()
}, 'xr-missing-provider-'))

test("a delegated agent asking for another profile's model runs there, not on the parent's catch-all profile", () => withTempDir(root => {
  const profiles = new ProfileStore(join(root, 'profiles.json'))
  profiles.save({ name: 'zai', provider: 'zhipu', model: 'glm-5.3-flash', apiKey: 'fixture', baseUrl: 'https://example.invalid' })
  profiles.replaceModelCapabilities('zai', { 'glm-5.3-flash': { context_limit: 200000 }, 'glm-5.2': { context_limit: 200000 } })
  profiles.save({ name: 'cc', provider: 'claude-code', model: 'claude-code/opus', apiKey: '', baseUrl: '' })
  profiles.save({ name: 'router', provider: 'openrouter', model: 'anthropic/claude-sonnet-5', apiKey: 'fixture', baseUrl: 'https://example.invalid' })
  profiles.save({ name: 'anthropic', provider: 'anthropic', model: 'claude-sonnet-5', apiKey: 'fixture', baseUrl: '' })
  profiles.setActive('zai')
  const parent = { metadata: { provider_profile: 'zai' } as Record<string, unknown> }
  expect(agentProvider(profiles, parent, 'claude-code/opus')?.name).toBe('claude-code')
  expect(agentProvider(profiles, parent, 'glm-5.2')?.name).toBe('zai')
  expect(agentProvider(profiles, { metadata: { provider_profile: 'router' } }, 'anthropic/claude-opus-5')?.name).toBe('router')
  expect(parent.metadata.provider_profile).toBe('zai')
}, 'xr-agent-provider-'))
