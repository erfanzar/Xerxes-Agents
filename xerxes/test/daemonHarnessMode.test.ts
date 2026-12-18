// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, spyOn, test } from 'bun:test'
import { join } from 'node:path'
import { ProfileStore } from '../src/bridge/profiles.js'
import { nativeHarnessMode } from '../src/daemon/harnessMode.js'
import { CONCURRENT_DISPATCH_METHODS } from '../src/daemon/server.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { DaemonTranscriptStore } from '../src/session/daemonTranscript.js'
import { withInMemoryDaemon, type InMemoryDaemonContext } from './support/daemonHarness.js'
import { withTempDir } from './support/tempWorkspace.js'

const bonsai = 'ternary-bonsai-2-27b'
const options = { serverOptions: { skillDirectories: [], modelCardContext: () => ({ runtime: {}, env: {} }) } }

const isolated = (body: (ctx: InMemoryDaemonContext) => Promise<void>) => withTempDir(dir => {
  const profileStore = new ProfileStore(join(dir, 'profiles.json'))
  profileStore.save({ name: 'chat', model: 'gpt-5.5', provider: 'openai', baseUrl: 'https://example.invalid', apiKey: '' })
  return withInMemoryDaemon(body, { serverOptions: { ...options.serverOptions, profileStore } })
})

test('native harness pin is serialized, scoped to the requested chat, and survives model changes and resume', async () => {
  expect(CONCURRENT_DISPATCH_METHODS.has('set_harness_mode')).toBeFalse()
  await isolated(async ({ client, runtime }) => {
    const first = await client.init('one')
    const one = runtime.sessionStatus('one')!
    one.messages.push({ role: 'assistant', content: 'history' })
    await client.init('two')
    const before = runtime.settings()
    const start = client.frames.length
    expect(await client.call('set_harness_mode', { session_key: 'one', harness_mode: 'lean' })).toEqual({ ok: true, harness_mode: 'lean' })
    expect(client.frames.slice(start).filter(f => f.params?.type === 'status_update').map(f => f.params?.payload)).toEqual([
      expect.objectContaining({ session_id: first.session_id, harness_mode: 'lean' }),
    ])
    expect(runtime.settings()).toEqual(before)
    expect((await client.call('session.status', { session_key: 'two' })).session).toMatchObject({ harness_mode: 'full' })
    await client.call('set_mode', { session_key: 'one', mode: 'plan' })
    expect(client.eventsOf('status_update').at(-1)).toMatchObject({ session_id: first.session_id, harness_mode: 'lean', mode: 'plan' })
    expect(await client.call('set_model', { session_key: 'one', model: 'gpt-5.5', provider_profile: 'chat', session_only: true })).toMatchObject({ ok: true, harness_mode: 'lean' })
    expect(client.eventsOf('status_update').at(-1)).toMatchObject({ session_id: first.session_id, harness_mode: 'lean' })
    runtime.evictSession('one')
    const resumed = await client.init('resume', { resume_session_id: first.session_id })
    expect(resumed).toMatchObject({ harness_mode: 'lean', session: { harness_mode: 'lean' } })
    expect(client.eventsOf('init_done').at(-1)).toMatchObject({ harness_mode: 'lean' })
    expect(client.eventsOf('status_update').at(-1)).toMatchObject({ harness_mode: 'lean' })
  })
})

test('a change during generation survives state synchronization and affects only the next prompt', async () => {
  await withTempDir(async dir => {
    const profiles = new ProfileStore(join(dir, 'profiles.json'))
    const systems: string[] = []
    let change: (() => Promise<unknown>) | undefined
    const runner = new AgentTurnRunner({
      model: bonsai, tools: [], bootstrapSystemPrompt: () => 'FULL BOOTSTRAP MARKER',
      promptProfileForSession: (session, turn) => nativeHarnessMode(session, {
        profiles, defaultModel: bonsai, hasGlobalOverride: false, runtime: {}, env: {}, turn,
      }),
      llm: { async *stream(request) {
        systems.push(request.messages.filter(m => m.role === 'system').map(m => String(m.content)).join('\n'))
        if (systems.length === 1) await change?.()
        yield { content: 'done' }
      } },
    })
    await withInMemoryDaemon(async ({ client, runtime }) => {
      await client.init('running')
      const pin = (harness_mode: string) => client.call('set_harness_mode', { session_key: 'running', harness_mode })
      await pin('lean')
      change = () => pin('full')
      await runtime.submitTurn('running', 'first', () => {})
      expect(runtime.sessionStatus('running')!.metadata.harness_mode).toBe('full')
      await runtime.submitTurn('running', 'second', () => {})
      expect(systems).toHaveLength(2)
      expect(systems[0]).not.toContain('FULL BOOTSTRAP MARKER')
      expect(systems[1]).toContain('FULL BOOTSTRAP MARKER')
    }, { runner, runtimeOptions: { model: bonsai }, serverOptions: { ...options.serverOptions, profileStore: profiles } })
  })
})

test('a pin updates other observers of this chat once, not clients of another chat', async () => {
  await isolated(async ({ client, connectClient }) => {
    const init = await client.init('shared')
    const peer = connectClient(), other = connectClient()
    await peer.call('session.open', { session_key: 'shared' })
    await other.init('other')
    const counts = [client, peer, other].map(c => c.eventsOf('status_update').length)
    await client.call('set_harness_mode', { session_key: 'shared', harness_mode: 'lean' })
    expect([client, peer, other].map((c, i) => c.eventsOf('status_update').length - counts[i]!)).toEqual([1, 1, 0])
    expect(peer.eventsOf('status_update').at(-1)).toMatchObject({ session_id: init.session_id, harness_mode: 'lean' })
  })
})

test('unset follows the model and provider without pinning a status read; explicit full wins', async () => {
  await withTempDir(async dir => {
    const profileStore = new ProfileStore(join(dir, 'profiles.json'))
    profileStore.save({ name: 'auto', model: bonsai, provider: 'openai', baseUrl: 'https://example.invalid', apiKey: '' })
    profileStore.save({ name: 'small', model: 'large', provider: 'openai', baseUrl: 'https://example.invalid', apiKey: '', promptProfile: 'lean' })
    await withInMemoryDaemon(async ({ client, runtime }) => {
      const init = await client.init('auto-chat')
      expect(init.harness_mode).toBe('lean')
      const change = (provider_profile: string) => client.call('set_model', { session_key: 'auto-chat', model: 'large', provider_profile, session_only: true })
      expect(await change('auto')).toMatchObject({ ok: true, harness_mode: 'full' })
      expect(client.eventsOf('init_done').at(-1)?.harness_mode).toBe('full')
      expect(await change('small')).toMatchObject({ ok: true, harness_mode: 'lean' })
      expect(runtime.sessionStatus('auto-chat')!.metadata.harness_mode).toBeUndefined()
      expect(await client.call('set_harness_mode', { session_key: 'auto-chat', harness_mode: 'full' })).toEqual({ ok: true, harness_mode: 'full' })
      expect((await client.call('session.status', { session_key: 'auto-chat' })).session).toMatchObject({ harness_mode: 'full' })
    }, { runtimeOptions: { model: bonsai }, serverOptions: { ...options.serverOptions, profileStore } })
  })
})

test('invalid, missing, unknown or external targets never change the active chat; failed saves do not publish', async () => {
  await isolated(async ({ client, runtime }) => {
    await client.init('native')
    const session = runtime.sessionStatus('native')!
    const count = client.eventsOf('status_update').length
    for (const harness_mode of ['Lean', ' lean', 'auto', true, null, undefined]) {
      expect(await client.call('set_harness_mode', { session_key: 'native', harness_mode })).toMatchObject({ ok: false })
    }
    for (const session_key of ['unknown', '', undefined]) expect(await client.call('set_harness_mode', { session_key, harness_mode: 'lean' })).toMatchObject({ ok: false })
    session.metadata.acp_binding = { agent_id: 'external', transport: 'stdio', connected: false }
    expect(await client.call('set_harness_mode', { session_key: 'native', harness_mode: 'lean' })).toMatchObject({ ok: false, error: expect.stringContaining('native') })
    expect((await client.call('session.status', { session_key: 'native' })).session).not.toHaveProperty('harness_mode')
    delete session.metadata.acp_binding
    session.messages.push({ role: 'assistant', content: 'existing' })
    const save = spyOn(DaemonTranscriptStore.prototype, 'save').mockRejectedValueOnce(new Error('disk full'))
    try {
      const failed = await client.callRaw('set_harness_mode', { session_key: 'native', harness_mode: 'lean' })
      expect(failed.error?.message ?? failed.result?.error).toContain('unchanged')
    } finally { save.mockRestore() }
    expect(session.metadata.harness_mode).toBeUndefined()
    expect(client.eventsOf('status_update')).toHaveLength(count)
  })
})
