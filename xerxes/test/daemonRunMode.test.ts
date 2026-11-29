// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { ProfileStore } from '../src/bridge/profiles.js'
import type { LocalCommandRunner } from '../src/daemon/localSetup.js'
import { runtimeSettingsFile } from '../src/daemon/runMode.js'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import type { JsonRpcPayload } from '../src/protocol/jsonRpc.js'
import { InMemoryDaemonClient, SocketDaemonClient } from './support/daemonHarness.js'
import { waitUntil, withTempDir } from './support/tempWorkspace.js'

type Call = (method: string, params?: JsonRpcPayload) => Promise<Record<string, unknown>>

const bonsai = { name: 'bonsai-local', provider: 'custom', base_url: 'http://127.0.0.1:11581/v1', api_key: '', model: 'ternary-bonsai-2-27b', data_trust: 'local', model_capabilities: {}, sampling: {} }
const openrouter = { name: 'openrouter', provider: 'openrouter', base_url: 'https://openrouter.ai/api/v1', api_key: 'or-key', model: 'deepseek/deepseek-v4.1-flash', model_capabilities: {}, sampling: {} }

async function withDaemon(
  profiles: Record<string, unknown> | undefined, options: { localSetup?: LocalCommandRunner; loaded?: Record<string, unknown>; realSocket?: boolean },
  body: (call: Call, ctx: { configPath: string; store: ProfileStore; eventsOf: (t: string) => JsonRpcPayload[] }) => Promise<void>,
): Promise<void> {
  await withTempDir(async root => {
    const profilesFile = join(root, 'profiles.json'); if (profiles) await writeFile(profilesFile, JSON.stringify({ profiles }))
    const store = new ProfileStore(profilesFile), configPath = join(root, 'daemon', 'config.json'), socketPath = join(root, 'daemon.sock')
    const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
    const server = new DaemonServer({
      profileStore: store, runtime, socketPath, modeSettings: { file: runtimeSettingsFile(configPath), loaded: options.loaded ?? {}, env: {} },
      ...(options.localSetup === undefined ? {} : { localSetup: options.localSetup }),
    })
    if (options.realSocket) await server.start()
    const client = options.realSocket ? await SocketDaemonClient.connect(socketPath) : new InMemoryDaemonClient(server, 'desktop-task')
    try {
      await client.call('initialize', { session_key: 'desktop-task' })
      await body((m, p = {}) => client.call(m, p), { configPath, store, eventsOf: t => client.eventsOf(t) })
    } finally { client.close(); await server.stop() }
  }, 'xerxes-run-mode-daemon-')
}

test('a fresh install has no mode, and the built-in Claude Code fallback is not reported as chosen', () =>
  withDaemon({ 'bonsai-local': bonsai }, {}, async call => {
    const listed = await call('provider_list', {}); expect(listed.active_chosen).toBe(false)
    const rows = listed.profiles as Array<{ name: string; local: boolean }>; expect(rows.find(r => r.name === 'bonsai-local')?.local).toBe(true); expect(rows.find(r => r.name === 'claude-code')?.local).toBe(false)
    expect(await call('run_mode.get', {})).toMatchObject({ ok: true, mode: null, worker: null, restart_pending: false })
  }))

test('Hybrid needs Bonsai and a cloud lead; then the lead runs the task, the boundary is saved and Bonsai takes the subagent tiers', async () => {
  await withDaemon({ openrouter }, {}, async call => { expect(await call('run_mode.set', { mode: 'hybrid' })).toMatchObject({ ok: false, code: 'needs_local_setup' }) })
  await withDaemon({ 'bonsai-local': bonsai, openrouter }, {}, async (call, { configPath, store }) => {
    // Bonsai is chosen, so no cloud model is there to lead yet.
    store.setActive('bonsai-local'); expect(await call('run_mode.set', { mode: 'hybrid', lead: 'cloud' })).toMatchObject({ ok: false, code: 'needs_cloud_profile' })
    expect(await call('run_mode.set', { mode: 'hybrid', lead: 'cloud', worker_profile: 'bonsai-local' })).toMatchObject({ ok: false, code: 'wrong_location' })
    expect(await call('run_mode.set', { mode: 'hybrid', lead: 'cloud', worker_profile: 'openrouter' })).toMatchObject({ ok: true, mode: 'hybrid', lead: 'cloud', advisor: null, restart_required: true, worker: { profile: 'openrouter', local: false } })
    expect(store.chosenActive()).toBe('openrouter')
    expect(((await call('session.status', {})).session as Record<string, unknown>).model).toBe('deepseek/deepseek-v4.1-flash')
    expect(JSON.parse(await readFile(configPath, 'utf8'))).toEqual({ runtime: { data_boundary: 'hybrid', boundary: { private_paths: ['**'], cloud_results: 'summary', approve_outbound: 'off' } } })
    expect((await call('agent.settings.get', {})).settings).toMatchObject({ default: 'balanced', balanced: { model: 'ternary-bonsai-2-27b', provider_profile: 'bonsai-local', reasoning_effort: 'off' }, smart: { model: 'deepseek/deepseek-v4.1-flash', provider_profile: 'openrouter' } })
    expect((await call('provider_list', {})).active_chosen).toBe(true)
  })
})

test('Hybrid is led by Bonsai unless asked otherwise: the cloud model advises, and leads switch both ways', async () => {
  await withDaemon({ 'bonsai-local': bonsai, openrouter }, {}, async (call, { configPath, store }) => {
    store.setActive('bonsai-local')
    // Bonsai leads by default, but an advisor is still needed.
    expect(await call('run_mode.set', { mode: 'hybrid' })).toMatchObject({ ok: false, code: 'needs_cloud_profile', error: 'Choose the cloud model that advises.' })
    expect(await call('run_mode.set', { mode: 'hybrid', worker_profile: 'bonsai-local' })).toMatchObject({ ok: false, code: 'wrong_location' })
    expect(await call('run_mode.set', { mode: 'hybrid', lead: 'sideways' })).toMatchObject({ ok: false, code: 'invalid_request' })
    expect(await call('run_mode.set', { mode: 'private', lead: 'local' })).toMatchObject({ ok: false, code: 'invalid_request' })

    const local = await call('run_mode.set', { mode: 'hybrid', worker_profile: 'openrouter' })
    expect(local).toMatchObject({
      ok: true, mode: 'hybrid', lead: 'local', restart_required: true,
      worker: { profile: 'bonsai-local', local: true },
      advisor: { profile: 'openrouter', model: 'deepseek/deepseek-v4.1-flash' },
    })
    expect(store.chosenActive()).toBe('bonsai-local')
    // Only the advisor is saved: no boundary, and no fully local mode, which would refuse it.
    expect(JSON.parse(await readFile(configPath, 'utf8'))).toEqual({ runtime: { advisor: { profile: 'openrouter', model: 'deepseek/deepseek-v4.1-flash' } } })
    // Every agent tier stays on Bonsai; the cloud is reached only through the advisor.
    expect((await call('agent.settings.get', {})).settings).toMatchObject({
      balanced: { provider_profile: 'bonsai-local', reasoning_effort: 'off' },
      smart: { provider_profile: 'bonsai-local' },
    })

    // Handing the lead to the cloud needs no name: the advisor leads.
    const cloud = await call('run_mode.set', { mode: 'hybrid', lead: 'cloud' })
    expect(cloud).toMatchObject({ ok: true, lead: 'cloud', advisor: null, worker: { profile: 'openrouter', local: false } })
    expect(JSON.parse(await readFile(configPath, 'utf8'))).toEqual({ runtime: { data_boundary: 'hybrid', boundary: { private_paths: ['**'], cloud_results: 'summary', approve_outbound: 'off' } } })
    // And back: the cloud lead becomes the advisor again.
    expect(await call('run_mode.set', { mode: 'hybrid', lead: 'local' })).toMatchObject({ ok: true, lead: 'local', worker: { profile: 'bonsai-local' }, advisor: { profile: 'openrouter' } })
    expect(await call('run_mode.get', {})).toMatchObject({ mode: 'hybrid', lead: 'local', advisor: { profile: 'openrouter' }, privacy: { ask_scope: 'request', cloud_results: 'summary' } })

    // Privacy goes with the mode, and only known values are accepted.
    expect(await call('run_mode.set', { mode: 'hybrid', privacy: { ask_scope: 'forever' } })).toMatchObject({ ok: false, code: 'invalid_request' })
    expect(await call('run_mode.set', { mode: 'hybrid', privacy: 'task' })).toMatchObject({ ok: false, code: 'invalid_request' })
    expect(await call('run_mode.set', { mode: 'hybrid', privacy: { ask_scope: 'task' } })).toMatchObject({ ok: true, lead: 'local', privacy: { ask_scope: 'task' } })
    expect(JSON.parse(await readFile(configPath, 'utf8')).runtime.escalation).toEqual({ ask_scope: 'task' })
    expect(await call('run_mode.set', { mode: 'hybrid', lead: 'cloud', privacy: { cloud_results: 'withhold' } })).toMatchObject({ ok: true, lead: 'cloud', privacy: { ask_scope: 'task', cloud_results: 'withhold' } })

    // An external agent runs its own model calls outside Xerxes: Hybrid does not start it.
    const refused = await call('acp.connect', { agent_id: 'claude-code' })
    expect(refused.ok).toBe(false)
    expect(String(refused.error)).toContain('Hybrid keeps your files on this machine')
  })
})

test('a cloud lead that reports no model is refused with the reason, and nothing is saved', () => {
  const unreachable = { name: 'unreachable', provider: 'openai', base_url: 'http://127.0.0.1:9/v1', api_key: 'k', model: '', data_trust: 'cloud', model_capabilities: {}, sampling: {} }
  return withDaemon({ 'bonsai-local': bonsai, unreachable }, {}, async (call, { configPath, store }) => {
    const refused = await call('run_mode.set', { mode: 'hybrid', lead: 'cloud', worker_profile: 'unreachable' })
    expect(refused).toMatchObject({ ok: false, code: 'worker_not_selected' }); expect(String(refused.error)).toContain('Check its sign-in')
    expect(store.get('unreachable')?.model).toBe(''); expect(await readFile(configPath, 'utf8').catch(() => 'absent')).toBe('absent')
  })
})

test('Private turns fully local mode on; Cloud needs a cloud model and leaves every tier on it', () =>
  withDaemon({ 'bonsai-local': bonsai, openrouter }, { loaded: { local_only: true } }, async (call, { configPath, store }) => {
    store.setActive('bonsai-local')
    expect(await call('run_mode.set', { mode: 'private' })).toMatchObject({ ok: true, mode: 'private', local_only: true, restart_required: false })
    expect((await call('agent.settings.get', {})).settings).toMatchObject({ smart: { provider_profile: 'bonsai-local' } })
    expect(await call('run_mode.set', { mode: 'cloud' })).toMatchObject({ ok: false, code: 'needs_cloud_profile' })
    expect(await call('run_mode.set', { mode: 'cloud', worker_profile: 'bonsai-local' })).toMatchObject({ ok: false, code: 'wrong_location' })
    expect(await call('run_mode.set', { mode: 'cloud', worker_profile: 'openrouter' })).toMatchObject({ ok: true, mode: 'cloud', local_only: false, restart_required: true })
    expect(JSON.parse(await readFile(configPath, 'utf8'))).toEqual({ runtime: {} }); expect((await call('agent.settings.get', {})).settings).toEqual({})
    expect(await call('run_mode.set', { mode: 'remote' })).toMatchObject({ ok: false, code: 'invalid_request' })
  }))

const makeLocalRunner = (getStore: () => ProfileStore | undefined, present: boolean, stderrLine?: string): LocalCommandRunner => async (argv, io) => {
  if (argv[0] === 'doctor') { io.stdout(JSON.stringify({ ok: true, engine: 'llama-server', ready: false, selection: { ok: true }, llama_server: { found: true, version: '0.9.0', new_enough: true }, model: { id: 'ternary-bonsai-2-27b', present, verified: present }, server: { running: false } }) + '\n'); return 1 }
  if (stderrLine) io.stderr(stderrLine)
  new ProfileStore(getStore()!.filePath).save({ name: 'bonsai-local', baseUrl: bonsai.base_url, apiKey: '', model: bonsai.model, provider: 'custom', dataTrust: 'local', setActive: false })
  io.stdout(JSON.stringify({ ok: true, engine: 'llama-server', profile: 'bonsai-local', context_length: 32768 }) + '\n'); return 0
}

test('a local setup started from the app reports progress and applies the chosen mode when it succeeds', async () => {
  let store: ProfileStore | undefined
  await withDaemon(undefined, { localSetup: makeLocalRunner(() => store, false, 'Downloading ternary-bonsai-2-27b: 50% (3.5 GiB / 7.1 GiB)\n'), realSocket: true }, async (call, ctx) => {
    store = ctx.store
    expect(await call('local.status', {})).toMatchObject({ ok: true, status: { engine: { name: 'llama-server', found: true }, model: { downloaded: false } }, job: null })
    expect(await call('local.setup', { then_mode: 'cloud' })).toMatchObject({ ok: false, code: 'invalid_request' })
    expect(await call('local.setup', { then_mode: 'private' })).toMatchObject({ ok: true, job: { state: 'running' } })
    let job: Record<string, unknown> | undefined
    await waitUntil(async () => { job = (await call('local.status', {})).job as Record<string, unknown> | undefined; return job?.state !== 'running' }, 5_000, 10)
    expect(job).toMatchObject({ state: 'done', result: { context_length: 32768 } })
    expect(ctx.eventsOf('local_setup').map(e => (e.job as Record<string, unknown>).step)).toContain('Downloading ternary-bonsai-2-27b: 50% (3.5 GiB / 7.1 GiB)')
    expect(await call('run_mode.get', {})).toMatchObject({ mode: 'private', worker: { profile: 'bonsai-local' } })
  })
})

test('a cloud lead picked for Hybrid before Bonsai was set up is applied when setup succeeds', async () => {
  let store: ProfileStore | undefined
  await withDaemon({ openrouter }, { localSetup: makeLocalRunner(() => store, true) }, async (call, ctx) => {
    store = ctx.store
    expect(await call('run_mode.set', { mode: 'hybrid', worker_profile: 'openrouter' })).toMatchObject({ ok: false, code: 'needs_local_setup' })
    expect(await call('local.setup', { then_mode: 'private', then_worker_profile: 'openrouter' })).toMatchObject({ ok: false, code: 'invalid_request' })
    expect(await call('local.setup', { then_mode: 'hybrid', then_worker_profile: 42 })).toMatchObject({ ok: false, code: 'invalid_request' })
    expect(await call('local.setup', { then_mode: 'hybrid', then_worker_profile: 'nobody' })).toMatchObject({ ok: false, code: 'unknown_profile' })
    expect(await call('local.setup', { then_mode: 'private', then_lead: 'cloud' })).toMatchObject({ ok: false, code: 'invalid_request' })
    expect(await call('local.setup', { then_mode: 'hybrid', then_lead: 'sideways' })).toMatchObject({ ok: false, code: 'invalid_request' })
    expect(await call('local.setup', { then_mode: 'hybrid', then_lead: 'cloud', then_worker_profile: 'openrouter' })).toMatchObject({ ok: true, job: { state: 'running' } })
    let job: Record<string, unknown> | undefined
    await waitUntil(async () => { job = (await call('local.status', {})).job as Record<string, unknown> | undefined; return job?.state !== 'running' }, 5_000, 10)
    expect(job).toMatchObject({ state: 'done' })
    expect(await call('run_mode.get', {})).toMatchObject({ mode: 'hybrid', lead: 'cloud', worker: { profile: 'openrouter', local: false } })
  })
})

test('a daemon without the ports says so instead of pretending', () =>
  withTempDir(async root => {
    const server = new DaemonServer({ profileStore: new ProfileStore(join(root, 'profiles.json')), runtime: new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, sessionDirectory: join(root, 's') }), socketPath: join(root, 'd.sock') })
    const c = new InMemoryDaemonClient(server)
    try {
      expect(await c.call('run_mode.get', {})).toMatchObject({ ok: false, code: 'unsupported' })
      expect(await c.call('local.status', {})).toMatchObject({ ok: false, code: 'unsupported' })
    } finally { c.close(); await server.stop() }
  }, 'xerxes-run-mode-bare-'))
