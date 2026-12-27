// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, mkdtemp, readFile, realpath, rm, writeFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { join } from 'node:path'

import { ProfileStore } from '../src/bridge/profiles.js'
import type { LocalCommandRunner } from '../src/daemon/localSetup.js'
import { runtimeSettingsFile } from '../src/daemon/runMode.js'
import { InMemoryDaemonRuntime, type DaemonSession } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import type { JsonRpcPayload } from '../src/protocol/jsonRpc.js'
import { enableLocalOnly } from '../src/runtime/localOnly.js'
import { InMemoryDaemonClient, SocketDaemonClient } from './support/daemonHarness.js'
import { waitUntil, withTempDir } from './support/tempWorkspace.js'

type Call = (method: string, params?: JsonRpcPayload) => Promise<Record<string, unknown>>

const bonsai = { name: 'bonsai-local', provider: 'custom', base_url: 'http://127.0.0.1:11581/v1', api_key: '', model: 'ternary-bonsai-2-27b', data_trust: 'local', model_capabilities: {}, sampling: {} }
const openrouter = { name: 'openrouter', provider: 'openrouter', base_url: 'https://openrouter.ai/api/v1', api_key: 'or-key', model: 'deepseek/deepseek-v4.1-flash', model_capabilities: {}, sampling: {} }

/** The cloud model works on files itself; commands run without the private folders, and local agents' replies are short. */
const HYBRID = { commands: 'hide', read_only_inputs: false, output_dir: '.', cloud_results: 'summary', summary_max_bytes: 3000, approve_outbound: 'off' }

async function withDaemon(
  profiles: Record<string, unknown> | undefined, options: { localSetup?: LocalCommandRunner; loaded?: Record<string, unknown>; realSocket?: boolean },
  body: (call: Call, ctx: { session: () => DaemonSession; configPath: string; store: ProfileStore; runtime: InMemoryDaemonRuntime; eventsOf: (t: string) => JsonRpcPayload[] }) => Promise<void>,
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
      await body((m, p = {}) => client.call(m, p), { session: () => runtime.listSessions()[0]!, configPath, store, runtime, eventsOf: t => client.eventsOf(t) })
    } finally { client.close(); await server.stop() }
  }, 'xerxes-run-mode-daemon-')
}

test('a fresh install has no mode, and the built-in Claude Code fallback is not reported as chosen', () =>
  withDaemon({ 'bonsai-local': bonsai }, {}, async call => {
    const listed = await call('provider_list', {}); expect(listed.active_chosen).toBe(false)
    const rows = listed.profiles as Array<{ name: string; local: boolean }>; expect(rows.find(r => r.name === 'bonsai-local')?.local).toBe(true); expect(rows.find(r => r.name === 'claude-code')?.local).toBe(false)
    expect(await call('run_mode.get', {})).toMatchObject({ ok: true, mode: null, worker: null, restart_pending: false })
  }))

test('a source is on this computer by its address, not by its kind', () => {
  const ollama = (base_url: string) => ({ ...openrouter, name: 'ollama', provider: 'ollama', base_url, model: 'llama4:70b' })
  const check = (base_url: string, local: boolean) => withDaemon({ 'bonsai-local': bonsai, ollama: ollama(base_url) }, {}, async (call, { eventsOf }) => {
    expect(await call('run_mode.set', { mode: local ? 'private' : 'cloud', worker_profile: 'ollama' })).toMatchObject({ ok: true, worker: { profile: 'ollama', local } })
    expect(eventsOf('status_update').at(-1)).toMatchObject({ model: 'llama4:70b', model_local: local })
    const rows = (await call('provider_list', {})).profiles as Array<{ name: string; local: boolean }>; expect(rows.find(r => r.name === 'ollama')?.local).toBe(local)
  })
  return Promise.all([check('http://192.168.1.20:11434/v1', false), check('https://ollama.com/v1', false), check('http://localhost:11434/v1', true)])
})

test('choosing another source can leave the open chat on the model it has', () =>
  withDaemon({ 'bonsai-local': bonsai, openrouter }, {}, async (call, { session }) => {
    expect(await call('run_mode.set', { mode: 'private' })).toMatchObject({ ok: true })
    session().messages.push({ role: 'user', content: 'What does payroll.xlsx say?' })
    expect(await call('provider_select', { name: 'openrouter', keep_chat: true })).toMatchObject({ ok: true }); expect(session().model).toBe('ternary-bonsai-2-27b')
    expect(await call('provider_select', { name: 'openrouter' })).toMatchObject({ ok: true }); expect(session().model).toBe('deepseek/deepseek-v4.1-flash')
  }))

test('Hybrid needs Bonsai and a cloud lead; then the lead runs the task, the boundary is saved and Bonsai takes the subagent tiers', async () => {
  await withDaemon({ openrouter }, {}, async call => { expect(await call('run_mode.set', { mode: 'hybrid' })).toMatchObject({ ok: false, code: 'needs_local_setup' }) })
  await withDaemon({ 'bonsai-local': bonsai, openrouter }, {}, async (call, { configPath, store }) => {
    // Bonsai is chosen, so no cloud model is there to lead yet.
    store.setActive('bonsai-local'); expect(await call('run_mode.set', { mode: 'hybrid', lead: 'cloud' })).toMatchObject({ ok: false, code: 'needs_cloud_profile' })
    expect(await call('run_mode.set', { mode: 'hybrid', lead: 'cloud', worker_profile: 'bonsai-local' })).toMatchObject({ ok: false, code: 'wrong_location' })
    expect(await call('run_mode.set', { mode: 'hybrid', lead: 'cloud', worker_profile: 'openrouter' })).toMatchObject({ ok: true, mode: 'hybrid', lead: 'cloud', advisor: null, restart_required: false, worker: { profile: 'openrouter', local: false } })
    expect(store.chosenActive()).toBe('openrouter')
    expect(((await call('session.status', {})).session as Record<string, unknown>).model).toBe('deepseek/deepseek-v4.1-flash')
    expect(JSON.parse(await readFile(configPath, 'utf8'))).toEqual({ runtime: { data_boundary: 'hybrid', boundary: HYBRID } })
    expect((await call('agent.settings.get', {})).settings).toMatchObject({ default: 'inherit', light: { model: 'ternary-bonsai-2-27b', provider_profile: 'bonsai-local' }, balanced: { provider_profile: 'openrouter' }, smart: { model: 'deepseek/deepseek-v4.1-flash', provider_profile: 'openrouter' } })
    expect((await call('provider_list', {})).active_chosen).toBe(true)
  })
})

test('Hybrid is led from the cloud unless asked otherwise, keeps the lead it has, and leads switch both ways', async () => {
  await withDaemon({ 'bonsai-local': bonsai, openrouter }, {}, async (call, { configPath, store }) => {
    store.setActive('bonsai-local')
    // The cloud leads by default, so a cloud model is needed; led locally, it is the advisor.
    expect(await call('run_mode.set', { mode: 'hybrid' })).toMatchObject({ ok: false, code: 'needs_cloud_profile', error: 'Choose the cloud model that leads.' })
    expect(await call('run_mode.set', { mode: 'hybrid', lead: 'local' })).toMatchObject({ ok: false, code: 'needs_cloud_profile', error: 'Choose the cloud model that advises.' })
    expect(await call('run_mode.set', { mode: 'hybrid', worker_profile: 'bonsai-local' })).toMatchObject({ ok: false, code: 'wrong_location' })
    expect(await call('run_mode.set', { mode: 'hybrid', lead: 'sideways' })).toMatchObject({ ok: false, code: 'invalid_request' })
    expect(await call('run_mode.set', { mode: 'private', lead: 'local' })).toMatchObject({ ok: false, code: 'invalid_request' })

    const local = await call('run_mode.set', { mode: 'hybrid', lead: 'local', worker_profile: 'openrouter' })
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
    expect(JSON.parse(await readFile(configPath, 'utf8'))).toEqual({ runtime: { data_boundary: 'hybrid', boundary: HYBRID } })
    // And back: the cloud lead becomes the advisor again.
    expect(await call('run_mode.set', { mode: 'hybrid', lead: 'local' })).toMatchObject({ ok: true, lead: 'local', worker: { profile: 'bonsai-local' }, advisor: { profile: 'openrouter' } })
    expect(await call('run_mode.get', {})).toMatchObject({ mode: 'hybrid', lead: 'local', advisor: { profile: 'openrouter' }, privacy: { ask_scope: 'request', cloud_results: 'summary' } })

    // Privacy goes with the mode, only known values are accepted, and a change that names no lead keeps this one.
    expect(await call('run_mode.set', { mode: 'hybrid', privacy: { ask_scope: 'forever' } })).toMatchObject({ ok: false, code: 'invalid_request' })
    expect(await call('run_mode.set', { mode: 'hybrid', privacy: 'task' })).toMatchObject({ ok: false, code: 'invalid_request' })
    expect(await call('run_mode.set', { mode: 'hybrid', privacy: { ask_scope: 'task' } })).toMatchObject({ ok: true, lead: 'local', privacy: { ask_scope: 'task' } })
    expect(JSON.parse(await readFile(configPath, 'utf8')).runtime.escalation).toEqual({ ask_scope: 'task' })
    expect(await call('run_mode.set', { mode: 'hybrid', lead: 'cloud', privacy: { cloud_results: 'withhold' } })).toMatchObject({ ok: true, lead: 'cloud', privacy: { ask_scope: 'task', cloud_results: 'withhold' } })

    // An external agent runs its own model calls outside Xerxes: Hybrid does not start it.
    const refused = await call('acp.connect', { agent_id: 'claude-code' })
    expect(refused.ok).toBe(false)
    expect(String(refused.error)).toContain('cannot keep private files from claude-code')
  })
})

test('mode, source and model change in one call: the open chat and new ones start on the picked model', () =>
  withDaemon({ 'bonsai-local': bonsai, openrouter }, {}, async (call, { store }) => {
    expect(await call('run_mode.set', { mode: 'hybrid', worker_profile: 'openrouter', worker_model: 'anthropic/claude-opus-5.6' })).toMatchObject({
      ok: true, mode: 'hybrid', lead: 'cloud', worker: { profile: 'openrouter', model: 'anthropic/claude-opus-5.6', local: false },
    })
    expect(store.get('openrouter')).toMatchObject({ model: 'anthropic/claude-opus-5.6', api_key: 'or-key' })
    expect((await call('agent.settings.get', {})).settings).toMatchObject({ smart: { model: 'anthropic/claude-opus-5.6' }, light: { provider_profile: 'bonsai-local' } })
    // Without a source it is a model of the current one.
    expect(await call('run_mode.set', { mode: 'cloud', worker_model: 'z-ai/glm-5' })).toMatchObject({ ok: true, mode: 'cloud', worker: { profile: 'openrouter', model: 'z-ai/glm-5' } })
    // Led locally it is the advisor's model, and the source keeps its own.
    expect(await call('run_mode.set', { mode: 'hybrid', lead: 'local', worker_model: 'openai/gpt-5.5' })).toMatchObject({ ok: true, advisor: { profile: 'openrouter', model: 'openai/gpt-5.5' }, worker: { profile: 'bonsai-local' } })
    expect(store.get('openrouter')?.model).toBe('z-ai/glm-5')
    expect(await call('run_mode.set', { mode: 'private', worker_model: 'z-ai/glm-5' })).toMatchObject({ ok: false, code: 'invalid_request' })
    expect(await call('run_mode.set', { mode: 'cloud', worker_model: '  ' })).toMatchObject({ ok: false, code: 'invalid_request' })
  }))

test('a built-in sign-in keeps the picked model, and a chat kept on another model moves to the one picked', () =>
  withDaemon({ openrouter }, {}, async (call, { store }) => {
    expect(await call('run_mode.set', { mode: 'cloud', worker_profile: 'claude-code', worker_model: 'claude-code/sonnet' })).toMatchObject({ ok: true, worker: { profile: 'claude-code', model: 'claude-code/sonnet' } })
    expect(store.get('claude-code')?.model).toBe('claude-code/sonnet')
    // This chat alone goes elsewhere; picking the app's own choice again brings it back.
    expect(await call('set_model', { session_key: 'desktop-task', provider_profile: 'openrouter', model: 'z-ai/glm-5', session_only: true })).toMatchObject({ ok: true })
    expect((await call('runtime.status', {})).model).toBeDefined()
    expect(await call('run_mode.set', { mode: 'cloud', worker_profile: 'claude-code', worker_model: 'claude-code/sonnet' })).toMatchObject({ ok: true })
    const sessions = (await call('session.active_list', { history_limit: 0 })).sessions as Array<Record<string, unknown>>
    expect(sessions[0]?.model).toBe('claude-code/sonnet')
  }))

test('a sign-in that does not offer the model is refused, and nothing changes', () => {
  const codex = { name: 'codex', provider: 'openai-codex', base_url: 'https://chatgpt.com/backend-api/codex', api_key: '', model: 'gpt-5.5', model_capabilities: { 'gpt-5.5': {} }, sampling: {} }
  return withDaemon({ 'bonsai-local': bonsai, openrouter, codex }, {}, async (call, { store }) => {
    store.setActive('openrouter')
    expect(await call('run_mode.set', { mode: 'cloud', worker_profile: 'codex', worker_model: 'claude-opus' })).toMatchObject({ ok: false, code: 'worker_not_selected', error: 'codex does not offer claude-opus.' })
    expect(store.chosenActive()).toBe('openrouter'); expect(store.get('codex')?.model).toBe('gpt-5.5')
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

test('Private also runs on a local server of the person’s own; Hybrid and Cloud say plainly why they cannot', () => {
  const ollama = { name: 'ollama', provider: 'custom', base_url: 'http://127.0.0.1:11434/v1', api_key: '', model: 'qwen3-14b', data_trust: 'local', model_capabilities: {}, sampling: {} }
  return withDaemon({ 'bonsai-local': bonsai, ollama, openrouter }, {}, async (call, { store }) => {
    expect(await call('run_mode.set', { mode: 'private', worker_profile: 'ollama', worker_model: 'qwen3-14b' })).toMatchObject({ ok: true, mode: 'private', local_only: true, worker: { profile: 'ollama', model: 'qwen3-14b', local: true } })
    expect(store.active()?.name).toBe('ollama')
    expect((await call('agent.settings.get', {})).settings).toMatchObject({ smart: { provider_profile: 'ollama' } })
    for (const mode of ['cloud', 'hybrid']) {
      const refused = await call('run_mode.set', { mode, worker_profile: 'ollama' })
      expect(refused).toMatchObject({ ok: false, code: 'wrong_location' }); expect(String(refused.error)).toMatch(/runs on this computer|is not a cloud model/)
    }
    // A cloud source is never accepted as Local, and naming the built-in model goes back to it.
    expect(await call('run_mode.set', { mode: 'private', worker_profile: 'openrouter' })).toMatchObject({ ok: false })
    expect(await call('run_mode.get')).toMatchObject({ mode: 'private', worker: { profile: 'ollama' } })
    expect(await call('run_mode.set', { mode: 'private', worker_profile: 'bonsai-local' })).toMatchObject({ ok: true, worker: { profile: 'bonsai-local' } })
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
    expect(await call('local.setup', { then_mode: 'hybrid', then_worker_model: 'z-ai/glm-5' })).toMatchObject({ ok: false, code: 'invalid_request' })
    expect(await call('local.setup', { then_mode: 'hybrid', then_worker_profile: 'openrouter', then_worker_model: 'z-ai/glm-5' })).toMatchObject({ ok: true, job: { state: 'running' } })
    let job: Record<string, unknown> | undefined
    await waitUntil(async () => { job = (await call('local.status', {})).job as Record<string, unknown> | undefined; return job?.state !== 'running' }, 5_000, 10)
    expect(job).toMatchObject({ state: 'done' })
    expect(await call('run_mode.get', {})).toMatchObject({ mode: 'hybrid', lead: 'cloud', worker: { profile: 'openrouter', model: 'z-ai/glm-5', local: false } })
  })
})

test('a mode chosen during a local download wins over the one waiting for it, and nothing restarts the runtime under the download', async () => {
  let store: ProfileStore | undefined, finish: () => void = () => {}
  const inner = makeLocalRunner(() => store, true)
  const runner: LocalCommandRunner = async (argv, io) => {
    if (argv[0] === 'setup') await new Promise<void>(resolve => { finish = resolve; io.signal.addEventListener('abort', () => resolve()) })
    return io.signal.aborted ? 1 : inner(argv, io)
  }
  await withDaemon({ openrouter, other: { ...openrouter, model: 'z-ai/glm-5' } }, { localSetup: runner }, async (call, ctx) => {
    store = ctx.store
    const waiting = async () => (await call('local.status', {})).then
    const settled = () => waitUntil(async () => ((await call('local.status', {})).job as Record<string, unknown>).state !== 'running', 5_000, 10)
    expect(await call('run_mode.set', { mode: 'cloud', worker_profile: 'openrouter' })).toMatchObject({ ok: true, mode: 'cloud' })
    await call('local.setup', { then_mode: 'hybrid', then_worker_profile: 'openrouter', then_lead: 'cloud' })
    expect(await waiting()).toEqual({ mode: 'hybrid', lead: 'cloud', worker_profile: 'openrouter' })
    // Another cloud model meanwhile: Hybrid still waits, and will lead with that one.
    await call('run_mode.set', { mode: 'cloud', worker_profile: 'other' })
    expect(await waiting()).toEqual({ mode: 'hybrid', lead: 'cloud', worker_profile: 'other', worker_model: 'z-ai/glm-5' })
    expect(await call('runtime.restart_if_idle', {})).toMatchObject({ ok: false, busy: true, blockers: ['The local model is downloading'] })
    // Choosing Cloud itself is a decision to stay there.
    await call('run_mode.set', { mode: 'cloud' })
    expect(await waiting()).toBeNull()
    finish(); await settled()
    expect(await call('run_mode.get', {})).toMatchObject({ mode: 'cloud' })
    // A cancelled download leaves nothing waiting.
    await call('local.setup', { then_mode: 'private' })
    expect(await call('local.setup.cancel', {})).toMatchObject({ ok: true, cancelled: true })
    await settled()
    expect(await waiting()).toBeNull()
  })
})

test('a mode picked while the local model downloads takes the place of the one that was waiting', async () => {
  let finish = (): void => undefined
  const runner: LocalCommandRunner = async (args, io) => {
    if (args[0] === 'setup') await new Promise<void>(resolve => { finish = resolve })
    io.stdout(JSON.stringify({ ok: true })); return 0
  }
  await withDaemon({ openrouter }, { localSetup: runner }, async call => {
    const first = await call('local.setup', { then_mode: 'hybrid', then_worker_profile: 'openrouter', then_worker_model: 'deepseek/deepseek-v4.1-flash', then_lead: 'cloud' })
    expect(first).toMatchObject({ ok: true, then: { mode: 'hybrid', worker_profile: 'openrouter' } })
    const local = await call('local.setup', { then_mode: 'private' })
    expect(local).toMatchObject({ ok: true, then: { mode: 'private' } })
    // One download, whichever mode it is for.
    expect((local.job as { id: string }).id).toBe((first.job as { id: string }).id)
    expect(await call('local.setup', { then_mode: 'hybrid', then_worker_profile: 'openrouter' })).toMatchObject({ ok: true, then: { mode: 'hybrid' } })
    // A setup that names no mode has nothing to add to a running one.
    expect(await call('local.setup', {})).toMatchObject({ ok: false, code: 'busy' })
    finish()
  })
})

test('a chat that ran on this computer is not sent to a cloud model by a change of mode', async () => {
  await withDaemon({ 'bonsai-local': bonsai, openrouter }, {}, async (call, { session, eventsOf }) => {
    expect(await call('run_mode.set', { mode: 'private' })).toMatchObject({ ok: true, mode: 'private' })
    const chat = async (): Promise<Record<string, unknown>> => (await call('session.status', {})).session as Record<string, unknown>
    // Nothing said yet: the open chat simply moves.
    const empty = await call('run_mode.set', { mode: 'cloud', worker_profile: 'openrouter' })
    expect(empty).toMatchObject({ ok: true, mode: 'cloud' }); expect(empty.chat_kept).toBeUndefined()
    expect((await chat()).model).toBe('deepseek/deepseek-v4.1-flash')

    expect(await call('run_mode.set', { mode: 'private' })).toMatchObject({ ok: true })
    session().messages.push({ role: 'user', content: 'What does payroll.xlsx say?' }, { role: 'assistant', content: 'Anna earns 4,200.' })
    for (const mode of ['hybrid', 'cloud']) {
      expect(await call('run_mode.set', { mode, worker_profile: 'openrouter' })).toMatchObject({ ok: true, mode, chat_kept: true, worker: { profile: 'openrouter' } })
      expect((await chat()).model).toBe('ternary-bonsai-2-27b')
      expect(eventsOf('status_update').at(-1)).toMatchObject({ model: 'ternary-bonsai-2-27b', model_local: true })
    }
    // Only when someone asks for it does the history go along.
    const moved = await call('run_mode.set', { mode: 'cloud', worker_profile: 'openrouter', move_chat: true })
    expect(moved.chat_kept).toBeUndefined(); expect((await chat()).model).toBe('deepseek/deepseek-v4.1-flash')
    expect(eventsOf('status_update').at(-1)).toMatchObject({ model: 'deepseek/deepseek-v4.1-flash', model_local: false })
  })
})

test('a mode that waits for a restart says which one is still at work', () =>
  withDaemon({ 'bonsai-local': bonsai, openrouter }, { loaded: { local_only: true } }, async call => {
    expect(await call('run_mode.set', { mode: 'private' })).toMatchObject({ mode: 'private', running_mode: 'private', restart_pending: false })
    expect(await call('run_mode.set', { mode: 'hybrid', worker_profile: 'openrouter' })).toMatchObject({ mode: 'hybrid', running_mode: 'private', restart_pending: true })
  }))

test('in Local someone can still connect a cloud source and move to it', async () => {
  const asked: string[] = []
  const platform = globalThis.fetch
  globalThis.fetch = Object.assign(async (input: Parameters<typeof fetch>[0]) => {
    const url = String(input instanceof Request ? input.url : input); asked.push(new URL(url).origin)
    return Response.json({ data: [{ id: 'good-model' }] })
  }, platform) as typeof fetch
  const restore = enableLocalOnly({})
  try {
    await withDaemon({ 'bonsai-local': bonsai }, { loaded: { local_only: true } }, async (call, { store }) => {
      expect(await call('run_mode.set', { mode: 'private' })).toMatchObject({ ok: true })
      const saved = await call('provider_save', { name: 'lab', provider: 'custom', base_url: 'https://models.lab.example/v1', api_key: 'k', activate: false })
      expect(saved).toMatchObject({ ok: true, models: ['good-model'] })
      // Listing what it offers is the one thing let through, and only when a person asked.
      expect(await call('fetch_models', { profile_name: 'lab', refresh: true, person_asked: true })).toMatchObject({ models: ['good-model'] })
      expect(new Set(asked)).toEqual(new Set(['https://models.lab.example'])); asked.length = 0
      await call('fetch_models', { profile_name: 'lab', refresh: true })
      expect(asked).toEqual([])
      await expect(fetch('https://models.lab.example/v1/models')).rejects.toThrow('local_only')
      expect(await call('run_mode.set', { mode: 'cloud', worker_profile: 'lab', worker_model: 'good-model' })).toMatchObject({ ok: true, mode: 'cloud', running_mode: 'private' })
      expect(store.get('lab')?.model).toBe('good-model')
      expect(await call('run_mode.set', { mode: 'hybrid', worker_profile: 'lab', worker_model: 'good-model' })).toMatchObject({ ok: true, mode: 'hybrid', lead: 'cloud' })
    })
  } finally { restore(); globalThis.fetch = platform }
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

test('a folder is kept private at once: saved, reported, in use without a restart, and closed to external agents', () =>
  withDaemon({ 'bonsai-local': bonsai, openrouter }, {}, async (call, { configPath, runtime, session }) => {
    const home = await realpath(await mkdtemp(join(homedir(), '.xerxes-kept-test-'))), other = join(home, 'Taxes')
    await mkdir(other)
    try {
      const saved = async () => (JSON.parse(await readFile(configPath, 'utf8')) as { runtime: Record<string, unknown> }).runtime
      expect(await call('run_mode.set', { mode: 'cloud', worker_profile: 'openrouter' })).toMatchObject({ ok: true, private_folders: [], privacy: { all_files: false } })
      expect(await call('private_folders.set', { add: [home] })).toMatchObject({ ok: true, mode: 'cloud', private_folders: [home], restart_pending: false })
      expect(await saved()).toEqual({ private_folders: [home] }); expect(runtime.settings().private_folders).toEqual([home])
      // Hybrid from the cloud and back is in use at once too, and the folder stays.
      expect(await call('run_mode.set', { mode: 'hybrid' })).toMatchObject({ ok: true, restart_required: false, restart_pending: false, running_mode: 'hybrid', private_folders: [home] })
      expect(runtime.settings()).toMatchObject({ data_boundary: 'hybrid', boundary: HYBRID, private_folders: [home] })
      expect(await call('run_mode.set', { mode: 'hybrid', privacy: { all_files: true } })).toMatchObject({ ok: true, restart_pending: false, privacy: { all_files: true } })
      expect((await saved()).boundary).toMatchObject({ private_paths: ['**'] })
      expect((await call('agent.settings.get', {})).settings).toMatchObject({ balanced: { provider_profile: 'bonsai-local' } })
      expect(await call('run_mode.set', { mode: 'hybrid', privacy: { all_files: false } })).toMatchObject({ ok: true, privacy: { all_files: false } })
      expect(await call('run_mode.set', { mode: 'cloud' })).toMatchObject({ ok: true, restart_pending: false })
      expect(await saved()).toEqual({ private_folders: [home] }); expect(runtime.settings().data_boundary).toBeUndefined()
      // An external agent reads files on its own, so it does not work beside one.
      session().cwd = home
      expect(String((await call('acp.connect', { agent_id: 'claude-code' })).error)).toContain('files you keep private')
      // Refusals name the reason and change nothing.
      for (const [params, code, why] of [[{ add: [join(home, 'gone')] }, 'invalid_folder', 'no such folder'], [{ add: [homedir()] }, 'invalid_folder', 'inside your home folder'], [{}, 'invalid_request', 'Name the folders'], [{ add: 'x' }, 'invalid_request', 'Name the folders'], [{ add: [3] }, 'invalid_request', 'Name the folders']] as const) {
        const refused = await call('private_folders.set', params as JsonRpcPayload)
        expect(refused).toMatchObject({ ok: false, code }); expect(String(refused.error)).toContain(why)
      }
      expect(await call('private_folders.set', { add: [other], remove: [home] })).toMatchObject({ ok: true, private_folders: [other] })
      expect(await call('private_folders.set', { remove: [other] })).toMatchObject({ ok: true, private_folders: [] })
      expect(await saved()).toEqual({}); expect(runtime.settings().private_folders).toBeUndefined()
    } finally { await rm(home, { recursive: true, force: true }) }
  }))
