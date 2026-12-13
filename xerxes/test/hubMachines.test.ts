// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { createHash } from 'node:crypto'
import { basename, join } from 'node:path'

import { ensureHubDirectories, hubPaths } from '../src/hub/paths.js'
import { derivedWorkspaceId } from '../src/hub/runtimePool.js'
import { createHubService, type HubServiceOptions } from '../src/hub/service.js'
import { SupervisorModelStore } from '../src/hub/supervisor/modelControl.js'
import { WorkspaceRegistry } from '../src/hub/workspaceRegistry.js'
import { verifyHubAuth } from '../src/security/hubAuthEnvelope.js'
import { FakeIdentity, TestClient, disposeAll, registerCleanup, standardUsers, tempDir, testSigner, until } from './hubHarness.js'

afterEach(disposeAll)

type Frame = { id: number; method: string; params: Record<string, unknown> }
const MACHINE = 'mach1234'
const row = (cwd: string, id = `s:${cwd}`): Record<string, unknown> => ({ id, key: `k:${id}`, cwd, title: `Task ${basename(cwd)}`, status: 'idle', model: 'm' })
const derived = (dir: string): string => derivedWorkspaceId(MACHINE, dir)

async function machineDaemon(dir: string, initial: { active?: Record<string, unknown>[]; saved?: Record<string, unknown>[]; models?: boolean }) {
  const socketPath = join(dir, 'm.sock'), requests: Frame[] = [], sockets = new Set<Bun.Socket<{ buffer: string }>>()
  const state = { active: initial.active ?? [], saved: initial.saved ?? [], models: initial.models ?? true, text: 'pong from the chosen model' }
  const respond = (f: Frame): Record<string, unknown> => {
    switch (f.method) {
      case 'initialize': return { ok: true, daemon_protocol: 35, session: { id: 'metadata', key: f.params.session_key }, connection_lease_supported: true }
      case 'connection.lease': return { ok: true, token: 'lease' }
      case 'runtime.status': return { ok: true, daemon_protocol: 35, runtime_id: 'rt-m', instance_id: 'i1', event_stream_supported: true, principal_auth_v1_supported: true, ...(state.models ? { hub_models_v1_supported: true } : {}) }
      case 'session.active_list': return { ok: true, sessions: state.active }
      case 'session.list': return { ok: true, sessions: state.saved }
      case 'events.subscribe': return { ok: true, subscription_id: 'sub', stream_id: 'stream', watermark: 'c0', oldest_cursor: 'c0', reset_required: false }
      case 'events.read': return { ok: true, events: [], through_cursor: f.params.after_cursor ?? 'c0' }
      case 'hub.models.catalog': return { ok: true, hostname: 'mac', profiles: [{ name: 'p1', label: 'Profile one', provider: 'openai', default_model: 'm-a', signs_in: false }, { name: 'p2', label: 'Profile two', provider: 'anthropic', default_model: 'c-1', signs_in: true }] }
      case 'hub.models.options': return f.params.profile === 'p1' || f.params.profile === 'p2' ? { ok: true, profile: f.params.profile, provider: 'openai', models: [{ id: 'm-a', label: 'Model A' }, { id: 'm-b' }], model: f.params.model ?? 'm-a', efforts: [{ effort: 'low', description: 'fast' }, { effort: 'high' }], default_effort: 'low' } : { ok: false, code: 'unknown_profile', error: 'No provider profile' }
      case 'hub.model.complete': return { ok: true, text: state.text, tool_calls: [], usage: { input_tokens: 5, output_tokens: 2 } }
      default: return { ok: true }
    }
  }
  const server = Bun.listen<{ buffer: string }>({
    unix: socketPath,
    socket: {
      open(s) { sockets.add(s); s.data = { buffer: '' } }, close(s) { sockets.delete(s) },
      data(s, bytes) {
        s.data.buffer += bytes.toString()
        for (let nl = s.data.buffer.indexOf('\n'); nl >= 0; nl = s.data.buffer.indexOf('\n')) {
          const frame = JSON.parse(s.data.buffer.slice(0, nl)) as Frame; s.data.buffer = s.data.buffer.slice(nl + 1); requests.push(frame)
          s.write(`${JSON.stringify({ jsonrpc: '2.0', id: frame.id, result: respond(frame) })}\n`)
        }
      },
    },
  })
  registerCleanup(() => { for (const s of sockets) s.terminate(); server.stop(true) })
  return { socketPath, requests, state, callsTo: (method: string): Frame[] => requests.filter(r => r.method === method) }
}

async function machineFixture(options: { active?: Record<string, unknown>[]; saved?: Record<string, unknown>[]; models?: boolean; supervisor?: HubServiceOptions['supervisor']; registryPollMs?: number; legacy?: boolean } = {}) {
  const home = await tempDir('xh-mach-'), paths = hubPaths({ XERXES_HOME: home }); await ensureHubDirectories(paths)
  const daemon = await machineDaemon(home, options), ids = [MACHINE, 'w1'], registry = new WorkspaceRegistry(paths.workspacesPath, { generateId: () => ids.shift() ?? crypto.randomUUID() })
  await registry.upsertMachine({ label: 'Mac', socketPath: daemon.socketPath })
  if (options.legacy) await registry.add({ label: 'Legacy', projectDir: join(home, 'legacy'), endpoint: { kind: 'local', socketPath: daemon.socketPath }, connection: { autoConnect: true }, consent: { bootstrap: false, update: false } }, (await registry.load()).revision)
  const identity = standardUsers(new FakeIdentity()), signer = testSigner(), errors: string[] = []
  const service = createHubService({
    paths, signer, registry, exposure: { port: 0 }, identity, registryPollMs: options.registryPollMs ?? 0,
    pool: { clientOptions: { retryBaseMs: 10, retryMaxMs: 25, random: () => 0.5, requestTimeoutMs: 2000 }, pollIntervalMs: 40 },
    ...(options.supervisor === undefined ? {} : { supervisor: options.supervisor }),
    onError: (e, ctx) => { errors.push(`${ctx}: ${e instanceof Error ? e.message : String(e)}`) },
  })
  registerCleanup(() => service.stop()); const info = await service.start(); await service.workspacesSettled
  await until(() => service.pool?.health(MACHINE)?.state === 'online' || undefined)
  const connect = async (who: string): Promise<TestClient> => { const c = await TestClient.connect(info.port, who); if (!c) throw new Error(`websocket for ${who} was refused`); return c }
  return { home, paths, daemon, identity, signer, service, info, errors, connect }
}

describe('machine entries discover their projects', () => {
  test('one derived workspace per distinct cwd with a deterministic id; found live; the machine entry is never listed; routing works; removal takes them along', async () => {
    const t = await machineFixture({ active: [row('/work/alpha'), row('/work/alpha', 's-alpha-2'), row('/work/beta')], saved: [row('/work/gamma'), { ...row('/work/sub'), parent_session_id: 'parent' }, row('relative')], registryPollMs: 30 })
    const dirs = ['/work/alpha', '/work/beta', '/work/gamma']
    await until(() => t.service.workspaceHealth().filter(i => i.machine_id === MACHINE).length === 3 || undefined)
    await until(() => dirs.every(d => t.service.pool?.health(derived(d))?.state === 'online') || undefined)
    expect(derived('/work/alpha')).toBe(`m-mach1234-${createHash('sha256').update('/work/alpha').digest('hex').slice(0, 12)}`)
    const ids = t.service.workspaceHealth().map(i => i.id).sort()
    expect(ids).toEqual(dirs.map(derived).sort()); expect(ids).not.toContain(MACHINE); expect(t.service.status().workspaces.map(i => i.id).sort()).toEqual(ids)
    const owner = await t.connect('owner'), listed = (await owner.ok('hub.workspaces.list')).workspaces as Array<{ id: string; label: string; health: string }>
    expect(listed.map(i => i.id).sort()).toEqual(ids); expect(listed.find(i => i.id === derived('/work/alpha'))).toMatchObject({ label: 'Mac · alpha', health: 'online' })
    const snapshot = (await owner.ok('hub.snapshot')).workspaces as Array<{ id: string; sessions: unknown[] }>
    expect(snapshot.map(i => i.id)).not.toContain(MACHINE); expect(snapshot.find(i => i.id === derived('/work/alpha'))?.sessions).toHaveLength(2); expect(snapshot.find(i => i.id === derived('/work/beta'))?.sessions).toHaveLength(1)
    t.daemon.state.active.push(row('/work/delta'))
    await until(() => t.service.pool?.derivedWorkspaces().some(i => i.projectDir === '/work/delta') || undefined)
    expect(t.service.pool?.derivedProjectDir(derived('/work/delta'))).toBe('/work/delta'); expect(t.service.pool?.derivedProjectDir(MACHINE)).toBeUndefined()
    expect(await owner.ok('hub.command', { workspace_id: derived('/work/delta'), command_id: 'open-1', action: 'session.open', args: {} })).toMatchObject({ ok: true, state: 'accepted' })
    expect(t.daemon.requests.find(r => r.method === 'session.open' && r.params.project_dir === '/work/delta' && r.params.hub_auth !== undefined)).toBeDefined()
    expect(await owner.fails('hub.command', { workspace_id: MACHINE, command_id: 'open-2', action: 'session.open', args: {} })).toBe('not_found')
    const registry = new WorkspaceRegistry(t.paths.workspacesPath); await registry.remove(MACHINE, (await registry.load()).revision)
    await until(() => t.service.pool?.derivedWorkspaces().length === 0 || undefined)
    expect((await owner.ok('hub.workspaces.list')).workspaces as unknown[]).toEqual([]); expect(t.errors).toEqual([])
  })
  test('hub.machines.list: the owner sees every machine, others only machines holding a workspace they can read', async () => {
    const t = await machineFixture({ active: [row('/work/alpha')], legacy: true })
    await until(() => t.service.pool?.derivedWorkspaces().length === 1 || undefined)
    const [owner, alice, viewer, guest] = await Promise.all(['owner', 'alice', 'viewer', 'guest'].map(t.connect))
    const all = (await owner!.ok('hub.machines.list')).machines as Array<Record<string, unknown>>
    expect(all).toHaveLength(1); expect(all[0]).toMatchObject({ id: MACHINE, label: 'Mac', health: 'online', read_only: false, models_supported: true })
    expect((all[0]!.workspace_ids as string[]).sort()).toEqual(['w1', derived('/work/alpha')].sort())
    const mine = (await alice!.ok('hub.machines.list')).machines as Array<Record<string, unknown>>
    expect(mine).toHaveLength(1); expect(mine[0]!.workspace_ids).toEqual(['w1'])
    expect(((await viewer!.ok('hub.machines.list')).machines as Array<Record<string, unknown>>)[0]!.workspace_ids).toEqual(['w1'])
    expect((await guest!.ok('hub.machines.list')).machines).toEqual([])
  })
})

describe('XERXES model chosen at runtime', () => {
  test('unconfigured: thread opens, submit is refused with code unconfigured, settings are owner only', async () => {
    const t = await machineFixture({ legacy: true }), alice = await t.connect('alice'), owner = await t.connect('owner')
    expect(await alice.ok('supervisor.thread.open')).toMatchObject({ config_status: 'unconfigured' })
    expect(await alice.fails('supervisor.message.submit', { message_id: 'm1', text: 'hello', source: 'text' })).toBe('unconfigured')
    expect(await alice.ok('supervisor.config.get')).toMatchObject({ status: 'unconfigured', can_edit: false, message: "Choose XERXES's model in XERXES settings" })
    expect(await owner.ok('supervisor.config.get')).toMatchObject({ status: 'unconfigured', can_edit: true })
    expect(await alice.fails('supervisor.config.options', { machine_id: MACHINE })).toBe('forbidden')
    expect(await alice.fails('supervisor.config.set', { machine_id: MACHINE, profile: 'p1', model: 'm-a', effort: null })).toBe('forbidden')
    expect(t.identity.audits.some(r => r.action === 'supervisor.config.set' && r.decision === 'denied')).toBe(true)
    expect(new SupervisorModelStore(t.paths.databasePath).get()).toBeUndefined(); expect(t.daemon.callsTo('hub.model.complete')).toHaveLength(0)
  })
  test('options are proxied from the daemon; set validates, persists, audits, broadcasts and hot-swaps; calls go signed to the chosen machine', async () => {
    const t = await machineFixture({ legacy: true }), alice = await t.connect('alice'), owner = await t.connect('owner')
    const catalog = await owner.ok('supervisor.config.options', { machine_id: MACHINE })
    expect(catalog).toMatchObject({ machine_id: MACHINE, models: [], efforts: [], default_effort: null })
    expect(catalog.profiles).toEqual([{ name: 'p1', label: 'Profile one', provider: 'openai', default_model: 'm-a' }, { name: 'p2', label: 'Profile two', provider: 'anthropic', default_model: 'c-1' }])
    expect(await owner.ok('supervisor.config.options', { machine_id: MACHINE, profile: 'p1' })).toMatchObject({ profile: 'p1', model: 'm-a', default_effort: 'low', models: [{ id: 'm-a', label: 'Model A' }, { id: 'm-b' }], efforts: [{ effort: 'low', description: 'fast' }, { effort: 'high' }] })
    expect(await owner.fails('supervisor.config.options', { machine_id: 'nope' })).toBe('not_found'); expect(await owner.fails('supervisor.config.options', { machine_id: MACHINE, profile: 'ghost' })).toBe('not_found')
    const { hub_auth: catalogAuth, ...catalogParams } = t.daemon.callsTo('hub.models.catalog')[0]!.params, verifiedCatalog = verifyHubAuth(catalogAuth, { publicKey: t.signer.publicKeyPem, method: 'hub.models.catalog', params: catalogParams })
    expect(verifiedCatalog.ok).toBe(true); if (verifiedCatalog.ok) expect(verifiedCatalog.claims).toMatchObject({ principal_kind: 'agent', principal_id: 'xerxes-supervisor', requested_by: 'owner', scopes: ['supervisor.model'] })
    for (const [params, err] of [[{ machine_id: MACHINE, profile: 'p1', model: 'not-offered', effort: null }, 'invalid_request'], [{ machine_id: MACHINE, profile: 'p1', model: 'm-a', effort: 'extreme' }, 'invalid_request'], [{ machine_id: 'nope', profile: 'p1', model: 'm-a', effort: null }, 'not_found'], [{ machine_id: MACHINE, profile: 'p1', model: 'm-a', effort: 'low', extra: 1 }, 'invalid_request']] as const)
      expect(await owner.fails('supervisor.config.set', params)).toBe(err)
    expect(new SupervisorModelStore(t.paths.databasePath).get()).toBeUndefined()
    expect(await owner.ok('supervisor.config.set', { machine_id: MACHINE, profile: 'p1', model: 'm-a', effort: 'low' })).toEqual({ status: 'configured', config: { machine_id: MACHINE, machine_label: 'Mac', profile: 'p1', model: 'm-a', effort: 'low' }, can_edit: true })
    await alice.event('supervisor.config_changed', p => p.status === 'configured' && p.can_edit === false && JSON.stringify(p).includes('"model":"m-a"'))
    await owner.event('supervisor.config_changed', p => p.can_edit === true)
    const store = new SupervisorModelStore(t.paths.databasePath); expect(store.get()).toMatchObject({ machineId: MACHINE, profile: 'p1', model: 'm-a', effort: 'low', updatedBy: 'owner' }); store.close()
    expect(t.identity.audits.some(r => r.action === 'supervisor.config.set' && r.decision === 'allowed' && r.outcome === 'accepted')).toBe(true)
    expect(await alice.ok('supervisor.config.get')).toMatchObject({ status: 'configured', can_edit: false, config: { model: 'm-a', effort: 'low' } })
    expect(await alice.ok('supervisor.thread.open')).toMatchObject({ config_status: 'configured', model: 'm-a' })
    await alice.ok('supervisor.message.submit', { message_id: 'm1', text: 'what is running?', source: 'text' })
    await alice.event('supervisor.thread_event', p => JSON.stringify(p).includes('pong from the chosen model'))
    const first = t.daemon.callsTo('hub.model.complete')[0]!
    expect(first.params).toMatchObject({ profile: 'p1', model: 'm-a', effort: 'low' }); expect(typeof first.params.system).toBe('string'); expect(Array.isArray(first.params.messages)).toBe(true); expect((first.params.tools as unknown[]).length).toBeGreaterThan(0); expect(typeof first.params.max_tokens).toBe('number')
    const { hub_auth: auth, ...completeParams } = first.params, verified = verifyHubAuth(auth, { publicKey: t.signer.publicKeyPem, method: 'hub.model.complete', params: completeParams })
    expect(verified.ok).toBe(true); if (verified.ok) expect(verified.claims).toMatchObject({ hub_id: t.signer.hubId, principal_kind: 'agent', principal_id: 'xerxes-supervisor', scopes: ['supervisor.model'], method: 'hub.model.complete' })
    t.daemon.state.text = 'second answer'; expect(await owner.ok('supervisor.config.set', { machine_id: MACHINE, profile: 'p1', model: 'm-b', effort: null })).toMatchObject({ status: 'configured', config: { model: 'm-b', effort: null } })
    await alice.ok('supervisor.message.submit', { message_id: 'm2', text: 'and now?', source: 'text' }); await alice.event('supervisor.thread_event', p => JSON.stringify(p).includes('second answer'))
    const second = t.daemon.callsTo('hub.model.complete')[1]!; expect(second.params.model).toBe('m-b'); expect(second.params).not.toHaveProperty('effort'); expect(t.errors).toEqual([])
  })
  test('the XERXES_HUB_SUPERVISOR_* model is only a fallback while nothing is stored', async () => {
    const t = await machineFixture({ legacy: true, supervisor: { kind: 'configured', model: { id: 'env-model', reportsCost: false, complete: async () => ({ text: 'from the env model', toolCalls: [] }) } } }), owner = await t.connect('owner')
    expect(await owner.ok('supervisor.config.get')).toMatchObject({ status: 'configured', can_edit: true }); expect(await owner.ok('supervisor.thread.open')).toMatchObject({ model: 'env-model', config_status: 'configured' })
    await owner.ok('supervisor.message.submit', { message_id: 'm1', text: 'hi', source: 'text' }); await owner.event('supervisor.thread_event', p => JSON.stringify(p).includes('from the env model'))
    expect(t.daemon.callsTo('hub.model.complete')).toHaveLength(0)
  })
  test('a machine that cannot run model calls is reported and refused', async () => {
    const t = await machineFixture({ legacy: true, models: false }), owner = await t.connect('owner')
    expect(((await owner.ok('hub.machines.list')).machines as Array<Record<string, unknown>>)[0]).toMatchObject({ models_supported: false })
    expect(await owner.fails('supervisor.config.options', { machine_id: MACHINE })).toBe('unsupported'); expect(await owner.fails('supervisor.config.set', { machine_id: MACHINE, profile: 'p1', model: 'm-a', effort: null })).toBe('unsupported')
    expect(t.daemon.callsTo('hub.models.catalog')).toHaveLength(0)
  })
})
