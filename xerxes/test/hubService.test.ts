// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { generateKeyPairSync } from 'node:crypto'
import { chmod, stat } from 'node:fs/promises'
import { join } from 'node:path'

import { runHubCli } from '../src/hub/cli.js'
import { HubEventStore } from '../src/hub/eventStore.js'
import { getHubStatus, runHub, stopHub } from '../src/hub/lifecycle.js'
import { ensureHubDirectories, hubPaths, type HubPaths } from '../src/hub/paths.js'
import { HubOperatorError } from '../src/hub/ports.js'
import { createHubService, type HubService } from '../src/hub/service.js'
import { HUB_KEY_FILENAME, HubSignerError, createHubSigner, loadOrCreateHubSigner } from '../src/hub/signer.js'
import { WorkspaceRegistry } from '../src/hub/workspaceRegistry.js'
import { verifyHubAuth, type HubAuthClaims } from '../src/security/hubAuthEnvelope.js'
import { FakeIdentity, TestClient, disposeAll, registerCleanup, standardUsers, tempDir, testSigner, until } from './hubHarness.js'

afterEach(disposeAll)

type Frame = { id: number; method: string; params: Record<string, unknown> }
async function fakeDaemon(dir: string, projectDir: string) {
  const socketPath = join(dir, 'd.sock'), requests: Frame[] = [], sockets = new Set<Bun.Socket<{ buffer: string }>>()
  const respond = (f: Frame): Record<string, unknown> => ({
    initialize: { ok: true, daemon_protocol: 35, session: { id: 'metadata', key: f.params.session_key }, connection_lease_supported: true },
    'connection.lease': { ok: true, token: 'lease' },
    'runtime.status': { ok: true, daemon_protocol: 35, runtime_id: 'rt', instance_id: 'i1', event_stream_supported: true, principal_auth_v1_supported: true },
    'session.active_list': { ok: true, sessions: [{ id: 's1', key: 'k1', cwd: projectDir, title: 'Task', status: 'idle', model: 'm' }] },
    'events.subscribe': { ok: true, subscription_id: 'sub', stream_id: 'stream', watermark: 'c0', oldest_cursor: 'c0', reset_required: false },
    'events.read': { ok: true, events: [], through_cursor: f.params.after_cursor ?? 'c0' },
  }[f.method] ?? { ok: true })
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
  return { socketPath, requests, push: (type: string, payload: Record<string, unknown>) => { for (const s of sockets) s.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type, payload } })}\n`) } }
}

async function serviceFixture(options: { identity?: boolean; lifecycle?: Parameters<typeof createHubService>[0]['lifecycle']; registryPollMs?: number } = {}) {
  const home = await tempDir('xh-svc-'), paths = hubPaths({ XERXES_HOME: home }), projectDir = join(home, 'project'); await ensureHubDirectories(paths)
  const daemon = await fakeDaemon(home, projectDir), registry = new WorkspaceRegistry(paths.workspacesPath, { generateId: () => 'w1' })
  await registry.add({ label: 'One', projectDir, endpoint: { kind: 'local', socketPath: daemon.socketPath }, connection: { autoConnect: true }, consent: { bootstrap: false, update: false } }, 0)
  const identity = standardUsers(new FakeIdentity()), signer = testSigner(), errors: string[] = []
  const service = createHubService({
    paths, signer, registry, exposure: { port: 0 }, ...(options.identity === false ? {} : { identity }),
    ...(options.lifecycle === undefined ? {} : { lifecycle: options.lifecycle }), ...(options.registryPollMs === undefined ? {} : { registryPollMs: options.registryPollMs }),
    pool: { clientOptions: { retryBaseMs: 10, retryMaxMs: 25, random: () => 0.5, requestTimeoutMs: 2000 }, pollIntervalMs: 5000 }, onError: (_e, ctx) => { errors.push(ctx) },
  })
  registerCleanup(() => service.stop()); const info = await service.start()
  return { home, paths, projectDir, daemon, identity, signer, service, info, errors, url: (p: string) => `http://127.0.0.1:${info.port}${p}` }
}

describe('Hub service', () => {
  test('composes registry, pool, store and server; reports real workspace health and journals status changes', async () => {
    const t = await serviceFixture()
    expect(t.info.hostname).toBe('127.0.0.1'); expect(t.service.status()).toMatchObject({ state: 'running', identity: 'configured', fail_closed: false, listening: true })
    await t.service.workspacesSettled; await until(() => t.service.workspaceHealth()[0]?.health === 'online' || undefined)
    expect(t.service.workspaceHealth()).toEqual([{ id: 'w1', health: 'online' }]); expect(t.service.status().workspaces).toEqual([{ id: 'w1', health: 'online', degraded: false }])
    expect(await (await fetch(t.url('/healthz'))).json()).toMatchObject({ status: 'ok', ready: true, workspaces: { total: 1, online: 1, degraded: 0 } })
    expect(t.service.store!.read(0, { workspaceIds: ['w1'] }).events.some(e => e.type === 'hub.workspace_status' && e.payload.health === 'online')).toBe(true)
    expect(t.daemon.requests.every(r => r.method !== 'shutdown')).toBe(true); expect(t.errors).toEqual([])
  })
  test('applies registry changes live: an added workspace connects and a removed one leaves without a restart', async () => {
    const t = await serviceFixture({ registryPollMs: 30 }); await t.service.workspacesSettled; await until(() => t.service.workspaceHealth()[0]?.health === 'online' || undefined)
    const registry = new WorkspaceRegistry(t.paths.workspacesPath)
    const snapshot = await registry.add({ label: 'Two', projectDir: join(t.home, 'two'), endpoint: { kind: 'local', socketPath: t.daemon.socketPath }, connection: { autoConnect: true }, consent: { bootstrap: false, update: false } }, (await registry.load()).revision)
    const second = snapshot.workspaces.at(-1)!.id
    await until(() => t.service.workspaceHealth().find(r => r.id === second)?.health === 'online' || undefined)
    await registry.remove('w1', snapshot.revision); await until(() => (t.service.workspaceHealth().length === 1 && t.service.workspaceHealth()[0]!.id === second) || undefined)
    expect(t.service.pool?.health('w1')).toBeUndefined(); expect(t.daemon.requests.some(r => r.method === 'shutdown')).toBe(false); expect(t.errors).toEqual([])
  })
  test('links saved SSH machines by itself, and revives one it had given up on as soon as it answers', async () => {
    const home = await tempDir('xh-svc-link-'), paths = hubPaths({ XERXES_HOME: home }); await ensureHubDirectories(paths)
    const daemon = await fakeDaemon(home, join(home, 'project')), registry = new WorkspaceRegistry(paths.workspacesPath), passes: string[][] = [], errors: unknown[] = []
    let reachable = false
    const service = createHubService({
      paths, signer: testSigner(), registry, identity: standardUsers(new FakeIdentity()), exposure: { port: 0 }, registryPollMs: 0, linkMachinesMs: 30,
      linkMachines: async online => {
        passes.push([...online])
        return [(await registry.upsertSshMachine({ label: 'box', sshAlias: 'box', remoteSocketPath: '/srv/alice/daemon.sock' })).id]
      },
      pool: { clientOptions: { retryBaseMs: 10, retryMaxMs: 25, random: () => 0.5 }, openTunnel: async () => { if (!reachable) throw new HubOperatorError('The remote daemon socket is missing'); return { socketPath: daemon.socketPath, close() {} } } },
      onError: e => { errors.push(e) },
    })
    registerCleanup(() => service.stop()); await service.start()
    await until(() => passes.length >= 2 || undefined)
    const id = (await registry.load()).workspaces[0]!.id, health = () => service.pool?.health(id)?.state
    await until(() => health() === 'needs_operator' || undefined)
    reachable = true; await until(() => health() === 'online' || undefined)
    await until(() => passes.at(-1)?.includes('box') || undefined); expect(errors).toEqual([])
    await service.stop(); const stopped = passes.length; await Bun.sleep(80); expect(passes).toHaveLength(stopped)
  })
  test('streams daemon events through the durable store to an authorized phone, and runs a signed command end to end', async () => {
    const t = await serviceFixture(); await t.service.workspacesSettled; await until(() => t.service.pool?.health('w1')?.state === 'online' || undefined)
    const alice = await TestClient.connect(t.info.port, 'alice'); expect(alice).toBeDefined()
    expect((await alice!.ok('hub.workspaces.list')).workspaces).toMatchObject([{ id: 'w1', label: 'One', health: 'online' }])
    await alice!.ok('hub.events.subscribe', { workspace_ids: ['w1'] })
    t.daemon.push('event_batch', { subscription_id: 'sub', through_cursor: 'c1', events: [{ event_id: 'e1', sequence: 1, cursor: 'c1', runtime_id: 'rt', instance_id: 'i1', project_dir: t.projectDir, session_id: 's1', type: 'turn_begin', payload: {}, occurred_at: new Date().toISOString() }] })
    await alice!.event('hub.event_batch', p => (p.events as Array<Record<string, unknown>>).some(e => e.type === 'turn_begin'))
    const cmd = { workspace_id: 'w1', session_id: 's1', command_id: 'c1', action: 'turn.submit', args: { text: 'hi' } }, result = await alice!.ok('hub.command', cmd)
    expect(result).toMatchObject({ ok: true, state: 'accepted' })
    const sent = t.daemon.requests.find(r => r.method === 'turn.submit' && r.params.hub_auth !== undefined)!; expect(sent.params.session_key).toBe('k1')
    const { hub_auth: envelope, ...params } = sent.params, verified = verifyHubAuth(envelope, { publicKey: t.signer.publicKeyPem, method: 'turn.submit', params })
    expect(verified.ok).toBe(true); if (verified.ok) expect(verified.claims).toMatchObject({ principal_id: 'alice', workspace_id: 'w1', hub_id: t.signer.hubId })
    expect(await alice!.ok('hub.command', cmd)).toEqual(result); expect(t.daemon.requests.filter(r => r.method === 'turn.submit')).toHaveLength(1)
  })
  test('without an identity port the service serves only /healthz and says so', async () => {
    const t = await serviceFixture({ identity: false })
    expect(t.service.status()).toMatchObject({ identity: 'missing', fail_closed: true, message: expect.stringContaining('/healthz') })
    expect(await (await fetch(t.url('/healthz'))).json()).toMatchObject({ status: 'identity_unavailable', ready: false, identity: 'missing' })
    for (const p of ['/', '/api/identity/ping', '/api/hub/v1/ws']) expect((await fetch(t.url(p))).status).toBe(503)
    expect(await TestClient.connect(t.info.port, 'alice')).toBeUndefined()
  })
  test('stop closes the server and sockets, releases the store, and never shuts a daemon down; it is idempotent', async () => {
    const t = await serviceFixture(); await t.service.workspacesSettled
    const alice = await TestClient.connect(t.info.port, 'alice'); await alice!.ok('hub.hello'); const before = t.daemon.requests.length
    await t.service.stop(); await t.service.stop(); expect(t.service.status().state).toBe('stopped'); expect(t.service.listening).toBe(false)
    await expect(fetch(t.url('/healthz'))).rejects.toThrow(); expect(await alice!.closed()).toBeNumber()
    expect(t.daemon.requests.slice(before).map(r => r.method)).not.toContain('shutdown')
    expect(t.daemon.requests.some(r => r.method === 'shutdown' || r.method === 'turn.cancel')).toBe(false)
    expect(() => new HubEventStore(t.paths.databasePath).close()).not.toThrow()
  })
  test('registers with runHub: reports HTTP readiness and live workspace health, and stops with the Hub', async () => {
    const home = await tempDir('xh-svc-run-'), paths = hubPaths({ XERXES_HOME: home }), projectDir = join(home, 'project')
    let service: HubService | undefined
    const handle = await runHub({ paths, installSignalHandlers: false, workspaceHealth: () => service?.workspaceHealth() ?? [] }); registerCleanup(() => handle.stop())
    const daemon = await fakeDaemon(home, projectDir), registry = new WorkspaceRegistry(paths.workspacesPath, { generateId: () => 'w1' })
    await registry.add({ label: 'One', projectDir, endpoint: { kind: 'local', socketPath: daemon.socketPath }, connection: { autoConnect: true }, consent: { bootstrap: false, update: false } }, 0)
    expect(handle.status().listeners.http).toBe(false)
    service = createHubService({ paths, signer: testSigner(), registry, identity: standardUsers(new FakeIdentity()), exposure: { port: 0 }, lifecycle: handle, pool: { clientOptions: { retryBaseMs: 10, retryMaxMs: 25, random: () => 0.5 } } })
    registerCleanup(() => service!.stop()); await service.start(); expect(handle.status().listeners.http).toBe(true)
    await service.workspacesSettled; await until(() => handle.status().workspaces.some(r => r.id === 'w1' && r.health === 'online') || undefined)
    await handle.stop(); await handle.closed; expect(service.status().state).toBe('stopped'); expect(daemon.requests.some(r => r.method === 'shutdown')).toBe(false)
  })
  test('a start failure cleans up and leaves nothing listening', async () => {
    const paths: HubPaths = hubPaths({ XERXES_HOME: join(await tempDir('xh-svc-bad-'), 'missing', 'deeper') })
    const service = createHubService({ paths, signer: testSigner(), exposure: { port: 0 }, onError: () => undefined })
    await expect(service.start()).rejects.toThrow(); expect(service.status().state).toBe('stopped'); await expect(service.start()).rejects.toThrow(/only be started once/)
  })
})

describe('hub run wiring', () => {
  test('xerxes hub run starts the service with identity configured and asks for an owner on a fresh home', async () => {
    const home = await tempDir('xh-cli-'), paths = hubPaths({ XERXES_HOME: home }), lines: string[] = [], errors: string[] = []
    const running = runHubCli(['run'], { paths, lifecycle: { paths, environment: { XERXES_HOME: home, XERXES_HUB_PORT: '0', XERXES_HUB_VOICE_MODELS: 'off' } }, stdout: l => lines.push(l), stderr: l => errors.push(l) })
    registerCleanup(async () => { await stopHub({ paths }).catch(() => undefined); await running.catch(() => undefined) })
    const listening = await until(() => lines.map(l => JSON.parse(l) as Record<string, unknown>).find(r => r.event === 'hub.listening'), 10_000)
    expect(typeof listening.port).toBe('number'); expect(listening.hostname).toBe('127.0.0.1'); expect(listening.identity).toBe('configured'); expect(listening.fail_closed).toBe(false)
    expect(((await (await fetch(`http://127.0.0.1:${String(listening.port)}/healthz`)).json()) as Record<string, unknown>).live).toBe(true)
    expect((await getHubStatus({ paths }))?.listeners.http).toBe(true); expect((await stat(join(paths.stateDir, HUB_KEY_FILENAME))).mode & 0o777).toBe(0o600)
    expect(await stopHub({ paths })).toEqual({ stopped: true }); expect(await running).toBe(0); expect(errors).toEqual([expect.stringContaining('xerxes hub owner init')])
  })
})

describe('Hub signer', () => {
  const claims = (hubId: string): HubAuthClaims => ({ hub_id: hubId, principal_id: 'alice', principal_kind: 'user', display_name: 'Alice', workspace_id: 'w1', method: 'turn.submit', params_hash: 'h', request_id: 'r', nonce: 'n', issued_at: Date.now(), expires_at: Date.now() + 60_000, scopes: ['session.submit'] })
  test('creates the key privately once, reloads the same identity, and refuses a group-readable key', async () => {
    const paths = hubPaths({ XERXES_HOME: await tempDir('xh-key-') }), first = await loadOrCreateHubSigner({ paths }), keyPath = join(paths.stateDir, HUB_KEY_FILENAME)
    expect((await stat(keyPath)).mode & 0o777).toBe(0o600); expect(first.publicKeyPem).toContain('PUBLIC KEY'); expect(JSON.stringify(first)).not.toContain('PRIVATE')
    const second = await loadOrCreateHubSigner({ paths }); expect(second.hubId).toBe(first.hubId); expect(second.fingerprint).toBe(first.fingerprint); expect(first.fingerprint).toMatch(/^[0-9a-f]{64}$/)
    expect(verifyHubAuth(first.sign(claims(first.hubId)), { publicKey: first.publicKeyPem, method: 'turn.submit', params: {} })).toMatchObject({ ok: false, reason: 'params_mismatch' })
    expect(() => first.sign(claims('hub-someone-else'))).toThrow(HubSignerError)
    await chmod(keyPath, 0o644); await expect(loadOrCreateHubSigner({ paths })).rejects.toThrow(HubSignerError)
  })
  test('rejects a non-Ed25519 or malformed key', () => {
    expect(() => createHubSigner('not a key')).toThrow(HubSignerError)
    expect(() => createHubSigner(generateKeyPairSync('rsa', { modulusLength: 2048 }).privateKey.export({ type: 'pkcs8', format: 'pem' }).toString())).toThrow(/Ed25519/)
  })
})
