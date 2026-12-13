// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { mkdtemp, realpath, rm } from 'node:fs/promises'
import { connect, createServer, type Socket } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { expect, it, vi } from 'vitest'

import { ProfileStore } from '../../bridge/profiles.js'
import { JobStore } from '../../cron/jobs.js'
import { RemoteProviderBindings } from '../../daemon/remoteProviderBindings.js'
import { InMemoryDaemonRuntime } from '../../daemon/runtime.js'
import { DaemonServer } from '../../daemon/server.js'
import { AgentTurnRunner } from '../../daemon/turnRunner.js'
import { GatewayClient } from '../gatewayClient.js'
import { prepareRemoteTask, shareableLocalProfiles, type RemoteTaskDecision, type RemoteTaskReview } from '../lib/remoteTaskSetup.js'

const storage = (dir: string) => ({ cronLeasePath: join(dir, 'cron.lease'), cronStoreFactory: () => new JobStore(join(dir, 'jobs.json')), cronArchiveDirectory: join(dir, 'cron-archive'), legacyScheduleDirectory: join(dir, 'scheduler') })
const approve: RemoteTaskDecision = { kind: 'local', profile: 'local', durationMinutes: 15, maxRequests: 50, maxOutputTokens: 4096, maxConcurrent: 1, consentProviderControlledOutput: false }
type Prepared = Awaited<ReturnType<typeof prepareRemoteTask>>

async function withFixture(run: (f: Awaited<ReturnType<typeof fixture>>, track: (p: Prepared) => Prepared) => Promise<void>) {
  const f = await fixture(), tracked: Prepared[] = []
  try { await run(f, p => (tracked.push(p), p)) } finally { for (const p of tracked.reverse()) await p.close(); await f.close() }
}

async function fixture() {
  const dir = await realpath(await mkdtemp(join(tmpdir(), 'xr-task-setup-')))
  let localCalls = 0, remoteCalls = 0
  const profiles = new ProfileStore(join(dir, 'local-profiles.json')), remoteProfiles = new ProfileStore(join(dir, 'remote-profiles.json'))
  profiles.save({ name: 'local', provider: 'openai', baseUrl: 'https://provider.invalid/v1', model: 'gpt-4o', apiKey: 'synthetic-private-key' })
  remoteProfiles.save({ name: 'remote', provider: 'openai', baseUrl: 'https://provider.invalid/v1', model: 'gpt-4o', apiKey: 'synthetic-remote-key' })
  const localRuntime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: dir, sessionDirectory: join(dir, 'local-sessions') })
  const localServer = new DaemonServer({ ...storage(join(dir, 'local')), runtime: localRuntime, projectDirectory: dir, socketPath: join(dir, 'local.sock'), profileStore: profiles, relayClientFactory: () => ({ async *stream() { localCalls++; yield { content: 'LOCAL REPLY' } } }) })
  const bindings = new RemoteProviderBindings()
  const runtime = new InMemoryDaemonRuntime(new AgentTurnRunner({ model: 'gpt-4o', tools: [], remoteProviderBindings: bindings, llm: { async *stream() { remoteCalls++; yield { content: 'REMOTE REPLY' } } } }), { model: 'gpt-4o', currentProjectDirectory: dir, sessionDirectory: join(dir, 'remote-sessions') })
  const server = new DaemonServer({ ...storage(join(dir, 'remote')), runtime, projectDirectory: dir, socketPath: join(dir, 'remote.sock'), remoteProviderBindings: bindings, profileStore: remoteProfiles })
  await localServer.start(); await server.start()
  const local = new GatewayClient({ externalSocketPath: join(dir, 'local.sock'), projectDir: dir })
  let renderer = new GatewayClient({ externalSocketPath: join(dir, 'remote.sock'), projectDir: dir })
  await local.start(); await renderer.start()
  const rpc = vi.fn((m: string, p: Record<string, unknown>) => local.request(m, p)), controller = new AbortController()
  return {
    dir, server, local, renderer, rpc, runtime, controller, profiles, remoteProfiles, bindings,
    get localCalls() { return localCalls }, get remoteCalls() { return remoteCalls },
    sessionFor: (id: string) => runtime.listSessions().find(s => s.id === id)!,
    rpcCount: (m: string) => rpc.mock.calls.filter(([method]) => method === m).length,
    async attach(prepared: Prepared) {
      renderer.close()
      renderer = new GatewayClient({ externalSocketPath: join(dir, 'remote.sock'), projectDir: dir, preparedSession: { id: prepared.sessionId, key: prepared.sessionKey! } })
      await renderer.start(); await renderer.request('session.resume', { session_id: prepared.sessionId }); return renderer
    },
    remote: { machine: { alias: 'test', target: 'fixture-host', workspacePath: dir }, projectDir: dir, socketPath: join(dir, 'remote.sock'), signal: controller.signal },
    async close() { controller.abort(); renderer.close(); local.close(); await server.stop(); await localServer.stop(); await runtime.shutdown(); await localRuntime.shutdown(); bindings.close(); await rm(dir, { recursive: true, force: true }) }
  }
}

it('one review shares two local providers, discovers them, switches models and revokes both', () => withFixture(async (f, track) => {
  f.profiles.save({ name: 'second', provider: 'openai', baseUrl: 'https://provider.invalid/v1', model: 'gpt-4.1', apiKey: 'synthetic-second-key', setActive: false })
  const review = vi.fn(async (v: RemoteTaskReview) => { expect(v.localBundleSupported).toBe(true); return { ...approve, profiles: ['local', 'second'] } })
  const prepared = track(await prepareRemoteTask(f.remote, f.rpc, review)); expect(review).toHaveBeenCalledOnce()
  const renderer = await f.attach(prepared), session = f.sessionFor(prepared.sessionId)
  expect(await renderer.request('model.options')).toMatchObject({ providers: [{ name: 'local' }, { name: 'second' }] })
  expect(await renderer.request('model.models', { profile_name: 'second' })).toMatchObject({ models: ['gpt-4.1'], source: 'approved_local_setup' })
  expect(await renderer.request('model.models', { profile_name: 'second' })).not.toHaveProperty('warning')
  expect(((await f.server.modelInventoryToolRequest(session.id, { provider_profile: '', limit: 20 })) as { entries: { provider_profile: string }[] }).entries.map(e => e.provider_profile)).toEqual(['local', 'second'])
  expect(((await f.server.modelInventoryToolRequest(session.id, { provider_profile: 'second' })) as { entries: { model: string }[] }).entries.map(e => e.model)).toEqual(['gpt-4.1'])
  for await (const d of f.bindings.sourceClient(session, 'gpt-4.1', 'second')!.llm.stream({ model: 'gpt-4.1', messages: [{ role: 'user', content: 'delegated' }] })) expect(d.content).toBe('LOCAL REPLY')
  expect(await renderer.request('set_model', { model: 'gpt-4.1', provider_profile: 'second' })).toMatchObject({ ok: true })
  expect(session.model).toBe('gpt-4.1'); expect(session.metadata.local_provider_profile).toBe('second')
  f.remoteProfiles.save({ name: 'second', provider: 'openai', baseUrl: 'https://provider.invalid/v1', model: 'gpt-4o', apiKey: 'synthetic-remote-key', setActive: false })
  expect(await renderer.request('set_model', { model: 'gpt-4o', provider_profile: 'second' })).toMatchObject({ ok: false, error: expect.stringContaining('not included in the approved local setup') })
  expect(session.model).toBe('gpt-4.1'); expect(session.metadata.local_provider_profile).toBe('second')
  await f.runtime.submitTurn(session.sessionKey, 'Use the second approved provider.', () => {})
  expect(session.messages.at(-1)?.content).toBe('LOCAL REPLY'); expect(f.remoteCalls).toBe(0)
  expect(JSON.stringify(session)).not.toContain('synthetic-second-key'); expect(f.rpcCount('provider.relay.authorize')).toBe(2)
  await prepared.close(); expect(f.rpcCount('provider.relay.revoke')).toBe(2); expect(() => f.bindings.client(session, 'gpt-4.1')).toThrow('unavailable')
}))

it.each([false, true])('partial bundle %s revokes already prepared providers', abort => withFixture(async f => {
  f.profiles.save({ name: 'second', provider: 'openai', baseUrl: 'https://provider.invalid/v1', model: 'gpt-4.1', apiKey: 'synthetic-second-key', setActive: false })
  let grants = 0
  const rpc = async (m: string, p: Record<string, unknown>) => m === 'provider.relay.authorize' && ++grants === 2 ? (abort && f.controller.abort(), { ok: false, error: 'synthetic-private-error' }) : f.rpc(m, p)
  await expect(prepareRemoteTask(f.remote, rpc, async () => ({ ...approve, profiles: ['local', 'second'] }))).rejects.toThrow('Remote task setup failed')
  expect(f.rpcCount('provider.relay.revoke')).toBe(1); expect(f.localCalls).toBe(0)
}))

it.each([{ kind: 'remote' } as const, approve])('reopens an untouched $kind task on a new preparation connection without saving a phantom conversation', decision => withFixture(async (f, track) => {
  const first = track(await prepareRemoteTask(f.remote, f.rpc, async () => decision))
  const renderer = await f.attach(first), session = f.sessionFor(first.sessionId)
  expect(session.messages).toHaveLength(0); renderer.close(); await first.close()
  const reviewed: RemoteTaskReview[] = []
  const second = track(await prepareRemoteTask({ ...f.remote, resumeSessionId: first.sessionId }, f.rpc, async v => { reviewed.push(v); return decision }))
  expect(second.sessionId).toBe(first.sessionId); expect(second.sessionKey).toBe(first.sessionKey)
  expect(f.runtime.listSessions().filter(s => s.id === first.sessionId)).toEqual([session])
  expect(reviewed[0]?.localRequirement.includes('Local provider')).toBe(decision.kind === 'local')
  expect(await Bun.file(join(f.dir, 'remote-sessions', session.id + '.json')).exists()).toBe(false)
  const restarted = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: f.dir, sessionDirectory: join(f.dir, 'remote-sessions') })
  try { await expect(restarted.openSession(session.id, 'default', { resume: true, cwd: f.dir })).rejects.toThrow('missing') } finally { await restarted.shutdown() }
  expect(f.localCalls).toBe(0); expect(f.remoteCalls).toBe(0)
}))

it('prepares and reviews before authorizing, then serves the exact remote task without copying credentials', () => withFixture(async (f, track) => {
  let reviewed: RemoteTaskReview | undefined, before: string[] = []
  const prepared = track(await prepareRemoteTask(f.remote, f.rpc, async v => { reviewed = v; before = f.rpc.mock.calls.map(c => c[0]); return approve }))
  expect(before).toEqual(['provider.relay.inventory']); expect(reviewed?.localBindingSupported).toBe(true); expect(reviewed?.workspace).toBe(f.dir)
  expect(reviewed?.profiles.find(p => p.name === 'local')).toMatchObject({ name: 'local', model: 'gpt-4o' })
  expect(JSON.stringify(reviewed)).not.toContain('synthetic-private-key')
  const renderer = await f.attach(prepared), session = f.sessionFor(prepared.sessionId)
  expect(f.runtime.listSessions().filter(s => s.id === prepared.sessionId)).toHaveLength(1)
  await renderer.request('turn.submit', { text: 'Run the approved task.' })
  await vi.waitFor(() => expect(session.messages.at(-1)?.content).toBe('LOCAL REPLY'))
  await vi.waitFor(() => expect(f.localCalls).toBe(2)); expect(f.remoteCalls).toBe(0)
  expect(session.messages.at(-1)?.content).toBe('LOCAL REPLY'); expect(JSON.stringify(session)).not.toContain('synthetic-private-key')
  await prepared.close(); await f.runtime.submitTurn(session.sessionKey, 'Try after revocation.', () => {})
  expect(f.localCalls).toBe(2); expect(f.remoteCalls).toBe(0); expect(session.messages.at(-1)?.turn_outcome).toMatchObject({ reason: 'turn_failed' })
}))

it('keeping remote setup grants no local authority and preserves remote execution', () => withFixture(async (f, track) => {
  const prepared = track(await prepareRemoteTask(f.remote, f.rpc, async () => ({ kind: 'remote' })))
  await f.attach(prepared); await f.runtime.submitTurn(f.sessionFor(prepared.sessionId).sessionKey, 'Use remote credentials.', () => {})
  expect(f.localCalls).toBe(0); expect(f.remoteCalls).toBe(1); expect(f.rpcCount('provider.relay.authorize')).toBe(0)
}))

it('abort while reviewing prevents late approval from granting access', () => withFixture(async f => {
  await expect(prepareRemoteTask(f.remote, f.rpc, async () => { f.controller.abort(); return approve })).rejects.toThrow('Remote task setup failed')
  expect(f.rpcCount('provider.relay.authorize')).toBe(0); expect(f.localCalls).toBe(0)
}))

it('remote disconnect revokes the local grant and never falls back', () => withFixture(async (f, track) => {
  track(await prepareRemoteTask(f.remote, f.rpc, async () => approve)); await f.server.stop()
  await vi.waitFor(() => expect(f.rpcCount('provider.relay.revoke')).toBeGreaterThan(0))
  expect(f.localCalls).toBe(0); expect(f.remoteCalls).toBe(0)
}))

it('a malformed inventory is rejected without echoing arbitrary data', () => {
  expect(() => shareableLocalProfiles({ ok: true, profiles: [{ name: 'bad\nsecret', model: 'm' }] })).toThrow('Remote task setup failed')
})

it('reopens saved tasks with the daemon-confirmed key and requires fresh approval after closure', () => withFixture(async (f, track) => {
  const first = track(await prepareRemoteTask(f.remote, f.rpc, async () => approve))
  await f.runtime.submitTurn(f.sessionFor(first.sessionId).sessionKey, 'Persist the first local task.', () => {}); await first.close()
  const before = f.localCalls; let inspected: RemoteTaskReview | undefined
  const second = track(await prepareRemoteTask({ ...f.remote, resumeSessionId: first.sessionId }, f.rpc, async v => { inspected = v; return approve }))
  expect(inspected?.sessionId).toBe(first.sessionId); expect(inspected?.localRequirement).toContain('local'); expect(f.localCalls).toBe(before)
  const renderer = await f.attach(second)
  const status = await renderer.request<{ session: { id: string; key: string } }>('session.status', { structured: true, history_limit: 0 })
  expect(status.session.id).toBe(first.sessionId); expect(status.session.key).toBe(second.sessionKey)
  await renderer.request('turn.submit', { text: 'Continue the same saved task.' })
  await vi.waitFor(() => expect(f.localCalls).toBeGreaterThan(before)); expect(f.remoteCalls).toBe(0)
}))

it('preflight omits history on the actual wire while ordinary child resume still restores it', () => withFixture(async (f, track) => {
  const sockets = new Set<Socket>(); let wire = ''
  const proxy = createServer(c => {
    const up = connect(f.remote.socketPath); sockets.add(c); sockets.add(up); up.on('data', d => { wire += d.toString() })
    c.on('error', () => up.destroy()); up.on('error', () => c.destroy())
    c.on('close', () => { up.destroy(); sockets.delete(c) }); up.on('close', () => sockets.delete(up)); c.pipe(up).pipe(c)
  })
  try {
    const seed = await f.runtime.openSession('history-seed', 'default', { cwd: f.dir }), marker = 'history-only-sentinel:' + 'x'.repeat(4096)
    seed.messages.push({ role: 'user', content: 'Existing conversation' })
    for (let i = 0; i < 100; i++) seed.messages.push({ role: 'assistant', content: marker })
    seed.metadata.local_provider_binding = { profile: 'p'.repeat(512) }; await f.runtime.flushSessions()
    const socketPath = join(f.dir, 'proxy.sock'); await new Promise<void>(r => proxy.listen(socketPath, r))
    let inspected: RemoteTaskReview | undefined
    const prepared = track(await prepareRemoteTask({ ...f.remote, socketPath, resumeSessionId: seed.id }, f.rpc, async v => { inspected = v; return { kind: 'remote' } }))
    expect(inspected?.localRequirement).toContain('p'.repeat(512))
    expect(wire).not.toContain('history-only-sentinel'); expect(wire).not.toContain('replay_assistant')
    const withoutCatalog = wire.split('\n').filter(Boolean).map(l => JSON.stringify(JSON.parse(l), (k, v) => k === 'skill_descriptions' || k === 'skills' ? undefined : v)).join('\n')
    expect(Buffer.byteLength(withoutCatalog)).toBeLessThan(64 * 1024); expect(f.rpcCount('provider.relay.authorize')).toBe(0)
    const resumed = await (await f.attach(prepared)).request<{ messages: { text?: string }[]; message_count: number }>('session.resume', { session_id: seed.id })
    expect(resumed.message_count).toBe(101); expect(resumed.messages.filter(m => m.text === marker)).toHaveLength(100)
  } finally { for (const s of sockets) s.destroy(); await new Promise<void>(r => proxy.close(() => r())) }
}))
