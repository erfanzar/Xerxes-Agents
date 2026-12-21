// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdtemp, realpath, rm } from 'node:fs/promises'
import type { Socket } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { ProfileStore } from '../src/bridge/profiles.js'
import { JobStore } from '../src/cron/jobs.js'
import { RemoteProviderBindings } from '../src/daemon/remoteProviderBindings.js'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { DaemonRpc } from '../src/desktop/main/daemon.js'
import { DesktopProviderForwarding } from '../src/desktop/main/providerForwarding.js'
import type { CompletionRequest } from '../src/llms/client.js'
import { seedModelsDev } from './fixtures/modelsDev.js'

seedModelsDev()

const until = async (check: () => boolean) => { for (let i = 0; i < 300; i++) { if (check()) return; await Bun.sleep(10) } throw new Error('Timed out') }
const signIn = (profiles: ProfileStore) => profiles.save({ name: 'local-signin', provider: 'openai', model: 'gpt-4o', apiKey: '', baseUrl: 'https://fixture.invalid', setActive: false })

async function fixture(preferred?: () => Promise<string | undefined>, options: { revokeOnDrop?: boolean } = {}) {
  const dir = await realpath(await mkdtemp(join(tmpdir(), 'xpf-'))), bindings = new RemoteProviderBindings(2000)
  const profiles = new ProfileStore(join(dir, 'local-profiles.json')), seen: string[] = [], events: unknown[] = []
  let fallback = 0, hold = false, aborted = false
  const save = (key: string, baseUrl = 'https://fixture.invalid') => profiles.save({ name: 'local-api', provider: 'openai', model: 'gpt-4o', apiKey: key, baseUrl })
  save('fixture-old-key')
  const localRuntime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: dir, sessionDirectory: join(dir, 'local-sessions') })
  const localServer = new DaemonServer({
    cronLeasePath: join(dir, 'local-cron.lease'), cronStoreFactory: () => new JobStore(join(dir, 'local-jobs.json')),
    runtime: localRuntime, socketPath: join(dir, 'l.sock'), projectDirectory: dir, profileStore: profiles,
    relayClientFactory: (_m, profile) => ({
      async *stream(_req: CompletionRequest, signal?: AbortSignal) {
        seen.push(profile.api_key)
        if (hold) { await new Promise<void>(r => { if (signal?.aborted) r(); else signal?.addEventListener('abort', () => r(), { once: true }) }); aborted = true; return }
        yield { content: 'LOCAL_REPLY' }
      },
    }),
  })
  const runner = new AgentTurnRunner({ model: 'gpt-4o', tools: [], remoteProviderBindings: bindings, localProviderRetryPolicy: { delaysMs: [200, 200, 200], maxSuggestedDelayMs: 200 }, llm: { async *stream() { fallback++; yield { content: 'UNAPPROVED' } } } })
  const remoteRuntime = new InMemoryDaemonRuntime(runner, { currentProjectDirectory: dir, sessionDirectory: join(dir, 'remote-sessions'), model: 'gpt-4o' })
  const remoteServer = new DaemonServer({ cronLeasePath: join(dir, 'remote-cron.lease'), cronStoreFactory: () => new JobStore(join(dir, 'remote-jobs.json')), runtime: remoteRuntime, socketPath: join(dir, 'r.sock'), projectDirectory: dir, remoteProviderBindings: bindings, profileStore: new ProfileStore(join(dir, 'remote-profiles.json')) })
  await localServer.start(); await remoteServer.start()
  const local = new DaemonRpc({ socketPath: join(dir, 'l.sock'), projectDir: dir, deadlineMs: 3000 })
  let forwarding: DesktopProviderForwarding
  const remote = new DaemonRpc({ socketPath: join(dir, 'r.sock'), projectDir: dir, deadlineMs: 3000, providerRelay: (b, fr, sig) => forwarding.relay(b, fr, sig) })
  forwarding = new DesktopProviderForwarding((m, p) => local.call(m, p), (m, p) => remote.call(m, p), 'verified-host', dir, preferred)
  remote.onConnection(on => { if (!on && options.revokeOnDrop !== false) void forwarding.disconnect() })
  local.onConnection(on => { if (!on) void forwarding.disconnect() })
  remote.onEvent((type, payload) => events.push({ type, payload })); remote.on('protocol_error', v => events.push(v))
  const created = { session_id: ((await remote.call('initialize', {})).session as { id: string }).id }
  const authorize = async () => { const review = await forwarding.inspect(); await forwarding.authorize({ review: review.review, consent: true, profiles: ['local-api'], profile: 'local-api', minutes: 60 }); return review }
  const turn = async () => {
    const count = remoteRuntime.listSessions().find(s => s.id === created.session_id)!.messages.length
    expect(await remote.call('turn.submit', { text: 'Reply locally', submission_id: crypto.randomUUID() })).toMatchObject({ ok: true })
    await until(() => { const s = remoteRuntime.listSessions().find(x => x.id === created.session_id)!; return s.messages.length > count && !s.activeTurnId && s.status === 'idle' })
    for (let i = 0; i < 300; i++) { const st = await remote.call('session.status', { history_limit: 0 }); if (st.provider_binding_busy === false && (st.session as { status?: string } | undefined)?.status === 'idle') return; await Bun.sleep(10) }
    throw new Error('Turn did not settle')
  }
  return {
    dir, profiles, save, seen, events, local, remote, forwarding, remoteRuntime, created, authorize, turn,
    // The client socket can close before the daemon removes its relay binding.
    bindingLost: () => {
      const session = remoteRuntime.listSessions().find(s => s.id === created.session_id)
      return session !== undefined && bindings.lost(session)
    },
    hold: () => { hold = true }, release: () => { hold = false }, aborted: () => aborted, fallback: () => fallback,
    async close() { await forwarding.disconnect(); local.dispose(); remote.dispose(); await localServer.stop(); await remoteServer.stop(); await localRuntime.shutdown(); await remoteRuntime.shutdown(); bindings.close(); await rm(dir, { recursive: true, force: true }) },
  }
}

test('desktop forwards through real daemons, rotates keys per request, revokes and retains a fail-closed saved requirement', async () => {
  const f = await fixture()
  try {
    const review = await f.authorize()
    expect(review.source).toBe('remote')
    await f.turn(); f.save('fixture-new-key'); await f.turn()
    expect(f.seen).toContain('fixture-old-key'); expect(f.seen.at(-1)).toBe('fixture-new-key')
    expect((await f.forwarding.inspect()).source).toBe('local')
    expect((await f.remote.call('fetch_models', { for_model_selection: true })).models).toEqual(['gpt-4o'])
    await f.forwarding.revoke(review.sessionKey)
    expect((await f.forwarding.inspect()).source).toBe('local-unavailable')
    const count = f.seen.length
    await f.turn(); expect(f.seen.length).toBe(count); expect(f.fallback()).toBe(0)
    await f.remoteRuntime.flushSessions()
    const saved = await Bun.file(join(f.dir, 'remote-sessions', `${f.created.session_id}.json`)).text()
    expect(saved).toContain('local_provider_binding')
    for (const s of [JSON.stringify(f.events), saved, JSON.stringify(review)]) {
      for (const secret of ['fixture-old-key', 'fixture-new-key', 'provider.remote.request']) expect(s).not.toContain(secret)
    }
    await f.authorize(); await f.turn(); expect(f.seen.length).toBeGreaterThan(count)
  } finally { await f.close() }
}, 20000)

test('disconnect cancels pending local work; reconnect retains identity but needs fresh consent', async () => {
  const f = await fixture()
  try {
    await f.authorize(); f.hold(); await f.remote.call('turn.submit', { text: 'Wait' })
    await until(() => f.seen.length > 0)
    ;(f.remote as unknown as { socket: Socket }).socket.destroy()
    await until(f.aborted)
    await until(() => !f.remoteRuntime.listSessions().find(s => s.id === f.created.session_id)?.activeTurnId)
    await f.remote.call('initialize', { resume_session_id: f.created.session_id })
    const review = await f.forwarding.inspect()
    expect(review.source).toBe('local-unavailable'); expect(f.fallback()).toBe(0)
    expect(review.sessionKey).toBe(f.remoteRuntime.listSessions().find(s => s.id === f.created.session_id)!.sessionKey)
  } finally { await f.close() }
}, 15000)

test('review is bound to the session and refuses working tasks, stale selections and changed routes', async () => {
  const f = await fixture()
  try {
    const review = await f.forwarding.inspect()
    await f.remote.call('session.open', { session_key: 'another' })
    await expect(f.forwarding.authorize({ consent: true, review: review.review, profiles: ['local-api'], profile: 'local-api', minutes: 60 })).rejects.toThrow('conversation changed')
    expect(await f.remote.call('provider.remote.bind', { consent: true, session_key: review.sessionKey, source: 'test', profile: 'local-api', model: 'gpt-4o' })).toMatchObject({ ok: false })
    await f.remote.call('initialize', { resume_session_id: f.created.session_id })
    await f.authorize(); f.save('fixture-new-key', 'https://changed.invalid')
    await f.turn(); expect(f.seen).toHaveLength(0); expect(f.fallback()).toBe(0)
    f.save('fixture-new-key'); await f.authorize(); f.hold(); await f.remote.call('turn.submit', { text: 'Hold' })
    await until(() => f.seen.length > 0)
    const busy = await f.forwarding.inspect(); expect(busy.running).toBe(true)
    await expect(f.forwarding.authorize({ consent: true, review: busy.review, profiles: ['local-api'], profile: 'local-api', minutes: 60 })).rejects.toThrow('working')
  } finally { await f.close() }
}, 15000)

test('partial authorization failure and cancellation revoke every prepared grant without binding', async () => {
  for (const cancel of [false, true]) {
    const revoked: string[] = [], calls: string[] = [], prof = (name: string) => ({ name, model: 'gpt-4o', supported: true, credential_source: 'local saved profile', output_limit_mode: 'request-bound' })
    let count = 0, forwarding: DesktopProviderForwarding
    forwarding = new DesktopProviderForwarding(async (m, p) => {
      if (m === 'provider.relay.inventory') return { ok: true, profiles: [prof('one'), prof('two')] }
      if (m === 'provider.relay.revoke') { revoked.push(String(p.id)); return { ok: true } }
      if (m === 'provider.relay.authorize') { count++; if (count === 2) { if (cancel) await forwarding.disconnect(); else return { ok: false, error: 'private diagnostic' } } return { ok: true, grant: { id: String(count).repeat(32) } } }
      return { ok: false }
    }, async m => { calls.push(m); return { ok: true, provider_binding_session_guard_supported: true, session: { key: 'task', cwd: '/project', status: 'idle' } } }, 'host', '/project')
    try {
      const review = await forwarding.inspect()
      await expect(forwarding.authorize({ review: review.review, consent: true, profile: 'one', profiles: ['one', 'two'], minutes: 60 })).rejects.toThrow()
      expect(calls).not.toContain('provider.remote.bind'); expect(revoked).toContain('1'.repeat(32))
      if (cancel) expect(revoked).toContain('2'.repeat(32))
    } finally { await forwarding.disconnect() }
  }
})

test('consent and old runtime checks reject before creating grants', async () => {
  let grants = 0
  const local = async (m: string) => { if (m === 'provider.relay.authorize') grants++; return { ok: true, profiles: [{ name: 'subscription', model: 'gpt-4o', supported: true, output_limit_mode: 'provider-controlled' }] } }
  const forwarding = new DesktopProviderForwarding(local, async () => ({ ok: true, provider_binding_session_guard_supported: true, session: { key: 'task', cwd: '/project', status: 'idle' } }), 'host', '/project')
  try {
    const review = await forwarding.inspect(), input = { review: review.review, consent: true, profile: 'subscription', profiles: ['subscription'], minutes: 60 }
    await expect(forwarding.authorize({ ...input, consent: false })).rejects.toThrow('Review')
    await expect(forwarding.authorize(input)).rejects.toThrow('provider-controlled')
    await expect(forwarding.authorize({ ...input, providerControlledOutput: true, minutes: 999 })).rejects.toThrow('duration')
    expect(grants).toBe(0)
    await expect(new DesktopProviderForwarding(local, async () => ({ ok: true }), 'host', '/project').inspect()).rejects.toThrow('Update the SSH runtime')
  } finally { await forwarding.disconnect() }
})

test('expired access is reported unavailable and cannot fall back to remote credentials', async () => {
  const originalNow = Date.now; let offset = 0
  Date.now = () => originalNow() + offset
  const f = await fixture()
  try {
    await f.authorize()
    offset = (await f.forwarding.inspect()).expiresAt! - originalNow() + 1
    expect((await f.forwarding.inspect()).source).toBe('local-unavailable')
    await f.turn(); expect(f.seen).toHaveLength(0); expect(f.fallback()).toBe(0)
  } finally { Date.now = originalNow; await f.close() }
})

test("a new SSH conversation follows this computer's sign-in provider with no review, and renews after a reconnect", async () => {
  let active = 'local-signin'
  const f = await fixture(async () => active)
  try {
    signIn(f.profiles)
    let changes = 0; f.forwarding.onChange(() => { changes++ })
    expect(await f.forwarding.current()).toMatchObject({ bound: false })
    expect(await f.forwarding.follow()).toEqual({ status: 'bound' })
    expect(changes).toBeGreaterThan(0)
    const bound = await f.forwarding.inspect()
    expect(bound.source).toBe('local'); expect(bound.sharedProfiles).toEqual(['local-signin', 'local-api'])
    await f.turn(); expect(f.seen.at(-1)).toBe(''); expect(f.fallback()).toBe(0)
    const shown = await f.forwarding.current() as { bound: boolean; live: boolean; destination: string; profile: string; model: string; requests: number; lastAt?: number }
    expect(shown).toMatchObject({ bound: true, live: true, destination: 'verified-host', profile: 'local-signin', model: 'gpt-4o' })
    expect(shown.requests).toBeGreaterThanOrEqual(1); expect(typeof shown.lastAt).toBe('number')
    expect(await f.forwarding.follow()).toEqual({ status: 'skipped', reason: 'already following' })
    await f.forwarding.disconnect()
    expect((await f.forwarding.inspect()).source).toBe('local-unavailable')
    const ended = await f.forwarding.current() as { bound: boolean; live: boolean; requests: number; inFlight: number }
    expect(ended).toMatchObject({ bound: true, live: false, inFlight: 0 }); expect(ended.requests).toBeGreaterThanOrEqual(1)
    const renewed = await f.forwarding.follow()
    if (renewed.status !== 'bound') expect(renewed).toMatchObject({ status: 'failed', reason: 'The conversation changed or is working. Review setup when it is idle.' })
    await until(() => f.forwarding.activityFor(bound.sessionKey).live)
    expect((await f.forwarding.inspect()).source).toBe('local')
    await f.turn(); expect(f.fallback()).toBe(0)
    active = 'local-api'
    expect((await f.forwarding.follow()).status).toBe('skipped')
  } finally { await f.close() }
}, 20000)

test('automatic renewal waits out a busy session operation without another follow call', async () => {
  let busy = false, bound = false, grants = 0, binds = 0
  const profile = { name: 'signin', model: 'gpt-4o', supported: true, credential_source: 'local provider authentication or environment', output_limit_mode: 'request-bound' }
  const forwarding = new DesktopProviderForwarding(
    async m => m === 'provider.relay.inventory' ? { ok: true, profiles: [profile] } : m === 'provider.relay.authorize' ? { ok: true, grant: { id: String(++grants).repeat(32) } } : { ok: true },
    async (m, p) => m === 'provider.remote.bind' ? (expect(busy).toBe(false), binds++, bound = true, { ok: true, binding: { workspace: '/project', profile: p.profile, model: p.model, binding: String(binds).repeat(32) } }) : { ok: true, provider_binding_session_guard_supported: true, provider_binding_busy: busy, provider_binding_lost: false, session: { key: 'task', cwd: '/project', status: 'idle', turn_count: 0, ...(bound ? { local_provider_label: 'Local provider: signin' } : {}) } },
    'host', '/project', async () => 'signin',
  )
  try {
    expect(await forwarding.follow()).toEqual({ status: 'bound' })
    await forwarding.disconnect(); busy = true
    expect(await forwarding.follow()).toEqual({ status: 'failed', reason: 'The conversation changed or is working. Review setup when it is idle.' })
    expect(forwarding.activityFor('task').live).toBe(false); expect(grants).toBe(1); expect(binds).toBe(1)
    busy = false
    await until(() => forwarding.activityFor('task').live)
    expect(grants).toBe(2); expect(binds).toBe(2); expect((await forwarding.inspect()).source).toBe('local')
  } finally { await forwarding.disconnect() }
})

test("a conversation already run on the host's providers is not taken over", async () => {
  const f = await fixture(async () => 'local-signin')
  try {
    signIn(f.profiles); await f.turn(); expect(f.fallback()).toBe(1)
    expect(await f.forwarding.follow()).toEqual({ status: 'skipped', reason: "this conversation uses the host's providers" })
    expect((await f.forwarding.inspect()).source).toBe('remote')
  } finally { await f.close() }
}, 20000)

test('without a preferred profile nothing is followed automatically', async () => {
  const f = await fixture()
  try {
    signIn(f.profiles)
    expect(await f.forwarding.follow()).toEqual({ status: 'skipped', reason: 'automatic provider access is off' })
    expect((await f.forwarding.inspect()).source).toBe('remote')
  } finally { await f.close() }
}, 20000)

test('switching an SSH task to a provider on this computer sticks through renewals, even for a task that ran on the host', async () => {
  const f = await fixture(async () => 'local-signin')
  try {
    signIn(f.profiles); await f.turn(); expect(f.fallback()).toBe(1)
    expect(await f.forwarding.useLocal('local-api')).toEqual({ ok: true })
    expect((await f.forwarding.inspect()).sharedProfiles[0]).toBe('local-api')
    await f.turn(); expect(f.seen.at(-1)).toBe('fixture-old-key')
    await f.forwarding.disconnect()
    expect(await f.forwarding.follow()).toEqual({ status: 'bound' })
    expect((await f.forwarding.inspect()).sharedProfiles[0]).toBe('local-api')
    await expect(f.forwarding.useLocal('missing')).rejects.toThrow('no missing profile')
  } finally { await f.close() }
}, 20000)

test('a brief drop of the link to the host does not end access: the next turn still runs through this computer', async () => {
  const f = await fixture(async () => 'local-signin', { revokeOnDrop: false })
  try {
    signIn(f.profiles); expect(await f.forwarding.follow()).toEqual({ status: 'bound' })
    const { sessionKey } = await f.forwarding.inspect()
    await f.turn(); const before = f.seen.length
    const transport = f.remote as unknown as { socket: { destroy(): void } | null }, dropped = transport.socket
    dropped?.destroy(); await until(() => transport.socket !== dropped && f.bindingLost())
    await f.remote.call('initialize', { session_key: sessionKey, resume_session_id: f.created.session_id })
    expect((await f.forwarding.inspect()).source).toBe('local-unavailable')
    expect(await f.forwarding.follow()).toEqual({ status: 'bound' })
    await f.turn(); expect(f.seen.length).toBeGreaterThan(before); expect(f.fallback()).toBe(0)
    expect(JSON.stringify(f.events)).not.toContain('grant is unavailable')
  } finally { await f.close() }
}, 20000)

test('a link that drops mid-turn is restored while the turn runs, and the turn finishes through this computer', async () => {
  const f = await fixture(async () => 'local-signin', { revokeOnDrop: false })
  try {
    signIn(f.profiles); expect(await f.forwarding.follow()).toEqual({ status: 'bound' })
    const { sessionKey } = await f.forwarding.inspect()
    f.hold(); await f.remote.call('turn.submit', { text: 'Long answer', submission_id: crypto.randomUUID() })
    await until(() => f.seen.length > 0); f.release()
    const transport = f.remote as unknown as { socket: { destroy(): void } | null }, dropped = transport.socket
    dropped?.destroy(); await until(() => transport.socket !== dropped && f.bindingLost())
    await f.remote.call('initialize', { session_key: sessionKey, resume_session_id: f.created.session_id })
    const session = () => f.remoteRuntime.listSessions().find(s => s.id === f.created.session_id)!
    expect(session().activeTurnId).not.toBe('')
    expect(await f.forwarding.follow()).toEqual({ status: 'bound' })
    await until(() => !session().activeTurnId)
    expect(session().messages.at(-1)).toMatchObject({ role: 'assistant', content: 'LOCAL_REPLY' })
    expect(f.fallback()).toBe(0)
  } finally { await f.close() }
}, 20000)

test('external ACP sessions (live or saved/disconnected) are never bound to local-Mac provider relays', async () => {
  const profile = { name: 'local-signin', model: 'gpt-4o', supported: true, credential_source: 'local provider authentication or environment', output_limit_mode: 'request-bound' }
  for (const sessionPatch of [{ acp_binding: { connected: true, agent_id: 'antigravity', transport: 'acp' } }, { acp_binding: { connected: false, agent_id: 'antigravity', transport: 'acp', error: 'exited' } }, { saved_acp_binding: { connected: false, agent_id: 'claude-code', transport: 'stream-json' } }]) {
    const remoteCalls: string[] = []
    const forwarding = new DesktopProviderForwarding(
      async m => m === 'provider.relay.inventory' ? { ok: true, profiles: [profile] } : { ok: true },
      async m => { remoteCalls.push(m); return { ok: true, provider_binding_session_guard_supported: true, session: { key: 'acp-task', cwd: '/project', status: 'idle', turn_count: 0, ...sessionPatch } } },
      'verified-host', '/project', async () => 'local-signin',
    )
    try {
      expect((await forwarding.inspect()).externalAcp).toBe(true)
      expect(await forwarding.follow()).toEqual({ status: 'skipped', reason: 'this conversation uses an external ACP runtime on the host' })
      expect(remoteCalls).not.toContain('provider.remote.bind')
    } finally { await forwarding.disconnect() }
  }
})
