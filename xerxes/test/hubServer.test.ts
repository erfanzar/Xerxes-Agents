// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { chmod, mkdir, symlink } from 'node:fs/promises'
import { join } from 'node:path'

import { emptyProjection, replaceSessionSummaries } from '../src/hub/projections.js'
import { verifyHubAuth } from '../src/security/hubAuthEnvelope.js'
import { TestClient, disposeAll, registerCleanup, startFixture, tempDir, until, type Fixture } from './hubHarness.js'

const openClients: TestClient[] = []
afterEach(async () => { await Promise.all(openClients.splice(0).map(async c => { c.close(); await c.closed().catch(() => undefined) })); await disposeAll() })

async function start(opts?: Parameters<typeof startFixture>[0]) {
  const f = await startFixture(opts), origClient = f.client.bind(f)
  const client: typeof f.client = async (...args) => { const c = await origClient(...args); openClients.push(c); return c }
  return Object.assign(f, { client })
}

const submit = (id = 'c1', text = 'hello') => ({ workspace_id: 'w1', session_id: 's1', command_id: id, action: 'turn.submit', args: { text } })
const rows = (v: unknown) => v as Array<Record<string, unknown>>

async function staticFixture(): Promise<{ fixture: Fixture; root: string; dir: string }> {
  const dir = await tempDir('xh-static-'), root = join(dir, 'public')
  await mkdir(join(root, 'assets'), { recursive: true })
  await Bun.write(join(root, 'index.html'), '<!doctype html><html><body>phone shell</body></html>')
  await Bun.write(join(root, 'assets', 'app-abcdef12.js'), 'console.log(1)')
  await Bun.write(join(root, 'sw.js'), 'self.skip = 1')
  await Bun.write(join(dir, 'secret.txt'), 'TOP SECRET'); await symlink(join(dir, 'secret.txt'), join(root, 'leak.txt'))
  return { fixture: await start({ staticRoot: root }), root, dir }
}

describe('Hub server: connection admission', () => {
  test('refuses an unauthenticated WebSocket and never trusts forwarded identity headers', async () => {
    const f = await start()
    expect((await fetch(f.url('/api/hub/v1/ws'), { headers: { upgrade: 'websocket', connection: 'Upgrade', origin: `http://127.0.0.1:${f.port}`, 'sec-websocket-key': 'dGhlIHNhbXBsZSBub25jZQ==', 'sec-websocket-version': '13', 'x-forwarded-user': 'owner', 'x-forwarded-for': '198.51.100.1' } })).status).toBe(401)
    expect(await TestClient.connect(f.port, undefined)).toBeUndefined(); expect(await TestClient.connect(f.port, 'nobody')).toBeUndefined()
  })

  test('refuses a wrong or missing Origin before authenticating', async () => {
    const f = await start(), before = f.identity.authenticateCalls
    for (const origin of ['https://evil.example.com', `http://127.0.0.1:${f.port + 1}`, null] as const) expect(await TestClient.connect(f.port, 'alice', { origin })).toBeUndefined()
    expect(f.identity.authenticateCalls).toBe(before)
    const ok = await TestClient.connect(f.port, 'alice'); expect(ok).toBeDefined(); if (ok) openClients.push(ok)
  })

  test('hub.hello reports the protocol, principal and a scope summary', async () => {
    const f = await start(), hello = await (await f.client('owner')).ok('hub.hello')
    expect(hello).toMatchObject({ protocol_version: 1, hub_id: f.signer.hubId, stream_id: f.store.streamId, principal: { kind: 'user', id: 'owner', display_name: 'OWNER', hub_owner: true } })
    expect(hello.hub_scopes).toContain('grants.manage')
    expect((await (await f.client('alice')).ok('hub.hello')).hub_scopes).toEqual([])
    expect((await (await f.client('robot')).ok('hub.hello')).principal).toMatchObject({ kind: 'agent', id: 'robot' })
  })

  test('methods owned by other subsystems answer unsupported, never fake success', async () => {
    const alice = await (await start()).client('alice')
    for (const m of ['hub.pairing.create', 'hub.devices.list', 'hub.grants.update', 'supervisor.thread.open', 'hub.notifications.subscribe'] as const) expect(await alice.fails(m)).toBe('unsupported')
  })

  test('an injected method handler receives the authenticated context', async () => {
    const seen: string[] = []
    const f = await start({ server: { methodHandlers: { 'hub.devices.list': ({ context }) => { seen.push(context.principal.id); return { devices: [] } } } } })
    expect(await (await f.client('alice')).ok('hub.devices.list')).toEqual({ devices: [] }); expect(seen).toEqual(['alice'])
  })

  test('refuses oversized frames, unknown methods and binary frames', async () => {
    const alice = await (await start()).client('alice')
    alice.sendRaw('x'.repeat(1_100_000)); await alice.waitFor(fr => fr.kind === 'response' && fr.ok === false && fr.error.code === 'frame_too_large')
    alice.sendRaw(JSON.stringify({ v: 1, kind: 'request', id: 'z', method: 'turn.submit', params: {} }))
    await alice.waitFor(fr => fr.kind === 'response' && fr.id === 'z' && fr.ok === false && fr.error.code === 'invalid_request')
    expect(await alice.ok('hub.hello')).toBeDefined(); alice.ws.send(new Uint8Array([1, 2, 3])); expect(await alice.closed()).toBe(1003)
  })

  test('rate limits per principal with an injectable clock, and per address before authentication', async () => {
    const f = await start({ server: { rateLimit: { principal: { limit: 3, windowMs: 1000 }, api: { limit: 2, windowMs: 60_000 } } } }), alice = await f.client('alice')
    for (let i = 0; i < 3; i += 1) await alice.ok('hub.hello')
    expect(await alice.fails('hub.hello')).toBe('rate_limited'); f.time.now += 2000; expect(await alice.ok('hub.hello')).toBeDefined()
    const statuses: number[] = []; for (let i = 0; i < 3; i += 1) statuses.push((await fetch(f.url('/api/identity/ping'))).status)
    expect(statuses).toContain(429)
  })
})

describe('Hub server: reads are filtered server-side', () => {
  test('workspaces.list hides what a session-only grant must not reveal, and exposes no endpoints or paths', async () => {
    const f = await start()
    expect((await (await f.client('guest')).ok('hub.workspaces.list')).workspaces).toEqual([{ id: 'w1', label: 'One', health: 'online', degraded: false, read_only: false, access: 'sessions', session_ids: ['s1'] }])
    const aliceList = rows((await (await f.client('alice')).ok('hub.workspaces.list')).workspaces)
    expect(aliceList.map(r => r.id)).toEqual(['w1']); expect(aliceList[0]!.access).toBe('workspace'); expect(aliceList[0]!.scopes).toContain('session.submit')
    const owner = await f.client('owner'), ownerText = JSON.stringify(await owner.ok('hub.workspaces.list'))
    expect(ownerText).toContain('"w2"')
    for (const secret of ['/proj', 'socket', 'endpoint', 'projectDir', 'ssh']) expect(ownerText).not.toContain(secret)
    f.health.set('w2', { state: 'stale', degraded: true })
    expect(rows((await owner.ok('hub.workspaces.list')).workspaces).find(r => r.id === 'w2')).toMatchObject({ health: 'stale', degraded: true })
  })

  test('snapshot returns only readable sessions', async () => {
    const f = await start(), guest = await f.client('guest'), workspaces = rows((await guest.ok('hub.snapshot')).workspaces)
    expect(workspaces).toHaveLength(1); expect(rows(workspaces[0]!.sessions).map(s => s.id)).toEqual(['s1'])
    expect(await guest.fails('hub.snapshot', { workspace_ids: ['w2'] })).toBe('forbidden')
    expect(rows(rows((await (await f.client('owner')).ok('hub.snapshot')).workspaces)[0]!.sessions).map(s => s.id).sort()).toEqual(['s1', 's2'])
  })

  test('events.read filters per session and refuses foreign scopes', async () => {
    const f = await start()
    f.store.append({ workspace_id: 'w1', session_id: 's1', type: 'turn_begin', payload: { n: 1 } })
    f.store.append({ workspace_id: 'w1', session_id: 's2', type: 'turn_begin', payload: { n: 2 } })
    f.store.append({ workspace_id: 'w2', type: 'hub.workspace_status', payload: { health: 'online' } })
    const guest = await f.client('guest'), alice = await f.client('alice')
    expect(rows((await guest.ok('hub.events.read', { workspace_ids: ['w1'] })).events).map(e => e.session_id)).toEqual(['s1'])
    expect(await guest.fails('hub.events.read', { workspace_ids: ['w2'] })).toBe('forbidden')
    expect(rows((await alice.ok('hub.events.read', { workspace_ids: ['w1'] })).events)).toHaveLength(2)
    expect(await alice.fails('hub.events.read', { workspace_ids: ['w1'], limit: 100_000 })).toBe('invalid_request')
  })

  test('history is read through the pool with small pages and per-session access', async () => {
    const f = await start()
    f.backend.handler = c => c.method === 'session.history' ? { state: 'accepted', result: { ok: true, history: { blob: Number(c.params.history_limit) > 2 ? 'x'.repeat(300_000) : 'small' } } } : undefined
    const alice = await f.client('alice'), guest = await f.client('guest')
    expect(await alice.ok('hub.history', { workspace_id: 'w1', session_id: 's1', limit: 8 })).toMatchObject({ session_id: 's1', history: { blob: 'small' } })
    expect(f.backend.callsTo('session.history').map(c => c.params.history_limit)).toEqual([8, 4, 2]); expect(f.backend.callsTo('session.history')[0]!.params.session_key).toBe('k1')
    expect(await guest.ok('hub.history', { workspace_id: 'w1', session_id: 's1' })).toMatchObject({ session_id: 's1' })
    expect(await guest.fails('hub.history', { workspace_id: 'w1', session_id: 's2' })).toBe('forbidden')
    expect(await alice.ok('hub.history', { workspace_id: 'w1', session_id: 's1', limit: 30 })).toMatchObject({ history: { blob: 'small' } })
    expect(f.backend.callsTo('session.history').some(c => c.params.history_limit === 30)).toBe(true)
    expect(await alice.ok('hub.history', { workspace_id: 'w1', session_id: 's1', limit: 40 })).toMatchObject({ history: { blob: 'small' } })
    expect(await alice.fails('hub.history', { workspace_id: 'w1', session_id: 's1', limit: 41 })).toBe('invalid_request')
    expect(await alice.fails('hub.history', { workspace_id: 'w1', session_id: 'ghost' })).toBe('not_found')
  })

  test('usage asks each runtime once, never double counts, and keeps plan-paid cost separate', async () => {
    const f = await start()
    f.backend.handler = c => c.method === 'usage.report' ? { state: 'accepted', result: { ok: true, models: [{ model: 'm', profile: 'p', calls: 2, input_tokens: 100, output_tokens: 50, cost_usd: 1.5 }, { model: 'm2', calls: 1, input_tokens: 10, output_tokens: 5, cost_usd: 9, cost_basis: 'subscription' }] } } : undefined
    const usage = await (await f.client('owner')).ok('hub.usage'), guest = await f.client('guest')
    expect(f.backend.callsTo('usage.report')).toHaveLength(1); expect(usage.runtimes).toBe(1)
    expect(usage.totals).toMatchObject({ input: 110, output: 55, billable_cost_usd: 1.5, subscription_price_estimate_usd: 9, subscription_label: 'Included in plan' })
    expect(rows(usage.by_model)).toHaveLength(2)
    expect((await guest.ok('hub.usage')).totals).toMatchObject({ input: 0, output: 0 }); expect(await guest.fails('hub.usage', { workspace_ids: ['w1'] })).toBe('forbidden')
  })

  test('usage gives plan limits and balances to the Hub owner only, and cached tokens and the start date to every reader', async () => {
    const f = await start()
    f.backend.handler = c => c.method === 'usage.report' ? { state: 'accepted', result: {
      ok: true, fetched_at: 5, models_since: 1_000,
      profiles: [{ profile: 'p', label: 'Claude', provider: 'anthropic', model: 'm', active: true, status: 'ok', plan: 'Max', balance: '$12.00', windows: [{ label: 'weekly', usedPercent: 40 }], unexpected: 'do-not-send' }],
      models: [{ model: 'm', calls: 2, input_tokens: 100, output_tokens: 50, cache_read_tokens: 900, cache_write_tokens: 30 }],
    } } : undefined
    const owner = await (await f.client('owner')).ok('hub.usage'), alice = await (await f.client('alice')).ok('hub.usage')
    for (const usage of [owner, alice]) expect(usage).toMatchObject({ models_since: 1_000, by_model: [{ model: 'm', cache_read_tokens: 900, cache_write_tokens: 30 }] })
    expect(owner.profiles).toMatchObject([{ profile: 'p', plan: 'Max', balance: '$12.00', windows: [{ label: 'weekly', usedPercent: 40 }] }])
    expect(JSON.stringify(owner)).not.toContain('do-not-send')
    expect(alice.profiles).toBeUndefined(); expect(JSON.stringify(alice)).not.toContain('$12.00')
  })

  test('usage says which models ran locally, and leaves it out when that is not known', async () => {
    const f = await start()
    f.backend.handler = c => c.method === 'usage.report' ? { state: 'accepted', result: { ok: true, models: [
      { model: 'here', calls: 1, input_tokens: 30, output_tokens: 1, local: true }, { model: 'cloud', calls: 1, input_tokens: 20, output_tokens: 1, local: false },
      { model: 'mixed', calls: 1, input_tokens: 5, output_tokens: 1, local: true }, { model: 'mixed', calls: 1, input_tokens: 5, output_tokens: 1, local: false },
      { model: 'unknown', calls: 1, input_tokens: 1, output_tokens: 1, local: null },
    ] } } : undefined
    const usage = await (await f.client('owner')).ok('hub.usage')
    expect(rows(usage.by_model).map(r => [r.model, r.local])).toEqual([['here', true], ['cloud', false], ['mixed', undefined], ['unknown', undefined]])
  })

  test('hub.task.options exposes live ACP/native models, efforts, and modes with per-session scope checks', async () => {
    const f = await start()
    f.backend.handler = c => c.method !== 'session.status' ? undefined : { state: 'accepted', result: { ok: true, session: { id: 's1', model: 'gemini-4-neon', title: 'Mobile parity', acp_binding: { agent_id: 'antigravity', name: 'Antigravity', transport: 'acp', connected: true, current_model: 'gemini-4-neon', current_mode: 'default', thought_level: 'high', models: [{ id: 'gemini-4-neon', name: 'Gemini 4 Neon' }, { id: 'claude-opus-4-6', name: 'Claude Opus 4.6' }], thought_levels: [{ id: 'low', name: 'Low' }, { id: 'high', name: 'High' }], modes: [{ id: 'default', name: 'Default' }, { id: 'plan', name: 'Plan' }] } } } }
    const opts = await (await f.client('alice')).ok('hub.task.options', { workspace_id: 'w1', session_id: 's1' })
    expect(rows(opts.models)).toEqual([{ profile: 'antigravity', model: 'gemini-4-neon', label: 'Gemini 4 Neon' }, { profile: 'antigravity', model: 'claude-opus-4-6', label: 'Claude Opus 4.6' }])
    expect(rows(opts.efforts)).toEqual([{ effort: 'low', label: 'Low' }, { effort: 'high', label: 'High' }])
    expect(rows(opts.modes)).toEqual([{ id: 'default', label: 'Default' }, { id: 'plan', label: 'Plan' }])
    expect(opts.effective).toMatchObject({ model: 'gemini-4-neon', effort: 'high', mode: 'default', plan_mode: false })
    expect(await (await f.client('guest')).fails('hub.task.options', { workspace_id: 'w1', session_id: 's2' })).toBe('forbidden')
  })

  test('hub.workspace.diff returns bounded git diffs and enforces session.read scope', async () => {
    const f = await start()
    f.backend.handler = c => c.method === 'workspace.diff' ? { state: 'accepted', result: { kind: 'ok', diff: { files: 1, insertions: 1, deletions: 0, truncated: false, untracked: ['note.md'], untrackedTruncated: false, lines: [{ kind: 'file', text: 'diff --git a/a.ts b/a.ts' }, { kind: 'add', text: '+const x = 1' }] } } } : undefined
    expect(await (await f.client('alice')).ok('hub.workspace.diff', { workspace_id: 'w1', session_id: 's1' })).toMatchObject({ kind: 'ok', diff: { files: 1, insertions: 1, deletions: 0, untracked: ['note.md'], truncated: false } })
    expect(await (await f.client('guest')).fails('hub.workspace.diff', { workspace_id: 'w1', session_id: 's2' })).toBe('forbidden')
  })
})

describe('Hub server: events', () => {
  test('subscribe pushes batches, honours acks and refuses foreign subscriptions', async () => {
    const f = await start(), alice = await f.client('alice'), viewer = await f.client('viewer')
    const subscribed = await alice.ok('hub.events.subscribe', { workspace_ids: ['w1'] }), subId = String(subscribed.subscription_id)
    expect(subscribed.reset_required).toBe(false)
    f.store.append({ workspace_id: 'w1', session_id: 's1', type: 'turn_begin', payload: { n: 1 } })
    const batch = await alice.event('hub.event_batch', p => rows(p.events).length > 0)
    expect(rows(batch.payload.events)[0]).toMatchObject({ type: 'turn_begin', session_id: 's1' })
    await alice.ok('hub.events.ack', { subscription_id: subId, cursor: String(batch.payload.through_cursor) })
    expect(await viewer.fails('hub.events.unsubscribe', { subscription_id: subId })).toBe('not_found')
    expect(await viewer.fails('hub.events.ack', { subscription_id: subId, cursor: 'x' })).toBe('not_found')
    await alice.ok('hub.events.unsubscribe', { subscription_id: subId }); expect(await alice.fails('hub.events.unsubscribe', { subscription_id: subId })).toBe('not_found')
  })

  test('a session-only subscriber never receives other sessions and cannot subscribe to other workspaces', async () => {
    const f = await start(), guest = await f.client('guest')
    await guest.ok('hub.events.subscribe', { workspace_ids: ['w1'] }); expect(await guest.fails('hub.events.subscribe', { workspace_ids: ['w2'] })).toBe('forbidden')
    f.store.append({ workspace_id: 'w1', session_id: 's2', type: 'turn_begin', payload: { secret: 'other session' } })
    f.store.append({ workspace_id: 'w1', session_id: 's1', type: 'turn_end', payload: {} })
    await guest.event('hub.event_batch', p => rows(p.events).some(e => e.type === 'turn_end'))
    expect(JSON.stringify(guest.frames)).not.toContain('other session')
  })

  test('a stale or foreign cursor is a gap, not a silent empty replay', async () => {
    const f = await start(); f.store.append({ workspace_id: 'w1', session_id: 's1', type: 'turn_begin', payload: {} }); const alice = await f.client('alice')
    expect(await alice.fails('hub.events.subscribe', { workspace_ids: ['w1'], after_cursor: 'garbage' })).toBe('invalid_request')
    const first = await alice.ok('hub.events.subscribe', { workspace_ids: ['w1'] })
    expect((await alice.ok('hub.events.read', { workspace_ids: ['w1'], after_cursor: String(first.watermark) })).events).toEqual([])
    expect(await alice.fails('hub.events.read', { workspace_ids: ['w2'], after_cursor: String(first.watermark) })).toBe('forbidden')
  })
})

describe('Hub server: commands over the socket', () => {
  test('a command runs once, replays its recorded outcome, and reports it to the caller', async () => {
    const f = await start(), alice = await f.client('alice'), first = await alice.ok('hub.command', submit('c1'))
    expect(first).toMatchObject({ ok: true, command_id: 'c1', state: 'accepted' })
    expect((await alice.event('hub.command_result', p => p.command_id === 'c1')).payload).toMatchObject({ workspace_id: 'w1', session_id: 's1', state: 'accepted' })
    expect(await alice.ok('hub.command', submit('c1'))).toEqual(first); expect(f.backend.callsTo('turn.submit')).toHaveLength(1)
    expect(await alice.fails('hub.command', submit('c1', 'different text'))).toBe('submission_conflict')
    expect(await alice.ok('hub.command.status', { workspace_id: 'w1', session_id: 's1', command_id: 'c1' })).toEqual(first)
  })

  test("the command result is only pushed to the caller's own sockets", async () => {
    const f = await start(), alice = await f.client('alice'), phone = await f.client('alice'), owner = await f.client('owner')
    await alice.ok('hub.command', submit('c1')); await phone.event('hub.command_result', p => p.command_id === 'c1')
    await Bun.sleep(15); expect(owner.events('hub.command_result')).toEqual([])
  })

  test('scope denial and agent interaction refusal surface as forbidden', async () => {
    const f = await start(); expect(await (await f.client('viewer')).fails('hub.command', submit('c1'))).toBe('forbidden')
    const robot = await f.client('robot')
    expect(await robot.fails('hub.command', { workspace_id: 'w1', session_id: 's1', command_id: 'p1', action: 'permission.respond', args: { request_id: 'r1', response: 'approve' } })).toBe('forbidden')
    expect(await robot.fails('hub.command', { workspace_id: 'w1', session_id: 's1', command_id: 'q1', action: 'question.respond', args: { request_id: 'r1', answers: { a: 'b' } } })).toBe('forbidden')
    expect(f.backend.calls.filter(c => c.method !== 'session.active_list')).toEqual([])
    expect((await robot.ok('hub.command', submit('ok'))).state).toBe('accepted')
  })

  test('the forwarded params carry a hub_auth envelope that verifies', async () => {
    const f = await start(); await (await f.client('alice')).ok('hub.command', submit('c1'))
    const { hub_auth: envelope, ...params } = f.backend.callsTo('turn.submit')[0]!.params
    const verified = verifyHubAuth(envelope, { publicKey: f.signer.publicKeyPem, method: 'turn.submit', params, now: f.time.now })
    expect(verified.ok).toBe(true); if (verified.ok) expect(verified.claims).toMatchObject({ principal_id: 'alice', workspace_id: 'w1', session_id: 's1' })
  })

  test('an audit failure refuses the mutation', async () => {
    const f = await start(), alice = await f.client('alice'); f.identity.failAudit = true
    expect(await alice.fails('hub.command', submit('c1'))).toBe('unavailable'); expect(f.backend.callsTo('turn.submit')).toEqual([])
  })

  test('an unknown outcome is reported and never replayed', async () => {
    const f = await start(); f.backend.handler = c => c.method === 'turn.submit' ? { state: 'unknown', error: { code: 'outcome_unknown', message: 'no answer' } } : undefined
    const alice = await f.client('alice'), first = await alice.ok('hub.command', submit('c1'))
    expect(first).toMatchObject({ ok: false, state: 'unknown' }); f.backend.handler = undefined
    expect(await alice.ok('hub.command', submit('c1'))).toEqual(first)
    expect(await alice.ok('hub.command.status', { workspace_id: 'w1', session_id: 's1', command_id: 'c1' })).toMatchObject({ state: 'unknown' })
    expect(f.backend.callsTo('turn.submit')).toHaveLength(1)
  })

  test('without a router commands are unsupported, not silently accepted', async () => {
    const alice = await (await start({ router: false })).client('alice')
    expect(await alice.fails('hub.command', submit('c1'))).toBe('unsupported')
    expect(await alice.fails('hub.command.status', { workspace_id: 'w1', command_id: 'c1' })).toBe('unsupported')
  })
})

describe('Hub server: presence', () => {
  const target = { workspace_id: 'w1', session_id: 's1' }

  test('is broadcast to authorized subscribers, collapsed per user, and expires', async () => {
    const f = await start(), viewer = await f.client('viewer'); await viewer.ok('hub.events.subscribe', { workspace_ids: ['w1'], session_ids: ['s1'] })
    const laptop = await f.client('alice'), phone = await f.client('alice')
    expect(await laptop.ok('hub.presence.update', { ...target, state: 'viewing' })).toEqual({ ttl_ms: 30_000 })
    await phone.ok('hub.presence.update', { ...target, state: 'typing' }); await until(() => viewer.events('hub.presence').length >= 2)
    const parts = rows(viewer.events('hub.presence').at(-1)!.payload.participants)
    expect(parts).toHaveLength(1); expect(parts[0]).toMatchObject({ principal_id: 'alice', display_name: 'ALICE', state: 'typing' })
    expect(Object.keys(parts[0]!).sort()).toEqual(['display_name', 'principal_id', 'principal_kind', 'state', 'updated_at'])
    f.time.now += 31_000; f.server.sweepPresence(); await until(() => rows(viewer.events('hub.presence').at(-1)!.payload.participants).length === 0 || undefined)
  })

  test('refuses drafts and unknown fields instead of dropping them', async () => {
    const alice = await (await start()).client('alice')
    for (const p of [{ ...target, state: 'typing', draft: 'half-written secret' }, { ...target, state: 'typing', text: 'abc' }, { ...target, state: 'dancing' }]) {
      expect(await alice.fails('hub.presence.update', p)).toBe('invalid_request')
    }
    expect(JSON.stringify(alice.frames)).not.toContain('half-written secret')
  })

  test('is only shown to people who may read that session, and a disconnect clears the entry', async () => {
    const f = await start(), guest = await f.client('guest'), viewer = await f.client('viewer'), alice = await f.client('alice')
    await guest.ok('hub.events.subscribe', { workspace_ids: ['w1'] }); await viewer.ok('hub.events.subscribe', { workspace_ids: ['w1'], session_ids: ['s2'] })
    await alice.ok('hub.presence.update', target); await guest.event('hub.presence', p => p.session_id === 's1')
    await Bun.sleep(15); expect(viewer.events('hub.presence')).toEqual([])
    expect(await guest.fails('hub.presence.update', { workspace_id: 'w1', session_id: 's2' })).toBe('forbidden')
    alice.close(); await until(() => rows(guest.events('hub.presence').at(-1)!.payload.participants).length === 0 || undefined)
  })
})

describe('Hub server: backpressure and revocation', () => {
  test('a client that cannot keep up is closed with 1013', async () => {
    const f = await start({ server: { maxBufferedBytes: 1024 } })
    f.projections.set('w1', replaceSessionSummaries(emptyProjection('w1'), Array.from({ length: 60 }, (_, i) => ({ id: `s${i}`, title: `Task number ${i}`, status: 'idle' })), new Date().toISOString()))
    const owner = await f.client('owner'); owner.sendRaw(JSON.stringify({ v: 1, kind: 'request', id: 'big', method: 'hub.snapshot', params: {} }))
    expect(await owner.closed()).toBe(1013)
  })

  test('revocation sends hub.revoked, then closes only the matching sockets', async () => {
    const f = await start(), alice = await f.client('alice'), viewer = await f.client('viewer')
    await alice.ok('hub.events.subscribe', { workspace_ids: ['w1'] })
    f.identity.revoke({ principalId: 'alice', deviceId: 'some-other-device', reason: 'x' }); f.identity.revoke({ principalId: 'alice', browserSessionId: 'other-session', reason: 'x' })
    await Bun.sleep(15); expect(alice.closeCode).toBeUndefined()
    f.identity.revoke({ principalId: 'alice', deviceId: 'dev-alice', reason: 'device revoked' })
    expect(await alice.closed()).toBe(1008); expect(alice.events('hub.revoked')).toHaveLength(1)
    expect(JSON.stringify(alice.events('hub.revoked')[0])).not.toContain('device revoked'); expect(viewer.closeCode).toBeUndefined(); expect(await viewer.ok('hub.hello')).toBeDefined()
  })

  test("revocation by browser session closes that session's sockets", async () => {
    const f = await start(), viewer = await f.client('viewer')
    f.identity.revoke({ principalId: 'viewer', browserSessionId: 'bs-viewer', reason: 'logout' })
    expect(await viewer.closed()).toBe(1008); expect(viewer.events('hub.revoked')).toHaveLength(1)
  })

  test('stopping the server closes sockets with 1001 (read from the raw close frame)', async () => {
    const f = await start(); let received = Buffer.alloc(0)
    const socket = await Bun.connect({ hostname: '127.0.0.1', port: f.port, socket: {
      data(_s, chunk) { received = Buffer.concat([received, chunk]) },
      open(open) { open.write(['GET /api/hub/v1/ws HTTP/1.1', `Host: 127.0.0.1:${f.port}`, 'Upgrade: websocket', 'Connection: Upgrade', `Origin: http://127.0.0.1:${f.port}`, 'Cookie: who=alice', 'Sec-WebSocket-Version: 13', 'Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==', '', ''].join('\r\n')) },
    } })
    registerCleanup(() => { socket.end() })
    await until(() => received.includes('\r\n\r\n') || undefined); expect(received.toString('latin1').startsWith('HTTP/1.1 101')).toBe(true)
    await until(() => f.server.connectionCount === 1 || undefined); await f.server.stop()
    const closeCode = (): number | undefined => {
      for (let off = received.indexOf('\r\n\r\n') + 4; off + 2 <= received.length;) {
        const op = received[off]! & 0x0f, len = received[off + 1]! & 0x7f
        if (len >= 126 || off + 2 + len > received.length) return undefined
        if (op === 0x8) return len >= 2 ? received.readUInt16BE(off + 2) : 1005
        off += 2 + len
      }
      return undefined
    }
    expect(await until(closeCode)).toBe(1001)
  })
})

describe('Hub server: HTTP', () => {
  test('healthz needs no auth, reports readiness and degraded workspaces, and leaks nothing', async () => {
    const f = await start(), ok = await fetch(f.url('/healthz'))
    expect(ok.status).toBe(200); expect(await ok.json()).toEqual({ status: 'ok', live: true, ready: true, identity: 'configured', workspaces: { total: 2, online: 2, degraded: 0 } })
    f.health.set('w2', { state: 'offline', degraded: false })
    const degraded = await (await fetch(f.url('/healthz'))).json() as Record<string, unknown>
    expect(degraded).toMatchObject({ status: 'degraded', workspaces: { total: 2, online: 1, degraded: 1 } }); expect(JSON.stringify(degraded)).not.toContain('w1')
    expect((await fetch(f.url('/healthz'), { method: 'POST' })).status).toBe(405); expect((await fetch(f.url('/healthz'), { method: 'HEAD' })).status).toBe(200)
  })

  test('without an identity port the Hub fails closed and says so', async () => {
    const f = await start({ identity: false })
    expect(f.server.identityConfigured).toBe(false); expect(await (await fetch(f.url('/healthz'))).json()).toMatchObject({ status: 'identity_unavailable', ready: false, identity: 'missing' })
    for (const p of ['/', '/index.html', '/api/identity/ping', '/api/hub/v1/ws', '/anything']) { const res = await fetch(f.url(p)); expect(res.status).toBe(503); expect(await res.text()).toContain('identity_unavailable') }
    expect(await TestClient.connect(f.port, 'alice')).toBeUndefined()
  })

  test('identity routes are delegated first and still get the security headers', async () => {
    const f = await start(), res = await fetch(f.url('/api/identity/ping'))
    expect(await res.text()).toBe('pong'); expect(res.headers.get('x-content-type-options')).toBe('nosniff'); expect((await fetch(f.url('/api/unknown'))).status).toBe(404)
  })

  test('serves the phone bundle with strict headers and correct caching', async () => {
    const { fixture: f } = await staticFixture(), index = await fetch(f.url('/')), csp = index.headers.get('content-security-policy') ?? ''
    expect(index.status).toBe(200); expect(await index.text()).toContain('phone shell')
    expect(index.headers.get('cache-control')).toBe('no-store'); expect(index.headers.get('x-content-type-options')).toBe('nosniff'); expect(index.headers.get('referrer-policy')).toBe('no-referrer')
    for (const s of ["frame-ancestors 'none'", "default-src 'self'", "object-src 'none'", `ws://127.0.0.1:${f.port}`]) expect(csp).toContain(s)
    expect(csp).not.toContain("'unsafe-inline'"); expect(csp).not.toContain("'unsafe-eval'")
    const hashed = await fetch(f.url('/assets/app-abcdef12.js'))
    expect(hashed.status).toBe(200); expect(hashed.headers.get('cache-control')).toBe('public, max-age=31536000, immutable'); expect(hashed.headers.get('content-type')).toContain('javascript')
    expect((await fetch(f.url('/sw.js'))).headers.get('cache-control')).toBe('no-cache')
    const route = await fetch(f.url('/inbox/task-1'), { headers: { accept: 'text/html' } })
    expect(await route.text()).toContain('phone shell'); expect(route.headers.get('cache-control')).toBe('no-store')
    expect((await fetch(f.url('/assets/missing.js'))).status).toBe(404); expect((await fetch(f.url('/'), { method: 'POST' })).status).toBe(405)
  })

  test('static serving cannot escape its root by traversal or symlink', async () => {
    const { fixture: f } = await staticFixture(), traversal = await fetch(f.url('/..%2f..%2fsecret.txt')), leak = await fetch(f.url('/leak.txt'))
    expect(traversal.status).toBe(400); expect(await traversal.text()).not.toContain('TOP SECRET')
    expect(await (await fetch(f.url('/%2e%2e/secret.txt'))).text()).not.toContain('TOP SECRET')
    expect(leak.status).toBe(404); expect(await leak.text()).not.toContain('TOP SECRET'); expect((await fetch(f.url('/%00'))).status).toBe(400)
  })

  test('without a phone bundle the shell is a clear 404', async () => {
    const res = await fetch((await start()).url('/')); expect(res.status).toBe(404); expect(await res.text()).toContain('phone bundle')
  })

  test('a bundle directory that is unreadable does not take the Hub down', async () => {
    const { fixture: f, root } = await staticFixture(); await chmod(root, 0o000)
    try { expect([404, 500]).toContain((await fetch(f.url('/'))).status); expect((await fetch(f.url('/healthz'))).status).toBe(200) }
    finally { await chmod(root, 0o755) }
  })
})
