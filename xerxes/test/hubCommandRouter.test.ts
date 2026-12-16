// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { createHash } from 'node:crypto'
import { afterEach, describe, expect, test } from 'bun:test'
import { join } from 'node:path'

import { COMMAND_SPECS, HUB_AUTH_LIFETIME_MS, HubCommandRouter, commandDaemonMethod, commandScope, type HubCommandRouterOptions } from '../src/hub/commandRouter.js'
import { HUB_COMMAND_ACTIONS, type HubCommandAction } from '../src/hub/protocol.js'
import { HUB_DAEMON_METHODS } from '../src/hub/runtimePool.js'
import { SupervisorGrantOverlay } from '../src/hub/supervisor/actions.js'
import { SUPERVISOR_PRINCIPAL_ID } from '../src/hub/supervisor/audit.js'
import { verifyHubAuth } from '../src/security/hubAuthEnvelope.js'
import { HUMAN_ONLY_SCOPES, type HubGrant, type HubScope } from '../src/security/principal.js'
import { FakeBackend, FakeIdentity, agentPrincipal, disposeAll, registerCleanup, standardUsers, tempDir, testSigner, workspaceGrant } from './hubHarness.js'

afterEach(disposeAll)

async function setup(extra: Partial<HubCommandRouterOptions> = {}) {
  const dir = await tempDir('xh-cmd-'), identity = standardUsers(new FakeIdentity()), backend = new FakeBackend(), signer = testSigner(), time = { now: Date.now() }, errors: string[] = [], databasePath = join(dir, 'hub.sqlite')
  const options: HubCommandRouterOptions = { databasePath, backend, identity, signer, clock: () => time.now, onError: (_e, ctx) => { errors.push(ctx) }, ...extra }
  const router = new HubCommandRouter(options); registerCleanup(() => router.close())
  return { dir, identity, backend, signer, time, errors, databasePath, router, options, mutations: () => backend.calls.filter(c => c.method !== 'session.active_list') }
}
function autopilotRouter(t: Awaited<ReturnType<typeof setup>>) {
  const overlay = new SupervisorGrantOverlay()
  if (!t.identity.users.has(SUPERVISOR_PRINCIPAL_ID)) t.identity.add(agentPrincipal(SUPERVISOR_PRINCIPAL_ID), [])
  const router = new HubCommandRouter({ ...t.options, databasePath: join(t.dir, 'hub-overlay.sqlite'), identity: overlay.wrapIdentity(t.identity), overlayGrants: () => overlay.current() })
  registerCleanup(() => router.close()); return { router, overlay }
}
const delegated = (scopes: HubScope[] = ['question.delegated', 'session.read']): HubGrant[] => [{ principalId: SUPERVISOR_PRINCIPAL_ID, resource: { type: 'session', workspaceId: 'w1', sessionId: 's1' }, effect: 'allow', scopes }]
const submit = (id = 'c1', text = 'hello') => ({ workspace_id: 'w1', session_id: 's1', command_id: id, action: 'turn.submit', args: { text } })
const claimsOf = (call: { params: Record<string, unknown> } | undefined) => (call!.params.hub_auth as { claims: Record<string, unknown> }).claims

const SPECS: Record<HubCommandAction, readonly [HubScope, string, Record<string, unknown>]> = {
  'session.open': ['session.submit', 'session.open', {}], 'turn.submit': ['session.submit', 'turn.submit', { text: 'go' }],
  'turn.steer': ['session.steer', 'turn.steer', { text: 'steer' }], 'turn.cancel': ['session.cancel', 'turn.cancel', {}],
  'permission.respond': ['permission.respond', 'permission_response', { request_id: 'p1', response: 'approve' }],
  'question.respond': ['question.respond', 'question_response', { request_id: 'q1', answers: { a: 'b' } }],
  'question.answer': ['question.delegated', 'question_response', { request_id: 'q1', answers: { a: 'b' } }],
  'permission.answer': ['permission.delegated', 'permission_response', { request_id: 'p1', response: 'approve' }],
  'plan.answer': ['permission.delegated', 'plan_response', { request_id: 'p2', decision: 'continue' }],
  'goal.set': ['goal.write', 'session.goal', { input: 'ship it' }], 'model.set': ['session.configure', 'set_model', { model: 'm1' }],
  'effort.set': ['session.configure', 'set_reasoning', { effort: 'high' }], 'mode.set': ['session.configure', 'set_mode', { mode: 'plan' }],
  'subagent.message': ['session.steer', 'subagent.steer', { task: 't1', message: 'hi' }], 'subagent.interrupt': ['session.cancel', 'subagent.interrupt', { task: 't1' }],
  'session.title': ['session.configure', 'session.title', { title: 'Renamed task' }], 'session.delete': ['session.configure', 'session.delete', {}],
  'acp.connect': ['session.submit', 'acp.connect', { agent_id: 'claude-code' }], 'acp.reconnect': ['session.submit', 'acp.reconnect', {}],
}
const command = (action: HubCommandAction, id: string) => ({ workspace_id: 'w1', ...(action === 'session.open' ? {} : { session_id: 's1' }), command_id: id, action, args: SPECS[action][2] })

describe('Hub command router', () => {
  test('maps every action to one scope and exactly one allowlisted daemon method', async () => {
    expect(Object.keys(COMMAND_SPECS).sort()).toEqual([...HUB_COMMAND_ACTIONS].sort())
    const t = await setup(), { router, overlay } = autopilotRouter(t)
    for (const action of HUB_COMMAND_ACTIONS) {
      const [scope, method] = SPECS[action]
      expect(commandScope(action)).toBe(scope); expect(commandDaemonMethod(action)).toBe(method); expect((HUB_DAEMON_METHODS as readonly string[]).includes(method)).toBe(true)
      t.backend.calls.length = 0
      const res = action === 'question.answer' || action === 'permission.answer' || action === 'plan.answer'
        ? await overlay.run(delegated([action === 'question.answer' ? 'question.delegated' : 'permission.delegated', 'session.read']), () => router.execute(t.identity.context(SUPERVISOR_PRINCIPAL_ID), command(action, `map-${action}`)))
        : await router.execute(t.identity.context('alice'), command(action, `map-${action}`))
      expect(res.state).toBe('accepted'); expect(t.mutations().map(c => c.method)).toEqual([method])
    }
  })

  test('refuses unknown actions, parameters and arguments before touching a daemon', async () => {
    const t = await setup(), alice = t.identity.context('alice')
    for (const params of [
      { ...submit(), action: 'shell.exec' }, { ...submit(), actor: { principal_id: 'owner' } }, { ...submit(), args: { text: 'x', cmd: 'rm -rf' } },
      { ...submit(), args: {} }, { ...submit(), args: { text: 'x'.repeat(40_000) } }, { ...submit(), session_id: undefined }, { ...submit(), command_id: '' },
      { ...command('permission.respond', 'p'), args: { request_id: 'p1', response: 'always' } },
      { ...command('permission.respond', 'p'), args: { request_id: 'p1', response: 'approve', extra: 1 } },
      { ...command('question.respond', 'q'), args: { request_id: 'q1', answers: { a: 5 } } },
    ]) await expect(t.router.execute(alice, params)).rejects.toMatchObject({ code: 'invalid_request' })
    expect(t.backend.calls).toEqual([])
  })

  test('denies actions that lack the required scope and audits the denial', async () => {
    const t = await setup()
    for (const who of ['viewer', 'guest']) for (const a of ['turn.submit', 'turn.steer', 'turn.cancel', 'goal.set', 'model.set'] as const)
      await expect(t.router.execute(t.identity.context(who), command(a, `deny-${who}-${a}`))).rejects.toMatchObject({ code: 'forbidden' })
    await expect(t.router.execute(t.identity.context('alice'), { ...submit('x'), workspace_id: 'w2' })).rejects.toMatchObject({ code: 'forbidden' })
    expect(t.backend.calls).toEqual([]); expect(t.identity.audits.length).toBeGreaterThan(0)
    expect(t.identity.audits.every(e => e.decision === 'denied' && e.outcome === 'rejected')).toBe(true)
  })

  test('an agent principal can never answer permissions or questions, whatever its grants say', async () => {
    const t = await setup()
    t.identity.add(agentPrincipal('rogue'), [{ principalId: 'rogue', resource: { type: 'hub' }, effect: 'allow', scopes: ['permission.respond', 'question.respond', 'session.read', 'session.submit'] }])
    for (const who of ['robot', 'rogue']) for (const a of ['permission.respond', 'question.respond'] as const)
      await expect(t.router.execute(t.identity.context(who), command(a, `agent-${who}-${a}`))).rejects.toMatchObject({ code: 'forbidden' })
    expect(t.mutations()).toEqual([]); expect(HUMAN_ONLY_SCOPES.has(commandScope('permission.respond'))).toBe(true); expect(HUMAN_ONLY_SCOPES.has(commandScope('question.respond'))).toBe(true)
    expect((await t.router.execute(t.identity.context('robot'), submit('ok'))).state).toBe('accepted')
    expect((await t.router.execute(t.identity.context('alice'), command('permission.respond', 'human'))).state).toBe('accepted')
  })

  test('Autopilot: question.answer only for the supervisor with overlay grants, never a permission, whatever it is granted', async () => {
    const t = await setup(), { router, overlay } = autopilotRouter(t), sup = t.identity.context(SUPERVISOR_PRINCIPAL_ID)
    t.identity.add(agentPrincipal('auto'), [{ principalId: 'auto', resource: { type: 'hub' }, effect: 'allow', scopes: ['question.delegated', 'session.read'] }])
    for (const run of [
      () => router.execute(t.identity.context('auto'), command('question.answer', 'auto-qa')),
      () => overlay.run(delegated(), () => router.execute(t.identity.context('auto'), command('question.answer', 'auto-qa2'))),
      () => router.execute(t.identity.context('robot'), command('question.answer', 'robot-qa')),
      () => router.execute(sup, command('question.answer', 'sup-bare')),
      () => overlay.run(delegated(), () => t.router.execute(sup, command('question.answer', 'no-overlay'))),
      () => router.execute(t.identity.context('owner'), command('question.answer', 'owner-qa')),
    ]) await expect(run()).rejects.toMatchObject({ code: 'forbidden' })
    const all = delegated(['question.delegated', 'permission.respond', 'question.respond', 'session.read'])
    for (const a of ['permission.respond', 'question.respond'] as const) await expect(overlay.run(all, () => router.execute(sup, command(a, `sup-${a}`)))).rejects.toMatchObject({ code: 'forbidden' })
    expect(t.mutations()).toEqual([]); expect(HUMAN_ONLY_SCOPES.has('question.delegated')).toBe(false)
    expect((await overlay.run(delegated(), () => router.execute(sup, command('question.answer', 'sup-qa')))).state).toBe('accepted')
    expect(t.mutations().map(c => c.method)).toEqual(['question_response']); expect(t.mutations()[0]!.params).toMatchObject({ request_id: 'q1', answers: { a: 'b' } })
  })

  test('replays the recorded outcome for the same command id and content, durably', async () => {
    const t = await setup(), alice = t.identity.context('alice'), first = await t.router.execute(alice, submit('c1'))
    expect(await t.router.execute(alice, { ...submit('c1'), args: { text: 'hello' } })).toEqual(first); expect(t.backend.callsTo('turn.submit')).toHaveLength(1)
    expect(t.router.status(alice, { workspace_id: 'w1', session_id: 's1', command_id: 'c1' })).toEqual(first)
    const again = new HubCommandRouter(t.options); registerCleanup(() => again.close())
    expect(await again.execute(alice, submit('c1'))).toEqual(first); expect(t.backend.callsTo('turn.submit')).toHaveLength(1)
    await t.router.execute(t.identity.context('owner'), submit('c1')); await t.router.execute(alice, { ...submit('c1'), session_id: 's2' })
    expect(t.backend.callsTo('turn.submit')).toHaveLength(3)
  })

  test('reusing a command id with different content is a submission_conflict', async () => {
    const t = await setup(), alice = t.identity.context('alice')
    await t.router.execute(alice, submit('c1', 'first'))
    await expect(t.router.execute(alice, submit('c1', 'second'))).rejects.toMatchObject({ code: 'submission_conflict' }); expect(t.backend.callsTo('turn.submit')).toHaveLength(1)
  })

  test('concurrent duplicates share one daemon call; concurrent conflicts are refused', async () => {
    const t = await setup(), alice = t.identity.context('alice')
    t.backend.handler = async c => { if (c.method === 'turn.submit') await Bun.sleep(10); return undefined }
    const [a, b] = await Promise.all([t.router.execute(alice, submit('c1')), t.router.execute(alice, submit('c1'))])
    expect(b).toEqual(a); expect(t.backend.callsTo('turn.submit')).toHaveLength(1)
    const winner = t.router.execute(alice, submit('c2', 'a')), loser = t.router.execute(alice, submit('c2', 'b'))
    await expect(loser).rejects.toMatchObject({ code: 'submission_conflict' }); expect((await winner).state).toBe('accepted')
  })

  test('refuses a mutation when the audit write fails, and does not poison the id', async () => {
    const t = await setup(), alice = t.identity.context('alice'); t.identity.failAudit = true
    await expect(t.router.execute(alice, submit('c1'))).rejects.toMatchObject({ code: 'unavailable' }); expect(t.backend.calls).toEqual([])
    await expect(t.router.execute(t.identity.context('viewer'), submit('c2'))).rejects.toMatchObject({ code: 'forbidden' })
    t.identity.failAudit = false; expect((await t.router.execute(alice, submit('c1'))).state).toBe('accepted'); expect(t.backend.callsTo('turn.submit')).toHaveLength(1)
  })

  test('a failing post-call audit never changes an outcome that already happened', async () => {
    const t = await setup(); t.backend.handler = c => { if (c.method === 'turn.submit') t.identity.failAudit = true; return undefined }
    expect((await t.router.execute(t.identity.context('alice'), submit('c1'))).state).toBe('accepted'); expect(t.errors).toContain('audit outcome')
  })

  test('audit records carry a request hash, never raw arguments', async () => {
    const t = await setup(); await t.router.execute(t.identity.context('alice'), submit('c1', 'super secret prompt text'))
    expect(t.identity.audits.length).toBeGreaterThanOrEqual(2)
    for (const e of t.identity.audits) {
      expect(e.requestHash).toMatch(/^[0-9a-f]{64}$/); expect(JSON.stringify(e)).not.toContain('super secret prompt text')
      expect(e.action).toBe('command.turn.submit'); expect(e.actor.principal_id).toBe('alice'); expect(e.submissionId).toBe('c1')
    }
  })

  test('forwards a signed hub_auth envelope bound to the exact params and the authenticated actor', async () => {
    const t = await setup()
    await t.router.execute(t.identity.context('alice'), submit('c1')); await t.router.execute(t.identity.context('robot'), submit('c2')); await t.router.execute(t.identity.context('alice'), command('permission.respond', 'c3'))
    const [human, agent, interaction] = t.mutations()
    for (const call of [human!, agent!, interaction!]) {
      const { hub_auth: env, ...params } = call.params, v = verifyHubAuth(env, { publicKey: t.signer.publicKeyPem, method: call.method, params, now: t.time.now })
      expect(v.ok).toBe(true); if (!v.ok) continue
      expect(v.claims).toMatchObject({ hub_id: t.signer.hubId, workspace_id: 'w1', session_id: 's1' }); expect(v.claims.expires_at - v.claims.issued_at).toBe(HUB_AUTH_LIFETIME_MS)
      expect(params.session_key).toBe('k1'); expect(params.project_dir).toBe('/proj/w1')
    }
    expect(claimsOf(human)).toMatchObject({ principal_id: 'alice', principal_kind: 'user', user_id: 'alice', device_id: 'dev-alice', scopes: ['session.submit'] }); expect(claimsOf(human).human_action_id).toBeUndefined()
    expect(claimsOf(agent)).toMatchObject({ principal_id: 'robot', principal_kind: 'agent', requested_by: 'alice' }); expect(claimsOf(agent).user_id).toBeUndefined()
    expect(claimsOf(interaction)).toMatchObject({ principal_id: 'alice', method: 'permission_response', scopes: ['permission.respond'], human_action_id: 'c3' }); expect(claimsOf(human).nonce).not.toBe(claimsOf(agent).nonce)
    const { hub_auth: env, ...params } = human!.params
    expect(verifyHubAuth(env, { publicKey: t.signer.publicKeyPem, method: 'turn.submit', params: { ...params, text: 'different' }, now: t.time.now })).toEqual({ ok: false, reason: 'params_mismatch' })
  })

  test('signs a fresh session.open with the session key it is opened under', async () => {
    const t = await setup(); await t.router.execute(t.identity.context('alice'), command('session.open', 'open-1'))
    const [open] = t.mutations(); expect(open!.method).toBe('session.open'); expect(String(open!.params.session_key)).toMatch(/^hub:/); expect(claimsOf(open).session_id).toBe(open!.params.session_key)
  })

  test('an unknown outcome is recorded and never replayed, even after a restart', async () => {
    const t = await setup(), alice = t.identity.context('alice')
    t.backend.handler = c => (c.method === 'turn.submit' ? { state: 'unknown', error: { code: 'outcome_unknown', message: 'written but unanswered' } } : undefined)
    const first = await t.router.execute(alice, submit('c1')); expect(first).toMatchObject({ ok: false, state: 'unknown' }); t.backend.handler = undefined
    expect(await t.router.execute(alice, submit('c1'))).toEqual(first); expect(t.router.status(alice, { workspace_id: 'w1', session_id: 's1', command_id: 'c1' })).toMatchObject({ state: 'unknown' })
    const restarted = new HubCommandRouter(t.options); registerCleanup(() => restarted.close())
    expect(await restarted.execute(alice, submit('c1'))).toMatchObject({ state: 'unknown' }); expect(t.backend.callsTo('turn.submit')).toHaveLength(1)
  })

  test('a command still in flight when the Hub stopped becomes unknown at the next open', async () => {
    const t = await setup(), key = createHash('sha256').update(JSON.stringify(['alice', 'w1', 's1', 'c9'])).digest('hex'), db = new Database(t.databasePath, { strict: true })
    db.query("INSERT INTO hub_commands (key, principal_id, workspace_id, session_id, command_id, action, request_hash, state, created_at, updated_at) VALUES (?, 'alice', 'w1', 's1', 'c9', 'turn.submit', 'h', 'in_flight', 1, 1)").run(key); db.close()
    const restarted = new HubCommandRouter(t.options); registerCleanup(() => restarted.close())
    expect(restarted.status(t.identity.context('alice'), { workspace_id: 'w1', session_id: 's1', command_id: 'c9' })).toMatchObject({ ok: false, state: 'unknown' })
  })

  test('daemon rejections are recorded and mapped; pre-write unavailability is retryable under the same id', async () => {
    const t = await setup(), alice = t.identity.context('alice')
    t.backend.handler = c => (c.method === 'turn.submit' ? { state: 'rejected', error: { code: 'turn-active', message: 'busy' } } : c.method === 'permission_response' ? { state: 'rejected', error: { code: 'daemon_rejected', message: 'gone' } } : undefined)
    expect(await t.router.execute(alice, submit('c1'))).toMatchObject({ state: 'rejected', error: { code: 'conflict' } })
    expect(await t.router.execute(alice, submit('c1'))).toMatchObject({ state: 'rejected' }); expect(t.backend.callsTo('turn.submit')).toHaveLength(1)
    expect(await t.router.execute(alice, command('permission.respond', 'p1'))).toMatchObject({ state: 'rejected', error: { code: 'interaction_already_resolved' } })
    let online = false; t.backend.handler = c => ((c.method === 'steer' || c.method === 'turn.steer') && !online ? { state: 'rejected', error: { code: 'unavailable', message: 'offline' } } : undefined)
    await expect(t.router.execute(alice, command('turn.steer', 's1'))).rejects.toMatchObject({ code: 'unavailable' })
    online = true; expect((await t.router.execute(alice, command('turn.steer', 's1'))).state).toBe('accepted'); expect(t.backend.callsTo('turn.steer')).toHaveLength(2)
  })

  test('refuses unknown workspaces and sessions that are not active', async () => {
    const t = await setup()
    await expect(t.router.execute(t.identity.context('owner'), { ...submit('c1'), workspace_id: 'nope' })).rejects.toMatchObject({ code: 'not_found' })
    await expect(t.router.execute(t.identity.context('alice'), { ...submit('c2'), session_id: 'ghost' })).rejects.toMatchObject({ code: 'not_found' }); expect(t.backend.callsTo('turn.submit')).toEqual([])
  })

  test('expected_revision is checked when supported and refused rather than ignored when not', async () => {
    const plain = await setup(), t = await setup({ revision: () => 7 }), alice = t.identity.context('alice')
    await expect(plain.router.execute(plain.identity.context('alice'), { ...submit('c1'), expected_revision: 3 })).rejects.toMatchObject({ code: 'unsupported' })
    await expect(t.router.execute(alice, { ...submit('c1'), expected_revision: 3 })).rejects.toMatchObject({ code: 'conflict' })
    expect((await t.router.execute(alice, { ...submit('c1'), expected_revision: 7 })).state).toBe('accepted')
  })

  test("status only answers for the caller's own commands", async () => {
    const t = await setup(), ref = { workspace_id: 'w1', session_id: 's1', command_id: 'c1' }, alice = t.identity.context('alice')
    await t.router.execute(alice, submit('c1')); expect(t.router.status(alice, ref)).toMatchObject({ state: 'accepted' })
    expect(() => t.router.status(t.identity.context('owner'), ref)).toThrow(/no such command/)
    expect(() => t.router.status(alice, { ...ref, command_id: 'zzz' })).toThrow(/no such command/)
    expect(() => t.router.status(alice, { ...ref, extra: 1 })).toThrow(/unknown parameter/)
  })

  test('workspace grants for other principals do not leak into command scope', async () => {
    const t = await setup(); t.identity.add(agentPrincipal('worker'), [workspaceGrant('worker', 'w1', 'viewer')])
    await expect(t.router.execute(t.identity.context('worker'), submit('c1'))).rejects.toMatchObject({ code: 'forbidden' })
  })

  test('signs hub_owner: true only for the single Hub owner human, never for non-owners or agents', async () => {
    const t = await setup(); for (const who of ['owner', 'alice', 'robot']) await t.router.execute(t.identity.context(who), submit(`${who}-1`, 'hello'))
    const [o, a, r] = t.mutations(); expect(claimsOf(o).hub_owner).toBe(true); expect(claimsOf(a).hub_owner).toBeUndefined(); expect(claimsOf(r).hub_owner).toBeUndefined()
  })

  test('turn.steer signs session.submit alongside session.steer only for humans who already hold session.submit', async () => {
    const t = await setup()
    t.identity.add({ kind: 'user', id: 'steerer', displayName: 'Steer Only', deviceId: 'dev-steer', hubOwner: false }, [{ principalId: 'steerer', resource: { type: 'workspace', workspaceId: 'w1' }, effect: 'allow', scopes: ['session.read', 'session.steer'] }])
    for (const [who, id] of [['owner', 'st-owner'], ['steerer', 'st-guest'], ['robot', 'st-agent']] as const) await t.router.execute(t.identity.context(who), command('turn.steer', id))
    expect(t.mutations().map(c => claimsOf(c).scopes)).toEqual([['session.steer', 'session.submit'], ['session.steer'], ['session.steer']])
  })
})
