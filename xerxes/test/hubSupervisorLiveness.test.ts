// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { join } from 'node:path'

import { emptyProjection, replaceSessionSummaries } from '../src/hub/projections.js'
import { UNKNOWN_OUTCOME_MESSAGE, actionToWire, type ActionRecord } from '../src/hub/supervisor/actions.js'
import { formatSupervisorStatus, type StatusSnapshot, type StatusTaskFacts } from '../src/hub/supervisor/digests.js'
import { SupervisorGrantOverlay, createHubSupervisor } from '../src/hub/supervisor/index.js'
import type { SupervisorStatusPort } from '../src/hub/supervisor/runner.js'
import { TURN_METADATA_KEY, createSupervisorToolRegistry } from '../src/hub/supervisor/tools.js'
import { FakeIdentity, disposeAll, registerCleanup, standardUsers, tempDir, until } from './hubHarness.js'
import { T0, makeRunner, makeWorld, scriptedModel, toolCall, type World } from './hubSupervisorHarness.js'

afterEach(disposeAll)

const PLACEHOLDER = 'I have nothing to add.'
const WATCHED = { tool_calls: 42, edits: 6, tests: { runs: 1, passed: 12, failed: 0, last: 'pass' as const }, last_activity_at: T0 - 120_000, anomalies: [] as readonly string[] }
const workingTask = (): StatusTaskFacts => ({ workspace_id: 'w1', session_id: 's2', workspace_label: 'One', title: 'Second task', status: 'working', agents_total: 3, agents_active: 2, pending_human_count: 1, goal_objective: 'ship the release', updated_at: new Date(T0 - 30_000).toISOString(), stale: false, watched: WATCHED })
const snapshot = (tasks: readonly StatusTaskFacts[] = [workingTask()]): StatusSnapshot => ({ tasks, attention: [] })
const port = (read: () => StatusSnapshot): SupervisorStatusPort => ({ read }), turn = (world: World, who = 'alice') => ({ threadId: 'shared', requester: world.user(who) })
const wake = (world: World, target = { workspaceId: 'w1', sessionId: 's2' }) => ({ ...turn(world), trigger: { kind: 'autopilot' as const, text: 'Autopilot: the Hub woke you for a periodic check-in.', target } })
const say = (world: World, text = 'did u run the inference engine?', who = 'alice') => { world.threads.access('shared', world.user(who)); world.threads.append({ threadId: 'shared', role: 'user', text, author: { id: who, name: who.toUpperCase() } }) }
const replies = (w: World) => w.threads.messagesFor('shared', 'alice').filter(m => m.role === 'xerxes')
const messageEvents = (w: World) => w.events.filter(e => e.type === 'supervisor.thread_event' && typeof e.payload.message === 'object')
const unknownErr = (params: Record<string, unknown>) => ({ ok: false as const, command_id: String(params.command_id), state: 'unknown' as const, error: { code: 'unavailable' as const, message: 'ssh dropped' } })

describe('supervisor status digest', () => {
  test('a wake digest reports the task, its state, progress counts and what waits', () => {
    const text = formatSupervisorStatus({ snapshot: snapshot(), now: T0, mode: 'wake', focus: { workspaceId: 'w1', sessionId: 's2' } })
    expect(text).toBeDefined(); for (const s of ['Second task', 'working', '2 of 3 agents', '42 tool calls', '1 item is waiting', 'last activity']) expect(text!).toContain(s)
    expect(text!).not.toContain(PLACEHOLDER)
  })
  test('an unwatched working task still reports the facts the Hub has', () => {
    const bare: StatusTaskFacts = { workspace_id: 'w1', session_id: 's2', workspace_label: 'One', title: 'Second task', status: 'working', agents_total: 0, agents_active: 0, pending_human_count: 0, goal_objective: '', updated_at: new Date(T0 - 30_000).toISOString(), stale: false }
    const text = formatSupervisorStatus({ snapshot: snapshot([bare]), now: T0, mode: 'wake' })!
    expect(text).toContain('Second task'); expect(text).toContain('working'); expect(text).toContain('last activity')
  })
  test('nothing observable: a wake has no digest, a direct turn always gets an honest answer', () => {
    const empty: StatusSnapshot = { tasks: [], attention: [] }
    expect(formatSupervisorStatus({ snapshot: empty, now: T0, mode: 'wake' })).toBeUndefined(); expect(formatSupervisorStatus({ snapshot: empty, now: T0, mode: 'wake', failure: 'the Hub database is closed' })).toBeUndefined()
    const direct = formatSupervisorStatus({ snapshot: empty, now: T0, mode: 'direct' })!, failed = formatSupervisorStatus({ snapshot: empty, now: T0, mode: 'direct', failure: 'the Hub database is closed' })!
    expect(direct).toContain('I could not check'); expect(direct).not.toContain(PLACEHOLDER); expect(failed).toContain('I could not check'); expect(failed).toContain('the Hub database is closed')
  })
  test('a stale task says so instead of reporting a live state as fact', () => {
    expect(formatSupervisorStatus({ snapshot: snapshot([{ ...workingTask(), stale: true }]), now: T0, mode: 'direct' })!).toContain('lost contact')
  })
})

describe('supervisor liveness', () => {
  test('a check-in wake with an empty model reply posts the observed progress, never a placeholder', async () => {
    const world = makeWorld(); world.setSessions([{ id: 's1', title: 'First task', status: 'idle' }, { id: 's2', title: 'Second task', status: 'working' }])
    const res = await makeRunner(world, scriptedModel([{ text: '   ', toolCalls: [] }]).model, { status: port(() => snapshot()) }).enqueue(wake(world))
    expect(res.stop).toBe('completed'); expect(res.reply?.text).toBeDefined(); expect(res.reply!.text).not.toBe(PLACEHOLDER)
    expect(res.reply!.text).toContain('Second task'); expect(res.reply!.text).toContain('working'); expect(res.reply!.text).toContain('42 tool calls')
    expect(res.reply!.origin).toBe('wake'); expect(replies(world).map(m => m.text)).toEqual([res.reply!.text])
  })
  test('a wake whose state is not observable posts no message at all', async () => {
    const world = makeWorld(), res = await makeRunner(world, scriptedModel([{ text: '', toolCalls: [] }]).model, { status: port(() => ({ tasks: [], attention: [] })) }).enqueue(wake(world))
    expect(res.stop).toBe('completed'); expect(res.reply).toBeUndefined(); expect(world.threads.messagesFor('shared', 'alice')).toEqual([]); expect(messageEvents(world)).toEqual([])
  })
  test("a person's question with an empty model reply is answered from the observed state", async () => {
    const world = makeWorld(); say(world); const asked = world.threads.messagesFor('shared', 'alice').at(-1)!
    const res = await makeRunner(world, scriptedModel([{ text: '', toolCalls: [] }]).model, { status: port(() => snapshot()) }).enqueue(turn(world))
    expect(res.stop).toBe('completed'); expect(res.reply!.text).not.toBe(PLACEHOLDER); expect(res.reply!.text).toContain('Second task'); expect(res.reply!.text).toContain('working')
    expect(res.reply!.causalMessageId).toBe(asked.id); expect(replies(world)).toHaveLength(1)
  })
  test('a person is told which check failed, by name, rather than given filler', async () => {
    const world = makeWorld(); say(world)
    const res = await makeRunner(world, scriptedModel([{ text: '', toolCalls: [] }]).model, { status: port(() => { throw new Error('the Hub database is closed') }) }).enqueue(turn(world))
    expect(res.stop).toBe('completed'); expect(res.reply!.text).toContain('I could not check'); expect(res.reply!.text).toContain('the Hub database is closed'); expect(res.reply!.text).not.toBe(PLACEHOLDER)
  })
  test('without a status reader a direct turn still says what it could not read', async () => {
    const world = makeWorld(); say(world); const res = await makeRunner(world, scriptedModel([{ text: '', toolCalls: [] }]).model).enqueue(turn(world))
    expect(res.stop).toBe('completed'); expect(res.reply!.text).toContain('I could not check'); expect(res.reply!.text).not.toBe(PLACEHOLDER)
  })
  test('a real model reply is never replaced by a digest', async () => {
    const world = makeWorld(); say(world); const res = await makeRunner(world, scriptedModel([{ text: 'Yes, it is running.', toolCalls: [] }]).model, { status: port(() => snapshot()) }).enqueue(turn(world))
    expect(res.reply?.text).toBe('Yes, it is running.'); expect(res.reply?.causalMessageId).toBeDefined()
  })
  test('a scheduled check-in carries the Hub facts even when the model did write something', async () => {
    const world = makeWorld(), res = await makeRunner(world, scriptedModel([{ text: 'Nothing needs doing.', toolCalls: [] }]).model, { status: port(() => snapshot()) }).enqueue({ ...wake(world), trigger: { kind: 'autopilot', text: 'Autopilot: the Hub woke you for a periodic check-in.', target: { workspaceId: 'w1', sessionId: 's2' }, scheduled: true } })
    for (const s of ['Nothing needs doing.', 'Second task', '42 tool calls', '1 item is waiting']) expect(res.reply!.text).toContain(s)
    expect(res.reply!.origin).toBe('wake')
  })
  test('an anomaly wake keeps a real reply as it is, without tacking facts on', async () => {
    const world = makeWorld()
    expect((await makeRunner(world, scriptedModel([{ text: 'Steered it back to the tests.', toolCalls: [] }]).model, { status: port(() => snapshot()) }).enqueue(wake(world))).reply?.text).toBe('Steered it back to the tests.')
  })
  test('the composed Hub wires real task state into a check-in that produced no reply', async () => {
    const identity = standardUsers(new FakeIdentity()), projection = replaceSessionSummaries(emptyProjection('w1'), [{ id: 's1', title: 'Working task', status: 'working' }, { id: 's2', title: 'Idle task', status: 'idle' }], new Date(T0).toISOString())
    const supervisor = createHubSupervisor({
      databasePath: join(await tempDir('supervisor-liveness-'), 'hub.sqlite'), identity, overlay: new SupervisorGrantOverlay(),
      execute: async (_c, p) => ({ ok: true, command_id: String(p.command_id), state: 'accepted', result: {} }),
      workspaces: { list: () => [{ id: 'w1', label: 'One' }], projection: id => (id === 'w1' ? projection : undefined), health: id => (id === 'w1' ? { state: 'online', degraded: false, instanceId: 'i1' } : undefined) },
      backend: { call: async () => ({ state: 'accepted', result: { ok: true } }) }, model: scriptedModel([{ text: '', toolCalls: [] }]).model, persona: 'You are XERXES (test persona).',
      isHubOwner: id => id === 'owner', autopilot: { checkInMs: 0 }, clock: () => T0,
    })
    registerCleanup(() => supervisor.close())
    await supervisor.handlers['supervisor.autopilot.set']!({ context: identity.context('owner'), grants: identity.grantsFor('owner') }, { workspace_id: 'w1', enabled: true })
    expect(supervisor.waker.checkIn()).toBe(1); await until(() => supervisor.threads.messagesFor('autopilot-owner', 'owner').some(m => m.role === 'xerxes'))
    const reply = supervisor.threads.messagesFor('autopilot-owner', 'owner').find(m => m.role === 'xerxes')!
    expect(reply.text).toContain('Working task'); expect(reply.text).toContain('working'); expect(reply.text).toContain('last activity'); expect(reply.text).not.toContain(PLACEHOLDER); expect(reply.origin).toBe('wake')
  })
})

describe('supervisor unconfirmed mutation', () => {
  test('an unknown outcome is checked against current state before it is reported', async () => {
    const world = makeWorld(), card = await world.propose('task.start', { workspace_id: 'w1', task_id: 's1', text: 'run the failing suite again' })
    world.behavior.run = p => { world.setSessions([{ id: 's1', title: 'First task', status: 'working' }, { id: 's2', title: 'Second task', status: 'working' }]); return unknownErr(p) }
    const done = await world.confirm('alice', card.id), wire = actionToWire(done); expect(done.state).toBe('unknown')
    for (const s of ['Could not confirm whether this was applied', 'First task', 'working', 'XERXES will not retry it']) expect(done.errorMessage).toContain(s)
    expect(done.outcome).toMatchObject({ verification: { conclusion: 'looks_applied' } }); expect(world.calls).toHaveLength(1)
    expect(wire.state).toBe('failed'); expect(String(wire.message)).toContain('XERXES checked'); expect(String(wire.message)).toContain('working')
  })
  test('an unknown outcome that left the task unchanged says so, and still never retries', async () => {
    const world = makeWorld(), card = await world.propose('task.start', { workspace_id: 'w1', task_id: 's1', text: 'run the failing suite again' }); world.behavior.run = unknownErr
    const done = await world.confirm('alice', card.id); expect(done.state).toBe('unknown'); expect(done.errorMessage).toContain('does not show it was applied')
    expect(done.outcome).toMatchObject({ verification: { conclusion: 'looks_not_applied' } }); expect(world.calls).toHaveLength(1)
    expect((await world.confirm('alice', card.id)).state).toBe('unknown'); expect(world.calls).toHaveLength(1)
  })
  test('a new task whose id never arrived cannot be matched, and that is said plainly', async () => {
    const world = makeWorld(), card = await world.propose('task.start', { workspace_id: 'w1', text: 'a brand new task' }); world.behavior.run = unknownErr
    const done = await world.confirm('alice', card.id); expect(done.state).toBe('unknown'); expect(done.outcome).toMatchObject({ verification: { conclusion: 'undetermined' } })
    expect(done.errorMessage).toContain('no task id'); expect(world.calls).toHaveLength(1)
  })
  test('a steer leaves no trace the projections can prove, and the message admits it', async () => {
    const world = makeWorld(), card = await world.propose('task.steer', { workspace_id: 'w1', task_id: 's1', text: 'focus on the failing test' }); world.behavior.run = unknownErr
    const done = await world.confirm('alice', card.id); expect(done.state).toBe('unknown'); expect(done.outcome).toMatchObject({ verification: { conclusion: 'undetermined' } })
    expect(done.errorMessage).toContain('does not prove'); expect(done.errorMessage).toContain('will not retry'); expect(UNKNOWN_OUTCOME_MESSAGE).toContain('will not retry'); expect(world.calls).toHaveLength(1)
  })
  test('the model is told what was checked, so its reply can be substantive', async () => {
    const world = makeWorld(), card = await world.propose('task.stop', { workspace_id: 'w1', task_id: 's1' }), done = await world.confirm('alice', card.id)
    expect(done.state).toBe('accepted'); expect(card.id).toBe(done.id)
    const unknown: ActionRecord = { ...done, state: 'unknown', auto: true, confirmedByName: 'OWNER', outcome: { verification: { conclusion: 'looks_applied', checked: '“First task” in One', observed: 'it now shows working' } }, errorMessage: 'Could not confirm whether this was applied. XERXES checked “First task” in One: it now shows working. That matches what was asked, so it was most likely applied. Check the task before trying again. XERXES will not retry it.' }
    const registry = createSupervisorToolRegistry({ workspaces: world.workspaces, backend: world.backend, digests: world.digests, actions: { createIntent: async () => unknown }, threads: world.threads })
    const res = JSON.parse(String(await registry.execute(toolCall('task_stop', { workspace_id: 'w1', task_id: 's1' }), { metadata: { [TURN_METADATA_KEY]: { threadId: 'shared', requester: world.user('alice'), reader: world.reader('alice'), denial: undefined } } }))) as Record<string, unknown>
    expect(res.state).toBe('unknown'); expect(res.message).toContain('XERXES checked'); expect(res.outcome).toMatchObject({ verification: { conclusion: 'looks_applied' } }); expect(String(res.note)).toContain('checked')
  })
})
