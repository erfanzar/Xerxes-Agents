// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'

import { utf8ByteLength } from '../src/hub/protocol.js'
import { TAIL_MAX_BYTES, TURN_METADATA_KEY, renderTail } from '../src/hub/supervisor/tools.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { disposeAll } from './hubHarness.js'
import { makeWorld, toolCall, type World } from './hubSupervisorHarness.js'

afterEach(disposeAll)

const run = async (world: World, name: string, args: JsonObject, who = 'alice'): Promise<Record<string, any>> =>
  JSON.parse(await world.registry.execute(toolCall(name, args), { metadata: { [TURN_METADATA_KEY]: { threadId: 'shared', requester: world.user(who), reader: world.reader(who), denial: undefined } } })) as Record<string, any>

describe('supervisor read tools', () => {
  test('tools refuse to run outside a supervisor turn', async () => { await expect(makeWorld().registry.execute(toolCall('workspace_list'), { metadata: {} })).rejects.toThrow('supervisor turn') })
  test('reads are filtered by the thread ACL: a session-only guest sees one task and no workspace', async () => {
    const world = makeWorld()
    expect((await run(world, 'tasks_list', {}, 'guest')).tasks.map((t: { task_id: string }) => t.task_id)).toEqual(['s1']); expect((await run(world, 'workspace_list', {}, 'guest')).workspaces).toEqual([])
    for (const [tool, args] of [['task_digest', { workspace_id: 'w1', task_id: 's2' }], ['task_tail', { workspace_id: 'w1', task_id: 's2' }], ['task_search', { workspace_id: 'w1', task_id: 's2', query: 'x' }]] as const) await expect(run(world, tool, args, 'guest')).rejects.toThrow('cannot read')
    expect(world.backendCalls).toHaveLength(0)
  })
  test('a person with a workspace grant sees the workspace and all of its tasks', async () => {
    const world = makeWorld(); expect((await run(world, 'workspace_list', {})).workspaces).toMatchObject([{ id: 'w1', label: 'One', health: 'online' }])
    const listed = await run(world, 'tasks_list', { workspace_id: 'w1' }); expect(listed.tasks).toHaveLength(2); expect(listed.tasks[0]).toHaveProperty('pending_human_count')
    await expect(run(world, 'tasks_list', { workspace_id: 'nope' })).rejects.toThrow('cannot read')
  })
  test('tasks_list pages with an opaque cursor', async () => {
    const world = makeWorld(), first = await run(world, 'tasks_list', { limit: 1 })
    expect(first.tasks).toHaveLength(1); expect(typeof first.next_cursor).toBe('string')
    const second = await run(world, 'tasks_list', { limit: 1, cursor: first.next_cursor })
    expect(second.tasks).toHaveLength(1); expect(second.tasks[0].task_id).not.toBe(first.tasks[0].task_id); expect(second.next_cursor).toBeUndefined()
  })
  test('task_tail is bounded to 64 KiB and keeps the newest steps', async () => {
    const world = makeWorld(), messages = Array.from({ length: 160 }, (_, i) => ({ role: 'assistant', content: `${i}:${'x'.repeat(600)}` }))
    world.backendBehavior.run = m => (m === 'session.active_list' ? { state: 'accepted', result: { ok: true, sessions: [{ id: 's1', key: 'k1' }] } } : { state: 'accepted', result: { ok: true, history: { actions: [{ messages }] } } })
    const tail = await run(world, 'task_tail', { workspace_id: 'w1', task_id: 's1' })
    expect(tail.truncated).toBe(true); expect(utf8ByteLength(JSON.stringify(tail.steps))).toBeLessThanOrEqual(TAIL_MAX_BYTES); expect(tail.steps.at(-1).startsWith('assistant: 159:')).toBe(true)
    expect(world.backendCalls.find(c => c.method === 'session.history')!.params).toMatchObject({ session_key: 'k1', history_limit: 20 })
    const sliced = await run(world, 'task_tail', { workspace_id: 'w1', task_id: 's1', after: 3 })
    expect(sliced.after).toBe(3); expect(sliced.total_steps).toBe(tail.steps.length); expect(sliced.steps).toEqual(tail.steps.slice(3))
  })
  test('renderTail reports tool steps without arguments or output', () => {
    expect(renderTail({ actions: [{ messages: [], executions: [{ name: 'ReadFile', arguments: { path: '/secret' }, result: 'TOP SECRET' }, { toolName: 'Grep', is_error: true }] }] }, 1024).lines).toEqual(['tool ReadFile', 'tool Grep (failed)'])
  })
  test('task_search is scoped to one task and drops hits from other sessions', async () => {
    const world = makeWorld()
    world.backendBehavior.run = () => ({ state: 'accepted', result: { ok: true, hits: [{ session_id: 's1', text: 'mine' }, { session_id: 'other', text: 'leak' }, { text: 'no session field' }] } })
    expect((await run(world, 'task_search', { workspace_id: 'w1', task_id: 's1', query: 'mine' })).hits).toEqual([{ session_id: 's1', text: 'mine' }, { text: 'no session field' }])
    expect(world.backendCalls[0]!.params).toMatchObject({ session_id: 's1', query: 'mine', limit: 10 })
  })
  test("tasks_search searches every readable workspace once and reads the daemon's `results` field", async () => {
    const world = makeWorld()
    world.backendBehavior.run = () => ({ state: 'accepted', result: { ok: true, results: [{ session_id: 's1', excerpt: 'Shading pass', message_index: 3, arguments: { cmd: 'x' } }, { session_id: 'ghost', excerpt: 'not a known task' }] } })
    const found = await run(world, 'tasks_search', { query: 'Shading' })
    expect(found.hits).toHaveLength(1); expect(found.hits[0]).toMatchObject({ workspace_id: 'w1', task_id: 's1', excerpt: 'Shading pass' }); expect(JSON.stringify(found.hits)).not.toContain('cmd')
    expect(world.backendCalls[0]!.params).toMatchObject({ query: 'Shading', limit: 30 }); expect(world.backendCalls[0]!.params).not.toHaveProperty('session_id')
  })
  test('task_search strips argument-like fields from hits at any depth before they reach the model', async () => {
    const world = makeWorld()
    world.backendBehavior.run = () => ({ state: 'accepted', result: { ok: true, hits: [{ session_id: 's1', text: 'ran a tool', arguments: '{"cmd":"rm -rf secret"}', input: { path: 'secret' }, inputs: { a: 1 }, tool_input: { x: 1 }, params: { y: 2 }, nested: [{ tool: 'Bash', arguments: { cmd: 'leak' }, note: 'kept' }] }] } })
    const found = await run(world, 'task_search', { workspace_id: 'w1', task_id: 's1', query: 'tool' })
    expect(found.hits).toEqual([{ session_id: 's1', text: 'ran a tool', nested: [{ tool: 'Bash', note: 'kept' }] }]); expect(JSON.stringify(found)).not.toContain('secret'); expect(JSON.stringify(found)).not.toContain('leak')
  })
  test('an unavailable workspace surfaces as a tool error, not an invented result', async () => {
    const world = makeWorld(); world.backendBehavior.run = () => ({ state: 'rejected', error: { code: 'unavailable', message: 'Workspace is not online' } })
    await expect(run(world, 'task_search', { workspace_id: 'w1', task_id: 's1', query: 'x' })).rejects.toThrow('not online')
  })
  test('arguments are validated with the schema bounds', async () => {
    const world = makeWorld()
    for (const [tool, args] of [['task_search', { workspace_id: 'w1', task_id: 's1', query: 'x'.repeat(300) }], ['tasks_list', { limit: 500 }], ['workspace_list', { extra: 1 }]] as const) await expect(run(world, tool, args)).rejects.toThrow()
  })
})

describe('notify.user', () => {
  test('reaches thread participants only', async () => {
    const world = makeWorld(); world.reader('owner')
    const out = await run(world, 'notify_user', { recipients: ['alice', 'mallory'], text: 'Heads up', severity: 'info' })
    expect(out.delivered_to).toEqual(['alice']); expect(out.skipped_not_in_thread).toEqual(['mallory']); expect(world.events.at(-1)!).toMatchObject({ type: 'supervisor.thread_event', to: ['alice'] })
    expect(world.threads.messagesFor('shared', 'owner').some(m => m.text.includes('Heads up'))).toBe(false); expect(world.threads.messagesFor('shared', 'alice').some(m => m.text.includes('Heads up'))).toBe(true)
  })
  test('refuses when nobody named takes part, and resolves people by display name', async () => {
    const world = makeWorld(); await expect(run(world, 'notify_user', { recipients: ['mallory'], text: 'x', severity: 'info' })).rejects.toThrow('participants')
    expect((await run(world, 'notify_user', { recipients: ['ALICE'], text: 'hello', severity: 'attention' })).delivered_to).toEqual(['alice'])
  })
  test('in a private thread the only audience is its owner', async () => {
    const world = makeWorld(); world.reader('owner'); const thread = world.threads.privateFor(world.user('alice'))
    const state = { threadId: thread.id, requester: world.user('alice'), reader: world.reader('alice', thread.id), denial: undefined }
    const out = JSON.parse(await world.registry.execute(toolCall('notify_user', { recipients: ['alice', 'owner'], text: 'psst', severity: 'info' }), { metadata: { [TURN_METADATA_KEY]: state } }))
    expect(out.delivered_to).toEqual(['alice']); expect(world.events.at(-1)!.to).toEqual(['alice'])
  })
})
