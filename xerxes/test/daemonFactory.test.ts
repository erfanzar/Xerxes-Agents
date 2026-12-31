// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'
import { parseFactoryRun } from '../src/client/factory.js'
import { isFactoryInsights } from '../src/client/factoryInsights.js'
import { DaemonInteractionBoard } from '../src/daemon/interactions.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { PersonalizationStore } from '../src/memory/personalization.js'
import { RunHistory } from '../src/runtime/runHistory.js'
import { InMemoryDaemonClient, withSocketDaemon, type SocketDaemonContext } from './support/daemonHarness.js'
import { waitUntil, withTempDir } from './support/tempWorkspace.js'

const key = 'factory-socket'
const title = 'Keyboard navigation for controls'
const brief = { outcome: 'A new control', scope: 'Controls only', constraints: 'Keep shortcuts', checks: [{ description: 'Keyboard', command: 'bun test' }] }
function fixture(check: (ctx: SocketDaemonContext, calls: string[], board: DaemonInteractionBoard) => Promise<void>, beforeReply?: () => Promise<void>) {
  const interactions = new DaemonInteractionBoard(), tools = new ToolRegistry(), calls: string[] = []
  tools.register({ type: 'function', function: { name: 'ListDir', description: 'Read project', parameters: { type: 'object', properties: {} } } }, () => {
    calls.push('ListDir'); return 'index.html'
  })
  for (const name of ['ReadFile', 'WriteFile', 'exec_command']) {
    tools.register({ type: 'function', function: { name, description: name, parameters: {} } }, () => { throw new Error('Draft cannot use build tools') })
  }
  const runner = new AgentTurnRunner({
    model: 'offline', permissionMode: 'manual', interactions, toolRegistry: tools, tools: tools.definitions(), toolExecutor: tools,
    llm: { async *stream(request) {
      await beforeReply?.()
      const source = JSON.stringify(request.messages)
      if (source.includes('Darius Immortals critic')) yield { content: '{"problems":[],"questions":[]}' }
      else if (source.includes('Darius Immortals planner')) yield { content: JSON.stringify({ ...brief, title }) }
      else if (source.includes('index.html')) yield { content: JSON.stringify({ success: 'Use only the keyboard to focus the control', negative: 'Refuse disabled input' }) }
      else yield { toolCalls: [{ id: 'list', type: 'function', function: { name: 'ListDir', arguments: {} } }] }
    } },
  })
  return withTempDir(async root => {
    const runHistory = new RunHistory(join(root, 'history.sqlite'))
    try {
      await withSocketDaemon(async ctx => {
        // Darius only works in a project it can copy with Git.
        await Bun.$`git init -q && git -c user.name=t -c user.email=t@t commit -q --allow-empty -m start`.cwd(ctx.dir).quiet()
        await check(ctx, calls, interactions)
      }, {
        runner, runtimeOptions: { interactions, model: 'offline' }, serverOptions: { interactions, runHistory, personalization: {
          store: new PersonalizationStore(root, root), authenticate: (proof, binding) => binding === '\0factory.run' ? proof === 'factory-owner' : proof === 'owner',
        } },
      })
    } finally { runHistory.close() }
  })
}

test('Factory RPC requires both native Desktop grants, binds the thread and never exposes its checkpoints to observers', () => fixture(async ({ client, server, dir, connectClient, runtime }, calls) => {
  const init = { project_dir: dir, session_owned_turns: true, personalization_proof: 'owner' }
  const reply = await client.init(key, init)
  expect(reply).toMatchObject({ factory_supported: true, personalization_supported: true })
  const { session_id } = reply
  await client.call('connection.lease')
  const observer = await connectClient(), fake = new InMemoryDaemonClient(server)
  const untrusted = await observer.init(key, { project_dir: dir, session_owned_turns: true, resume_session_id: session_id })
  expect(untrusted.factory_supported).toBeUndefined()
  const params = { session_key: key, session_id, proof: 'factory-owner', action: 'draft', text: 'Add a button' }
  const query = { session_key: key, session_id, proof: 'factory-owner', action: 'board' }
  try {
    expect((await fake.init(key, { ...init, resume_session_id: session_id })).factory_supported).toBeUndefined()
    expect((await fake.call('factory.run', params)).ok).toBe(false)
    expect((await fake.call('factory.run', query)).ok).toBe(false)
  } finally { fake.close() }
  expect((await observer.call('factory.run', params)).ok).toBe(false)
  expect((await observer.call('factory.run', query)).ok).toBe(false)
  for (const bad of [{ proof: 'owner' }, { session_id: 'other' }, { session_key: 'other' }]) {
    expect((await client.call('factory.run', { ...params, ...bad })).ok).toBe(false)
    expect((await client.call('factory.run', { ...query, ...bad })).ok).toBe(false)
  }
  expect(await client.call('factory.run', query)).toEqual({ ok: true, board: [], truncated: false })
  const draft = await client.call('factory.run', params)
  expect(draft.error).toBeUndefined()
  expect(parseFactoryRun(draft.run)).toMatchObject({ sessionId: session_id, stage: 'brief', status: 'running' })
  const { request_id } = await client.nextEvent('approval_request')
  expect(await client.call('factory.run', query)).toMatchObject({ ok: true, board: [{ sessionId: session_id, status: 'running' }] })
  expect(calls).toEqual([])
  expect(observer.eventsOf('approval_request')).toEqual([])
  expect((await observer.call('session.open', { session_key: key })).pending_interactions).toEqual([])
  expect(await observer.call('run.list', { session_key: key })).toMatchObject({ ok: true, attention: [], attention_total: 0 })
  expect((await observer.call('permission_response', { request_id, response: 'approve' })).ok).toBe(false)
  expect((await client.call('turn.submit', { session_key: key, text: 'Do not run' })).ok).toBe(false)
  expect((await client.call('session.delete', { session_id })).ok).toBe(false)
  expect((await client.call('permission_response', { request_id, response: 'approve' })).ok).toBe(true)
  const status = () => client.call('factory.run', { ...params, action: 'status' })
  let latest = parseFactoryRun((await status()).run)
  for (let i = 0; i < 80 && latest?.status === 'running'; i++) { await Bun.sleep(20); latest = parseFactoryRun((await status()).run) }
  expect(latest).toMatchObject({ stage: 'brief', status: 'ready', brief, title })
  const board = await client.call('factory.run', query)
  expect(board).toMatchObject({ ok: true, board: [{ title, id: latest?.id, sessionId: session_id, status: 'ready', total: 1 }], truncated: false })
  // The owner's window can name its jobs before opening one. Nobody else can.
  const names = { proof: 'owner' }
  expect(await client.call('factory.names', names)).toEqual({ ok: true, names: { [String(session_id)]: title } })
  expect((await client.call('factory.names', { proof: 'other' })).ok).toBe(false)
  const outside = new InMemoryDaemonClient(server)
  try { expect(await outside.call('factory.names', names)).toEqual({ ok: false, error: expect.any(String) }) } finally { outside.close() }
  expect(JSON.stringify(await observer.call('session.list', { scope: 'global' }))).not.toContain(title)
  for (const secret of [params.text, brief.outcome, brief.scope, brief.constraints, 'bun test']) expect(JSON.stringify(board)).not.toContain(secret)
  expect(calls).toEqual(['ListDir'])
  expect((await observer.call('factory.run', { ...params, action: 'status' })).ok).toBe(false)
  expect((await observer.call('session.status', { session_key: key })).ok).toBe(true)
  expect((await observer.call('session.active_list', {})).ok).toBe(true)
  expect((await observer.init(key, { project_dir: dir, resume_session_id: session_id })).factory_run).toBeUndefined()
  await runtime.flushSessions()
  expect((await runtime.listSavedSessions()).find(s => s.id === session_id)?.title).toBe('Darius Immortals')
  expect(await observer.call('session.list', { project_dir: dir })).toMatchObject({ ok: true, sessions: [{ title: 'Darius Immortals' }] })
  const publicData = JSON.stringify([runtime.sessionStatus(key)?.metadata, observer.frames, client.eventsOf('session_title')])
  for (const secret of [title, params.text, brief.outcome, brief.scope, brief.constraints]) expect(publicData).not.toContain(secret)
  runtime.evictSession(key)
  expect(runtime.sessionStatus(key)).toBeUndefined()
  const fresh = await connectClient()
  const other = await fresh.init('board-reader', init)
  expect(await fresh.call('factory.run', { ...query, session_key: 'board-reader', session_id: other.session_id })).toEqual(board)
  expect(runtime.sessionStatus(key)).toBeUndefined()
  runtime.evictSession('board-reader')
  const reopened = await fresh.init(key, { ...init, resume_session_id: session_id })
  expect(parseFactoryRun(reopened.factory_run)).toEqual(latest)
  expect(reopened.pending_interactions).toEqual([])
  expect((await fresh.call('slash', { command: '/branch Duplicate' })).ok).toBe(false)
  expect(runtime.listSessions()).toHaveLength(1)
}), 12_000)

test('Board caps newest jobs after merging, binds the workspace and discards a response if privacy changes', () => fixture(async ({ client, dir, runtime }, calls) => {
  const { session_id } = await client.init(key, { project_dir: dir, session_owned_turns: true, personalization_proof: 'owner' })
  const query = { session_key: key, session_id, proof: 'factory-owner', action: 'board' }
  const session = runtime.sessionStatus(key)
  if (!session) throw new Error('Missing reader')
  const rows = Array.from({ length: 101 }, (_, n) => ({ id: `run-${n}`, sessionId: `reader-${n}`, title: 'Test job', stage: 'build', status: 'running',
    message: 'Building', revision: 1, updatedAt: n, repairs: 0, passed: 0, total: 0, reviewsDone: 0, reviewsTotal: 0 } as const))
  let workspace = ''
  runtime.listSavedFactoryRows = async cwd => { workspace = cwd ?? ''; return rows }
  expect(await client.call('factory.run', query)).toEqual({ ok: true, board: rows.slice(1).reverse(), truncated: true })
  expect(workspace).toBe(session.cwd)
  runtime.listSavedFactoryRows = async () => { session.metadata.shared = true; return rows }
  const lost = await client.call('factory.run', query)
  expect(lost.ok).toBe(false)
  expect(lost.board).toBeUndefined()
  expect(calls).toEqual([])
}))

test('Factory insights and preferences use the private Desktop workspace and a separate preference revision', () => fixture(async ({ client, connectClient, dir, runtime }, calls) => {
  const { session_id } = await client.init(key, { project_dir: dir, session_owned_turns: true, personalization_proof: 'owner' })
  const session = runtime.sessionStatus(key)
  if (!session) throw new Error('Missing reader')
  const observer = await connectClient()
  await observer.init(key, { project_dir: dir, resume_session_id: session_id })
  const query = { action: 'insights', session_key: key, session_id, proof: 'factory-owner' }
  const rows = ['one', 'two'].map(id => ({ id, sessionId: `session-${id}`, title: 'Private job', stage: 'build', status: 'blocked',
    message: 'Needs attention', revision: 2, updatedAt: 10, repairs: 0, passed: 0, total: 1, reviewsDone: 0, reviewsTotal: 0, issues: ['runner'] } as const))
  let workspace = ''
  runtime.listSavedFactoryRows = async cwd => { workspace = cwd ?? ''; return rows }
  const initial = await client.call('factory.run', query)
  if (!isFactoryInsights(initial.insights)) throw new Error('Missing workspace insights')
  expect(initial).toMatchObject({ ok: true, insights: { preferences: { concurrency: 2 }, proposals: [{ recipe: 'earlyPreflight', count: 2 }] } })
  expect(workspace).toBe(session.cwd)
  expect(JSON.stringify(initial)).not.toContain('Private job')
  const change = { ...query, action: 'preference', revision: initial.insights.preferences.revision, change: { kind: 'concurrency', value: 1 } }
  for (const request of [query, change]) {
    expect((await observer.call('factory.run', request)).ok).toBe(false)
    for (const bad of [{ proof: 'owner' }, { session_id: 'other' }, { session_key: 'other' }]) {
      expect((await client.call('factory.run', { ...request, ...bad })).ok).toBe(false)
    }
  }
  expect((await client.call('factory.run', { ...change, revision: 2 })).ok).toBe(false)
  runtime.listSavedFactoryRows = async () => { session.metadata.shared = true; return rows }
  const denied = await client.call('factory.run', change)
  expect(denied.ok).toBe(false)
  expect(denied.insights).toBeUndefined()
  delete session.metadata.shared
  runtime.listSavedFactoryRows = async () => rows
  expect(await client.call('factory.run', query)).toEqual(initial)
  const saved = await client.call('factory.run', change)
  expect(saved).toMatchObject({ ok: true, insights: { preferences: { concurrency: 1 } } })
  expect((await client.call('factory.run', change)).ok).toBe(false)
  expect(await client.call('factory.run', query)).toEqual(saved)
  expect(session.extra.factory_v1).toBeUndefined()
  expect(calls).toEqual([])
  expect(JSON.stringify(observer.frames)).not.toContain(change.revision)
}))

test('Disconnect cancels a private Factory decision before lease expiry and reconnect never replays it', () => fixture(async ({ client, dir, connectClient }, calls, board) => {
  const init = { project_dir: dir, session_owned_turns: true, personalization_proof: 'owner' }
  const { session_id } = await client.init(key, init)
  const { token } = await client.call('connection.lease')
  expect(token).toBeString()
  const params = { session_key: key, session_id, proof: 'factory-owner' }
  expect((await client.call('factory.run', { ...params, action: 'draft', text: 'Add a button' })).ok).toBe(true)
  const { request_id } = await client.nextEvent('approval_request')
  if (typeof request_id !== 'string') throw new Error('Missing Factory approval ID')
  expect(board.pendingPermissionIds()).toEqual([request_id])
  client.close()
  await waitUntil(() => board.pendingPermissionIds().length === 0, 3_000, 10, 'Factory approval cancellation on disconnect')
  const replacement = await connectClient()
  expect((await replacement.call('connection.lease', { token, project_dir: dir })).ok).toBe(true)
  const untrusted = await replacement.init(key, { project_dir: dir, resume_session_id: session_id })
  expect(untrusted.pending_interactions).toEqual([])
  expect(JSON.stringify(untrusted.reconnect_events)).not.toContain(String(request_id))
  expect(untrusted.factory_run).toBeUndefined()
  expect((await replacement.call('factory.run', { ...params, action: 'status' })).ok).toBe(false)
  const restored = await replacement.init(key, { ...init, resume_session_id: session_id })
  const interrupted = parseFactoryRun(restored.factory_run)
  expect(interrupted).toMatchObject({ stage: 'brief', status: 'paused', interrupted: true })
  expect((await replacement.call('permission_response', { request_id, response: 'approve' })).ok).toBe(false)
  expect(replacement.eventsOf('approval_request')).toEqual([])
  expect(calls).toEqual([])
  // Only this newly authorized window can resume, and the tool needs a new decision.
  const resumed = await replacement.call('factory.run', { ...params, action: 'resume', id: interrupted!.id, revision: interrupted!.revision })
  expect(parseFactoryRun(resumed.run)).toMatchObject({ status: 'running' })
  expect((await replacement.nextEvent('approval_request')).request_id).not.toBe(request_id)
  expect(calls).toEqual([])
}))

test('A replacement initialization cannot inherit a pending Factory decision or restart it', () => fixture(async ({ client, dir }, calls) => {
  const init = { project_dir: dir, session_owned_turns: true, personalization_proof: 'owner' }
  const { session_id } = await client.init(key, init)
  const params = { session_key: key, session_id, proof: 'factory-owner' }
  expect((await client.call('factory.run', { ...params, action: 'draft', text: 'Add a button' })).ok).toBe(true)
  const { request_id } = await client.nextEvent('approval_request')
  const lost = await client.init(key, { project_dir: dir, resume_session_id: session_id })
  expect(lost.pending_interactions).toEqual([])
  expect(lost.factory_run).toBeUndefined()
  expect((await client.call('permission_response', { request_id, response: 'approve' })).ok).toBe(false)
  const restored = await client.init(key, { ...init, resume_session_id: session_id })
  let latest = parseFactoryRun(restored.factory_run)
  for (let i = 0; i < 80 && latest?.status === 'running'; i++) {
    await Bun.sleep(20)
    latest = parseFactoryRun((await client.call('factory.run', { ...params, action: 'status' })).run)
  }
  expect(latest).toMatchObject({ stage: 'brief', status: 'paused', interrupted: true })
  expect(calls).toEqual([])
  expect(client.eventsOf('approval_request')).toHaveLength(1)
}))

test('A Factory job stays pinned while the previous window detaches and workers drain', async () => {
  let release = () => {}, started = 0
  const pending = new Promise<void>(resolve => { release = resolve })
  await fixture(async ({ client, dir, runtime }) => {
    try {
      const { session_id } = await client.init(key, { project_dir: dir, session_owned_turns: true, personalization_proof: 'owner' })
      if (typeof session_id !== 'string') throw new Error('Missing Factory session ID')
      const draft = await client.call('factory.run', { session_key: key, session_id, proof: 'factory-owner', action: 'draft', text: 'Add a button' })
      expect(draft.ok).toBe(true)
      await waitUntil(() => started === 2)
      await client.init('another-thread', { project_dir: dir })
      expect(await runtime.evictIdleSessions({ maxLoaded: 1 })).not.toContain(session_id)
      expect(runtime.sessionStatus(key)?.id).toBe(session_id)
    } finally { release() }
  }, () => { started++; return pending })
})

test('Stop clears the pending approval without running the tool or emitting a chat turn', () => fixture(async ({ client, dir }, calls) => {
  const { session_id } = await client.init(key, { project_dir: dir, session_owned_turns: true, personalization_proof: 'owner' })
  const params = { session_key: key, session_id, proof: 'factory-owner' }
  const run = parseFactoryRun((await client.call('factory.run', { ...params, action: 'draft', text: 'Add a button' })).run)
  expect(run?.status).toBe('running')
  const { request_id } = await client.nextEvent('approval_request')
  expect((await client.call('factory.run', { ...params, action: 'stop', id: run?.id, revision: run?.revision })).ok).toBe(true)
  expect(await client.nextEvent('approval_response')).toMatchObject({ request_id, response: 'reject' })
  expect((await client.call('permission_response', { request_id, response: 'approve' })).ok).toBe(false)
  expect(calls).toEqual([])
  expect(client.eventsOf('turn_end')).toEqual([])
}))
