// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { afterEach, expect, test } from 'bun:test'
import { join } from 'node:path'

import { ProfileStore } from '../src/bridge/profiles.js'
import { LocalSuperagent } from '../src/daemon/localSuperagent.js'
import { disposeAll, registerCleanup, tempDir } from './hubHarness.js'

afterEach(disposeAll)

const until = async (done: () => boolean): Promise<void> => {
  for (let i = 0; i < 300 && !done(); i += 1) await Bun.sleep(10)
  expect(done()).toBe(true)
}

/** Superagent after the owner asked for a task and it was started. `reports` holds each wake-up about that task. */
async function delegated() {
  const root = await tempDir('xh-task-report-'), profiles = new ProfileStore(join(root, 'profiles.json'))
  profiles.save({ name: 'openrouter', provider: 'openrouter', apiKey: 'k', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true })
  const sessions: Record<string, unknown>[] = [], events: Record<string, unknown>[] = [], reports: string[] = [], troubles: string[] = []
  const later = { ms: 0 }, outage = { on: false }
  let calls = 0
  const usage = { input_tokens: 1, output_tokens: 1 }
  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent.sqlite'), hostname: 'test-mac', profiles, taskPollMs: 60_000, persona: 'Test persona', clock: () => Date.now() + later.ms,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions }],
    callLocalRpc: async (method, params) => {
      if (method === 'session.active_list') return { ok: true, sessions }
      if (method !== 'session.open') return { ok: true }
      const key = String(params.session_key)
      sessions.push({ id: 'worker-1', key, title: 'Fix the build', status: 'idle', model: 'anthropic/claude-sonnet-4' })
      return { ok: true, session: { id: 'worker-1', key } }
    },
    completeModel: async params => {
      calls += 1
      if (calls === 1) return { ok: true, text: '', tool_calls: [{ id: 't1', name: 'task_start', arguments: JSON.stringify({ workspace_id: 'local', text: 'Fix the build' }) }], usage }
      const last = JSON.stringify((Array.isArray(params.messages) ? params.messages : []).at(-1))
      if (outage.on) return { ok: false, error: 'provider unavailable' }
      if (last.includes('task_report')) reports.push(last)
      if (last.includes('task_trouble')) troubles.push(last)
      return { ok: true, text: calls === 2 ? 'Started it.' : 'Here is how it went.', tool_calls: [], usage }
    },
    broadcast: (_type, payload) => { events.push(payload) },
  })
  registerCleanup(() => agent.close())
  const messages = () => events.flatMap(e => e.kind === 'message' ? [String((e.message as { text?: string }).text)] : [])
  const said = (text: string) => messages().includes(text)
  agent.open({})
  await agent.control({ autopilot: { enabled: true, mode: 'auto' } })
  await agent.send({ text: 'Get the build fixed.' })
  await until(() => said('Started it.'))
  const notify = (type: string, payload: Record<string, unknown> = {}) => agent.notifyWorkspaceEvent({ workspace_id: 'local', session_id: 'worker-1', type, payload })
  /** Every saved notice, including those in the shared feed, which the private chat does not show. */
  const notices = () => {
    const db = new Database(join(root, 'local-superagent.sqlite'), { readonly: true })
    try { return db.query<{ text: string }, []>("SELECT text FROM hub_supervisor_messages WHERE role='system'").all().map(m => m.text) } finally { db.close() }
  }
  /** Who may read a saved notice. Null means everyone in its thread. */
  const readers = (part: string) => {
    const db = new Database(join(root, 'local-superagent.sqlite'), { readonly: true })
    try { return db.query<{ audience: string | null }, [string]>('SELECT audience FROM hub_supervisor_messages WHERE instr(text,?)>0').all(part).map(m => m.audience) } finally { db.close() }
  }
  const supervisor = agent['supervisor'], thread = agent['threadId'], owner = supervisor.threads.get(thread)!.ownerId!
  return { agent, sessions, reports, troubles, messages, notices, said, notify, later, outage, readers, abilities: supervisor.abilities, scope: { owner, thread, workspace: 'local' } }
}

test('a task Superagent started reports back once when it finishes', async () => {
  const t = await delegated()
  t.notify('turn_begin')
  await Bun.sleep(50)
  expect(t.reports).toHaveLength(0)
  t.notify('turn_end', { stop_reason: 'end_turn' })
  await until(() => t.said('Here is how it went.'))
  expect(t.reports).toHaveLength(1)
  expect(t.reports[0]).toContain('worker-1'); expect(t.reports[0]).toContain('finished')
  // The same end seen again by the task poller is not a second report.
  t.notify('turn_end', { stop_reason: 'end_turn' })
  await Bun.sleep(100)
  expect(t.reports).toHaveLength(1)
})

test('a task Superagent started reports back when it fails', async () => {
  const t = await delegated()
  t.notify('turn_begin'); t.notify('turn_end', { error: 'provider unavailable' })
  await until(() => t.reports.length > 0)
  expect(t.reports[0]).toContain('error')
})

test('a report that meets a model outage is sent once the model is back', async () => {
  const t = await delegated()
  t.outage.on = true
  t.notify('turn_begin'); t.notify('turn_end', { stop_reason: 'end_turn' })
  await until(() => t.messages().some(text => text.includes('could not reach its model')))
  await t.abilities.wakes.drain()
  expect(t.reports).toHaveLength(0)
  t.outage.on = false; t.later.ms = 2 * 60_000
  await t.abilities.wakes.drain()
  expect(t.reports).toHaveLength(1); expect(t.reports[0]).toContain('worker-1')
})

test('a job that ends while Superagent is paused is reviewed after Resume', async () => {
  const t = await delegated(), { jobs, wakes } = t.abilities
  t.sessions.push({ id: 'mine', key: 'mine', title: 'Mine', status: 'idle', model: 'anthropic/claude-sonnet-4' })
  const job = jobs.create(t.scope, { objective: 'Tidy the docs', criteria: ['tidy'] })
  jobs.attachTask(t.scope, job.id, 'mine', 'worker')
  const reviews = () => wakes.list(t.scope).filter(w => w.reason.includes(job.id))
  await t.agent.control({ paused: true })
  for (const type of ['turn_begin', 'turn_end']) t.agent.notifyWorkspaceEvent({ workspace_id: 'local', session_id: 'mine', type, payload: {} })
  await Bun.sleep(50)
  expect(reviews()).toMatchObject([{ state: 'pending' }])
  await t.agent.control({ paused: false })
  await until(() => reviews()[0]?.state === 'delivered')
  expect(reviews()).toHaveLength(1)
})

test('a failure named only by its stop reason is not reported as finished', async () => {
  const t = await delegated()
  t.notify('turn_begin'); t.notify('turn_end', { cancelled: false, stop_reason: 'provider_failed' })
  await until(() => t.reports.length > 0)
  expect(t.reports[0]).toContain('stopped with an error'); expect(t.reports[0]).not.toContain('you started finished')
})

test('a started task that repeats itself wakes Superagent once, and still reports when it finishes', async () => {
  const t = await delegated()
  t.notify('turn_begin')
  for (let i = 0; i < 8; i += 1) t.notify('tool_call', { id: `c${i}`, name: 'ReadFile', arguments: '{"file_path":"a.ts"}' })
  await until(() => t.troubles.length > 0)
  await Bun.sleep(50)
  expect(t.troubles).toHaveLength(1)
  expect(t.troubles[0]).toContain('worker-1'); expect(t.troubles[0]).toContain('ReadFile was called 5 times')
  expect(t.reports).toHaveLength(0)
  t.notify('turn_end', { stop_reason: 'completed' })
  await until(() => t.reports.length > 0)
  expect(t.reports[0]).toContain('finished')
})

test('a task the owner stopped is not reported', async () => {
  const t = await delegated()
  t.notify('turn_begin'); t.notify('turn_end', { cancelled: true, stop_reason: 'aborted' })
  await Bun.sleep(100)
  expect(t.reports).toHaveLength(0)
})

test('a task with a goal is reported when the goal settles, not after each round', async () => {
  const t = await delegated()
  for (let round = 0; round < 2; round += 1) {
    t.notify('turn_begin'); t.notify('status_update', { goal: 'Fix it', goal_phase: 'active' }); t.notify('turn_end', { stop_reason: 'completed' })
  }
  await Bun.sleep(100)
  expect(t.reports).toHaveLength(0)
  // A failed round blocks the goal only after its turn has ended.
  t.notify('status_update', { goal: 'Fix it', goal_phase: 'blocked' })
  await until(() => t.reports.length > 0)
  expect(t.reports).toHaveLength(1)
  expect(t.reports[0]).toContain('blocked goal')
})

test('Autopilot leaves the ending of a reported task to its report, and still handles other tasks', async () => {
  const t = await delegated()
  const woke = () => t.notices().filter(text => text.startsWith('Autopilot: woke for a finished goal'))
  t.notify('turn_begin'); t.notify('status_update', { goal: 'Fix it', goal_phase: 'active' }); t.notify('turn_end', { stop_reason: 'completed' })
  t.notify('status_update', { goal: 'Fix it', goal_phase: 'complete' })
  await until(() => t.reports.length > 0)
  await Bun.sleep(50)
  expect(t.reports).toHaveLength(1); expect(woke()).toHaveLength(0)
  t.sessions.push({ id: 'mine', key: 'mine', title: 'Mine', status: 'idle', model: 'anthropic/claude-sonnet-4' })
  for (const goal_phase of ['active', 'complete']) t.agent.notifyWorkspaceEvent({ workspace_id: 'local', session_id: 'mine', type: 'status_update', payload: { goal: 'Mine', goal_phase } })
  await until(() => woke().length > 0)
})

test('a waiting task posts one plain message, and still reports when it finishes', async () => {
  const t = await delegated()
  await t.agent.control({ autopilot: { enabled: false } })
  const waiting = () => t.messages().filter(text => text.includes('is waiting for your answer'))
  const question = { id: 'q1', questions: [{ id: 'answer', question: 'Which branch?', options: [] }] }
  t.notify('turn_begin'); t.notify('question_request', question); t.notify('question_request', question)
  await until(() => waiting().length > 0)
  expect(waiting()).toEqual(['“Fix the build” is waiting for your answer. Open the task to respond.'])
  // The task may have been started from a thread that other people can read.
  expect(t.readers('is waiting for your answer')).toEqual([JSON.stringify([t.scope.owner])])
  expect(t.reports).toHaveLength(0)
  t.notify('turn_end', { stop_reason: 'completed' })
  await until(() => t.reports.length > 0)
  expect(t.reports[0]).toContain('finished')
})

test('a question that Superagent is already reviewing gets no second message', async () => {
  const t = await delegated()
  await t.agent.control({ autopilot: { enabled: false } })
  t.notify('turn_begin'); t.notify('question_request', { id: 'q1', superagent_review: 'reviewing' })
  await Bun.sleep(50)
  expect(t.messages().filter(text => text.includes('is waiting for your'))).toHaveLength(0)
})

/** A linked computer whose tasks are only seen by asking for its list. `boot` starts Superagent on the same saved data. */
async function linked() {
  const root = await tempDir('xh-task-report-linked-'), profiles = new ProfileStore(join(root, 'profiles.json'))
  profiles.save({ name: 'openrouter', provider: 'openrouter', apiKey: 'k', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true })
  const reports: string[] = [], usage = { input_tokens: 1, output_tokens: 1 }, id = 'ssh:away:0123456789ab'
  /** `onSubmit` is how the task's row looks once the task was sent. */
  const remote: { row?: Record<string, unknown>; onSubmit: Record<string, unknown>; later: number } = { onSubmit: {}, later: 0 }
  let started = false
  const boot = () => {
    const agent = new LocalSuperagent({
      databasePath: join(root, 'local-superagent.sqlite'), hostname: 'test-mac', profiles, taskPollMs: 20, persona: 'Test persona', clock: () => Date.now() + remote.later,
      listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions: [] }],
      callLocalRpc: async () => ({ ok: true }),
      callRemoteRpc: async (_socket, method, params) => {
        if (method === 'session.active_list') return { ok: true, sessions: remote.row ? [{ ...remote.row }] : [] }
        if (method === 'session.open') {
          remote.row = { id: 'far-1', key: String(params.session_key), title: 'Train it', status: 'idle', turn_count: 0, model: 'anthropic/claude-sonnet-4' }
          return { ok: true, session: { id: 'far-1', key: String(params.session_key) } }
        }
        if (method === 'turn.submit') Object.assign(remote.row!, remote.onSubmit)
        return { ok: true }
      },
      completeModel: async params => {
        if (!started) {
          started = true
          return { ok: true, text: '', tool_calls: [{ id: 't1', name: 'task_start', arguments: JSON.stringify({ workspace_id: id, text: 'Train it' }) }], usage }
        }
        const last = JSON.stringify((Array.isArray(params.messages) ? params.messages : []).at(-1))
        if (last.includes('task_report')) reports.push(last)
        return { ok: true, text: 'Noted.', tool_calls: [], usage }
      },
      broadcast: () => undefined,
    })
    registerCleanup(() => agent.close())
    agent.syncRemoteWorkspaces({ workspaces: [{ id, label: 'Away', host: 'away', project_dir: '/srv/away', socket_path: '/tmp/away.sock' }] })
    return agent
  }
  return { remote, reports, boot }
}

test('a linked task that starts and ends between two checks is still reported, once', async () => {
  const t = await linked()
  t.remote.onSubmit = { turn_count: 1, last_stop_reason: 'completed' }
  const agent = t.boot()
  agent.open({})
  await agent.send({ text: 'Train it over there.' })
  await until(() => t.reports.length > 0)
  expect(t.reports[0]).toContain('far-1'); expect(t.reports[0]).toContain('finished')
  await Bun.sleep(150)
  expect(t.reports).toHaveLength(1)
})

test('a linked task that failed between two checks is reported as failed', async () => {
  const t = await linked()
  t.remote.onSubmit = { turn_count: 1, last_stop_reason: 'provider_failed' }
  const agent = t.boot()
  agent.open({})
  await agent.send({ text: 'Train it over there.' })
  await until(() => t.reports.length > 0)
  expect(t.reports[0]).toContain('stopped with an error')
})

test('a linked task that ends after a restart is reported although no screen was opened', async () => {
  const t = await linked()
  t.remote.onSubmit = { turn_count: 1, status: 'working', active_turn_id: 'turn-1' }
  const first = t.boot()
  first.open({})
  await first.send({ text: 'Train it over there.' })
  await until(() => t.remote.row?.status === 'working')
  await Bun.sleep(50); first.close()
  t.boot()
  await Bun.sleep(100)
  expect(t.reports).toHaveLength(0)
  Object.assign(t.remote.row!, { status: 'idle', active_turn_id: '', last_stop_reason: 'completed' })
  await until(() => t.reports.length > 0)
  expect(t.reports[0]).toContain('finished')
})

test('a linked task that shows no sign of having run is reported as unconfirmed, and only after a while', async () => {
  const t = await linked(), agent = t.boot()
  agent.open({})
  await agent.send({ text: 'Train it over there.' })
  await until(() => t.remote.row !== undefined)
  await Bun.sleep(150)
  expect(t.reports).toHaveLength(0)
  t.remote.later = 6 * 60_000
  await until(() => t.reports.length > 0)
  expect(t.reports[0]).toContain('could not be confirmed'); expect(t.reports[0]).not.toContain('you started finished')
})

test('a linked task with an active goal is reported when the goal completes', async () => {
  const t = await linked()
  t.remote.onSubmit = { turn_count: 1, last_stop_reason: 'completed', goal: 'Train it', goal_phase: 'active' }
  const agent = t.boot()
  agent.open({})
  await agent.send({ text: 'Train it over there.' })
  await until(() => t.remote.row?.turn_count === 1)
  await Bun.sleep(150)
  expect(t.reports).toHaveLength(0)
  Object.assign(t.remote.row!, { turn_count: 2, goal_phase: 'complete' })
  await until(() => t.reports.length > 0)
  expect(t.reports[0]).toContain('finished')
})

test('a task the owner started is not reported', async () => {
  const t = await delegated()
  t.sessions.push({ id: 'mine', key: 'mine', title: 'Mine', status: 'idle', model: 'anthropic/claude-sonnet-4' })
  t.agent.notifyWorkspaceEvent({ workspace_id: 'local', session_id: 'mine', type: 'turn_end', payload: {} })
  await Bun.sleep(100)
  expect(t.reports).toHaveLength(0)
})
