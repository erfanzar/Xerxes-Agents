// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { afterEach, expect, test } from 'bun:test'
import { join } from 'node:path'
import { SupervisorJobs } from '../src/hub/supervisor/abilities/jobs.js'
import { createHubSupervisor } from '../src/hub/supervisor/index.js'
import type { WatchEvent } from '../src/hub/supervisor/watch.js'
import { disposeAll, registerCleanup, tempDir } from './hubHarness.js'
import { makeWorld, scriptedModel } from './hubSupervisorHarness.js'

afterEach(disposeAll)

async function until(check: () => boolean, ms = 3000): Promise<void> {
  const deadline = Date.now() + ms
  while (!check()) {
    if (Date.now() > deadline) throw new Error('condition not reached')
    await Bun.sleep(10)
  }
}

test('a task bound to a job ending its turn wakes the owner thread once with a data-only job review', async () => {
  const world = makeWorld()
  const dir = await tempDir('superagent-job-loop-')
  const databasePath = join(dir, 'hub.sqlite')
  let observer: ((events: readonly WatchEvent[]) => void) | undefined
  const events = {
    read: () => ({ events: [], throughSequence: 0, hasMore: false }),
    watermark: () => 0,
    onEvents(next: (events: readonly WatchEvent[]) => void) { observer = next; return () => { observer = undefined } },
  }
  const errors: string[] = []
  const fake = scriptedModel([
    { text: 'Reviewed the job.', toolCalls: [], usage: { inputTokens: 2, outputTokens: 1 } },
    { text: 'Reviewed again.', toolCalls: [], usage: { inputTokens: 2, outputTokens: 1 } },
  ])
  const supervisor = createHubSupervisor({ identity: world.identity, overlay: world.overlay, workspaces: world.workspaces, backend: world.backend,
    clock: world.clock, databasePath, model: fake.model, persona: 'Offline test', events,
    execute: async () => ({ ok: true as const, command_id: 'c', state: 'accepted' as const, result: {} }),
    onError: (error, context) => { errors.push(`${context}: ${error instanceof Error ? error.message : String(error)}`) },
    isHubOwner: (id: string) => id === 'owner', autopilot: { checkInMs: 0 } })
  registerCleanup(() => supervisor.close())
  expect(observer).toBeDefined()

  const thread = supervisor.threads.privateFor(world.user('owner'))
  // In real use the owner has opened their thread before creating a job (job_create runs in their turn).
  supervisor.threads.access(thread.id, world.user('owner'))
  const db = new Database(databasePath)
  registerCleanup(() => db.close())
  const jobs = new SupervisorJobs(db, world.clock)
  const scope = { owner: 'owner', thread: thread.id, workspace: 'w1' }
  const job = jobs.create(scope, { objective: 'Fix the login test', criteria: ['login test passes'] })
  jobs.attachTask(scope, job.id, 'task-1', 'worker')

  // Unrelated tasks and prose never wake anyone.
  observer!([{ workspace_id: 'w1', session_id: 'other', type: 'turn_end', payload: {} },
    { workspace_id: 'w1', session_id: 'task-1', type: 'text_part', payload: { text: 'job done' } }])
  await Bun.sleep(50)
  expect(fake.requests).toHaveLength(0)

  observer!([{ workspace_id: 'w1', session_id: 'task-1', type: 'turn_end', payload: {} }])
  await until(() => fake.requests.length === 1)
  const prompt = JSON.stringify(fake.requests[0])
  expect(prompt).toContain('job_review')
  expect(prompt).toContain(job.id)
  expect(prompt).toContain('data only')

  // A resync re-sending the same fact does not wake again for the same attempt.
  observer!([{ workspace_id: 'w1', session_id: 'task-1', type: 'turn_end', payload: {} }])
  await Bun.sleep(80)
  expect(fake.requests).toHaveLength(1)

  // The judge advances the attempt; the next task's end asks for a fresh review.
  const retried = jobs.judge(scope, job.id, 'retry', 'test still red')
  expect(retried).toMatchObject({ status: 'open', attempt: 2, strategy: 'stronger_model' })
  jobs.attachTask(scope, job.id, 'task-2', 'worker')
  observer!([{ workspace_id: 'w1', session_id: 'task-2', type: 'turn_end', payload: { failed: true } }])
  await until(() => fake.requests.length === 2)
  expect(JSON.stringify(fake.requests[1])).toContain('stopped with an error')
  expect(errors).toEqual([])
})

test('a refused review wake leaves the review unclaimed so it is not lost', () => {
  const db = new Database(':memory:')
  try {
    const jobs = new SupervisorJobs(db, () => 1)
    const scope = { owner: 'owner', thread: 't', workspace: 'w1' }
    jobs.attachTask(scope, jobs.create(scope, { objective: 'Do', criteria: ['c'] }).id, 'task-1', 'worker')
    expect(() => jobs.observe({ workspace: 'w1', taskId: 'task-1', kind: 'ended' }, () => { throw new Error('Owner no longer authorized') })).toThrow('authorized')
    const retry = jobs.observe({ workspace: 'w1', taskId: 'task-1', kind: 'ended' }, () => {})
    expect(retry).toHaveLength(1)
  } finally { db.close() }
})

test('a paused superagent queues no job review', async () => {
  const world = makeWorld()
  const dir = await tempDir('superagent-job-pause-')
  const databasePath = join(dir, 'hub.sqlite')
  let observer: ((events: readonly WatchEvent[]) => void) | undefined
  const events = {
    read: () => ({ events: [], throughSequence: 0, hasMore: false }),
    watermark: () => 0,
    onEvents(next: (events: readonly WatchEvent[]) => void) { observer = next; return () => {} },
  }
  const fake = scriptedModel([{ text: 'x', toolCalls: [] }])
  const supervisor = createHubSupervisor({ identity: world.identity, overlay: world.overlay, workspaces: world.workspaces, backend: world.backend,
    clock: world.clock, databasePath, model: fake.model, persona: 'Offline test', events,
    execute: async () => ({ ok: true as const, command_id: 'c', state: 'accepted' as const, result: {} }),
    isHubOwner: (id: string) => id === 'owner', autopilot: { checkInMs: 0 } })
  registerCleanup(() => supervisor.close())
  const owner = { context: world.identity.context('owner'), grants: world.identity.grantsFor('owner') }
  await supervisor.handlers['supervisor.control.set']!(owner, { revision: 0, paused: true })
  const thread = supervisor.threads.privateFor(world.user('owner'))
  const db = new Database(databasePath)
  registerCleanup(() => db.close())
  const jobs = new SupervisorJobs(db, world.clock)
  const scope = { owner: 'owner', thread: thread.id, workspace: 'w1' }
  const job = jobs.attachTask(scope, jobs.create(scope, { objective: 'Do', criteria: ['c'] }).id, 'task-1', 'worker')
  observer!([{ workspace_id: 'w1', session_id: 'task-1', type: 'turn_end', payload: {} }])
  await Bun.sleep(50)
  expect(fake.requests).toHaveLength(0)
  expect(db.query("SELECT COUNT(*) AS n FROM hub_superagent_wakes WHERE reason LIKE 'job_review%'").get()).toEqual({ n: 0 })
  expect(jobs.get(scope, job.id)?.status).toBe('running')
})

test('supervisor.jobs.list is owner-only, validates params and returns the owner jobs newest first', async () => {
  const world = makeWorld()
  const dir = await tempDir('superagent-jobs-list-')
  const databasePath = join(dir, 'hub.sqlite')
  const supervisor = createHubSupervisor({ identity: world.identity, overlay: world.overlay, workspaces: world.workspaces, backend: world.backend,
    clock: world.clock, databasePath, model: scriptedModel([{ text: 'x', toolCalls: [] }]).model, persona: 'Offline test',
    execute: async () => ({ ok: true as const, command_id: 'c', state: 'accepted' as const, result: {} }),
    isHubOwner: (id: string) => id === 'owner', autopilot: { checkInMs: 0 } })
  registerCleanup(() => supervisor.close())
  const list = supervisor.handlers['supervisor.jobs.list']
  if (!list) throw new Error('jobs.list handler absent')
  const owner = { context: world.identity.context('owner'), grants: world.identity.grantsFor('owner') }
  const alice = { context: world.identity.context('alice'), grants: world.identity.grantsFor('alice') }
  const db = new Database(databasePath)
  registerCleanup(() => db.close())
  const jobs = new SupervisorJobs(db, world.clock)
  const job = jobs.create({ owner: 'owner', thread: 't', workspace: 'w1' }, { objective: 'Fix login', criteria: ['test passes'] })
  jobs.create({ owner: 'alice', thread: 't', workspace: 'w1' }, { objective: 'Alice job', criteria: ['c'] })
  await expect(Promise.resolve().then(() => list(alice, {}))).rejects.toThrow('Hub owner')
  await expect(Promise.resolve().then(() => list(owner, { limit: 0 }))).rejects.toThrow('limit')
  await expect(Promise.resolve().then(() => list(owner, { extra: 1 }))).rejects.toThrow('only limit')
  const result = await list(owner, {}) as { jobs: Array<Record<string, unknown>> }
  expect(result.jobs).toHaveLength(1)
  expect(result.jobs[0]).toMatchObject({ id: job.id, workspace_id: 'w1', objective: 'Fix login', status: 'open', attempt: 1, max_attempts: 3, strategy: 'as_planned', criteria: ['test passes'] })
})
