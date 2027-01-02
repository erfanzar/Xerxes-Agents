// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { afterEach, expect, test } from 'bun:test'
import { JOB_STRATEGY_LADDER, SupervisorJobs, parseVerifierReport, verifierPrompt, VERIFIER_PRESET } from '../src/hub/supervisor/abilities/jobs.js'
import { SuperagentAbilities } from '../src/hub/supervisor/abilities/service.js'
import { createSupervisorToolRegistry, TURN_METADATA_KEY } from '../src/hub/supervisor/tools.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { disposeAll } from './hubHarness.js'
import { makeWorld, toolCall } from './hubSupervisorHarness.js'

afterEach(disposeAll)

const scope = { owner: 'owner', thread: 'private-owner', workspace: 'w1' }

test('a job persists objective, criteria and attempts across instances and stays scoped to its owner and workspace', () => {
  const db = new Database(':memory:')
  try {
    const first = new SupervisorJobs(db, () => 100)
    const job = first.create(scope, { objective: 'Fix the flaky login test', criteria: ['login.test.ts passes 5 runs in a row'] })
    expect(job).toMatchObject({ status: 'open', attempt: 1, maxAttempts: 3, strategy: 'as_planned', taskId: null, evidence: [] })
    const second = new SupervisorJobs(db, () => 200); expect(second.get(scope, job.id)?.criteria).toEqual(['login.test.ts passes 5 runs in a row'])
    expect(second.get({ ...scope, owner: 'other' }, job.id)).toBeUndefined(); expect(second.get({ ...scope, workspace: 'w2' }, job.id)).toBeUndefined()
    expect(second.listForOwner('owner').map(row => row.id)).toEqual([job.id])
    expect(() => second.create(scope, { objective: 'x', criteria: [] })).toThrow('criteria')
    expect(() => second.create(scope, { objective: 'x', criteria: ['a'], maxAttempts: 9 })).toThrow('max_attempts')
  } finally { db.close() }
})

test('retry walks the strategy ladder and escalates when attempts run out; done and cancel close the job', () => {
  const db = new Database(':memory:')
  try {
    const jobs = new SupervisorJobs(db, () => 1); let job = jobs.create(scope, { objective: 'Ship it', criteria: ['tests pass'], maxAttempts: 3 })
    job = jobs.attachTask(scope, job.id, 't1', 'worker'); expect(job.status).toBe('running'); job = jobs.judge(scope, job.id, 'retry', 'tests still red')
    expect(job).toMatchObject({ status: 'open', attempt: 2, strategy: JOB_STRATEGY_LADDER[1], taskId: null })
    job = jobs.attachTask(scope, job.id, 't2', 'worker'); job = jobs.judge(scope, job.id, 'retry', 'still red')
    expect(job).toMatchObject({ status: 'open', attempt: 3, strategy: JOB_STRATEGY_LADDER[2] }); job = jobs.attachTask(scope, job.id, 't3', 'worker')
    job = jobs.judge(scope, job.id, 'retry', 'red again'); expect(job).toMatchObject({ status: 'escalated', attempt: 3, strategy: 'ask_owner' })
    expect(job.evidence.map(e => e.verdict)).toEqual(['retry', 'retry', 'retry'])
    expect(() => jobs.judge(scope, job.id, 'done', 'late')).toThrow('already escalated')
    expect(() => jobs.attachTask(scope, job.id, 't4', 'worker')).toThrow('no more tasks')
    const other = jobs.create(scope, { objective: 'Other', criteria: ['c'] }); expect(jobs.judge(scope, other.id, 'done', 'checked').status).toBe('done')
    const third = jobs.create(scope, { objective: 'Third', criteria: ['c'] }); expect(jobs.cancel(scope, third.id).status).toBe('cancelled')
    expect(jobs.list(scope, false)).toHaveLength(0)
  } finally { db.close() }
})

test('a task event asks for one review per attempt and role, ignores unrelated tasks, and re-arms after a new attach', () => {
  const db = new Database(':memory:')
  try {
    const jobs = new SupervisorJobs(db, () => 1)
    const job = jobs.attachTask(scope, jobs.create(scope, { objective: 'Do', criteria: ['c'] }).id, 't1', 'worker')
    expect(jobs.observe({ workspace: 'w1', taskId: 'other', kind: 'ended' })).toEqual([])
    expect(jobs.observe({ workspace: 'w2', taskId: 't1', kind: 'ended' })).toEqual([])
    const reviews = jobs.observe({ workspace: 'w1', taskId: 't1', kind: 'ended' }); expect(reviews).toHaveLength(1)
    expect(reviews[0]?.reason).toContain('job_review'); expect(reviews[0]?.reason).toContain('worker task')
    expect(jobs.observe({ workspace: 'w1', taskId: 't1', kind: 'ended' })).toEqual([]); jobs.attachTask(scope, job.id, 'v1', 'verifier')
    expect(jobs.observe({ workspace: 'w1', taskId: 'v1', kind: 'failed' })[0]?.reason).toContain('verifier task'); jobs.judge(scope, job.id, 'done', 'verified')
    expect(jobs.observe({ workspace: 'w1', taskId: 'v1', kind: 'ended' })).toEqual([])
  } finally { db.close() }
})

test('only typed events of a linked task count for a job; prose, session-less and unrelated events do not', () => {
  const db = new Database(':memory:')
  try {
    const jobs = new SupervisorJobs(db, () => 1)
    jobs.attachTask(scope, jobs.create(scope, { objective: 'Do', criteria: ['c'] }).id, 't1', 'worker')
    const follow = (type: string, payload: Readonly<Record<string, unknown>>, session: { session_id?: string } = { session_id: 't1' }) => jobs.follow({ workspace_id: 'w1', ...session, type, payload })
    expect(follow('turn_end', {})).toBe('ended')
    expect(follow('turn_end', { error: 'boom' })).toBe('failed')
    expect(follow('status_update', { goal_phase: 'blocked' })).toBe('blocked')
    expect(follow('text_part', { text: 'job done!' })).toBeUndefined()
    expect(follow('turn_end', {}, {})).toBeUndefined()
    expect(follow('turn_end', {}, { session_id: 'other' })).toBeUndefined()
  } finally { db.close() }
})

test('verifier reports parse only a well-formed final json block, and a contradictory pass is a fail', () => {
  const pass = 'Checked.\n```json\n{"verdict":"pass","checks":[{"criterion":"tests pass","pass":true,"evidence":"12 passed"}]}\n```'
  expect(parseVerifierReport(pass)).toMatchObject({ verdict: 'pass', checks: [{ evidence: '12 passed' }] })
  const contradictory = '```json\n{"verdict":"pass","checks":[{"criterion":"a","pass":false,"evidence":"red"}]}\n```'
  expect(parseVerifierReport(contradictory).verdict).toBe('fail'); expect(parseVerifierReport('all good, trust me').verdict).toBe('unreadable')
  expect(parseVerifierReport('```json\n{"verdict":"pass","checks":[]}\n```').verdict).toBe('unreadable')
  expect(parseVerifierReport('```json\nnot json\n```').verdict).toBe('unreadable'); const prompt = verifierPrompt({ objective: 'Ship', criteria: ['a', 'b'] })
  expect(prompt).toContain('without changing anything'); expect(prompt).toContain('2. b'); expect(VERIFIER_PRESET).toBe('reviewer')
})

test('job tools run through the supervisor registry, audit, and refuse done without a passing verifier report', async () => {
  const world = makeWorld(); const audit: string[] = []
  const abilities = new SuperagentAbilities({ db: world.db, clock: world.clock, backend: world.backend,
    authorized: owner => owner === 'owner', deliver: async () => {}, audit: async action => { audit.push(action) } })
  try {
    const registry = createSupervisorToolRegistry({ ...world, abilities }); const names = registry.definitions().map(definition => definition.function.name)
    for (const name of ['job_create', 'job_list', 'job_attach', 'job_judge', 'job_cancel']) expect(names).toContain(name)
    const privateThread = world.threads.privateFor(world.user('owner'))
    const turn = { threadId: privateThread.id, requester: world.user('owner'), reader: world.reader('owner', privateThread.id), denial: undefined }
    const run = async (name: string, args: JsonObject): Promise<Record<string, unknown>> =>
      JSON.parse(await registry.execute(toolCall(name, args), { metadata: { [TURN_METADATA_KEY]: turn } }))
    const created = await run('job_create', { workspace_id: 'w1', objective: 'Fix login', criteria: ['login test passes'] })
    const job = created.job as { id: string }; expect(created.verifier_preset).toBe('reviewer')
    expect(String(created.verifier_prompt)).toContain('login test passes')
    await run('job_attach', { workspace_id: 'w1', job_id: job.id, task_id: 't1', role: 'worker' })
    await run('job_attach', { workspace_id: 'w1', job_id: job.id, task_id: 'v1', role: 'verifier' })
    await expect(registry.execute(toolCall('job_judge', { workspace_id: 'w1', job_id: job.id, verdict: 'done', evidence: 'looks fine', verifier_report: 'trust me' }), { metadata: { [TURN_METADATA_KEY]: turn } }))
      .rejects.toThrow('unreadable')
    expect(abilities.jobs.get({ owner: 'owner', thread: privateThread.id, workspace: 'w1' }, job.id)?.status).toBe('verifying')
    const report = '```json\n{"verdict":"pass","checks":[{"criterion":"login test passes","pass":true,"evidence":"1 passed"}]}\n```'
    const done = await run('job_judge', { workspace_id: 'w1', job_id: job.id, verdict: 'done', evidence: 'verifier passed', verifier_report: report })
    expect(done).toMatchObject({ status: 'done' }); const listed = await run('job_list', { workspace_id: 'w1' })
    expect((listed.jobs as unknown[]).length).toBe(1); expect(audit).toContain('intent:job.create'); expect(audit).toContain('outcome:job.judge')
    const guest = { threadId: 'shared', requester: world.user('guest'), reader: world.reader('guest'), denial: undefined }
    await expect(abilities.execute('job.create', { workspace_id: 'w1', objective: 'x', criteria: ['y'] }, guest)).rejects.toThrow()
  } finally { abilities.dispose() }
})
