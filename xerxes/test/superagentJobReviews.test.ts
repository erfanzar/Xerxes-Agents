// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { afterEach, expect, test } from 'bun:test'

import { MAX_JOB_REVIEWS, SupervisorJobs } from '../src/hub/supervisor/abilities/jobs.js'
import { disposeAll, registerCleanup } from './hubHarness.js'

afterEach(disposeAll)

const scope = { owner: 'owner', thread: 't', workspace: 'w1' }

/** A job whose worker is task t1. `event` returns how many reviews that event asked for. */
function linkedJob() {
  const db = new Database(':memory:'), jobs = new SupervisorJobs(db, () => 1), handedOver: string[] = []
  registerCleanup(() => { db.close() })
  const { id } = jobs.attachTask(scope, jobs.create(scope, { objective: 'Do', criteria: ['c'] }).id, 't1', 'worker')
  const event = (type: string, payload: Readonly<Record<string, unknown>> = {}): number => {
    const kind = jobs.follow({ workspace_id: 'w1', session_id: 't1', type, payload })
    return kind === undefined ? 0 : jobs.observe({ workspace: 'w1', taskId: 't1', kind }, undefined, job => { handedOver.push(job.id) }).length
  }
  const turn = (): number => { event('turn_begin'); return event('turn_end') }
  return { jobs, id, event, turn, handedOver }
}

test('each new turn of a job is reviewed, and the same ending seen twice is not', () => {
  const t = linkedJob()
  expect(t.turn()).toBe(1)
  expect(t.event('turn_end')).toBe(0)
  expect(t.turn()).toBe(1)
  expect(t.event('turn_end')).toBe(0)
})

test('a job with a goal is reviewed when the goal settles, not after each round', () => {
  const t = linkedJob()
  for (let round = 0; round < 3; round += 1) {
    t.event('turn_begin')
    expect(t.event('status_update', { goal_phase: 'active' })).toBe(0)
    expect(t.event('turn_end')).toBe(0)
  }
  expect(t.event('status_update', { goal_phase: 'complete' })).toBe(1)
  expect(t.event('status_update', { goal_phase: 'complete' })).toBe(0)
})

test('a goal that is still blocked when a new turn starts is reviewed at the end of that turn', () => {
  const t = linkedJob()
  expect(t.event('status_update', { goal_phase: 'blocked' })).toBe(1)
  t.event('turn_begin')
  // The goal's phase is sent again after every turn_begin.
  expect(t.event('status_update', { goal_phase: 'blocked' })).toBe(0)
  expect(t.event('turn_end')).toBe(1)
})

test('a turn that was turned away is not an ending', () => {
  const t = linkedJob()
  t.event('turn_begin')
  expect(t.event('turn_end', { cancelled: true, unstarted: true })).toBe(0)
  expect(t.event('turn_end')).toBe(1)
})

test('reviews that never settle a job hand it to the owner once', () => {
  const t = linkedJob()
  for (let i = 0; i < MAX_JOB_REVIEWS; i += 1) expect(t.turn()).toBe(1)
  expect(t.turn()).toBe(0)
  const job = t.jobs.get(scope, t.id)
  expect(job?.status).toBe('escalated'); expect(job?.evidence.at(-1)?.verdict).toBe('escalate')
  expect(t.turn()).toBe(0)
  expect(t.handedOver).toEqual([t.id])
})

test('a new attempt starts its own count of reviews', () => {
  const t = linkedJob()
  for (let i = 0; i < MAX_JOB_REVIEWS; i += 1) t.turn()
  t.jobs.judge(scope, t.id, 'retry', 'Not done yet')
  t.jobs.attachTask(scope, t.id, 't1', 'worker')
  expect(t.turn()).toBe(1)
  expect(t.handedOver).toEqual([])
})
