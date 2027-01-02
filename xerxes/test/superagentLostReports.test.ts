// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { afterEach, expect, test } from 'bun:test'
import { join } from 'node:path'

import { hasSavedBackgroundWork } from '../src/hub/supervisor/abilities/backgroundWork.js'
import { SupervisorTaskReports } from '../src/hub/supervisor/abilities/taskReports.js'
import { SupervisorWakes, WakeDelayedError, type Wake } from '../src/hub/supervisor/abilities/wakes.js'
import { disposeAll, registerCleanup, tempDir } from './hubHarness.js'

afterEach(disposeAll)

const scope = { owner: 'owner', thread: 'private-owner', workspace: 'local', origin: 'owner' as const }
const until = async (done: () => boolean): Promise<void> => {
  for (let i = 0; i < 200 && !done(); i += 1) await Bun.sleep(10)
  expect(done()).toBe(true)
}

/** A wake-up whose delivery was still running when Xerxes closed. */
async function interrupted() {
  const path = join(await tempDir('xh-lost-report-'), 'superagent.sqlite'), db = new Database(path, { create: true })
  registerCleanup(() => db.close())
  const options = { clock: () => Date.now(), paused: () => false, authorized: () => true, claimTtlMs: 100 }
  let started = false
  const first = new SupervisorWakes(db, { ...options, deliver: () => { started = true; return new Promise<void>(() => {}) } })
  const wake = first.schedule(scope, { after: 0, reason: 'task_report: the task ended' })
  await until(() => started)
  first.dispose()
  return { path, db, options, wake }
}

test('a wake-up cut off by closing Xerxes counts as saved work', async () => {
  const { path } = await interrupted()
  expect(hasSavedBackgroundWork(path)).toBe(true)
})

test('a wake-up cut off by closing Xerxes is delivered after a restart without waiting for another one', async () => {
  const { db, options, wake } = await interrupted(), delivered: Wake[] = []
  const second = new SupervisorWakes(db, { ...options, deliver: async w => { delivered.push(w) } })
  registerCleanup(() => second.dispose())
  await until(() => delivered.length > 0)
  // The first attempt may already have acted, so this one is marked as a retry.
  expect(delivered).toMatchObject([{ id: wake.id, retry: true }])
  await Bun.sleep(250)
  expect(delivered).toHaveLength(1)
})

test('a wake-up that meets a temporary failure is tried again later, a few times at most', async () => {
  const db = new Database(':memory:'), time = { now: Date.now() }, tries: Wake[] = [], minute = 60_000
  let notBefore = 0
  const wakes = new SupervisorWakes(db, { clock: () => time.now, paused: () => false, authorized: () => true,
    deliver: async w => { tries.push(w); throw new WakeDelayedError('no model', notBefore) } })
  registerCleanup(() => { wakes.dispose(); db.close() })
  const wake = wakes.schedule(scope, { after: 0, reason: 'task_report: the task ended' })
  const row = () => wakes.list(scope).find(w => w.id === wake.id)
  const first = time.now
  await wakes.drain()
  expect(row()).toMatchObject({ state: 'pending', at: first + minute })
  await wakes.drain(); expect(tries).toHaveLength(1)
  // A used-up daily limit says when it starts again.
  time.now = first + minute; notBefore = time.now + 5 * 60 * minute
  await wakes.drain()
  expect(tries.at(-1)).toMatchObject({ retry: true }); expect(row()).toMatchObject({ state: 'pending', at: notBefore })
  for (let i = 0; i < 2; i += 1) { time.now = row()!.at; await wakes.drain() }
  expect(tries).toHaveLength(4); expect(row()).toMatchObject({ state: 'failed' })
})

test('a sent report covers only the turn it was about', () => {
  const db = new Database(':memory:'), reports = new SupervisorTaskReports(db)
  registerCleanup(() => { reports.dispose(); db.close() })
  const event = (type: string, payload: Record<string, unknown> = {}) => reports.follow({ workspace_id: 'local', session_id: 't1', type, payload } as never)
  reports.expect(scope, 't1')
  event('turn_begin')
  expect(event('turn_end', { stop_reason: 'completed' })).toBe('ended')
  reports.settle('local', 't1', () => {})
  // Autopilot can notice the same ending a little later.
  expect(reports.covers('local', 't1')).toBe(true)
  event('turn_begin')
  expect(reports.covers('local', 't1')).toBe(false)
})
