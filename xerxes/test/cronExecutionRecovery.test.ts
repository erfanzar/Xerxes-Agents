// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, spyOn, test } from 'bun:test'
import { join } from 'node:path'

import { CronJob, JobStore, resumedCronMetadata } from '../src/cron/jobs.js'
import { CronScheduler } from '../src/cron/scheduler.js'
import { withTempDir } from './support/tempWorkspace.js'

const T0 = '2026-09-01T09:00:00Z'

for (const fault of ['receipt', 'removal'] as const) test(`completed execution is not retried after ${fault} persistence fails`, () => withTempDir(async dir => {
  const quiet = spyOn(console, 'error').mockImplementation(() => {})
  try {
    const store = new JobStore(join(dir, 'jobs.json'))
    store.add(new CronJob({ id: 'job', prompt: 'work', oneshot: true, nextRunAt: T0 }))
    let executions = 0, failWrites = false
    const update = store.update.bind(store), remove = store.remove.bind(store)
    store.update = (...a) => { if (failWrites && fault === 'receipt') throw new Error('disk unavailable'); return update(...a) }
    store.remove = (...a) => { if (failWrites) throw new Error('disk unavailable'); return remove(...a) }
    await new CronScheduler(store, () => { executions++; failWrites = true; return 'done' }).tick(new Date(T0))
    failWrites = false
    const reopened = new JobStore(store.path), restarted = new CronScheduler(reopened, () => { executions++; return 'duplicate' })
    await restarted.tick(new Date('2026-09-02T09:00:00Z'))
    const recovered = reopened.get('job')!
    expect(executions).toBe(1); expect(recovered.paused).toBe(true)
    expect(recovered.metadata.execution_recovery_required).toBe(true); expect(recovered.metadata.retry_count).toBeUndefined()
    expect(recovered.metadata.execution_receipt).toMatchObject({ state: fault === 'receipt' ? 'running' : 'completed' })
    reopened.update('job', { paused: false, metadata: resumedCronMetadata(recovered) })
    await restarted.tick(new Date('2026-09-03T09:00:00Z'))
    expect(executions).toBe(2); expect(reopened.get('job')).toBeUndefined()
  } finally { quiet.mockRestore() }
}, 'cron-recovery-'))

test('intent receipt is durable before execution and normal model failures retain retry behavior', () => withTempDir(async dir => {
  const quiet = spyOn(console, 'error').mockImplementation(() => {})
  try {
    const store = new JobStore(join(dir, 'jobs.json'))
    store.add(new CronJob({ id: 'job', prompt: 'work', oneshot: true, nextRunAt: T0 }))
    await new CronScheduler(store, () => {
      expect(new JobStore(store.path).get('job')?.metadata.execution_receipt).toMatchObject({ state: 'running' })
      throw new Error('provider unavailable')
    }).tick(new Date(T0))
    const job = store.get('job')!
    expect(job.metadata.execution_receipt).toBeUndefined(); expect(job.metadata.retry_count).toBe(1); expect(job.nextRunAt).toBe('2026-09-01T09:01:00.000Z')
  } finally { quiet.mockRestore() }
}, 'cron-intent-'))

test('a failed recurring advance leaves an execution fence instead of repeating the due occurrence', () => withTempDir(async dir => {
  const warning = spyOn(console, 'warn').mockImplementation(() => {})
  try {
    const store = new JobStore(join(dir, 'jobs.json'))
    store.add(new CronJob({ id: 'job', prompt: 'work', schedule: '0 9 * * *', nextRunAt: T0 }))
    const update = store.update.bind(store)
    store.update = (...a) => { if ('nextRunAt' in a[1]) throw new Error('advance unavailable'); return update(...a) }
    let executions = 0
    await new CronScheduler(store, () => { executions++; return 'done' }).tick(new Date(T0))
    store.update = update
    await new CronScheduler(new JobStore(store.path), () => { executions++; return 'duplicate' }).tick(new Date('2026-09-01T09:01:00Z'))
    expect(executions).toBe(1); expect(store.get('job')?.paused).toBe(true); expect(store.get('job')?.metadata.execution_recovery_required).toBe(true)
  } finally { warning.mockRestore() }
}, 'cron-advance-'))
