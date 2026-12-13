// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, spyOn, test } from 'bun:test'
import { join } from 'node:path'

import { CronJob, CronScheduler, JobStore } from '../src/cron/index.js'
import { withTempDir } from './support/tempWorkspace.js'

const T0 = '2026-05-15T12:00:00Z'
const withStore = (run: (store: JobStore) => Promise<void>) => withTempDir(async dir => { const q = spyOn(console, 'error').mockImplementation(() => {}); try { await run(new JobStore(join(dir, 'jobs.json'))) } finally { q.mockRestore() } }, 'xerxes-cron-lifecycle-')
const abortableRunner = (onStart?: () => void) => {
  const started = Promise.withResolvers<void>()
  return { started, runner: (_job: CronJob, signal: AbortSignal) => new Promise<string>((_res, rej) => { onStart?.(); signal.addEventListener('abort', () => rej(signal.reason), { once: true }); started.resolve() }) }
}

test('a long-running job does not stop later ticks from firing other due jobs', () => withStore(async store => {
  store.add(new CronJob({ id: 'slow', prompt: 'p', oneshot: true, projectRoot: '/a', nextRunAt: T0 }))
  const slow = Promise.withResolvers<string>(), fired: string[] = [], scheduler = new CronScheduler(store, job => (fired.push(job.id), job.id === 'slow' ? slow.promise : 'fast'), { jobTimeout: 0 })
  const first = scheduler.tick(new Date(T0)); await Bun.sleep(0); expect(fired).toEqual(['slow'])
  store.add(new CronJob({ id: 'fast', prompt: 'p', oneshot: true, projectRoot: '/b', missedRunPolicy: 'skip', misfireGraceSeconds: 1, nextRunAt: '2026-05-15T12:00:30Z' }))
  expect(await scheduler.tick(new Date('2026-05-15T12:00:30Z'))).toEqual(['fast']); expect(store.get('fast')).toBeUndefined(); expect(fired).toEqual(['slow', 'fast'])
  slow.resolve('done'); expect(await first).toEqual(['slow'])
}))
test('time a runner spends paused waiting for admission does not count toward the job timeout', () => withStore(async store => {
  store.add(new CronJob({ id: 'followup', prompt: 'p', oneshot: true, maxRuns: 3, nextRunAt: T0 })); let worked = false
  const scheduler = new CronScheduler(store, async (_job, signal, clock) => { clock.pause(); await Bun.sleep(150); clock.resume(); signal.throwIfAborted(); await Bun.sleep(20); signal.throwIfAborted(); worked = true; return 'ran' }, { jobTimeout: 60 })
  expect(await scheduler.tick(new Date(T0))).toEqual(['followup']); expect(worked).toBe(true); expect(store.get('followup')).toBeUndefined()
}))
test('the timeout still applies once the paused runner is admitted', () => withStore(async store => {
  store.add(new CronJob({ id: 'hung', prompt: 'p', intervalSeconds: 60, nextRunAt: T0 }))
  const scheduler = new CronScheduler(store, async (_job, signal, clock) => { clock.pause(); await Bun.sleep(80); clock.resume(); await new Promise((_res, rej) => signal.addEventListener('abort', () => rej(signal.reason), { once: true })); return 'never' }, { jobTimeout: 40 })
  expect(await scheduler.tick(new Date(T0))).toEqual([]); expect(store.get('hung')?.metadata.last_error).toContain('timed out after 40ms'); await scheduler.waitForIdle()
}))
test('cancelling a running one-shot pauses it instead of scheduling a retry', () => withStore(async store => {
  store.add(new CronJob({ id: 'once', prompt: 'send the report', oneshot: true, nextRunAt: T0 })); let runs = 0
  const { started, runner } = abortableRunner(() => { runs += 1 }), scheduler = new CronScheduler(store, runner, { jobTimeout: 0 })
  const tick = scheduler.tick(new Date(T0)); await started.promise; expect(scheduler.cancel('once')).toBe(true); expect(await tick).toEqual([])
  const job = store.get('once')!; expect(job.paused).toBe(true); expect(job.nextRunAt).toBe(T0)
  expect(job.metadata.retry_count).toBeUndefined(); expect(job.metadata.execution_receipt).toBeUndefined(); expect(job.metadata.last_cancelled_at).toBe('2026-05-15T12:00:00.000Z')
  expect(await scheduler.tick(new Date('2026-05-15T12:05:00Z'))).toEqual([]); expect(runs).toBe(1)
}))
test('cancelling a recurring job keeps its cadence without recording a failure', () => withStore(async store => {
  store.add(new CronJob({ id: 'every', prompt: 'p', intervalSeconds: 60, nextRunAt: T0 }))
  const { started, runner } = abortableRunner(), scheduler = new CronScheduler(store, runner, { jobTimeout: 0 })
  const tick = scheduler.tick(new Date(T0)); await started.promise; scheduler.cancel('every'); await tick
  const job = store.get('every')!; expect(job.paused).toBe(false); expect(job.nextRunAt).toBe('2026-05-15T12:01:00.000Z'); expect(job.metadata.last_error).toBeUndefined(); expect(job.metadata.last_cancelled_at).toBe('2026-05-15T12:00:00.000Z')
}))
test('stopping the scheduler mid-run sends a one-shot to review instead of replaying it', () => withStore(async store => {
  store.add(new CronJob({ id: 'once', prompt: 'p', oneshot: true, nextRunAt: T0 }))
  const { started, runner } = abortableRunner(), scheduler = new CronScheduler(store, runner, { jobTimeout: 0 })
  const tick = scheduler.tick(new Date(T0)); await started.promise; scheduler.stop(); await tick
  const job = store.get('once')!; expect(job.paused).toBe(true); expect(job.metadata.execution_recovery_required).toBe(true); expect(job.metadata.retry_count).toBeUndefined()
}))
