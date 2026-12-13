// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'

import { CronJob, CronScheduler, JobStore, archiveOutput, nextFireAt } from '../src/cron/index.js'
import { withTempDir } from './support/tempWorkspace.js'

const T0 = '2026-05-15T12:00:00.000Z'

function withStore<T>(fn: (store: JobStore, dir: string) => Promise<T> | T, silent = false) {
  return withTempDir(async dir => {
    const errors: unknown[][] = []
    const prevErr = console.error, prevWarn = console.warn
    if (silent) { console.error = (...a: unknown[]) => { errors.push(a) }; console.warn = () => {} }
    try { return await fn(new JobStore(join(dir, 'jobs.json')), dir) }
    finally { if (silent) { console.error = prevErr; console.warn = prevWarn } }
  }, 'xerxes-cron-hardening-')
}

function silenceConsole(): { errors: unknown[][]; restore: () => void } {
  const errors: unknown[][] = []
  const prevErr = console.error, prevWarn = console.warn
  console.error = (...a: unknown[]) => { errors.push(a) }; console.warn = () => {}
  return { errors, restore: () => { console.error = prevErr; console.warn = prevWarn } }
}

test('scheduler preserves the local timezone across repeated fall-back executions', () => withStore(async store => {
  store.add(new CronJob({ id: 'fold', prompt: 'work', schedule: '30 1 * * *', timezone: 'America/New_York', nextRunAt: '2026-11-01T05:30:00Z' }))
  const scheduler = new CronScheduler(store, () => 'done')
  expect(await scheduler.tick(new Date('2026-11-01T05:30:00Z'))).toEqual(['fold'])
  expect(new JobStore(store.path).get('fold')?.nextRunAt).toBe('2026-11-01T06:30:00.000Z')
  expect(await scheduler.tick(new Date('2026-11-01T06:30:00Z'))).toEqual(['fold'])
  expect(store.get('fold')?.nextRunAt).toBe('2026-11-02T06:30:00.000Z')
}))

test('nextFireAt finds Feb-29 schedules across non-leap years', () => {
  for (const from of ['2026-06-01T00:00:00.000Z', '2027-03-01T00:00:00.000Z', '2028-02-01T00:00:00.000Z']) {
    expect(nextFireAt('0 9 29 2 *', new Date(from)).toISOString()).toBe('2028-02-29T09:00:00.000Z')
  }
})

test('nextFireAt ORs restricted day-of-month and day-of-week fields', () => {
  const base = new Date(T0)
  expect(nextFireAt('0 9 1 * 1', base).toISOString()).toBe('2026-05-18T09:00:00.000Z')
  expect(nextFireAt('0 9 * * 1', base).toISOString()).toBe('2026-05-18T09:00:00.000Z')
  expect(nextFireAt('0 9 1 * *', base).toISOString()).toBe('2026-06-01T09:00:00.000Z')
})

test('nextFireAt accepts 7 as a Sunday day-of-week alias', () => {
  const sat = new Date('2026-05-16T12:00:00.000Z')
  const fromSeven = nextFireAt('0 9 * * 7', sat)
  expect(fromSeven.toISOString()).toBe('2026-05-17T09:00:00.000Z'); expect(fromSeven.getUTCDay()).toBe(0)
  expect(nextFireAt('0 9 * * 5-7', sat).toISOString()).toBe('2026-05-17T09:00:00.000Z')
})

test('a failed one-shot is retained, retried, then paused after bounded retries', () => withStore(async store => {
  store.add(new CronJob({ id: 'flaky-once', prompt: 'p', oneshot: true, nextRunAt: T0 }))
  let failures = 0
  const scheduler = new CronScheduler(store, () => { failures += 1; throw new Error('boom') }, { maxOneShotRetries: 2, oneShotRetryBaseMs: 1_000 })

  expect(await scheduler.tick(new Date(T0))).toEqual([])
  let job = store.get('flaky-once')
  expect(job).toBeDefined(); expect(job?.paused).toBe(false); expect(job?.nextRunAt).toBe('2026-05-15T12:00:01.000Z')
  expect(job?.metadata).toMatchObject({ last_error: 'boom', retry_count: 1 })

  expect(await scheduler.tick(new Date('2026-05-15T12:00:01.500Z'))).toEqual([])
  job = store.get('flaky-once')
  expect(job?.nextRunAt).toBe('2026-05-15T12:00:03.000Z'); expect(job?.metadata.retry_count).toBe(2)

  expect(await scheduler.tick(new Date('2026-05-15T12:00:04.000Z'))).toEqual([])
  job = store.get('flaky-once')
  expect(job).toBeDefined(); expect(job?.paused).toBe(true); expect(failures).toBe(3)
}, true))

test('a retried one-shot that eventually succeeds is removed', () => withStore(async store => {
  store.add(new CronJob({ id: 'recovers', prompt: 'p', oneshot: true, nextRunAt: T0 }))
  let attempts = 0
  const scheduler = new CronScheduler(store, () => { if (++attempts === 1) throw new Error('transient'); return 'done' }, { oneShotRetryBaseMs: 1_000 })
  expect(await scheduler.tick(new Date(T0))).toEqual([]); expect(store.get('recovers')).toBeDefined()
  expect(await scheduler.tick(new Date('2026-05-15T12:00:01.500Z'))).toEqual(['recovers']); expect(store.get('recovers')).toBeUndefined()
}, true))

test('a recurring job without a schedule is paused instead of hot-looping', () => withStore(async store => {
  store.add(new CronJob({ id: 'scheduleless', prompt: 'p', schedule: '', nextRunAt: T0 }))
  const runs: string[] = []
  const scheduler = new CronScheduler(store, j => { runs.push(j.id); return '' })
  expect(await scheduler.tick(new Date(T0))).toEqual([])
  expect(store.get('scheduleless')?.paused).toBe(true); expect(store.get('scheduleless')?.nextRunAt).toBeUndefined()
  expect(await scheduler.tick(new Date('2026-05-15T12:01:00.000Z'))).toEqual([]); expect(runs).toEqual([])
}, true))

test('a hung job times out without starving other due jobs or future ticks', () => withStore(async store => {
  const { errors, restore } = silenceConsole()
  try {
    for (const id of ['hung', 'quick']) store.add(new CronJob({ id, prompt: 'p', schedule: '* * * * *', nextRunAt: T0 }))
    const scheduler = new CronScheduler(store, j => (j.id === 'hung' ? new Promise<string>(() => {}) : `ran:${j.id}`), { jobTimeout: 20 })
    expect(await scheduler.tick(new Date(T0))).toEqual(['quick'])
    expect(errors.some(e => e[0] === 'CronScheduler job hung failed')).toBe(true)
    expect(store.get('hung')?.nextRunAt).toBe('2026-05-15T12:01:00.000Z')
    expect(store.get('hung')?.metadata.last_error).toContain('timed out')
    expect(await scheduler.tick(new Date('2026-05-15T12:01:00.000Z'))).toEqual(['quick'])
  } finally { restore() }
}))

test('archiveOutput never overwrites same-second runs and prunes to the retention cap', () => withTempDir(async dir => {
  const instant = new Date(T0)
  const first = await archiveOutput(dir, 'job1', 'first', instant), second = await archiveOutput(dir, 'job1', 'second', instant)
  expect(first).not.toBe(second); expect(readFileSync(first, 'utf8')).toBe('first'); expect(readFileSync(second, 'utf8')).toBe('second')
  for (let i = 0; i < 12; i += 1) await archiveOutput(dir, 'job1', `extra:${i}`, new Date(instant.getTime() + (i + 1) * 1_000), { retention: 10 })
  const remaining = readdirSync(join(dir, 'job1')).sort()
  expect(remaining).toHaveLength(10)
  const contents = remaining.map(n => readFileSync(join(dir, 'job1', n), 'utf8'))
  expect(contents).toContain('extra:11'); expect(contents).not.toContain('first'); expect(contents).not.toContain('second')
}, 'xerxes-cron-hardening-'))

test('job store saves atomically without leaving temporary files behind', () => withStore((store, dir) => {
  store.add(new CronJob({ id: 'atomic', prompt: 'p' })); store.update('atomic', { paused: true }); store.remove('atomic')
  store.add(new CronJob({ id: 'kept', prompt: 'p' }))
  expect(readdirSync(dir).sort()).toEqual(['jobs.json', 'jobs.json.writer.sqlite'])
  const persisted = JSON.parse(readFileSync(join(dir, 'jobs.json'), 'utf8')) as Array<Record<string, unknown>>
  expect(persisted).toHaveLength(1); expect(persisted[0]?.id).toBe('kept'); expect(store.get('kept')?.prompt).toBe('p')
}))

test('timeout aborts the runner and retains ownership until it settles', () => withStore(async store => {
  store.add(new CronJob({ id: 'owned', prompt: 'p', schedule: '* * * * *', nextRunAt: T0 }))
  let calls = 0, signal: AbortSignal | undefined, finish!: (v: string) => void
  const scheduler = new CronScheduler(store, (_j, c) => { calls++; signal = c; return new Promise<string>(r => { finish = r }) }, { jobTimeout: 10 })
  expect(await scheduler.tick(new Date(T0))).toEqual([]); expect(signal?.aborted).toBe(true)
  expect(await scheduler.tick(new Date('2026-05-15T12:01:00Z'))).toEqual([]); expect(calls).toBe(1)
  finish('late success'); await Bun.sleep(0)
  expect(store.get('owned')?.metadata.last_error).toContain('timed out')
  await scheduler.tick(new Date('2026-05-15T12:02:00Z')); expect(calls).toBe(2); finish('cleanup')
}, true))

test('stop cancels an active manually ticked runner', () => withStore(async store => {
  store.add(new CronJob({ id: 'stop', prompt: 'p', oneshot: true, nextRunAt: T0 }))
  let started!: () => void
  const ready = new Promise<void>(r => { started = r })
  const scheduler = new CronScheduler(store, (_j, sig) => new Promise<string>((_res, rej) => { sig.addEventListener('abort', () => rej(sig.reason), { once: true }); started() }), { jobTimeout: 0 })
  const tick = scheduler.tick(new Date(T0))
  await ready; scheduler.stop()
  expect(await tick).toEqual([]); expect(store.get('stop')?.metadata.last_error).toContain('scheduler stopped')
}, true))

test('manual jobs share ownership, project limits, and global limits with scheduled jobs', () => withStore(async store => {
  const first = new CronJob({ id: 'first', prompt: 'p', projectRoot: '/one' }), sameProject = new CronJob({ id: 'same', prompt: 'p', projectRoot: '/one' })
  const other = new CronJob({ id: 'other', prompt: 'p', projectRoot: '/two' }), third = new CronJob({ id: 'third', prompt: 'p', projectRoot: '/three' })
  const pending = Promise.withResolvers<string>()
  const scheduler = new CronScheduler(store, () => 'automatic', { maxConcurrentJobs: 2, maxConcurrentJobsPerProject: 1 })
  const running = scheduler.runNow(first, () => pending.promise)
  await expect(scheduler.runNow(first, async () => 'duplicate')).rejects.toThrow('already running')
  await expect(scheduler.runNow(sameProject, async () => 'same')).rejects.toThrow('concurrency limit')
  const second = scheduler.runNow(other, () => pending.promise)
  await expect(scheduler.runNow(third, async () => 'third')).rejects.toThrow('concurrency limit')
  expect(scheduler.activeCount).toBe(2)
  let idle = false
  const drained = scheduler.waitForIdle().then(() => { idle = true })
  await Bun.sleep(0); expect(idle).toBe(false)
  pending.resolve('done'); await Promise.all([running, second, drained])
  expect(scheduler.activeCount).toBe(0)
  expect(await scheduler.runNow(sameProject, async () => 'allowed')).toBe('allowed')
}))

test('manual runs cannot bypass the scheduler lease', () => withStore(async store => {
  const scheduler = new CronScheduler(store, () => 'out', { holdsLease: () => false })
  await expect(scheduler.runNow(new CronJob({ id: 'job', prompt: 'p' }), async () => 'out')).rejects.toThrow('another daemon')
}))

test('deferred scheduled jobs preserve their due time until capacity is available', () => withStore(async store => {
  for (const id of ['a', 'b', 'c']) store.add(new CronJob({ id, prompt: 'p', oneshot: true, nextRunAt: '2026-05-15T12:00:00Z' }))
  const scheduler = new CronScheduler(store, j => j.id, { maxConcurrentJobs: 1 })
  const now = new Date('2026-05-15T12:00:00Z')
  expect(await scheduler.tick(now)).toEqual(['a']); expect(store.get('b')?.nextRunAt).toBe('2026-05-15T12:00:00Z')
  expect(await scheduler.tick(now)).toEqual(['b']); expect(await scheduler.tick(now)).toEqual(['c'])
}))

test('operator cancellation stays visible and retains admission until cleanup', () => withStore(async store => {
  const scheduler = new CronScheduler(store, () => '', { jobTimeout: 0 })
  const job = new CronJob({ id: 'cancel', prompt: 'work' })
  let finish!: () => void, signal!: AbortSignal
  const running = scheduler.runNow(job, async s => { signal = s; await new Promise<void>(r => { finish = r }); s.throwIfAborted() })
  await Promise.resolve()
  expect(scheduler.state(job.id)).toBe('running'); expect(scheduler.cancel(job.id)).toBe(true)
  expect(signal.aborted).toBe(true); expect(scheduler.state(job.id)).toBe('cancelling')
  await expect(scheduler.runNow(job, async () => '')).rejects.toThrow('already running')
  finish(); await expect(running).rejects.toThrow('cancelled by operator'); await scheduler.waitForIdle()
  expect(scheduler.state(job.id)).toBe('idle'); expect(scheduler.cancel(job.id)).toBe(false)
}))

test('one-shot delivery failure stays inspectable without rerunning its successful prompt', () => withStore(async store => {
  store.add(new CronJob({ id: 'once', prompt: 'work', oneshot: true, nextRunAt: T0 }))
  let executions = 0
  const scheduler = new CronScheduler(store, () => { executions++; return 'finished output' }, { onComplete: () => { throw new Error('destination offline') } })
  await scheduler.tick(new Date(T0))
  const persisted = new JobStore(store.path).get('once')
  expect(persisted?.paused).toBe(true); expect(persisted?.metadata.delivery_state).toBe('failed')
  expect(persisted?.metadata.delivery_error).toContain('destination offline')
  await scheduler.tick(new Date('2026-05-16T12:00:00Z')); expect(executions).toBe(1)
}, true))

test('persisted per-job timeout and zero retry override scheduler defaults', () => withStore(async store => {
  store.add(new CronJob({ id: 'limited', prompt: 'work', oneshot: true, nextRunAt: T0, timeoutMs: 5, maxRetries: 0 }))
  const persisted = new JobStore(store.path).get('limited')!
  expect(persisted.timeoutMs).toBe(5); expect(persisted.maxRetries).toBe(0)
  let aborted = false
  const scheduler = new CronScheduler(store, async (_j, s) => {
    await new Promise<void>(r => s.addEventListener('abort', () => { aborted = true; r() }, { once: true }))
    s.throwIfAborted(); return ''
  }, { jobTimeout: 10000, maxOneShotRetries: 10 })
  expect(await scheduler.tick(new Date(T0))).toEqual([]); await scheduler.waitForIdle()
  expect(aborted).toBe(true); expect(store.get('limited')?.paused).toBe(true); expect(store.get('limited')?.metadata.retry_count).toBe(1)
  expect(() => store.update('limited', { timeoutMs: -1 })).toThrow(); expect(store.get('limited')?.timeoutMs).toBe(5)
}, true))

test('interval jobs persist and coalesce missed ticks without becoming one-shot jobs', () => withStore(async store => {
  store.add(new CronJob({ id: 'interval', prompt: 'work', intervalSeconds: 30 }))
  const scheduler = new CronScheduler(store, () => 'done')
  expect(await scheduler.tick(new Date(T0))).toEqual([]); expect(store.get('interval')?.nextRunAt).toBe('2026-05-15T12:00:30.000Z')
  expect(await scheduler.tick(new Date('2026-05-15T12:00:29Z'))).toEqual([])
  expect(await scheduler.tick(new Date('2026-05-15T12:02:00Z'))).toEqual(['interval'])
  expect(new JobStore(store.path).get('interval')?.nextRunAt).toBe('2026-05-15T12:02:30.000Z')
  expect(() => store.update('interval', { schedule: '* * * * *' })).toThrow()
  expect(store.get('interval')?.intervalSeconds).toBe(30)
  expect(store.update('interval', { intervalSeconds: null, schedule: '* * * * *' })?.intervalSeconds).toBeUndefined()
}))
