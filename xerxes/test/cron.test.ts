// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

import { CronJob, CronScheduler, JobStore, nextFireAt, routeOutput } from '../src/cron/index.js'
import { withTempDir } from './support/tempWorkspace.js'

const T0 = '2026-05-15T12:00:00.000Z'
const withStore = <T>(fn: (store: JobStore, dir: string) => Promise<T> | T) =>
  withTempDir(dir => fn(new JobStore(join(dir, 'jobs.json')), dir), 'xerxes-cron-')

function captureConsoleErrors<T>(fn: (errors: unknown[][], waitLog: () => Promise<void>) => Promise<T> | T) {
  const prev = console.error, errors: unknown[][] = []
  let resolveLog = () => {}
  const logged = new Promise<void>(r => { resolveLog = r })
  console.error = (...a: unknown[]) => { errors.push(a); resolveLog() }
  return Promise.resolve().then(() => fn(errors, () => logged)).finally(() => { console.error = prev })
}

test('cron arithmetic supports every minute, specific times, steps, and Sunday-zero', () => {
  expect(nextFireAt('* * * * *', new Date(T0)).toISOString()).toBe('2026-05-15T12:01:00.000Z')
  expect(nextFireAt('0 9 * * *', new Date('2026-05-15T08:30:00.000Z')).toISOString()).toBe('2026-05-15T09:00:00.000Z')
  expect(nextFireAt('*/15 * * * *', new Date('2026-05-15T12:04:00.000Z')).toISOString()).toBe('2026-05-15T12:15:00.000Z')
  const sunday = nextFireAt('0 9 * * 0', new Date('2026-05-16T23:59:00.000Z'))
  expect(sunday.getUTCDay()).toBe(0); expect(sunday.getUTCHours()).toBe(9)
})

test('cron arithmetic rejects expressions without five fields', () => {
  expect(() => nextFireAt('not enough fields')).toThrow('5-field')
})

test('job store initializes empty, persists jobs, and updates them', () => withStore(store => {
  expect(store.listJobs()).toEqual([])
  const id = store.newId()
  expect(id).toMatch(/^[a-f0-9]{12}$/)
  const job = store.add(new CronJob({ id, prompt: 'say hi', schedule: '* * * * *', workspaceId: 'workspace', metadata: { source: 'test' } }))
  expect(store.get(job.id)).toMatchObject({ id, prompt: 'say hi', workspaceId: 'workspace', metadata: { source: 'test' } })
  expect(store.update(job.id, { paused: true })?.paused).toBe(true); expect(store.get(job.id)?.paused).toBe(true)
}))

test('job store stamps the owning project root and tolerates records without one', () => withTempDir(dir => {
  const path = join(dir, 'jobs.json')
  const store = new JobStore(path, { projectRoot: '/repo/alpha' })
  store.add(new CronJob({ id: 'stamped', prompt: 'hi' }))
  store.add(new CronJob({ id: 'explicit', prompt: 'hi', projectRoot: '/repo/beta' }))
  expect(store.get('stamped')?.projectRoot).toBe('/repo/alpha'); expect(store.get('explicit')?.projectRoot).toBe('/repo/beta')
  expect(JSON.parse(readFileSync(path, 'utf8'))[0].project_root).toBe('/repo/alpha')
  expect(store.update('stamped', { projectRoot: '/repo/gamma' })?.projectRoot).toBe('/repo/gamma')
  writeFileSync(path, JSON.stringify([{ id: 'legacy', prompt: 'hi', workspace_id: 'ws' }]), 'utf8')
  const legacy = new JobStore(path)
  expect(legacy.get('legacy')?.projectRoot).toBeUndefined(); expect(legacy.get('legacy')?.workspaceId).toBe('ws')
}, 'xerxes-cron-'))

test('job store replaces same-id jobs and reports removals', () => withStore(store => {
  store.add(new CronJob({ id: 'abc', prompt: 'first' })); store.add(new CronJob({ id: 'abc', prompt: 'second' }))
  expect(store.listJobs()).toHaveLength(1); expect(store.get('abc')?.prompt).toBe('second')
  expect(store.remove('abc')).toBe(true); expect(store.listJobs()).toEqual([]); expect(store.remove('abc')).toBe(false)
}))

test('route output always archives and does not deliver archive-only targets', () => withTempDir(async dir => {
  const sent: unknown[][] = [], sender = (...a: unknown[]) => { sent.push(a) }
  const p1 = await routeOutput({ platform: 'none' }, 'content', { archiveDirectory: dir, jobId: 'job1', sender })
  expect(readFileSync(p1, 'utf8')).toBe('content'); expect(sent).toEqual([])
  const p2 = await routeOutput({ platform: 'workspace' }, 'workspace content', { archiveDirectory: dir, jobId: 'workspace-job', sender })
  expect(readFileSync(p2, 'utf8')).toBe('workspace content'); expect(sent).toEqual([])
}, 'xerxes-cron-'))

test('route output forwards channel targets with the configured recipient', () => withTempDir(async dir => {
  const sent: Array<[string, string, string]> = []
  const p = await routeOutput({ platform: 'telegram', recipient: '123' }, 'Daily digest', { archiveDirectory: dir, jobId: 'job1', sender: (pl, r, c) => { sent.push([pl, r, c]) } })
  expect(readFileSync(p, 'utf8')).toBe('Daily digest'); expect(sent).toEqual([['telegram', '123', 'Daily digest']])
}, 'xerxes-cron-'))

test('scheduler schedules a recurring job before its first fire', () => withStore(async store => {
  const job = store.add(new CronJob({ id: 'nightly', prompt: 'summarize', schedule: '* * * * *' }))
  const scheduler = new CronScheduler(store, c => `ran:${c.id}`)
  expect(await scheduler.tick(new Date(T0))).toEqual([]); expect(store.get(job.id)?.nextRunAt).toBe('2026-05-15T12:01:00.000Z')
  expect(await scheduler.tick(new Date('2026-05-15T12:02:00.000Z'))).toEqual(['nightly'])
  expect(store.get(job.id)?.lastRunAt).toBe('2026-05-15T12:02:00.000Z')
}))

test('scheduler skips paused jobs', () => withStore(async store => {
  store.add(new CronJob({ id: 'paused', prompt: 'hi', schedule: '* * * * *', paused: true, nextRunAt: T0 }))
  const runs: string[] = []
  const scheduler = new CronScheduler(store, j => { runs.push(j.id); return '' })
  expect(await scheduler.tick(new Date('2026-05-15T13:00:00.000Z'))).toEqual([]); expect(runs).toEqual([])
}))

test('scheduler removes a one-shot job after it runs', () => withStore(async store => {
  store.add(new CronJob({ id: 'once', prompt: 'once', oneshot: true }))
  const scheduler = new CronScheduler(store, () => 'out')
  expect(await scheduler.tick(new Date(T0))).toEqual([])
  expect(await scheduler.tick(new Date('2026-05-15T12:01:00.000Z'))).toEqual(['once']); expect(store.listJobs()).toEqual([])
}))

test('scheduler invokes completion after a job runs', () => withStore(async store => {
  store.add(new CronJob({ id: 'complete', prompt: 'p', schedule: '* * * * *' }))
  const completions: Array<[string, string]> = []
  const scheduler = new CronScheduler(store, () => 'result text', { onComplete: (j, out) => { completions.push([j.id, out]) } })
  await scheduler.tick(new Date(T0)); await scheduler.tick(new Date('2026-05-15T12:02:00.000Z'))
  expect(completions).toEqual([['complete', 'result text']])
}))

test('scheduler logs completion failures but still advances the job schedule', () => withStore(store => captureConsoleErrors(async errors => {
  store.add(new CronJob({ id: 'delivery-failure', prompt: 'p', schedule: '* * * * *', nextRunAt: T0 }))
  const scheduler = new CronScheduler(store, () => 'result text', { onComplete: () => { throw new Error('delivery unavailable') } })
  expect(await scheduler.tick(new Date(T0))).toEqual(['delivery-failure'])
  expect(store.get('delivery-failure')?.nextRunAt).toBe('2026-05-15T12:01:00.000Z')
  expect(errors[0]?.[0]).toBe('CronScheduler onComplete failed for job delivery-failure')
})))

test('scheduler starts with an immediate background tick', () => withStore(async store => {
  store.add(new CronJob({ id: 'background', prompt: 'p', schedule: '* * * * *', nextRunAt: new Date(Date.now() - 60_000).toISOString() }))
  let resolveRun = (_v: string) => {}
  const ran = new Promise<string>(r => { resolveRun = r })
  const scheduler = new CronScheduler(store, j => { resolveRun(j.id); return 'out' }, { pollInterval: 60_000 })
  scheduler.start()
  try { expect(await Promise.race([ran, Bun.sleep(100).then(() => 'timeout')])).toBe('background') } finally { scheduler.stop() }
}))

test('scheduler logs background job failures without rejecting the tick', () => withStore(store => captureConsoleErrors(async (errors, waitLog) => {
  store.add(new CronJob({ id: 'background-error', prompt: 'p', schedule: '* * * * *', nextRunAt: new Date(Date.now() - 60_000).toISOString() }))
  const scheduler = new CronScheduler(store, () => { throw new Error('runner unavailable') }, { pollInterval: 60_000 })
  scheduler.start()
  try { await Promise.race([waitLog(), Bun.sleep(100)]); expect(errors[0]?.[0]).toBe('CronScheduler job background-error failed') } finally { scheduler.stop() }
})))

test('scheduler isolates a failing job, always reschedules, and runs later jobs', () => withStore(store => captureConsoleErrors(async errors => {
  store.add(new CronJob({ id: 'broken', prompt: 'p', schedule: '* * * * *', nextRunAt: T0 }))
  store.add(new CronJob({ id: 'healthy', prompt: 'p', schedule: '* * * * *', nextRunAt: T0 }))
  store.add(new CronJob({ id: 'once-broken', prompt: 'p', oneshot: true, nextRunAt: T0 }))
  const scheduler = new CronScheduler(store, j => { if (j.id !== 'healthy') throw new Error('runner exploded'); return `ran:${j.id}` })
  expect(await scheduler.tick(new Date('2026-05-15T12:00:30.000Z'))).toEqual(['healthy'])
  expect(store.get('broken')?.nextRunAt).toBe('2026-05-15T12:01:00.000Z'); expect(store.get('broken')?.lastRunAt).toBe('2026-05-15T12:00:30.000Z')
  expect(store.get('healthy')?.nextRunAt).toBe('2026-05-15T12:01:00.000Z')
  const onceBroken = store.get('once-broken')
  expect(onceBroken?.nextRunAt).toBe('2026-05-15T12:01:30.000Z')
  expect(onceBroken?.metadata).toMatchObject({ last_error: 'runner exploded', last_error_at: '2026-05-15T12:00:30.000Z', retry_count: 1 })
  expect(errors.map(e => e[0])).toEqual(['CronScheduler job broken failed', 'CronScheduler job once-broken failed'])
})))
