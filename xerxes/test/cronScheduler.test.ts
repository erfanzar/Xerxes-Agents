// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { existsSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

import {
  acquireCronLease, classifyCronLeaseHolder, CronJob, CronScheduler, JobStore, readCronLease, releaseCronLease,
} from '../src/cron/index.js'
import { withTempDir } from './support/tempWorkspace.js'

const HOLDER = { acquiredAt: '2026-05-15T12:00:00.000Z', command: 'bun /repo/src/cli.ts daemon', ownerKey: '/repo', pid: 4242 } as const
const addSharedJob = (store: JobStore) => store.add(new CronJob({ id: 'shared', prompt: 'summarize', schedule: '* * * * *', nextRunAt: '2026-05-15T12:00:00.000Z' }))

test('lease classification separates our own lease, a live holder, and an abandoned one', () => {
  const alive = () => true, sameCommand = () => HOLDER.command
  expect(classifyCronLeaseHolder(HOLDER, { commandOf: sameCommand, isAlive: alive, ownerKey: HOLDER.ownerKey, pid: HOLDER.pid })).toBe('owned')
  expect(classifyCronLeaseHolder(HOLDER, { commandOf: sameCommand, isAlive: alive, ownerKey: '/other-repo', pid: 99 })).toBe('refused')
  expect(classifyCronLeaseHolder(HOLDER, { commandOf: () => '', isAlive: () => false, ownerKey: '/other-repo', pid: 99 })).toBe('stale')
  expect(classifyCronLeaseHolder(HOLDER, { commandOf: () => '/usr/bin/unrelated --thing', isAlive: alive, ownerKey: '/other-repo', pid: 99 })).toBe('stale')
  expect(classifyCronLeaseHolder(HOLDER, { commandOf: () => '', isAlive: alive, ownerKey: '/other-repo', pid: 99 })).toBe('refused')
})

test('lease acquire is exclusive, re-entrant for its owner, and released only by it', async () => {
  await withTempDir(dir => {
    const path = join(dir, 'cron.lease'), opts = { commandOf: () => 'daemon-a', isAlive: () => true }
    const first = acquireCronLease(path, { ...opts, ownerKey: '/repo-a', pid: 101 })
    expect(first.state).toBe('acquired'); expect(first.held).toBe(true); expect(readCronLease(path)?.pid).toBe(101)
    const again = acquireCronLease(path, { ...opts, ownerKey: '/repo-a', pid: 101 })
    expect(again.state).toBe('owned'); expect(again.held).toBe(true)
    const other = acquireCronLease(path, { ...opts, ownerKey: '/repo-b', pid: 202 })
    expect(other.state).toBe('refused'); expect(other.held).toBe(false); expect(other.holder?.ownerKey).toBe('/repo-a')
    expect(releaseCronLease(path, { ownerKey: '/repo-b', pid: 202 })).toBe(false); expect(existsSync(path)).toBe(true)
    expect(releaseCronLease(path, { ownerKey: '/repo-a', pid: 101 })).toBe(true); expect(existsSync(path)).toBe(false)
  }, 'xerxes-cron-lease-')
})

test('a lease abandoned by a dead holder is recovered by exactly one of two recoverers', async () => {
  await withTempDir(dir => {
    const path = join(dir, 'cron.lease')
    writeFileSync(path, `${JSON.stringify({ acquired_at: HOLDER.acquiredAt, command: HOLDER.command, owner_key: HOLDER.ownerKey, pid: HOLDER.pid })}\n`, 'utf8')
    const commands = new Map<number, string>([[HOLDER.pid, '/usr/bin/unrelated --recycled'], [301, 'daemon-c'], [302, 'daemon-d']])
    const isAlive = () => true, commandOf = (pid: number) => commands.get(pid) ?? ''
    let winner: string | undefined
    const second = acquireCronLease(path, {
      commandOf: pid => {
        if (pid === HOLDER.pid && !winner) winner = acquireCronLease(path, { commandOf, isAlive, ownerKey: '/repo-c', pid: 301 }).state
        return commandOf(pid)
      },
      isAlive, ownerKey: '/repo-d', pid: 302,
    })
    expect(winner).toBe('acquired'); expect(second.held).toBe(false); expect(second.state).toBe('refused'); expect(readCronLease(path)?.pid).toBe(301)
  }, 'xerxes-cron-lease-')
})

test('scheduler without the lease runs nothing and leaves the store untouched', async () => {
  await withTempDir(async dir => {
    const store = new JobStore(join(dir, 'jobs.json')); addSharedJob(store)
    const runs: string[] = []
    let leased = false
    const scheduler = new CronScheduler(store, job => { runs.push(job.id); return 'done' }, { holdsLease: () => leased })
    expect(await scheduler.tick(new Date('2026-05-15T12:01:00.000Z'))).toEqual([]); expect(runs).toEqual([])
    expect(store.get('shared')?.nextRunAt).toBe('2026-05-15T12:00:00.000Z'); expect(store.get('shared')?.lastRunAt).toBeUndefined()
    leased = true
    expect(await scheduler.tick(new Date('2026-05-15T12:01:00.000Z'))).toEqual(['shared']); expect(runs).toEqual(['shared'])
  }, 'xerxes-cron-lease-')
})

test('a throwing lease predicate skips the tick instead of running the shared store', async () => {
  await withTempDir(async dir => {
    const previousWarn = console.warn
    console.warn = () => {}
    try {
      const store = new JobStore(join(dir, 'jobs.json')); addSharedJob(store)
      const runs: string[] = []
      const scheduler = new CronScheduler(store, job => { runs.push(job.id); return 'done' }, { holdsLease: () => { throw new Error('lease file unreadable') } })
      expect(await scheduler.tick(new Date('2026-05-15T12:01:00.000Z'))).toEqual([]); expect(runs).toEqual([])
    } finally { console.warn = previousWarn }
  }, 'xerxes-cron-lease-')
})

test('missed-run policies survive restart and skip without reporting an execution', async () => {
  await withTempDir(async dir => {
    const path = join(dir, 'jobs.json'), store = new JobStore(path), occurrence = '2030-01-01T09:00:00.000Z'
    store.add(new CronJob({ id: 'skip', prompt: 'skip', schedule: '0 9 * * *', nextRunAt: occurrence, missedRunPolicy: 'skip', misfireGraceSeconds: 60 }))
    store.add(new CronJob({ id: 'once', prompt: 'once', oneshot: true, nextRunAt: occurrence, missedRunPolicy: 'skip', misfireGraceSeconds: 60 }))
    store.add(new CronJob({ id: 'coalesce', prompt: 'coalesce', intervalSeconds: 30, nextRunAt: occurrence }))
    const recovered = new JobStore(path), calls: string[] = []
    const scheduler = new CronScheduler(recovered, async job => { calls.push(job.id); return 'done' })
    await scheduler.tick(new Date('2030-01-02T10:00:00.000Z'))
    expect(calls).toEqual(['coalesce']); expect(recovered.get('skip')?.nextRunAt).toBe('2030-01-03T09:00:00.000Z')
    expect(recovered.get('skip')?.lastRunAt).toBeUndefined(); expect(recovered.get('once')?.paused).toBe(true)
    expect(recovered.get('once')?.metadata.last_missed_run).toMatchObject({ occurrence, policy: 'skip' })
    await scheduler.tick(new Date('2030-01-03T09:00:30.000Z'))
    expect(calls.filter(id => id === 'skip')).toHaveLength(1); expect(calls.filter(id => id === 'once')).toHaveLength(0)
  }, 'xerxes-cron-lease-')
})

test('skip respects the exact grace boundary, clock rollback and recovered execution receipts', async () => {
  await withTempDir(async dir => {
    const store = new JobStore(join(dir, 'jobs.json')), nextRunAt = '2030-01-01T09:00:00.000Z'
    store.add(new CronJob({ id: 'boundary', prompt: 'boundary', intervalSeconds: 30, nextRunAt, missedRunPolicy: 'skip', misfireGraceSeconds: 60 }))
    store.add(new CronJob({ id: 'uncertain', prompt: 'uncertain', intervalSeconds: 30, nextRunAt, missedRunPolicy: 'skip', metadata: { execution_receipt: { state: 'running' } } }))
    const calls: string[] = [], scheduler = new CronScheduler(store, async job => { calls.push(job.id); return 'done' })
    await scheduler.tick(new Date('2030-01-01T08:00:00Z'))
    expect(calls).toEqual([]); expect(store.get('uncertain')?.metadata.execution_recovery_required).toBe(true)
    await scheduler.tick(new Date('2030-01-01T09:01:00Z'))
    expect(calls).toEqual(['boundary']); expect(store.get('uncertain')?.paused).toBe(true)
    expect(() => CronJob.fromRecord({ id: 'bad', prompt: 'bad', missed_run_policy: 'replay' })).toThrow('missedRunPolicy')
    expect(() => CronJob.fromRecord({ id: 'bad', prompt: 'bad', misfire_grace_seconds: 0 })).toThrow('misfire_grace_seconds')
  }, 'xerxes-cron-lease-')
})
