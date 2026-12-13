// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

import { Scheduler } from '../src/runtime/scheduler.js'
import { withTempDir } from './support/tempWorkspace.js'

const taskPayload = (id: string): Parameters<Scheduler['createTrigger']>[0]['payload'] => ({ id, objective: `scheduled task ${id}`, creatorId: 'scheduler', dependencies: [] })

test('scheduler creates, disables, enables, and removes triggers durably', () => withTempDir(async directory => {
  const scheduler = new Scheduler({ directory, now: () => 1_000 })
  expect((await scheduler.createTrigger({ id: 't1', owner: 'user', schedule: { kind: 'interval', intervalSeconds: 60 }, payload: taskPayload('t1-run') })).enabled).toBeTrue()
  await scheduler.disableTrigger('t1'); expect((await scheduler.load()).triggers.get('t1')?.enabled).toBeFalse()
  await scheduler.enableTrigger('t1'); expect((await scheduler.load()).triggers.get('t1')?.enabled).toBeTrue()
  await scheduler.removeTrigger('t1'); expect((await scheduler.load()).triggers.has('t1')).toBeFalse()
}, 'xerxes-scheduler-'))

test('scheduler evaluates interval triggers and records delivery idempotency', () => withTempDir(async directory => {
  let now = 1_000
  const scheduler = new Scheduler({ directory, now: () => now })
  await scheduler.createTrigger({ id: 'every-minute', owner: 'user', schedule: { kind: 'interval', intervalSeconds: 60 }, payload: taskPayload('every-minute-run') })
  expect(await scheduler.evaluate(now)).toHaveLength(1)
  await scheduler.fire('every-minute', 'delivery-1')
  expect((await scheduler.fire('every-minute', 'delivery-1')).fired).toBeFalse()
  now += 61_000; expect(await scheduler.evaluate(now)).toHaveLength(1)
}, 'xerxes-scheduler-'))

test('scheduler matches cron patterns against current time', () => withTempDir(async directory => {
  const scheduler = new Scheduler({ directory, now: () => new Date('2026-08-26T14:05:00.000Z').getTime() })
  await scheduler.createTrigger({ id: 'top-of-hour', owner: 'user', schedule: { kind: 'cron', minute: '5', hour: '14' }, payload: taskPayload('cron-run') })
  expect(await scheduler.evaluate()).toHaveLength(1)
  expect(await new Scheduler({ directory, now: () => new Date('2026-08-26T14:06:00.000Z').getTime() }).evaluate()).toHaveLength(0)
}, 'xerxes-scheduler-cron-'))

test('scheduler only fires webhook and event triggers', () => withTempDir(async directory => {
  const scheduler = new Scheduler({ directory })
  await scheduler.createTrigger({ id: 'web', owner: 'user', schedule: { kind: 'webhook', path: '/webhook' }, payload: taskPayload('web-run') })
  await scheduler.createTrigger({ id: 'interval', owner: 'user', schedule: { kind: 'interval', intervalSeconds: 1 }, payload: taskPayload('interval-run') })
  expect((await scheduler.fire('web', 'd1')).fired).toBeTrue(); expect((await scheduler.fire('interval', 'd2')).fired).toBeFalse()
}, 'xerxes-scheduler-fire-'))

test('a time-based trigger stops being due once it is recorded as fired', () => withTempDir(async directory => {
  let clock = 1_000_000
  const scheduler = new Scheduler({ directory, now: () => clock })
  await scheduler.createTrigger({ id: 'hourly', owner: 'user', schedule: { kind: 'interval', intervalSeconds: 3600 }, payload: taskPayload('hourly-run') })
  expect((await scheduler.evaluate()).map(t => t.id)).toEqual(['hourly'])
  expect(await scheduler.markFired('hourly')).toBe(true); expect(await scheduler.evaluate()).toEqual([])
  clock += 3599 * 1000; expect(await scheduler.evaluate()).toEqual([])
  clock += 2 * 1000; expect((await scheduler.evaluate()).map(t => t.id)).toEqual(['hourly'])
}, 'xerxes-scheduler-interval-'))

test('concurrent fires of one delivery id produce exactly one task', () => withTempDir(async directory => {
  const scheduler = new Scheduler({ directory })
  await scheduler.createTrigger({ id: 'hook', owner: 'user', schedule: { kind: 'webhook', path: '/incoming' }, payload: taskPayload('hook-run') })
  const results = await Promise.all([scheduler.fire('hook', 'delivery-1'), scheduler.fire('hook', 'delivery-1'), scheduler.fire('hook', 'delivery-1')])
  expect(results.filter(r => r.fired)).toHaveLength(1)
}, 'xerxes-scheduler-race-'))

test('markFired preserves an explicit occurrence time instead of replacing it with the clock', () => withTempDir(async directory => {
  const scheduler = new Scheduler({ directory, now: () => 100000 })
  await scheduler.createTrigger({ id: 'interval', owner: 'user', schedule: { kind: 'interval', intervalSeconds: 10 }, payload: taskPayload('interval') })
  await scheduler.markFired('interval', 95000)
  expect((await scheduler.load()).triggers.get('interval')?.lastFiredAt).toBe(95000)
  expect(await scheduler.evaluate(104999)).toEqual([]); expect((await scheduler.evaluate(105000)).map(t => t.id)).toEqual(['interval'])
}, 'scheduler-occurrence-'))

test('trigger configuration changes serialize with delivery deduplication across instances', () => withTempDir(async directory => {
  const first = new Scheduler({ directory }), second = new Scheduler({ directory })
  await first.createTrigger({ id: 'event', owner: 'user', schedule: { kind: 'event', topic: 'build' }, payload: taskPayload('event') })
  const [disabled, fired] = await Promise.all([first.disableTrigger('event'), second.fire('event', 'delivery')])
  expect(disabled).toBeUndefined(); expect(fired.fired).toBe(false)
  await second.enableTrigger('event')
  expect((await Promise.all([first.fire('event', 'delivery'), second.fire('event', 'delivery')])).filter(r => r.fired)).toHaveLength(1)
}, 'scheduler-mutation-'))

test('legacy scheduler rejects a competing writer and resumes after its process exits', () => withTempDir(async directory => {
  const scheduler = new Scheduler({ directory })
  await scheduler.createTrigger({ id: 'event', owner: 'user', schedule: { kind: 'event', topic: 'build' }, payload: taskPayload('event') })
  const child = Bun.spawn([process.execPath, '--eval', "import { Database } from 'bun:sqlite'; const db=new Database(process.argv[1]); db.exec('BEGIN IMMEDIATE'); console.log('locked'); await Bun.sleep(60000);", join(directory, 'scheduler.writer.sqlite')], { stdout: 'pipe', stderr: 'pipe' })
  try {
    const reader = child.stdout.getReader()
    expect(new TextDecoder().decode((await reader.read()).value)).toContain('locked'); reader.releaseLock()
    await expect(scheduler.disableTrigger('event')).rejects.toThrow()
    expect((await scheduler.load()).triggers.get('event')?.enabled).toBe(true)
    child.kill('SIGKILL'); await child.exited
    await scheduler.disableTrigger('event'); expect((await scheduler.load()).triggers.get('event')?.enabled).toBe(false)
  } finally { child.kill(); await child.exited }
}, 'scheduler-lock-'))
