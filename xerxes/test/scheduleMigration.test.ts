// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

import { JobStore } from '../src/cron/jobs.js'
import { migrateScheduledTrigger, previewScheduleMigration } from '../src/cron/migration.js'
import { Scheduler } from '../src/runtime/scheduler.js'
import { withTempDir } from './support/tempWorkspace.js'

test('preview reports unsupported dependencies without disabling any source', () => withTempDir(async dir => {
  const source = new Scheduler({ directory: dir }), target = new JobStore(join(dir, 'jobs.json'))
  for (const id of ['simple', 'dependent']) {
    await source.createTrigger({ id, owner: 'user', schedule: { kind: 'interval', intervalSeconds: 60 }, payload: { id, objective: 'Review', creatorId: 'user', dependencies: id === 'dependent' ? ['other'] : [] } })
  }
  const preview = await previewScheduleMigration(source, dir)
  expect(preview.find(i => i.id === 'simple')).toMatchObject({ supported: true, enabled: true, destination: null })
  expect(preview.find(i => i.id === 'dependent')).toMatchObject({ supported: false, enabled: true, reason: 'Dependent trigger tasks require explicit workflow migration' })
  await expect(migrateScheduledTrigger(source, target, 'dependent', dir)).rejects.toThrow('workflow migration')
  expect([...(await source.load()).triggers.values()].every(t => t.enabled && !t.migratedTo)).toBe(true)
  expect(target.listJobs()).toHaveLength(0)
}, 'schedule-preview-'))

test('migration fences the source and idempotently imports a paused interval job', () => withTempDir(async dir => {
  const source = new Scheduler({ directory: dir }), target = new JobStore(join(dir, 'jobs.json'))
  const def = { id: 'old', owner: 'user', schedule: { kind: 'interval' as const, intervalSeconds: 30 }, payload: { id: 'task', objective: 'Review code', creatorId: 'user', dependencies: [] } }
  await source.createTrigger(def)
  const id = await migrateScheduledTrigger(source, target, 'old', dir)
  expect(target.get(id)?.intervalSeconds).toBe(30); expect(target.get(id)?.paused).toBe(true); expect(await source.evaluate()).toEqual([])
  await expect(source.enableTrigger('old')).rejects.toThrow('migrated')
  await expect(source.createTrigger(def)).rejects.toThrow('migrated')
  await expect(source.removeTrigger('old')).rejects.toThrow('recovery record')
  target.update(id, { prompt: 'Reviewed settings' })
  expect(await migrateScheduledTrigger(source, target, 'old', dir)).toBe(id)
  expect(target.listJobs()).toHaveLength(1); expect(target.get(id)?.prompt).toBe('Reviewed settings')
}, 'schedule-migrate-'))

test('failed transfer stays fenced and can retry only its recorded destination', () => withTempDir(async dir => {
  const source = new Scheduler({ directory: dir })
  await source.createTrigger({ id: 'old', owner: 'user', schedule: { kind: 'interval', intervalSeconds: 30 }, payload: { id: 'task', objective: 'Review', creatorId: 'user', dependencies: [] } })
  await expect(source.migrateTrigger('old', 'target', async () => { throw new Error('disk full') })).rejects.toThrow('disk full')
  const restored = new Scheduler({ directory: dir })
  expect((await restored.load()).triggers.get('old')?.enabled).toBe(false); expect(await restored.evaluate()).toEqual([])
  await expect(restored.migrateTrigger('old', 'other', async () => {})).rejects.toThrow('another destination')
  let transferred = false
  await restored.migrateTrigger('old', 'target', async () => { transferred = true })
  expect(transferred).toBe(true)
}, 'schedule-migrate-failure-'))
