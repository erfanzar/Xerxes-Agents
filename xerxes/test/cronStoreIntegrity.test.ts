// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFileSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

import { CronJob, JobStore } from '../src/cron/jobs.js'
import { withTempDir } from './support/tempWorkspace.js'

const rev = (job: CronJob) => Bun.hash(JSON.stringify(job.toRecord())).toString(16)

test('removal refuses a schedule changed after inspection, including a new execution receipt', () => withTempDir(async dir => {
  const store = new JobStore(join(dir, 'jobs.json')), job = store.add(new CronJob({ id: 'guarded', prompt: 'work' })), r = rev(job)
  store.update(job.id, { metadata: { execution_receipt: { state: 'running' } } })
  expect(() => store.remove(job.id, r)).toThrow('Schedule changed')
  expect(store.get(job.id)?.metadata.execution_receipt).toEqual({ state: 'running' })
  expect(store.remove(job.id, rev(store.get(job.id)!))).toBe(true)
}, 'cron-remove-revision-'))

for (const contents of ['{torn', '{}', '[null]', '[{"id":"broken"}]', '[{"id":"same","prompt":"a"},{"id":"same","prompt":"b"}]']) {
  test(`cron store preserves invalid data during reads and mutations: ${contents}`, () => withTempDir(async dir => {
    const path = join(dir, 'jobs.json')
    writeFileSync(path, contents)
    const store = new JobStore(path)
    expect(() => store.listJobs()).toThrow(); expect(() => store.add(new CronJob({ id: 'new', prompt: 'work' }))).toThrow()
    expect(() => store.update('broken', { paused: true })).toThrow(); expect(() => store.remove('broken')).toThrow()
    expect(readFileSync(path, 'utf8')).toBe(contents)
  }, 'cron-integrity-'))
}

test('cron invalid updates fail before persistence and valid legacy records remain usable', () => withTempDir(async dir => {
  const path = join(dir, 'jobs.json')
  writeFileSync(path, '[{"id":"legacy","prompt":"work"}]')
  const store = new JobStore(path), before = readFileSync(path, 'utf8')
  expect(() => store.update('legacy', { prompt: '' })).toThrow(); expect(() => store.add(new CronJob({ id: '', prompt: 'work' }))).toThrow()
  expect(readFileSync(path, 'utf8')).toBe(before)
  expect(store.update('legacy', { paused: true })?.paused).toBe(true); expect(new JobStore(path).get('legacy')?.prompt).toBe('work')
}, 'cron-integrity-'))

test('cron refuses to recreate a store deleted after opening', () => withTempDir(async dir => {
  const path = join(dir, 'jobs.json'), store = new JobStore(path)
  store.add(new CronJob({ id: 'existing', prompt: 'work' })); rmSync(path)
  expect(() => store.add(new CronJob({ id: 'new', prompt: 'work' }))).toThrow(); expect(() => readFileSync(path)).toThrow(); expect(() => new JobStore(dir)).toThrow()
}, 'cron-integrity-'))

test('cron writer lock rejects contention and releases after an executor exits', () => withTempDir(async dir => {
  const path = join(dir, 'jobs.json'), store = new JobStore(path)
  store.add(new CronJob({ id: 'existing', prompt: 'work' }))
  const child = Bun.spawn([process.execPath, '--eval', `import { Database } from 'bun:sqlite'; const db = new Database(process.argv[1]); db.exec('BEGIN IMMEDIATE'); console.log('locked'); await Bun.sleep(60000);`, `${path}.writer.sqlite`], { stdout: 'pipe', stderr: 'pipe' })
  try {
    const reader = child.stdout.getReader(), ready = await reader.read()
    expect(new TextDecoder().decode(ready.value)).toContain('locked'); reader.releaseLock()
    expect(() => store.add(new CronJob({ id: 'blocked', prompt: 'work' }))).toThrow()
    expect(store.listJobs().map(j => j.id)).toEqual(['existing'])
    child.kill('SIGKILL'); await child.exited
    store.add(new CronJob({ id: 'after', prompt: 'work' }))
    expect(store.listJobs().map(j => j.id)).toEqual(['existing', 'after'])
  } finally { child.kill(); await child.exited }
}, 'cron-writer-'))

test('cron revision check inside the writer transaction preserves newer edits', () => withTempDir(async dir => {
  const path = join(dir, 'jobs.json'), first = new JobStore(path), r = rev(first.add(new CronJob({ id: 'shared', prompt: 'original' })))
  new JobStore(path).update('shared', { prompt: 'newer' })
  expect(() => first.update('shared', { prompt: 'stale' }, r)).toThrow('Schedule changed')
  expect(first.get('shared')?.prompt).toBe('newer')
}, 'cron-revision-'))
