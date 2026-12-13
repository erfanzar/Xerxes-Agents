// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { realpath } from 'node:fs/promises'
import { join } from 'node:path'

import { CronJob, JobStore } from '../src/cron/jobs.js'
import { requestDaemonControl } from '../src/daemon/controlClient.js'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { withTempDir } from './support/tempWorkspace.js'

test('schedule.remove rejects unfinished execution receipts and preserves archived evidence', () => withTempDir(async rawDir => {
  const dir = await realpath(rawDir), store = new JobStore(join(dir, 'jobs.json')), socketPath = join(dir, 'daemon.sock')
  const archive = join(dir, 'archive', 'guarded', 'result.md')
  await Bun.write(archive, 'retained evidence')
  store.add(new CronJob({ id: 'guarded', prompt: 'work', paused: true, projectRoot: dir, metadata: { execution_receipt: { state: 'running', occurrence: 'fixture' } } }))
  const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: dir, sessionDirectory: join(dir, 'sessions') })
  const server = new DaemonServer({ runtime, socketPath, projectDirectory: dir, cronStoreFactory: () => store, cronLeasePath: join(dir, 'lease'), cronArchiveDirectory: join(dir, 'archive') })
  await server.start()
  try {
    expect(await requestDaemonControl(socketPath, 'schedule.remove', { schedule_id: 'guarded' })).toMatchObject({ ok: false })
    expect(store.get('guarded')).toBeDefined(); store.update('guarded', { metadata: {} })
    expect(await requestDaemonControl(socketPath, 'schedule.remove', { schedule_id: 'guarded' })).toEqual({ ok: true, schedule_id: 'guarded', removed: true })
    expect(store.get('guarded')).toBeUndefined(); expect(await Bun.file(archive).text()).toBe('retained evidence')
  } finally { await server.stop() }
}, 'schedule-remove-'))
