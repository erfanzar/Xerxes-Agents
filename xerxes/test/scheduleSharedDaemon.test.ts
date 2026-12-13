// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, realpath } from 'node:fs/promises'
import { join } from 'node:path'

import { CronJob, JobStore } from '../src/cron/jobs.js'
import { requestDaemonControl } from '../src/daemon/controlClient.js'
import { InMemoryDaemonRuntime, type DaemonEvent } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { withTempDir } from './support/tempWorkspace.js'

async function waitFor(pred: () => boolean, timeoutMs = 3_000) {
  const deadline = Date.now() + timeoutMs
  while (!pred()) { if (Date.now() >= deadline) throw new Error('condition was not met in time'); await Bun.sleep(10) }
}

test('schedule RPCs from a session-less CLI connection manage the project they name', () => withTempDir(async rawDir => {
  const dir = await realpath(rawDir), launch = join(dir, 'launch'), other = join(dir, 'other'), socketPath = join(dir, 'daemon.sock')
  await mkdir(launch); await mkdir(other)
  const store = new JobStore(join(dir, 'jobs.json'))
  store.add(new CronJob({ id: 'in-launch', prompt: 'a', paused: true, intervalSeconds: 60, projectRoot: launch }))
  store.add(new CronJob({ id: 'in-other', prompt: 'b', paused: true, intervalSeconds: 60, projectRoot: other }))
  const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: launch, sessionDirectory: join(dir, 'sessions') })
  const server = new DaemonServer({ runtime, socketPath, projectDirectory: launch, cronStoreFactory: () => store, cronLeasePath: join(dir, 'lease'), cronArchiveDirectory: join(dir, 'archive') })
  await server.start()
  try {
    const listed = await requestDaemonControl(socketPath, 'schedule.list', { expected_project_directory: other })
    expect(listed.ok).toBe(true); expect((listed.jobs as { id: string }[]).map(j => j.id)).toEqual(['in-other'])
    expect((await requestDaemonControl(socketPath, 'schedule.inspect', { schedule_id: 'in-launch', expected_project_directory: other })).ok).toBe(false)
    expect(((await requestDaemonControl(socketPath, 'schedule.list', { expected_project_directory: launch })).jobs as { id: string }[]).map(j => j.id)).toEqual(['in-launch'])
    expect(await requestDaemonControl(socketPath, 'schedule.list', { expected_project_directory: 42 })).toMatchObject({ ok: false })
  } finally { await server.stop() }
}, 'schedule-shared-daemon-'))

test('a follow-up queued behind its conversation turn runs instead of timing out unrun', () => withTempDir(async rawDir => {
  const dir = await realpath(rawDir), prompts: string[] = []
  const runtime = new InMemoryDaemonRuntime({ async *run(_s, text): AsyncGenerator<DaemonEvent> { prompts.push(text); yield { type: 'text_part', payload: { text: 'follow-up done' } } } }, { currentProjectDirectory: dir, sessionDirectory: join(dir, 'sessions') })
  const chat = await runtime.openSession('chat'), store = new JobStore(join(dir, 'jobs.json'))
  store.add(new CronJob({ id: 'followup', prompt: 'check the build', oneshot: true, maxRuns: 2, targetSessionId: chat.id, nextRunAt: new Date(Date.now() - 1_000).toISOString() }))
  const server = new DaemonServer({ runtime, socketPath: join(dir, 'daemon.sock'), projectDirectory: dir, cronStoreFactory: () => store, cronLeasePath: join(dir, 'lease'), cronArchiveDirectory: join(dir, 'archive'), cronJobTimeout: 100, cronPollInterval: 10 })
  const humanTurn = (server as unknown as { withSessionOperation(k: string, op: () => Promise<void>): Promise<void> }).withSessionOperation('chat', () => Bun.sleep(400))
  await server.start()
  try {
    await humanTurn
    await waitFor(() => store.get('followup') === undefined || typeof store.get('followup')?.metadata.last_error === 'string')
    expect(store.get('followup')?.metadata.last_error).toBeUndefined(); expect(prompts.some(p => p.includes('check the build'))).toBe(true)
  } finally { await server.stop() }
}, 'schedule-followup-queue-'))
