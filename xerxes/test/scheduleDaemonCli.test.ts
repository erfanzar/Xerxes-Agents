// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFile, readdir, realpath } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import process from 'node:process'

import { InMemoryDaemonRuntime, type DaemonEvent, type TurnRunner } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { JobStore } from '../src/cron/jobs.js'
import { withTempDir } from './support/tempWorkspace.js'

const rootDir = resolve(import.meta.dir, '..')

async function invokeCli(args: readonly string[]) {
  const child = Bun.spawn({ cmd: [process.execPath, 'src/cli.ts', ...args], cwd: rootDir, stdout: 'pipe', stderr: 'pipe' })
  return { exit: await child.exited, stdout: await new Response(child.stdout).text(), stderr: await new Response(child.stderr).text() }
}

async function waitFor<T>(read: () => T | Promise<T>, pred: (v: T) => boolean, timeoutMs = 4_500): Promise<T> {
  const deadline = Date.now() + timeoutMs
  let v = await read()
  while (!pred(v)) {
    if (Date.now() >= deadline) throw new Error(`condition was not met before ${timeoutMs}ms: ${JSON.stringify(v)}`)
    await Bun.sleep(50); v = await read()
  }
  return v
}

function jobIdFromStore(store: JobStore): string {
  const jobs = store.listJobs()
  if (jobs.length !== 1) throw new Error(`expected one scheduled job, found ${jobs.length}`)
  return jobs[0]!.id
}

test('schedule CLI uses the daemon CronScheduler for automatic runs and durable pause/resume', async () => {
  await withTempDir(async rawDir => {
    const dir = await realpath(rawDir), project = join(dir, 'project'), otherProject = join(dir, 'other-project')
    await Bun.write(join(project, 'marker.txt'), 'project'); await Bun.write(join(otherProject, 'marker.txt'), 'other')
    const socketPath = join(dir, 'daemon.sock'), jobsPath = join(dir, 'jobs.json'), leasePath = join(dir, 'scheduler.lease'), archiveDirectory = join(dir, 'archive')
    const calls: string[] = []
    const runner: TurnRunner = { async *run(s, text): AsyncGenerator<DaemonEvent> { calls.push(`${s.cwd}:${text}`); yield { type: 'text_part', payload: { text: 'scheduled fixture result' } } } }
    const runtime = new InMemoryDaemonRuntime(runner, { currentProjectDirectory: project, sessionDirectory: join(dir, 'sessions') })
    const store = new JobStore(jobsPath, { projectRoot: project })
    const mkServer = (cronStoreFactory: () => JobStore) => new DaemonServer({ socketPath, projectDirectory: project, runtime, autoTitle: false, cronStoreFactory, cronLeasePath: leasePath, cronArchiveDirectory: archiveDirectory, cronPollInterval: 25 })
    const server = mkServer(() => store)
    await server.start()
    try {
      const create = await invokeCli(['schedule', 'create', '--schedule', 'interval:1', '--objective', 'fixture automatic run', '--project-dir', project, '--socket', socketPath, '--timezone', 'UTC'])
      expect(create.exit).toBe(0); expect(create.stderr).toBe('')
      const persisted = new JobStore(jobsPath, { projectRoot: project }), id = jobIdFromStore(persisted)
      expect(persisted.get(id)).toMatchObject({ projectRoot: project, timezone: 'UTC', paused: false })

      await waitFor(() => store.get(id)?.lastRunAt, Boolean)
      expect(calls).toHaveLength(1); expect(calls[0]).toContain('fixture automatic run')
      const archived = await readdir(join(archiveDirectory, id)), archive = archived.find(n => n.endsWith('.md'))
      expect(archived.some(n => n.endsWith('.md'))).toBe(true); expect(archive).toBeDefined()
      expect(await readFile(join(archiveDirectory, id, archive!), 'utf8')).toContain('scheduled fixture result')

      const cli = (sub: string, dirArg = project) => invokeCli(['schedule', sub, '--id', id, '--project-dir', dirArg, '--socket', socketPath])
      expect((await cli('disable')).exit).toBe(0); expect(store.get(id)?.paused).toBe(true)
      const callsBeforePause = calls.length
      await Bun.sleep(1_200)
      expect(calls).toHaveLength(callsBeforePause)

      expect((await cli('fire')).exit).toBe(0)
      await waitFor(() => store.get(id)?.runsStarted ?? 0, n => n >= 2)
      expect(calls).toHaveLength(callsBeforePause + 1)

      await server.stop()
      const restarted = mkServer(() => new JobStore(jobsPath, { projectRoot: project }))
      await restarted.start()
      try {
        expect(new JobStore(jobsPath, { projectRoot: project }).get(id)?.paused).toBe(true)
        expect((await cli('enable')).exit).toBe(0)
        await waitFor(() => new JobStore(jobsPath, { projectRoot: project }).get(id)?.runsStarted ?? 0, n => n >= 3)
        const foreign = await cli('remove', otherProject)
        expect(foreign.exit).not.toBe(0); expect(`${foreign.stdout}\n${foreign.stderr}`).toMatch(/workspace|project|not found/i)
        expect(new JobStore(jobsPath, { projectRoot: project }).get(id)).toBeDefined()
      } finally { await restarted.stop() }
    } finally { await server.stop() }
  }, 'xerxes-schedule-daemon-cli-')
}, 20_000)
