// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { existsSync } from 'node:fs'
import { mkdir, readFile, realpath, rename, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { CronJob, JobStore } from '../src/cron/jobs.js'
import { factoryDigest } from '../src/daemon/factoryWorkflow.js'
import { movedExtra, movedMetadata, movedPath } from '../src/daemon/projectMove.js'
import type { TurnRunner } from '../src/daemon/runtime.js'
import { projectMemoryDirectoryFor } from '../src/memory/agentMemory.js'
import { eventFrame, withInMemoryDaemon, type InMemoryDaemonContext } from './support/daemonHarness.js'
import { withEnv, withTempDir } from './support/tempWorkspace.js'

const runner: TurnRunner = { async *run(session, text) { yield { type: 'text_part', payload: { text: `${text} in ${session.cwd}` } } } }

interface Project extends InMemoryDaemonContext { readonly before: string; readonly after: string; readonly jobs: JobStore }

async function withProject(body: (ctx: Project) => Promise<void>, run: TurnRunner = runner): Promise<void> {
  await withTempDir(home => withEnv({ XERXES_HOME: home }, () => {
    const jobs = new JobStore(join(home, 'jobs.json'))
    return withInMemoryDaemon(async ctx => {
      const root = await realpath(ctx.dir), before = join(root, 'before'), after = join(root, 'after')
      await mkdir(before)
      await body({ ...ctx, before, after, jobs })
    }, { runner: run, serverOptions: { cronStoreFactory: () => jobs } })
  }))
}

async function thread(ctx: InMemoryDaemonContext, folder: string, key: string): Promise<{ id: string; client: ReturnType<InMemoryDaemonContext['connectClient']> }> {
  const client = ctx.connectClient(key)
  const opened = await client.call('initialize', { session_key: key, project_dir: folder })
  expect(opened.cwd_missing).toBeUndefined()
  await client.call('prompt', { user_input: 'Hello' })
  await client.next(eventFrame('turn_end'))
  await ctx.runtime.flushSessions()
  return { id: String(opened.session_id), client }
}

test('only paths inside the project move', () => {
  expect(movedPath('/a/app', '/a/app', '/b/new')).toBe('/b/new')
  expect(movedPath('/a/app/web', '/a/app', '/b/new')).toBe('/b/new/web')
  expect(movedPath('/a/app-two', '/a/app', '/b/new')).toBeUndefined()
  expect(movedMetadata({ project_root: '/a/app', title: 'T', acp_binding: { cwd: '/a/app', agent_id: 'antigravity' } }, '/a/app', '/b/new'))
    .toEqual({ project_root: '/b/new', title: 'T', acp_binding: { cwd: '/b/new', agent_id: 'antigravity' } })
  expect(movedMetadata({ project_root: '/a/other', acp_binding: { cwd: '/a/other' } }, '/a/app', '/b/new'))
    .toEqual({ project_root: '/a/other', acp_binding: { cwd: '/a/other' } })
})

test('a Darius job moves with its project', () => {
  const route = (cwd: string) => JSON.stringify([cwd, 'default', 'm', 'main', 'code'])
  const job = (cwd: string) => ({ route: route(cwd), scenario: '', run: { id: 'r', workflow: { model: 'm', binding: factoryDigest(route(cwd)) } } })
  expect(movedExtra({ kept: 1, factory_v1: job('/a/app') }, '/a/app', '/b/new')).toEqual({ kept: 1, factory_v1: job('/b/new') })
  const other = { factory_v1: job('/a/app-two') }
  expect(movedExtra(other, '/a/app', '/b/new')).toBe(other)
})

test('a renamed project keeps its threads, notes and schedules', async () => {
  await withProject(async ctx => {
    const { before, after, client: owner, jobs, runtime } = ctx
    const open = await thread(ctx, before, 'open-thread'), closed = await thread(ctx, before, 'closed-thread')
    const other = join(dirname(before), 'before-two')
    await mkdir(other)
    const unrelated = await thread(ctx, other, 'other-thread')
    runtime.evictSession('closed-thread')
    const notes = join(projectMemoryDirectoryFor(before), 'MEMORY.md')
    await mkdir(dirname(notes), { recursive: true })
    await writeFile(notes, 'Use tabs')
    jobs.add(new CronJob({ id: 'nightly', prompt: 'Check', schedule: '0 1 * * *', projectRoot: before }))

    expect(await owner.call('workspace.relocate', { from: before, to: other })).toMatchObject({ ok: false, error: expect.stringContaining('still exists') })
    await rename(before, after)

    // The agent program exists. Only the folder is gone, and the message has to say so.
    const failed = await open.client.call('acp.connect', { session_id: open.id, agent_id: 'custom', command: process.execPath })
    expect(failed).toMatchObject({ ok: false, code: 'project-missing' })
    expect(String(failed.error)).toContain(before)
    expect(String(failed.error)).not.toContain('ENOENT')
    // A window that was open through the rename learns of it from the next message.
    open.client.frames.length = 0
    await open.client.call('prompt', { user_input: 'Still there?' })
    await open.client.next(eventFrame('turn_end'))
    expect(open.client.eventsOf('status_update').some(p => p.cwd_missing === true)).toBe(true)
    const again = ctx.connectClient('second-window')
    expect(await again.call('initialize', { resume_session_id: open.id, project_dir: before })).toMatchObject({ ok: true, cwd_missing: true })

    expect(await owner.call('workspace.relocate', { from: before, to: join(after, 'nope') })).toMatchObject({ ok: false, error: expect.stringContaining('Not a folder') })
    expect(await owner.call('workspace.relocate', { from: 'before', to: after })).toMatchObject({ ok: false })
    const moved = await owner.call('workspace.relocate', { from: before, to: after })
    expect(moved).toEqual({ ok: true, from: before, to: after, moved: 2 })

    for (const id of [open.id, closed.id]) {
      const reopened = await ctx.connectClient(`again-${id}`).call('initialize', { resume_session_id: id, project_dir: after })
      expect(reopened).toMatchObject({ ok: true, cwd: after })
      expect(reopened.cwd_missing).toBeUndefined()
      expect(JSON.stringify(reopened.session)).toContain('Hello')
    }
    const saved = await runtime.listSavedSessions()
    expect(Object.fromEntries(saved.map(s => [s.id, s.cwd]))).toEqual({ [open.id]: after, [closed.id]: after, [unrelated.id]: other })
    expect(await readFile(join(projectMemoryDirectoryFor(after), 'MEMORY.md'), 'utf8')).toBe('Use tabs')
    expect(existsSync(notes)).toBe(false)
    expect(jobs.get('nightly')?.projectRoot).toBe(after)

    // The moved thread works on, in the new folder.
    open.client.frames.length = 0
    await open.client.call('prompt', { user_input: 'Next' })
    expect(JSON.stringify(await open.client.next(eventFrame('text_part')))).toContain(`Next in ${after}`)
  })
})

test('notes already at the new folder are kept, and the caller is told', async () => {
  await withProject(async ctx => {
    const { before, after, client } = ctx
    await thread(ctx, before, 'noted')
    for (const [folder, text] of [[before, 'old'], [after, 'new']] as const) {
      await mkdir(projectMemoryDirectoryFor(folder), { recursive: true })
      await writeFile(join(projectMemoryDirectoryFor(folder), 'MEMORY.md'), text)
    }
    await rename(before, after)
    expect(await client.call('workspace.relocate', { from: before, to: after })).toMatchObject({ ok: true, moved: 1, warnings: [expect.stringContaining('notes of its own')] })
    expect(await readFile(join(projectMemoryDirectoryFor(after), 'MEMORY.md'), 'utf8')).toBe('new')
    expect(await readFile(join(projectMemoryDirectoryFor(before), 'MEMORY.md'), 'utf8')).toBe('old')
  })
})

test('a project with work running is not moved', async () => {
  const gate = Promise.withResolvers<void>()
  await withProject(async ctx => {
    const { before, after, runtime } = ctx, client = ctx.connectClient('busy')
    const opened = await client.call('initialize', { session_key: 'busy', project_dir: before })
    const turn = client.call('prompt', { user_input: 'Long' })
    await client.next(eventFrame('text_part'))
    await rename(before, after)
    expect(await ctx.connectClient('mover').call('workspace.relocate', { from: before, to: after })).toMatchObject({ ok: false, error: expect.stringContaining('still running') })
    expect(runtime.sessionById(String(opened.session_id))?.cwd).toBe(before)
    gate.resolve()
    await turn
    await client.next(eventFrame('turn_end'))
  }, { async *run() { yield { type: 'text_part', payload: { text: 'Working' } }; await gate.promise } })
})
