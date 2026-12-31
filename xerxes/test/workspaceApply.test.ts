// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterAll, expect, test } from 'bun:test'
import { cp, readdir, realpath, rename, rm } from 'node:fs/promises'
import { hostname } from 'node:os'
import { join } from 'node:path'

import { nativeSubagentWorktrees } from '../src/runtime/subagentWorktrees.js'
import { applyWorkspacePatch, recoverWorkspaceApply, type WorkspaceGit } from '../src/runtime/workspaceApply.js'
import { makeTempDir, sanitizedGitEnv } from './support/tempWorkspace.js'

let baseRepoTemplate: string | undefined
let cachedDeadPid: number | undefined

afterAll(async () => {
  if (baseRepoTemplate) await rm(baseRepoTemplate, { recursive: true, force: true })
})

const runGit = (defaultCwd: string): WorkspaceGit => async (args, cwd = defaultCwd, env = {}, raw = false) => {
  const child = Bun.spawn(['git', '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', '-c', 'commit.gpgsign=false', '-c', 'core.hooksPath=/dev/null', ...args], {
    cwd, env: { ...sanitizedGitEnv(), GIT_OPTIONAL_LOCKS: '0', ...env }, stdout: 'pipe', stderr: 'pipe',
  })
  const [code, output, error] = await Promise.all([child.exited, new Response(child.stdout).text(), new Response(child.stderr).text()])
  if (code) throw new Error(error)
  return raw ? output : output.trim()
}

async function deadPid(): Promise<number> {
  if (cachedDeadPid !== undefined) {
    try { process.kill(cachedDeadPid, 0) } catch { return cachedDeadPid }
  }
  const child = Bun.spawn([process.execPath, '-e', 'process.exit(0)'], { stdout: 'ignore', stderr: 'ignore' })
  await child.exited
  cachedDeadPid = child.pid
  return child.pid
}

async function withFixture<T>(body: (f: {
  root: string; git: WorkspaceGit; port: ReturnType<typeof nativeSubagentWorktrees>
  tree: Awaited<ReturnType<ReturnType<typeof nativeSubagentWorktrees>['create']>>; id: string; storage: string
}) => Promise<T>): Promise<T> {
  if (!baseRepoTemplate) {
    baseRepoTemplate = await realpath(await makeTempDir('xerxes-apply-tpl-'))
    const g = runGit(baseRepoTemplate)
    await g(['init'])
    await Promise.all([
      Bun.write(join(baseRepoTemplate, 'a.txt'), 'original a\n'),
      Bun.write(join(baseRepoTemplate, 'b.txt'), 'original b\n'),
      Bun.write(join(baseRepoTemplate, 'binary.bin'), new Uint8Array([0, 1, 255])),
    ])
    await g(['add', '.'])
    await g(['commit', '-m', 'apply fixture'])
  }
  const root = await realpath(await makeTempDir('xerxes-apply-'))
  try {
    await cp(baseRepoTemplate, root, { recursive: true })
    const git = runGit(root), port = nativeSubagentWorktrees(root)
    const tree = await port.create({ taskId: 'apply', taskName: 'Apply' })
    const id = tree.branch.replace('xerxes/agent-', '')
    await Promise.all([Bun.write(join(tree.path, 'a.txt'), 'agent a\n'), Bun.write(join(tree.path, 'b.txt'), 'agent b\n')])
    return await body({ root, git, port, tree, id, storage: join(root, '.git/xerxes-agent-worktrees') })
  } finally { await rm(root, { recursive: true, force: true }) }
}

const applyOnce = async (f: { port: ReturnType<typeof nativeSubagentWorktrees>; id: string }) => {
  const review = await f.port.inspect(f.id), check = await f.port.checkApply(f.id, review.reviewId)
  return { review, check, applied: await f.port.apply(f.id, review.reviewId, check.destinationState!) }
}

test('checked integration applies text, binary, rename and new files while preserving the parent index and source', () => withFixture(async f => {
  await rename(join(f.tree.path, 'a.txt'), join(f.tree.path, 'renamed.txt'))
  await Promise.all([
    Bun.write(join(f.tree.path, 'binary.bin'), new Uint8Array([0, 42, 255])),
    Bun.write(join(f.tree.path, 'new.txt'), 'new agent file\n'),
    Bun.write(join(f.root, 'staged.txt'), 'user staged file'),
  ])
  await f.git(['add', 'staged.txt'])
  const index = await Bun.file(join(f.root, '.git/index')).bytes()
  const review = await f.port.inspect(f.id), check = await f.port.checkApply(f.id, review.reviewId)
  expect(check.canApply).toBe(true)
  const applied = await f.port.apply(f.id, review.reviewId, check.destinationState!)
  expect(applied.status).toBe('applied')
  expect(await Bun.file(join(f.root, 'a.txt')).exists()).toBe(false)
  expect(await Bun.file(join(f.root, 'renamed.txt')).text()).toBe('agent a\n')
  expect(await Bun.file(join(f.root, 'new.txt')).text()).toBe('new agent file\n')
  expect(await Bun.file(join(f.root, 'binary.bin')).bytes()).toEqual(new Uint8Array([0, 42, 255]))
  expect(await Bun.file(join(f.root, '.git/index')).bytes()).toEqual(index)
  expect(await Bun.file(join(f.tree.path, 'renamed.txt')).text()).toBe('agent a\n')
  expect(await Bun.file(join(applied.backupPath, 'record.json')).json()).toMatchObject({ status: 'applied', reviewId: review.reviewId })
  await expect(f.port.apply(f.id, review.reviewId, check.destinationState!)).rejects.toThrow('Destination changed')
}))

test('a change that empties a folder can be applied', () => withFixture(async f => {
  await Bun.write(join(f.root, 'old/deep/only.txt'), 'owner\n')
  await f.git(['add', '.']); await f.git(['commit', '-m', 'one file in its own folder'])
  const tree = await f.port.create({ taskId: 'empty', taskName: 'Empty' })
  await rm(join(tree.path, 'old'), { recursive: true })
  const { applied } = await applyOnce({ port: f.port, id: tree.branch.replace('xerxes/agent-', '') })
  expect(applied.status).toBe('applied')
  expect(await readdir(f.root)).not.toContain('old')
}))

test.each([false, true])('partial apply failure restores owned writes and preserves concurrent changes (concurrent=%s)', concurrent => withFixture(async f => {
  const review = await f.port.inspect(f.id), check = await f.port.checkApply(f.id, review.reviewId)
  const injected: WorkspaceGit = async (args, cwd, env, raw) => {
    if (cwd === f.root && args[0] === 'apply' && !args.includes('--check') && !args.includes('--numstat')) {
      await Bun.write(join(f.root, 'a.txt'), 'agent a\n')
      if (concurrent) await Bun.write(join(f.root, 'b.txt'), 'concurrent writer\n')
      throw new Error('injected partial write failure')
    }
    return f.git(args, cwd, env, raw)
  }
  await expect(applyWorkspacePatch({ git: injected, storage: f.storage, destination: f.root, patch: review.diff, reviewId: review.reviewId, destinationState: check.destinationState! }))
    .rejects.toThrow(concurrent ? 'needs-recovery' : 'rolled-back')
  expect(await Bun.file(join(f.root, 'a.txt')).text()).toBe('original a\n')
  expect(await Bun.file(join(f.root, 'b.txt')).text()).toBe(concurrent ? 'concurrent writer\n' : 'original b\n')
  const id = (await readdir(f.storage)).find(n => n.startsWith('integration-'))!
  expect((await Bun.file(join(f.storage, id, 'record.json')).json()).status).toBe(concurrent ? 'needs-recovery' : 'rolled-back')
  expect(await Bun.file(join(f.storage, id, 'original-0')).text()).toBe('original a\n')
}))

test('destination drift after checking rejects integration without replacing the newer file', () => withFixture(async f => {
  const review = await f.port.inspect(f.id), check = await f.port.checkApply(f.id, review.reviewId)
  await Bun.write(join(f.root, 'a.txt'), 'new parent work\n')
  await expect(f.port.apply(f.id, review.reviewId, check.destinationState!)).rejects.toThrow('Destination changed')
  expect(await Bun.file(join(f.root, 'a.txt')).text()).toBe('new parent work\n')
  expect(await Bun.file(join(f.root, 'b.txt')).text()).toBe('original b\n')
}))

test.each(['clean', 'concurrent', 'corrupt', 'live'] as const)('interrupted integration recovery: %s', scenario => withFixture(async f => {
  const { applied } = await applyOnce(f)
  const recordPath = join(applied.backupPath, 'record.json'), lockPath = join(f.storage, 'integration.lock')
  await Bun.write(recordPath, JSON.stringify({ ...await Bun.file(recordPath).json(), status: 'prepared' }))
  await Bun.write(join(f.root, 'b.txt'), scenario === 'concurrent' ? 'newer work\n' : 'original b\n')
  if (scenario === 'corrupt') await Bun.write(join(applied.backupPath, 'original-0'), 'damaged backup')
  await Bun.write(lockPath, JSON.stringify({ id: applied.id, pid: scenario === 'live' ? process.pid : await deadPid(), host: hostname() }))
  const recover = () => recoverWorkspaceApply({ git: f.git, destination: f.root, storage: f.storage, id: applied.id })
  if (scenario === 'corrupt' || scenario === 'live') {
    await expect(recover()).rejects.toThrow(scenario === 'corrupt' ? 'checksum mismatch' : 'still running')
    expect(await Bun.file(join(f.root, 'a.txt')).text()).toBe('agent a\n')
    expect(await Bun.file(lockPath).exists()).toBe(true)
  } else {
    expect(await recover()).toMatchObject({ status: scenario === 'clean' ? 'rolled-back' : 'needs-recovery', conflicts: scenario === 'clean' ? [] : ['b.txt'] })
    expect(await Bun.file(join(f.root, 'a.txt')).text()).toBe('original a\n')
    expect(await Bun.file(join(f.root, 'b.txt')).text()).toBe(scenario === 'clean' ? 'original b\n' : 'newer work\n')
    expect(await Bun.file(lockPath).exists()).toBe(false)
    expect(await recover()).toMatchObject({ status: scenario === 'clean' ? 'rolled-back' : 'needs-recovery' })
  }
}))

test.each(['preparation', 'apply', 'recovery'])('killed workers leave recoverable ownership (%s)', phase => withFixture(async f => {
  const review = await f.port.inspect(f.id), check = await f.port.checkApply(f.id, review.reviewId)
  const modulePath = new URL('../src/runtime/workspaceApply.ts', import.meta.url).pathname
  const workerPath = join(f.storage, 'crash-worker.ts'), lockPath = join(f.storage, 'integration.lock')
  await Bun.write(workerPath, `import { applyWorkspacePatch } from ${JSON.stringify(modulePath)};
const o = ${JSON.stringify({ storage: f.storage, destination: f.root, patch: review.diff, destinationState: check.destinationState, reviewId: review.reviewId })};
await applyWorkspacePatch({ ...o, git: async (args, cwd, env = {}, raw = false) => {
  if (${JSON.stringify(phase)} === 'preparation' && args.includes('--numstat')) { process.kill(process.pid, 'SIGKILL'); await new Promise(() => {}); }
  if (cwd === o.destination && args[0] === 'apply' && !args.includes('--check') && !args.includes('--numstat')) { await Bun.write(cwd + '/a.txt', 'agent a\\n'); process.kill(process.pid, 'SIGKILL'); await new Promise(() => {}); }
  const c = Bun.spawn(['git', '-c', 'core.hooksPath=/dev/null', ...args], { cwd, env: { ...Bun.env, ...env }, stdout: 'pipe', stderr: 'pipe' });
  const [code, out, err] = await Promise.all([c.exited, new Response(c.stdout).text(), new Response(c.stderr).text()]);
  if (code) throw new Error(err); return raw ? out : out.trim();
}});`)
  const spawnWorker = async () => {
    const w = Bun.spawn([process.execPath, workerPath], { stdout: 'pipe', stderr: 'pipe' })
    const [code, , err] = await Promise.all([w.exited, new Response(w.stdout).text(), new Response(w.stderr).text()])
    expect(code).not.toBe(0); expect(err).toBe(''); return w.pid
  }
  const workerPid = await spawnWorker()
  const owner = await Bun.file(lockPath).json()
  expect(owner.pid).toBe(workerPid)
  expect(await Bun.file(join(f.root, 'a.txt')).text()).toBe(phase === 'preparation' ? 'original a\n' : 'agent a\n')
  if (phase === 'recovery') {
    await Bun.write(workerPath, `import { recoverWorkspaceApply } from ${JSON.stringify(modulePath)};
await recoverWorkspaceApply({ ...${JSON.stringify({ storage: f.storage, destination: f.root, id: owner.id })}, git: async () => { process.kill(process.pid, 'SIGKILL'); await new Promise(() => {}); return ''; } });`)
    const recoveryPid = await spawnWorker()
    expect((await Bun.file(lockPath).json()).pid).toBe(recoveryPid)
  }
  expect((await f.port.integrations()).records).toEqual(expect.arrayContaining([expect.objectContaining({ id: owner.id, status: phase === 'preparation' ? 'preparing' : 'prepared' })]))
  expect(await f.port.recoverIntegration(owner.id)).toMatchObject({ status: phase === 'preparation' ? 'abandoned' : 'rolled-back', conflicts: [] })
  expect(await Bun.file(join(f.root, 'a.txt')).text()).toBe('original a\n')
  expect(await Bun.file(lockPath).exists()).toBe(false)
  if (phase === 'preparation') expect(await f.port.apply(f.id, review.reviewId, check.destinationState!)).toMatchObject({ status: 'applied' })
}))

test('recovery serializes callers without blocking the event loop and leaves the live owner intact', () => withFixture(async f => {
  const entered = Promise.withResolvers<void>(), release = Promise.withResolvers<void>()
  let running: Promise<unknown> | undefined
  try {
    const { applied } = await applyOnce(f), recordPath = join(applied.backupPath, 'record.json')
    await Bun.write(recordPath, JSON.stringify({ ...await Bun.file(recordPath).json(), status: 'prepared' }))
    running = recoverWorkspaceApply({ storage: f.storage, destination: f.root, id: applied.id, git: async (...args) => { entered.resolve(); await release.promise; return f.git(...args) } })
    await entered.promise
    await expect(f.port.recoverIntegration(applied.id)).rejects.toThrow('Another recovery is active')
    expect((await Bun.file(join(f.storage, 'integration.lock')).json()).pid).toBe(process.pid)
    release.resolve()
    expect(await running).toMatchObject({ status: 'rolled-back' })
  } finally { release.resolve(); await running }
}))

test.each(['applied', 'rolled-back', 'abandoned'])('terminal integration %s releases a dead lock without changing newer files', status => withFixture(async f => {
  const { applied } = await applyOnce(f)
  const recordPath = join(applied.backupPath, 'record.json'), lockPath = join(f.storage, 'integration.lock')
  await Bun.write(recordPath, JSON.stringify({ ...await Bun.file(recordPath).json(), status, ...(status === 'abandoned' ? { original: [], expected: [] } : {}) }))
  await Bun.write(join(f.root, 'a.txt'), 'newer work after completion\n')
  await Bun.write(lockPath, JSON.stringify({ id: applied.id, pid: await deadPid(), host: hostname() }))
  expect(await f.port.recoverIntegration(applied.id)).toMatchObject({ status, conflicts: [] })
  expect(await Bun.file(join(f.root, 'a.txt')).text()).toBe('newer work after completion\n')
  expect(await Bun.file(join(f.root, 'b.txt')).text()).toBe('agent b\n')
  expect(await Bun.file(lockPath).exists()).toBe(false)
  expect(await Bun.file(recordPath).json()).toMatchObject({ status })
}))

test('recovery inspection classifies original, applied and concurrent content without writing', () => withFixture(async f => {
  const { applied } = await applyOnce(f), recordPath = join(applied.backupPath, 'record.json')
  await Bun.write(recordPath, JSON.stringify({ ...await Bun.file(recordPath).json(), status: 'prepared' }))
  await Bun.write(join(f.root, 'b.txt'), 'original b\n')
  expect((await f.port.inspectIntegration(applied.id)).files).toMatchObject([{ path: 'a.txt', action: 'restore' }, { path: 'b.txt', action: 'unchanged' }])
  await Bun.write(join(f.root, 'b.txt'), 'concurrent change\n')
  expect((await f.port.inspectIntegration(applied.id)).files).toMatchObject([{ action: 'restore' }, { action: 'conflict' }])
  expect(await Bun.file(join(f.root, 'a.txt')).text()).toBe('agent a\n')
  expect(await Bun.file(join(f.root, 'b.txt')).text()).toBe('concurrent change\n')
  await Bun.write(join(applied.backupPath, 'original-0'), 'corrupt')
  await expect(f.port.inspectIntegration(applied.id)).rejects.toThrow('checksum mismatch')
}))
