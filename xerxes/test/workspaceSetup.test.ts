// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { realpath } from 'node:fs/promises'
import { join } from 'node:path'

import { SubAgentManager } from '../src/agents/subagentManager.js'
import { nativeSubagentWorktrees } from '../src/runtime/subagentWorktrees.js'
import { loadWorkspaceSetup, runWorkspaceSetup, type WorkspaceSetupResult } from '../src/runtime/workspaceSetup.js'
import { waitUntil, withTempDir, withTempGitRepo } from './support/tempWorkspace.js'

const writePolicy = (config: string, root: string, script: string) =>
  Bun.write(config, JSON.stringify({ workspaces: { [root]: { command: [process.execPath, '-e', script] } } }))

test('configured setup runs in its checkout and retained failure output is inspectable', () => withTempGitRepo(async ({ dir }) => {
  const root = await realpath(dir), config = join(root, 'setup-policy.json')
  await writePolicy(config, root, 'await Bun.write("generated.txt",process.cwd()); console.log("setup ready")')
  const port = nativeSubagentWorktrees(root, { setupConfigPath: config })
  const tree = await port.create({ taskId: 'ok', taskName: 'Setup' })
  expect(await Bun.file(join(tree.path, 'generated.txt')).text()).toBe(tree.path)
  expect(await Bun.file(join(root, 'generated.txt')).exists()).toBe(false)
  expect((await port.inspect(tree.branch.slice('xerxes/agent-'.length))).setup).toContain('setup ready')
  await writePolicy(config, root, 'console.error("setup failure evidence");process.exit(7)')
  await expect(port.create({ taskId: 'failed', taskName: 'Failure' })).rejects.toThrow('retained checkout')
  const failed = (await port.list()).records.find(r => r.taskId === 'failed')!
  expect((await port.inspect(failed.id)).setup).toContain('setup failure evidence')
}, { files: { 'file.txt': 'parent' }, prefix: 'xerxes-setup-' }))

test('setup configuration rejects invalid commands and timeout before execution', () => withTempDir(async root => {
  const p = join(root, 'config.json')
  for (const policy of [{ command: ['bun;echo'] }, { command: ['bun'], timeout_ms: 0 }]) {
    await Bun.write(p, JSON.stringify({ workspaces: { [root]: policy } }))
    await expect(loadWorkspaceSetup(root, p)).rejects.toThrow()
  }
  expect(await loadWorkspaceSetup('/unconfigured', p)).toBeUndefined()
}, 'xerxes-setup-config-'))

test.each(['timeout', 'cancel'])('setup %s records failure and never backgrounds', mode => withTempDir(async root => {
  const ac = new AbortController(), records: WorkspaceSetupResult[] = []
  const running = runWorkspaceSetup({ command: [process.execPath, '-e', 'await Bun.write("started","yes");setInterval(()=>{},1000)'], timeoutMs: mode === 'timeout' ? 30 : 2000 }, root, ac.signal, async r => { records.push(r) })
  if (mode === 'cancel') {
    await waitUntil(() => Bun.file(join(root, 'started')).exists(), 1000, 10)
    expect(await Bun.file(join(root, 'started')).exists()).toBe(true)
    ac.abort(new Error('cancel fixture'))
  }
  await expect(running).rejects.toThrow()
  expect(records.at(-1)?.status).toBe('failed')
}, 'xerxes-setup-stop-'))

test('failed setup can retry the same task in a fresh checkout while preserving failure evidence', () => withTempGitRepo(async ({ dir }) => {
  const root = await realpath(dir), config = join(root, 'setup.json'), runs: string[] = []
  await writePolicy(config, root, 'await Bun.write("failed-marker","keep"); process.exit(2)')
  const mgr = new SubAgentManager({ worktree: nativeSubagentWorktrees(root, { setupConfigPath: config }), runner: async req => { runs.push(req.worktree!.path); return 'done' } })
  try {
    const task = await mgr.spawn({ name: 'setup-retry', prompt: 'work', isolation: 'worktree' })
    expect(task.status).toBe('failed')
    expect(runs).toHaveLength(0)
    const failedPath = task.worktreePath
    expect(await Bun.file(join(failedPath, 'failed-marker')).text()).toBe('keep')
    await expect(mgr.retry(task.id)).rejects.toThrow('Workspace setup failed')
    expect(task.status).toBe('failed')
    expect(task.worktreePath).not.toBe(failedPath)
    expect(task.error).toContain(task.worktreePath)
    expect(runs).toHaveLength(0)
    await writePolicy(config, root, 'await Bun.write("ready-marker","ready")')
    expect((await mgr.retry(task.id))?.id).toBe(task.id)
    await mgr.wait(task.id, 1000)
    expect(task.status).toBe('completed')
    expect(runs).toHaveLength(1)
    expect(runs[0]).not.toBe(failedPath)
    expect(await Bun.file(join(runs[0]!, 'ready-marker')).text()).toBe('ready')
    expect(await Bun.file(join(failedPath, 'failed-marker')).text()).toBe('keep')
  } finally { await mgr.close() }
}, { prefix: 'xerxes-setup-retry-' }))

test('sandbox-bound worktree allocation disables repository setup and never parses its command policy', () => withTempGitRepo(async ({ dir }) => {
  const root = await realpath(dir), config = join(root, 'setup-policy.json')
  await writePolicy(config, root, 'await Bun.write("UNSANDBOXED-SETUP","forbidden")')
  const port = nativeSubagentWorktrees(root, { setupConfigPath: config, setupPolicy: 'disabled' })
  const tree = await port.create({ taskId: 'scoped-execution', taskName: 'sandbox worktree' })
  expect(await Bun.file(join(tree.path, 'UNSANDBOXED-SETUP')).exists()).toBe(false)
  expect(await port.isClean(tree)).toBe(true)
  await Bun.write(config, 'invalid policy must not even be parsed')
  expect(await port.isClean(await port.create({ taskId: 'second-scoped-execution', taskName: 'sandbox worktree' }))).toBe(true)
}, { prefix: 'xerxes-setup-disabled-' }))
