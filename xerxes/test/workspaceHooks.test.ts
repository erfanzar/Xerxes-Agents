// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, realpath, rm } from 'node:fs/promises'
import { join } from 'node:path'

import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { HookRunner } from '../src/extensions/hooks.js'
import { inspectWorkspaceHooks, previewWorkspaceHooks, workspaceHookFailures, workspaceShellHooks } from '../src/extensions/workspaceHooks.js'
import { withTempDir } from './support/tempWorkspace.js'

test.skipIf(process.platform === 'win32')('workspace shell hooks select separate configs and working directories during concurrent turns', () => withTempDir(async root => {
  const home = join(root, 'home'), a = join(root, 'a'), b = join(root, 'b')
  await Promise.all([home, a, b].map(p => mkdir(p)))
  await Promise.all([
    Bun.write(join(home, 'config.json'), JSON.stringify({ hooks: { on_turn_start: [{ command: 'pwd > user-hook.txt' }] } })),
    Bun.write(join(a, 'xerxes.json'), JSON.stringify({ hooks: { on_turn_start: [{ command: 'printf A > workspace-hook.txt' }] } })),
    Bun.write(join(b, 'xerxes.json'), JSON.stringify({ hooks: { on_turn_start: [{ command: 'printf B > workspace-hook.txt' }] } })),
  ])
  const errors: string[] = []
  const forWs = workspaceShellHooks({ home, allowWorkspace: true, reportError: e => errors.push(e) })
  await Promise.all([a, b].map(cwd => forWs(cwd).run('on_turn_start', {})))
  expect((await Bun.file(join(a, 'user-hook.txt')).text()).trim()).toBe(await realpath(a))
  expect((await Bun.file(join(b, 'user-hook.txt')).text()).trim()).toBe(await realpath(b))
  expect(await Bun.file(join(a, 'workspace-hook.txt')).text()).toBe('A')
  expect(await Bun.file(join(b, 'workspace-hook.txt')).text()).toBe('B')
  expect(errors).toEqual([])
  expect(forWs(a)).toBe(forWs(a))
  await rm(join(b, 'workspace-hook.txt'))
  await workspaceShellHooks({ home, allowWorkspace: false, reportError: e => errors.push(e) })(b).run('on_turn_start', {})
  expect(await Bun.file(join(b, 'workspace-hook.txt')).exists()).toBe(false)
}, 'xerxes-workspace-hooks-'))

test('session lifecycle hooks resolve using the opened and evicted session project', () => withTempDir(async root => {
  const seen: string[] = []
  const runtime = new InMemoryDaemonRuntime(undefined, {
    currentProjectDirectory: root, sessionDirectory: join(root, 'sessions'),
    hookRunnerForSession: s => {
      const h = new HookRunner()
      h.register('on_session_start', () => void seen.push(`start:${s.cwd}`))
      h.register('on_session_end', () => void seen.push(`end:${s.cwd}`))
      return h
    },
  })
  try {
    const other = join(root, 'other')
    await mkdir(other)
    await runtime.openSession('other', undefined, { cwd: other })
    runtime.evictSession('other')
    expect(seen).toEqual([`start:${other}`, `end:${other}`])
  } finally { await runtime.shutdown() }
}, 'xerxes-lifecycle-hooks-'))

test('inspection reports cached configuration and trust without executing hooks', () => withTempDir(async root => {
  const home = join(root, 'home'), config = join(home, 'config.json')
  await mkdir(home)
  await Promise.all([
    Bun.write(config, JSON.stringify({ hooks: { PreToolUse: [{ command: 'touch must-not-exist', matcher: 'ReadFile', timeout_ms: 500 }] } })),
    Bun.write(join(root, 'xerxes.json'), '{invalid'),
  ])
  const factory = workspaceShellHooks({ home, allowWorkspace: false, reportError: () => {} })
  const inspection = inspectWorkspaceHooks(factory(root))!
  expect(inspection).toMatchObject({ sources: [config], workspaceTrusted: false, errors: [], hooks: [{ event: 'tool_permission_check', blocking: true, matcher: 'ReadFile', timeoutMs: 500 }] })
  expect(await Bun.file(join(root, 'must-not-exist')).exists()).toBe(false)
  await Bun.write(config, '{}')
  expect(inspectWorkspaceHooks(factory(root))).toBe(inspection)
  expect(inspectWorkspaceHooks(workspaceShellHooks({ home, allowWorkspace: true, reportError: () => {} })(root))?.errors[0]).toContain(join(root, 'xerxes.json'))
}, 'xerxes-hook-inspect-'))

test.skipIf(process.platform === 'win32')('hook inspection records bounded outcomes without inputs or output and excludes unmatched hooks', () => withTempDir(async root => {
  const home = join(root, 'home')
  await mkdir(home)
  await Bun.write(join(home, 'config.json'), JSON.stringify({
    hooks: {
      on_turn_start: [{ command: 'printf private-output' }],
      tool_permission_check: [{ command: 'exit 2', matcher: '^ReadFile$' }],
      on_turn_end: [{ command: 'exit 1' }],
      on_session_start: [{ command: 'sleep 1', timeout_ms: 20 }],
    },
  }))
  const runner = workspaceShellHooks({ home, allowWorkspace: false, reportError: () => {} })(root)
  await runner.run('tool_permission_check', { toolName: 'WriteFile' })
  expect(inspectWorkspaceHooks(runner)?.recent).toHaveLength(0)
  await runner.run('on_turn_start', { secret: 'private-input' })
  await runner.run('tool_permission_check', { toolName: 'ReadFile' })
  await runner.run('on_turn_end', {})
  const snapshot = inspectWorkspaceHooks(runner)!.recent
  expect(snapshot.map(i => i.status)).toEqual(['completed', 'denied', 'failed'])
  expect(snapshot[2]).toMatchObject({ failureKind: 'exit', exitCode: 1 })
  expect(JSON.stringify(snapshot)).not.toContain('private-')
  await runner.run('on_session_start', {})
  expect(inspectWorkspaceHooks(runner)?.recent.at(-1)).toMatchObject({ status: 'failed', failureKind: 'timeout' })
  expect(inspectWorkspaceHooks(runner)?.recent.at(-1)?.exitCode).toBeUndefined()
  const failures = workspaceHookFailures(inspectWorkspaceHooks(runner)!)
  expect(failures).toMatchObject({ failed: 2, denied: 1, retainedExecutions: 4 })
  expect(failures.results.map(r => r.status)).toEqual(['failed', 'failed', 'denied'])
  expect(workspaceHookFailures(inspectWorkspaceHooks(runner)!, 'PreToolUse')).toMatchObject({ failed: 0, denied: 1 })
  expect(() => workspaceHookFailures(inspectWorkspaceHooks(runner)!, 'typo')).toThrow('Hook failures')
  expect(JSON.stringify(failures)).not.toContain('private-')
  await Promise.all(Array.from({ length: 101 }, () => runner.run('on_turn_start', {})))
  expect(inspectWorkspaceHooks(runner)?.recent).toHaveLength(100)
  expect(snapshot).toHaveLength(3)
  expect(workspaceHookFailures(inspectWorkspaceHooks(runner)!).results).toEqual([])
}, 'xerxes-hook-results-'))

test('hook preview resolves aliases, preserves execution order, and never executes commands', () => withTempDir(async root => {
  const home = join(root, 'home')
  await mkdir(home)
  await Promise.all([
    Bun.write(join(home, 'config.json'), JSON.stringify({ hooks: { PreToolUse: [{ command: 'touch should-not-exist', matcher: '^ReadFile$', timeout_ms: 200 }, { command: 'exit 2', matcher: '^WriteFile$' }, { command: 'exit 0' }] } })),
    Bun.write(join(root, 'xerxes.json'), JSON.stringify({ hooks: { PreToolUse: [{ command: 'touch untrusted' }] } })),
  ])
  const inspection = inspectWorkspaceHooks(workspaceShellHooks({ home, allowWorkspace: false, reportError: () => {} })(root))!
  expect(previewWorkspaceHooks(inspection, 'PreToolUse', 'ReadFile')).toMatchObject({ event: 'tool_permission_check', executed: false, matched: 2, hooks: [{ index: 1, matches: true, blocking: true, timeoutMs: 200 }, { index: 2, matches: false }, { index: 3, matches: true }] })
  expect(previewWorkspaceHooks(inspection, 'on_turn_end').hooks).toEqual([])
  expect(() => previewWorkspaceHooks(inspection, 'typo')).toThrow('Hook preview')
  expect(inspection.recent).toEqual([])
  expect(await Bun.file(join(root, 'should-not-exist')).exists()).toBe(false)
  expect(await Bun.file(join(root, 'untrusted')).exists()).toBe(false)
}, 'xerxes-hook-preview-'))

test('hooks can be inspected before any chat is open', () => withTempDir(async root => {
  const home = join(root, 'home')
  await mkdir(home)
  await Bun.write(join(home, 'hooks.json'), JSON.stringify({ hooks: { Stop: [{ hooks: [{ type: 'command', command: 'finish' }] }] } }))
  const hooksFor = workspaceShellHooks({ home, allowWorkspace: false, reportError: () => {} })
  const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions'), hookRunnerForSession: s => hooksFor(s.cwd) })
  try {
    expect(runtime.inspectHooks('not-open')).toMatchObject({ workspace: root, hooks: [{ command: 'finish' }] })
    expect(runtime.sessionStatus('not-open')).toBeUndefined()
  } finally { await runtime.shutdown() }
}, 'xerxes-no-chat-hooks-'))
