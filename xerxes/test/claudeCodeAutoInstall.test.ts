// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

import { claudeExecutable } from '../src/auth/claudeCodeLogin.js'
import { CLAUDE_CODE_PACKAGE, ensureClaudeCode } from '../src/runtime/companionInstall.js'
import { waitUntil, withTempDir } from './support/tempWorkspace.js'

test('choosing Claude Code installs it through Bun when it is missing, once for concurrent callers', () => withTempDir(async root => {
  let installed: string | undefined
  const runs: string[][] = []
  const host = {
    autoInstall: true, bunExecutable: '/fake/bun', stateFile: join(root, 'update.json'), now: () => 1_000,
    find: () => installed,
    run: async (argv: readonly string[]) => { runs.push([...argv]); await Bun.sleep(10); installed = '/tmp/me/.bun/bin/claude'; return { code: 0, output: '' } },
  }
  const [first, second] = await Promise.all([ensureClaudeCode(host), ensureClaudeCode(host)])
  expect(first).toEqual({ path: '/tmp/me/.bun/bin/claude', status: 'installed' })
  expect(second).toEqual(first)
  expect(runs).toEqual([['/fake/bun', 'add', '--global', CLAUDE_CODE_PACKAGE]])
  expect(await Bun.file(join(root, 'update.json')).json()).toEqual({ updatedAt: 1_000 })
}))

test('a failed install says why and what to do; the switch turns installs off', async () => {
  await expect(ensureClaudeCode({ autoInstall: true, find: () => undefined, run: async () => ({ code: 1, output: 'error: network unreachable\n' }) }))
    .rejects.toThrow('Could not install Claude Code automatically (bun add exited 1): error: network unreachable')
  let ran = false
  await expect(ensureClaudeCode({ environment: { XERXES_AUTO_INSTALL_CLAUDE_CODE: '0' }, find: () => undefined, run: async () => { ran = true; return { code: 0, output: '' } } }))
    .rejects.toThrow('automatic install is off')
  expect(ran).toBe(false)
})

test('a Claude Code Xerxes installed is updated at most daily; one from another installer is left alone', () => withTempDir(async root => {
  const runs: string[][] = []
  let now = 10 * 24 * 60 * 60_000
  const managed = {
    autoInstall: true, environment: { HOME: '/tmp/me' }, bunExecutable: '/fake/bun', stateFile: join(root, 'update.json'), now: () => now,
    find: () => '/tmp/me/.bun/bin/claude', run: async (argv: readonly string[]) => { runs.push([...argv]); return { code: 0, output: '' } },
  }
  expect(await ensureClaudeCode(managed)).toEqual({ path: '/tmp/me/.bun/bin/claude', status: 'present' })
  await waitUntil(() => runs.length > 0)
  expect(runs).toEqual([['/fake/bun', 'add', '--global', `${CLAUDE_CODE_PACKAGE}@latest`]])
  now += 60 * 60_000
  await ensureClaudeCode(managed)
  await Bun.sleep(20)
  expect(runs).toHaveLength(1)
  now += 24 * 60 * 60_000
  await ensureClaudeCode({ ...managed, find: () => '/tmp/me/.local/bin/claude' })
  await Bun.sleep(20)
  expect(runs).toHaveLength(1)
}))

test("Claude Code installed by Xerxes (in Bun's global bin) is found", () => withTempDir(async root => {
  const bin = join(root, '.bun', 'bin', 'claude')
  await Bun.write(bin, '#!/bin/sh\n')
  await Bun.$`chmod +x ${bin}`
  expect(claudeExecutable({ HOME: root, PATH: '/nonexistent' })).toBe(bin)
  expect(claudeExecutable({ HOME: root, PATH: '/nonexistent', BUN_INSTALL: join(root, 'elsewhere') })).toBeUndefined()
}))
