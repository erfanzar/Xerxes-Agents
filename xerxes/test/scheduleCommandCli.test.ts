// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join, resolve } from 'node:path'

import { withTempDir } from './support/tempWorkspace.js'

const rootDir = resolve(import.meta.dir, '..')
function spawnCli(args: string[]) {
  const child = Bun.spawn({ cmd: [process.execPath, 'src/cli.ts', ...args], cwd: rootDir, stdout: 'pipe', stderr: 'pipe' })
  return { process: child, stdout: new Response(child.stdout).text(), stderr: new Response(child.stderr).text() }
}

test('schedule CLI rejects unsupported sources and legacy storage before creating inert triggers', () => withTempDir(async dir => {
  const unsupported = spawnCli(['schedule', 'create', '--schedule', 'webhook:/hooks/build', '--objective', 'run build', '--socket', join(dir, 'absent.sock')])
  expect(await unsupported.process.exited).not.toBe(0); expect(await unsupported.stderr).toMatch(/webhook|unsupported/)
  const legacy = spawnCli(['schedule', 'create', '--id', 'old-trigger', '--owner', 'user', '--schedule', 'interval:60', '--objective', 'work', '--directory', dir])
  expect(await legacy.process.exited).not.toBe(0); expect(await legacy.stderr).toMatch(/legacy|migrat/)
  expect(await Bun.file(join(dir, 'scheduler.jsonl')).exists()).toBe(false)
  const missing = spawnCli(['schedule', 'list', '--project-dir', dir, '--socket', join(dir, 'absent.sock')])
  expect(await missing.process.exited).not.toBe(0); expect(await missing.stderr).toMatch(/daemon|socket/)
}, 'xerxes-schedule-cli-'))
