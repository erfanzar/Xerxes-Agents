// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { dirname, join, resolve } from 'node:path'
import process from 'node:process'
import { fileURLToPath } from 'node:url'
import { withTempDir } from './support/tempWorkspace.js'

const rootDir = resolve(dirname(fileURLToPath(import.meta.url)), '..')

async function runCli(args: string[]) {
  const child = Bun.spawn({ cmd: [process.execPath, 'src/cli.ts', ...args], cwd: rootDir, stdout: 'pipe', stderr: 'pipe' })
  const [exitCode, stdout, stderr] = await Promise.all([child.exited, new Response(child.stdout).text(), new Response(child.stderr).text()])
  return { exitCode, stdout, stderr }
}

test('xerxes workspace CLI manages a local workspace end-to-end', async () => {
  await withTempDir(async dir => {
    expect((await runCli(['workspace', 'create', '--id', 'cli-ws', '--working-dir', dir])).exitCode).toBe(0)
    expect((await runCli(['workspace', 'write', '--id', 'cli-ws', '--path', 'note.txt', '--content', 'hello workspace', '--working-dir', dir])).exitCode).toBe(0)
    const read = await runCli(['workspace', 'read', '--id', 'cli-ws', '--path', 'note.txt', '--working-dir', dir])
    expect(read.exitCode).toBe(0)
    expect(read.stdout).toContain('hello workspace')
    const exec = await runCli(['workspace', 'exec', '--id', 'cli-ws', 'cat', 'note.txt', '--working-dir', dir])
    expect(exec.exitCode).toBe(0)
    expect(exec.stdout).toContain('hello workspace')
  }, 'xerxes-workspace-cli-')
})

test('workspace exec passes flags to the command after --', async () => {
  await withTempDir(async dir => {
    await runCli(['workspace', 'create', '--id', 'flag-ws', '--working-dir', dir])
    await Bun.write(join(dir, 'note.txt'), 'hello')
    const exec = await runCli(['workspace', 'exec', '--id', 'flag-ws', '--working-dir', dir, '--', 'head', '-n', '1', 'note.txt'])
    expect(exec.exitCode).toBe(0)
    expect(exec.stdout).toContain('hello')
  }, 'xerxes-workspace-cli-flags-')
})
