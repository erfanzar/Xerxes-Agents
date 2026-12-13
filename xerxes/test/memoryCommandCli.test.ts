// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { dirname, resolve } from 'node:path'
import process from 'node:process'
import { fileURLToPath } from 'node:url'
import { withTempDir } from './support/tempWorkspace.js'

const rootDir = resolve(dirname(fileURLToPath(import.meta.url)), '..')

async function runCli(args: string[]) {
  const child = Bun.spawn({ cmd: [process.execPath, 'src/cli.ts', ...args], cwd: rootDir, stdout: 'pipe', stderr: 'pipe' })
  const [exitCode, stdout] = await Promise.all([child.exited, new Response(child.stdout).text()])
  return { exitCode, stdout }
}

test('xerxes memory CLI records and lists governed memory', async () => {
  await withTempDir(async directory => {
    const record = await runCli(['memory', 'record', '--id', 'cli-fact', '--content', 'Bun is fast.', '--source', 'cli', '--agent-id', 'agent-a', '--sensitivity', 'internal', '--directory', directory])
    expect(record.exitCode).toBe(0)
    expect(record.stdout).toContain('recorded memory cli-fact')
    const list = await runCli(['memory', 'list', '--directory', directory])
    expect(list.exitCode).toBe(0)
    expect(list.stdout).toContain('cli-fact')
  }, 'xerxes-memory-cli-')
})
