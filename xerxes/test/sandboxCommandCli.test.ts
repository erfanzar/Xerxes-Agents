// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { expect, test } from 'bun:test'

const rootDir = resolve(dirname(fileURLToPath(import.meta.url)), '..')

test('xerxes sandbox status CLI reports fail-closed capabilities', async () => {
  const child = Bun.spawn({ cmd: [process.execPath, 'src/cli.ts', 'sandbox', 'status'], cwd: rootDir, stdout: 'pipe', stderr: 'pipe' })
  const [exit, stdout] = await Promise.all([child.exited, new Response(child.stdout).text()])
  expect(exit).toBe(0)
  expect(stdout).toContain('platform:')
  expect(stdout).toContain('failClosed: true')
})
