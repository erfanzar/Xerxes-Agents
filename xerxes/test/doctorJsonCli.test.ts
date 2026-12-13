// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { expect, test } from 'bun:test'

const rootDir = resolve(dirname(fileURLToPath(import.meta.url)), '..')

test('xerxes doctor --json outputs JSON array', async () => {
  const child = Bun.spawn({ cmd: [process.execPath, 'src/cli.ts', 'doctor', '--json'], cwd: rootDir, stdout: 'pipe', stderr: 'pipe' })
  const [exit, stdout] = await Promise.all([child.exited, new Response(child.stdout).text()])
  expect(exit).toBe(0)
  const parsed = JSON.parse(stdout) as Array<{ name: string }>
  expect(Array.isArray(parsed)).toBeTrue()
  expect(parsed.length).toBeGreaterThan(0)
  expect(typeof parsed[0]?.name).toBe('string')
})
