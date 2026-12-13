// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { resolve } from 'node:path'

test('xerxes channels list CLI prints supported channels', async () => {
  const child = Bun.spawn({ cmd: [process.execPath, 'src/cli.ts', 'channels', 'list'], cwd: resolve(import.meta.dir, '..'), stdout: 'pipe', stderr: 'pipe' })
  const [exit, stdout] = await Promise.all([child.exited, new Response(child.stdout).text()])
  expect(exit).toBe(0)
  for (const ch of ['telegram', 'discord', 'email']) expect(stdout).toContain(ch)
})
