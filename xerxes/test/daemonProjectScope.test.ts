// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { realpathSync } from 'node:fs'
import { rm } from 'node:fs/promises'
import { join } from 'node:path'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { InMemoryDaemonClient } from './support/daemonHarness.js'
import { withTempDir } from './support/tempWorkspace.js'

test('initialize without project_dir uses the daemon project, not process cwd', async () => {
  await withTempDir(async directory => {
    const project = join(directory, 'the-project'); await Bun.write(join(project, 'marker.txt'), 'x')
    const server = new DaemonServer({
      socketPath: join(directory, 'daemon.sock'), projectDirectory: project, skillDirectories: [], autoTitle: false,
      runtime: new InMemoryDaemonRuntime(undefined, { model: 'claude-code/default', sessionDirectory: join(directory, 'sessions') }),
    })
    const client = new InMemoryDaemonClient(server)
    try {
      expect((await client.call('initialize', { session_key: 'k1' })).cwd).toBe(realpathSync(project))
    } finally { client.close(); await server.stop() }
  }, 'xerxes-proj-scope-')
})

test('a transcript deleted under a live daemon does not wedge initialize', async () => {
  await withTempDir(async directory => {
    const sessionDirectory = join(directory, 'sessions'); const gate = { release: (): void => {} }
    const runner = {
      async *run(): AsyncGenerator<{ type: string; payload: Record<string, unknown> }> {
        yield { type: 'text_part', payload: { text: 'real exchange' } }; await new Promise<void>(resolve => { gate.release = resolve })
        yield { type: 'text_part', payload: { text: 'done' } }
      },
    }
    const server = new DaemonServer({
      socketPath: join(directory, 'daemon.sock'), skillDirectories: [], autoTitle: false,
      runtime: new InMemoryDaemonRuntime(runner, { model: 'claude-code/default', sessionDirectory }),
    })
    const client = new InMemoryDaemonClient(server)
    try {
      await client.init('live-key')
      const settledPromise = client.callRaw('turn.submit', { session_key: 'live-key', text: 'speak' }); gate.release()
      expect((await settledPromise).error?.message).toBeUndefined()
      await rm(join(sessionDirectory, 'live-key.json'), { force: true }); await rm(join(sessionDirectory, 'live-key.jsonl'), { force: true })
      const checker = new InMemoryDaemonClient(server, 'inmem:2')
      try {
        const frame = await checker.callRaw('initialize', { session_key: 'fresh-key' })
        expect(frame.error?.message).toBeUndefined(); expect((frame.result as { ok?: boolean } | undefined)?.ok).toBe(true)
      } finally { checker.close() }
    } finally { client.close(); await server.stop() }
  }, 'xerxes-flush-poison-')
})
