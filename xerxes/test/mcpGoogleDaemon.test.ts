// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdirSync, mkdtempSync, realpathSync, rmSync } from 'node:fs'
import { Socket } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { desktopPersonalization } from '../src/cli/daemon.js'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { DaemonRpc } from '../src/desktop/main/daemon.js'
import { InMemoryDaemonClient } from './support/daemonHarness.js'

test('Google settings require Desktop proof; only the authenticated local turn can use the grant', async () => {
  const home = realpathSync(mkdtempSync(join(tmpdir(), 'google-rpc-'))), project = join(home, 'workspace')
  mkdirSync(join(home, 'daemon')); mkdirSync(join(project, '.git'), { recursive: true })
  const auth = desktopPersonalization(home)
  if (!auth) throw new Error('Could not create temporary Desktop proof key')
  const calls: unknown[] = [], eligible: boolean[] = []
  const runtime = new InMemoryDaemonRuntime({
    async *run(session) {
      eligible.push(server.isGoogleDesktopTurn(session.id), server.isGoogleDesktopTurn('wrong-session'))
      yield { type: 'text_part', payload: { text: 'offline' } }
    },
  }, { model: 'offline-test', currentProjectDirectory: project, sessionDirectory: join(home, 'sessions') })
  const server: DaemonServer = new DaemonServer({ projectDirectory: project, skillDirectories: [], runtime,
    socketPath: join(home, 'fake.sock'), personalization: auth,
    googleSettings: async params => { calls.push(params); return { ok: true, configured: false } },
  })
  const client = new InMemoryDaemonClient(server), socket = new Socket()
  // Use the physical-connection path without binding a platform-specific Unix socket.
  const connection = Object.assign(client.connection, { socket, buffer: '', decoder: new TextDecoder(), pendingRequestBytes: 0,
    pendingRequestCount: 0, queuedOutputBytes: 0, outputQueue: [], outputQueueHead: 0, outputBlocked: false, queue: Promise.resolve() })
  server['connections'].add(connection)
  const host = new DaemonRpc({ env: { XERXES_HOME: home }, personalDesktop: true, projectDir: project })
  Object.assign(host, { socket, personalSocket: socket, ensure: async () => {}, send: client.call.bind(client) })
  try {
    const session_key = 'google-local'
    expect((await client.call('mcp.google', { action: 'status', proof: 'forged' })).ok).toBe(false)
    expect(calls).toHaveLength(0)
    const init = await host.call('initialize', { session_key })
    expect((await host.call('mcp.google', { action: 'status', session_key })).ok).toBe(true)
    expect(calls).toEqual([{ action: 'status', session_key }])
    expect((await host.call('turn.submit', { session_key, text: 'test' })).ok).toBe(true)
    await client.nextEvent('turn_end')
    expect(eligible).toEqual([true, false])
    expect(server.isGoogleDesktopTurn(String(init.session_id))).toBe(false)
  } finally {
    server['connections'].delete(connection); client.close(); socket.destroy(); auth.close()
    await server.stop(); rmSync(home, { recursive: true, force: true })
  }
})
