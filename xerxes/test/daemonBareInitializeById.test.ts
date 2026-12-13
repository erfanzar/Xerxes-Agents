// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { HubDaemonClient } from '../src/hub/daemonClient.js'
import { withInMemoryDaemon, withSocketDaemon, type InMemoryDaemonClient, type SocketDaemonClient } from './support/daemonHarness.js'

async function seedResumedChat(client: InMemoryDaemonClient | SocketDaemonClient, directory: string, runtime: { sessionStatus(k: string): { messages: unknown[] } | undefined }) {
  const opened = await client.call('initialize', { project_dir: directory, session_key: 'seed-key' })
  const id = String((opened.session as { id?: string } | undefined)?.id ?? '')
  await client.call('turn.submit', { session_key: 'seed-key', text: 'remember this turn' }); await client.nextEvent('turn_end')
  await client.call('slash', { command: `/resume ${id}` }); return { id, messages: runtime.sessionStatus(id)?.messages.length ?? 0 }
}

test('a bare initialize whose key is a chat id attaches that chat instead of replacing it with an empty session', () =>
  withInMemoryDaemon(async ({ client, dir, runtime, connectClient }) => {
    const { id, messages } = await seedResumedChat(client, dir, runtime); const other = connectClient('other'); expect(id).toMatch(/^[0-9a-f]{8,32}$/); expect(runtime.sessionStatus(id)?.sessionKey).toBe(id); expect(messages).toBeGreaterThan(0)
    const attached = await other.call('initialize', { project_dir: dir, session_key: id, history_limit: 0 }); expect(attached.ok).not.toBe(false); expect((attached.session as { id?: string } | undefined)?.id).toBe(id)
    const live = runtime.listSessions().filter(s => s.id === id); expect(live).toHaveLength(1); expect(live[0]!.messages.length).toBe(messages); expect(live[0]!.turnCount).toBeGreaterThan(0)
  }, { prefix: 'xerxes-bare-init-' }))

test('a Hub per-task lane keyed by a chat id resumes it by id and leaves its history intact', () =>
  withSocketDaemon(async ({ client, dir, runtime, socketPath }) => {
    const { id, messages } = await seedResumedChat(client, dir, runtime)
    const lane = new HubDaemonClient({ socketPath, projectDir: dir, sessionKey: id, requestTimeoutMs: 5000, retryBaseMs: 60_000 })
    try {
      const handshake = await lane.connect(); expect((handshake.initialized.session as { id?: string } | undefined)?.id).toBe(id)
      expect(runtime.sessionStatus(id)?.messages.length).toBe(messages)
    } finally { lane.close() }
  }, { prefix: 'xerxes-bare-init-' }))

test('a bare initialize on a non-id slot key still starts that slot fresh', () =>
  withInMemoryDaemon(async ({ dir, runtime, connectClient }) => {
    const other = connectClient('other'); await other.call('initialize', { project_dir: dir, session_key: 'slot-key' })
    await other.call('turn.submit', { session_key: 'slot-key', text: 'hello' }); await other.nextEvent('turn_end'); await Bun.sleep(0)
    const before = runtime.sessionStatus('slot-key')?.id; await other.call('initialize', { project_dir: dir, session_key: 'slot-key' })
    const after = runtime.sessionStatus('slot-key'); expect(after?.messages.length).toBe(0); expect(after?.id).not.toBe(before)
  }, { prefix: 'xerxes-bare-init-' }))
