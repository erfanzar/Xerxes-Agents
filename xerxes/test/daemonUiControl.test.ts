// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import type { DaemonServer, DaemonUiControlInput } from '../src/daemon/server.js'
import { type InMemoryDaemonClient, withInMemoryDaemon } from './support/daemonHarness.js'

async function withServer(uiControl: ConstructorParameters<typeof DaemonServer>[0]['uiControl'], body: (client: InMemoryDaemonClient) => Promise<void>): Promise<void> {
  await withInMemoryDaemon(async ({ client, dir }) => {
    await client.init('ui-control', { project_dir: dir }); await body(client)
  }, {
    prefix: 'xerxes-ui-control-',
    runtimeOptions: { model: 'protocol-model' },
    serverOptions: { skillDirectories: [], ...(uiControl ? { uiControl } : {}) },
  })
}

test('a UI control with no host port reports what the daemon did, not a delivered action', async () => {
  await withServer(undefined, async client => {
    const response = await client.call('slash', { command: '/skin nocturne' })
    expect(await client.nextEvent('ui_command')).toMatchObject({ action: 'skin', argument: 'nocturne' })
    expect(response).toMatchObject({ ok: true, action: 'skin', handled: false })
    const body = String((await client.nextEvent('notification')).body ?? '')
    expect(body).not.toContain('Sent native UI command'); expect(body).toContain('client-side control'); expect(body).toContain('ui_command')
  })
})

test('an installed host port owns both the outcome and the message', async () => {
  const seen: DaemonUiControlInput[] = []
  await withServer(
    { execute(input) { seen.push(input); return { message: 'Skin switched to nocturne.', payload: { skin: 'nocturne' } } } },
    async client => {
      const response = await client.call('slash', { command: '/skin nocturne' }); await client.nextEvent('ui_command')
      expect(response).toMatchObject({ ok: true, action: 'skin', handled: true })
      expect(response.result).toEqual({ skin: 'nocturne' })
      expect(String((await client.nextEvent('notification')).body ?? '')).toBe('Skin switched to nocturne.')
    },
  )
  expect(seen).toHaveLength(1); expect(seen[0]).toMatchObject({ action: 'skin', argument: 'nocturne' })
})

test('an unsupported control is refused rather than forwarded', async () => {
  await withServer(undefined, async client => {
    expect((await client.call('slash', { command: '/reboot-the-terminal' })).ok).toBe(false)
  })
})
