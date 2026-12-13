// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { mkdtemp, realpath, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import { InMemoryDaemonRuntime } from '../../daemon/runtime.js'
import { DaemonServer } from '../../daemon/server.js'
import { ProfileStore } from '../../bridge/profiles.js'
import { GatewayClient } from '../gatewayClient.js'

it('permissions reports the selected session policy without changing another session', async () => {
  const dir = await realpath(await mkdtemp(join(tmpdir(), 'xr-permission-rpc-'))), sock = join(dir, 'rpc.sock')
  const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: dir, sessionDirectory: join(dir, 'sessions'), permissionMode: 'auto' })
  const server = new DaemonServer({ runtime, socketPath: sock, projectDirectory: dir, profileStore: new ProfileStore(join(dir, 'profiles.json')) })
  const first = new GatewayClient({ externalSocketPath: sock, projectDir: dir }), second = new GatewayClient({ externalSocketPath: sock, projectDir: dir })
  const slash = (c: GatewayClient, command: string) => c.request('slash.exec', { command })
  try {
    await server.start(); await first.start(); await second.start()
    const { session_id } = await first.request<{ session_id: string }>('session.create'); await second.request('session.create')
    expect(await slash(first, 'permissions manual')).toMatchObject({ ok: true, permission_mode: 'manual' })
    expect(await slash(first, 'permissions')).toMatchObject({ ok: true, permission_mode: 'manual' })
    expect(await slash(second, 'permissions')).toMatchObject({ ok: true, permission_mode: 'auto' })
    expect(await slash(first, 'permissions nonsense')).toMatchObject({ ok: false })
    expect(await slash(first, 'permissions')).toMatchObject({ permission_mode: 'manual' })
    const policies: string[] = []
    second.on('event', e => { if (e.type === 'session.info' && e.payload.permission_mode) policies.push(e.payload.permission_mode) })
    await second.request('session.resume', { session_id })
    expect(policies.length).toBeGreaterThan(0); expect(new Set(policies)).toEqual(new Set(['manual']))
  } finally { first.close(); second.close(); await server.stop(); await runtime.shutdown(); await rm(dir, { recursive: true, force: true }) }
})
