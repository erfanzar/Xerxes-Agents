// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { mkdtemp, realpath, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, it, vi } from 'vitest'
import { ProfileStore } from '../../bridge/profiles.js'
import { DaemonServer } from '../../daemon/server.js'
import { InMemoryDaemonRuntime } from '../../daemon/runtime.js'
import { RemoteProviderBindings } from '../../daemon/remoteProviderBindings.js'
import { GatewayClient } from '../gatewayClient.js'

it('local binding suppresses stale remote discovery notices and resume does not query the remote provider', async () => {
  const dir = await realpath(await mkdtemp(join(tmpdir(), 'xr-local-discovery-'))), release = Promise.withResolvers<void>()
  let calls = 0
  const http = Bun.serve({ hostname: '127.0.0.1', port: 0, idleTimeout: 0, async fetch() { calls++; await release.promise; return new Response('fixture unavailable', { status: 503 }) } })
  const baseUrl = `${http.url.href}v1`, socketPath = join(dir, 'rpc.sock'), profiles = new ProfileStore(join(dir, 'profiles.json'))
  profiles.save({ name: 'remote', provider: 'openai', model: 'gpt-5', baseUrl, apiKey: 'synthetic-only' })
  const runtime = new InMemoryDaemonRuntime(undefined, { model: 'gpt-5', runtimeSettings: { provider: 'openai', model: 'gpt-5', base_url: baseUrl }, currentProjectDirectory: dir, sessionDirectory: join(dir, 'sessions') })
  const bindings = new RemoteProviderBindings(), server = new DaemonServer({ runtime, profileStore: profiles, socketPath, projectDirectory: dir, remoteProviderBindings: bindings, autoDiscoverModelCapabilities: true })
  const client = new GatewayClient({ externalSocketPath: socketPath, projectDir: dir }), events: unknown[] = []
  client.on('event', e => events.push(e))
  try {
    await server.start(); await client.start()
    const { session_id } = await client.request<{ session_id: string }>('session.create')
    await vi.waitFor(() => expect(calls).toBe(1), { interval: 5 })
    expect(await client.request('provider.remote.bind', { consent: true, source: 'local fixture', profile: 'local', model: 'gpt-4o' })).toMatchObject({ ok: true })
    events.length = 0; release.resolve(); await Bun.sleep(20)
    expect(JSON.stringify(events)).not.toContain('Model capability discovery')
    await client.request('session.resume', { session_id, history_limit: 0 }); await Bun.sleep(20)
    expect(calls).toBe(1); expect(JSON.stringify(events)).not.toContain('Model capability discovery')
  } finally { release.resolve(); client.close(); await server.stop(); await runtime.shutdown(); bindings.close(); http.stop(true); await rm(dir, { recursive: true, force: true }) }
})
