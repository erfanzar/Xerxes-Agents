// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { createServer, type Server, type Socket } from 'node:net'
import { once } from 'node:events'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import { GatewayClient } from '../gatewayClient.js'

const listen = (s: Server, p: string) => new Promise<void>(r => s.listen(p, r))
const close = (s?: Server) => (s?.listening ? new Promise<void>(r => s.close(() => r())) : Promise.resolve())
const serveRpc = (result: Record<string, unknown>, sockets?: Set<Socket>) => createServer(sock => {
  sockets?.add(sock); sock.on('close', () => sockets?.delete(sock))
  let buf = ''
  sock.on('data', chunk => {
    buf += String(chunk)
    for (let i = buf.indexOf('\n'); i >= 0; i = buf.indexOf('\n')) {
      const { id } = JSON.parse(buf.slice(0, i)) as { id: number }; buf = buf.slice(i + 1)
      sock.write(`${JSON.stringify({ jsonrpc: '2.0', id, result })}\n`)
    }
  })
})

it('external gateways verify protocol without replacing the remote daemon for a different local build', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'xr-gw-')), path = join(dir, 'rpc.sock')
  const server = serveRpc({ runtime: 'bun-typescript', daemon_protocol: 35, daemon_build_id: 'remote-build' })
  await listen(server, path)
  const client = new GatewayClient({ externalSocketPath: path, projectDir: '/remote/project', expectedDaemonBuildId: 'different-local-build' })
  try {
    await client.start(); expect(client.didSpawnDaemon).toBe(false)
    expect(await client.request('runtime.status', {})).toMatchObject({ daemon_build_id: 'remote-build' })
  } finally { client.close(); await close(server); await rm(dir, { recursive: true, force: true }) }
})

it('a missing external tunnel never falls back to starting a local daemon', async () => {
  const client = new GatewayClient({ externalSocketPath: '/tmp/xerxes-does-not-exist/rpc.sock', projectDir: '/remote/project' })
  try { await expect(client.start()).rejects.toThrow('Remote daemon tunnel is unavailable'); expect(client.didSpawnDaemon).toBe(false) }
  finally { client.close() }
})

it('waits for a replacement external socket and reconnects the same gateway', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'xr-reconnect-')), path = join(dir, 'rpc.sock'), sockets = new Set<Socket>()
  const make = () => serveRpc({ runtime: 'bun-typescript', daemon_protocol: 35 }, sockets)
  const drop = async (s: Server) => { const lost = once(client, 'close'); sockets.forEach(k => k.destroy()); await close(s); await lost }
  const initial = make(), client = new GatewayClient({ externalSocketPath: path, projectDir: '/remote/project' })
  let replacement: Server | undefined
  await listen(initial, path)
  try {
    await client.start(); await drop(initial)
    let recovered = false; const pending = client.start().then(() => { recovered = true })
    await new Promise(r => setTimeout(r, 120)); expect(recovered).toBe(false)
    replacement = make(); await listen(replacement, path); await pending
    expect(client.connected).toBe(true); expect(client.didSpawnDaemon).toBe(false)
    await drop(replacement); replacement = undefined
    const cancelled = client.start(); client.close()
    await expect(cancelled).rejects.toThrow('cancelled'); expect(client.connected).toBe(false)
  } finally { client.close(); sockets.forEach(k => k.destroy()); await close(initial); await close(replacement); await rm(dir, { recursive: true, force: true }) }
})
