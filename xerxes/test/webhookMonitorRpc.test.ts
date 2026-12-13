// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHmac } from 'node:crypto'
import { mkdir } from 'node:fs/promises'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { RunHistory } from '../src/runtime/runHistory.js'
import { TerminalMonitors } from '../src/runtime/terminalMonitors.js'
import { TerminalRegistry } from '../src/runtime/terminalRegistry.js'
import { WebhookMonitorHub } from '../src/runtime/webhookMonitorSource.js'
import { registerMonitorTools } from '../src/tools/monitorTools.js'
import { SocketDaemonClient } from './support/daemonHarness.js'
import { withTempDir } from './support/tempWorkspace.js'

const secret = 'offline-rpc-webhook-test-secret-1234567890'
const signed = (body: string, id: string): RequestInit => {
  const ts = String(Math.floor(Date.now() / 1000))
  return {
    method: 'POST', body,
    headers: { 'x-xerxes-timestamp': ts, 'x-xerxes-delivery-id': id, 'x-xerxes-signature': 'sha256=' + createHmac('sha256', secret).update(`${ts}.${id}.${body}`).digest('hex') },
  }
}

test('daemon exposes configured webhook sources, signed events and ownership without exposing secrets', () =>
  withTempDir(async root => {
    const workspace = join(root, 'workspace'), socketPath = join(root, 'daemon.sock')
    await mkdir(workspace)
    const history = new RunHistory(join(root, 'runs.sqlite')), terminals = new TerminalRegistry({ runHistory: history })
    const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: workspace, sessionDirectory: join(root, 'sessions') })
    const hub = new WebhookMonitorHub({ sources: [{ name: 'build', secret }], port: 0 })
    const monitors = new TerminalMonitors(terminals, history, undefined, undefined, undefined, undefined, undefined, {
      source: hub, resolveWorkspace: o => runtime.listSessions().find(s => s.id === o)?.cwd ?? (() => { throw new Error('missing owner') })(),
    })
    const server = new DaemonServer({ socketPath, projectDirectory: workspace, runtime, runHistory: history, terminalRegistry: terminals, monitors, monitorWebhookServer: hub, autoTitle: false })
    let owner: SocketDaemonClient | undefined, foreign: SocketDaemonClient | undefined
    try {
      await server.start()
      owner = await SocketDaemonClient.connect(socketPath)
      foreign = await SocketDaemonClient.connect(socketPath)
      await owner.init('owner', { project_dir: workspace })
      await foreign.init('foreign', { project_dir: workspace })
      expect(await owner.call('monitor.sources', {})).toEqual({ ok: true, webhooks: [{ name: 'build' }] })
      expect((await owner.call('monitor.create', { source_kind: 'webhook', webhook_name: 'build', file_path: 'bad', match: 'error' })).ok).toBe(false)
      const created = await owner.call('monitor.create', { source_kind: 'webhook', webhook_name: 'build', match: 'error', duration_seconds: 60 })
      expect(created.ok).toBe(true)
      const mon = created.monitor as Record<string, unknown>, id = String(mon.id), sessionId = String(mon.owner)
      const tools = new ToolRegistry()
      registerMonitorTools(tools, monitors)
      const discover = { id: 'sources', type: 'function' as const, function: { name: 'list_monitor_sources', arguments: {} } }
      await expect(tools.execute(discover, { metadata: {} })).rejects.toThrow('authenticated session')
      expect(JSON.parse(await tools.execute(discover, { sessionId, metadata: {} }))).toEqual({ webhooks: [{ name: 'build' }] })
      await expect(tools.execute({ id: 'react', type: 'function', function: { name: 'monitor_webhook', arguments: { webhook_name: 'build', match: 'error', react: true } } }, { sessionId, metadata: {} }))
        .rejects.toThrow('direct user turn')
      expect(JSON.stringify(created)).not.toContain(secret)
      const endpoint = new URL('/monitors/build', hub.url!).href
      expect((await fetch(endpoint, { method: 'POST', body: 'error unsigned' })).status).toBe(401)
      expect((await fetch(endpoint, signed('info', 'irrelevant'))).status).toBe(202)
      expect((await fetch(endpoint, signed('error build failed', 'failure'))).status).toBe(202)
      expect((await fetch(endpoint, signed('error build failed', 'failure'))).status).toBe(200)
      const watch = (await owner.call('monitor.inspect', { monitor_id: id })).monitor as Record<string, unknown>
      expect(watch.source).toEqual({ kind: 'webhook', name: 'build' })
      expect(watch.events).toEqual([expect.objectContaining({ text: expect.stringContaining('error build failed') })])
      expect((await foreign.callRaw('monitor.stop', { monitor_id: id })).error).toBeDefined()
      expect(await owner.call('monitor.stop', { monitor_id: id })).toMatchObject({ ok: true, monitor: { state: 'stopped' } })
      expect((await fetch(endpoint, signed('error after stop', 'after-stop'))).status).toBe(410)
      const second = (await owner.call('monitor.create', { source_kind: 'webhook', webhook_name: 'build', match: 'error' })).monitor as Record<string, unknown>
      owner.close(); foreign.close()
      await server.stop()
      expect(hub.url).toBeUndefined()
      expect(monitors.list(String(second.owner)).find(r => r.id === second.id)?.state).toBe('interrupted')
    } finally { owner?.close(); foreign?.close(); monitors.close(); await server.stop(); history.close() }
  }, 'xerxes-webhook-rpc-'))
