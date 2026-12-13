// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, realpath, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { nativeFileMonitorSource } from '../src/runtime/fileMonitorSource.js'
import { RunHistory } from '../src/runtime/runHistory.js'
import { TerminalMonitors } from '../src/runtime/terminalMonitors.js'
import { TerminalRegistry } from '../src/runtime/terminalRegistry.js'
import { InMemoryDaemonClient } from './support/daemonHarness.js'
import { waitUntil, withTempDir } from './support/tempWorkspace.js'

test('file monitor RPC watches real workspace changes with authenticated ownership', () =>
  withTempDir(async root => {
    const workspace = join(root, 'workspace'), file = join(workspace, 'watched.txt')
    await mkdir(workspace, { recursive: true })
    await writeFile(file, 'before')
    await writeFile(join(root, 'outside.txt'), 'outside')
    const history = new RunHistory(join(root, 'runs.sqlite')), terminals = new TerminalRegistry({ runHistory: history })
    const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: workspace, sessionDirectory: join(root, 'sessions') })
    const monitors = new TerminalMonitors(terminals, history, undefined, undefined, undefined, {
      source: nativeFileMonitorSource,
      resolveWorkspace: owner => {
        const s = runtime.listSessions().find(c => c.id === owner)
        if (!s) throw new Error('File monitor owner session is unavailable')
        return s.cwd
      },
    })
    const server = new DaemonServer({ socketPath: join(root, 'daemon.sock'), projectDirectory: workspace, runtime, runHistory: history, terminalRegistry: terminals, monitors, autoTitle: false })
    const owner = new InMemoryDaemonClient(server, 'monitor-owner'), foreign = new InMemoryDaemonClient(server, 'monitor-foreign')
    try {
      expect((await owner.init('monitor-owner', { project_dir: workspace })).ok).toBe(true)
      await foreign.init('monitor-foreign', { project_dir: workspace })
      const created = await owner.call('monitor.create', { source_kind: 'file', file_path: 'watched.txt', trigger: 'change', duration_seconds: 60 })
      expect(created.ok).toBe(true)
      const monitor = created.monitor as Record<string, unknown>
      expect(monitor).toMatchObject({ terminalId: '', trigger: 'change', source: { kind: 'file', path: await realpath(file), workspace: await realpath(workspace) } })
      const id = String(monitor.id)
      await writeFile(file, 'after')
      let inspected: Record<string, unknown> | undefined
      await waitUntil(async () => {
        inspected = (await owner.call('monitor.inspect', { monitor_id: id })).monitor as Record<string, unknown> | undefined
        return Array.isArray(inspected?.events) && inspected.events.length === 1
      }, 3_000, 20)
      if (!inspected) throw new Error('monitor inspection missing after file change')
      expect(inspected.events).toEqual([expect.objectContaining({ text: expect.stringContaining('"event":"changed"') })])
      const fInspect = await foreign.callRaw('monitor.inspect', { monitor_id: id })
      expect(fInspect.error ?? fInspect.result?.error).toBeDefined()
      expect((await foreign.callRaw('monitor.stop', { monitor_id: id })).error).toBeDefined()
      expect(await owner.call('monitor.stop', { monitor_id: id })).toMatchObject({ ok: true, monitor: { state: 'stopped' } })
      await writeFile(file, 'after-stop')
      await Bun.sleep(100)
      expect((await owner.call('monitor.inspect', { monitor_id: id })).monitor).toMatchObject({ state: 'stopped', events: [expect.anything()] })
      const invalid = await owner.callRaw('monitor.create', { source_kind: 'file', file_path: '../outside.txt', trigger: 'change', duration_seconds: 60 })
      const failure = invalid.error ?? invalid.result?.error
      expect(typeof failure === 'object' && failure !== null ? (failure as { message?: unknown }).message : failure).toMatch(/workspace|outside|traversal|regular/i)
    } finally { owner.close(); foreign.close(); await server.stop(); monitors.close(); history.close() }
  }, 'xerxes-file-monitor-rpc-'))
