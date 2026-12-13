// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { ensureHubDirectories, hubPaths } from '../src/hub/paths.js'
import { getHubStatus, HubLifecycleError, runHub, startHub, stopHub, type HubHandle, type HubStatus } from '../src/hub/lifecycle.js'
import { runHubCli } from '../src/hub/cli.js'

const temporary: string[] = [], handles: HubHandle[] = []
afterEach(async () => {
  await Promise.all(handles.splice(0).map(h => h.stop()))
  await Promise.all(temporary.splice(0).map(p => rm(p, { recursive: true, force: true })))
})
async function fixture() {
  const home = await mkdtemp(join(tmpdir(), 'xh-life-'))
  temporary.push(home)
  return { home, paths: hubPaths({ XERXES_HOME: home }) }
}

describe('Hub lifecycle', () => {
  test('real foreground control socket reports readiness, private modes, workspace health, and runs shutdown hooks', async () => {
    const { paths } = await fixture(), steps: string[] = []
    const handle = await runHub({ paths, installSignalHandlers: false, shutdownHooks: [() => { steps.push('phones') }, () => { steps.push('runtime-pool') }], workspaceHealth: () => [{ id: 'w1', health: 'unavailable' }] })
    handles.push(handle)
    expect(await getHubStatus({ paths })).toMatchObject({ service: 'xerxes-hub', pid: process.pid, listeners: { control: true, http: false }, workspaces: [{ id: 'w1', health: 'unavailable' }] })
    expect((await stat(paths.pidPath)).mode & 0o777).toBe(0o600); expect((await stat(paths.controlSocketPath)).mode & 0o777).toBe(0o600)
    expect(JSON.parse(await readFile(paths.pidPath, 'utf8')).hostname).toBeString()
    expect(await stopHub({ paths })).toEqual({ stopped: true })
    await handle.closed
    expect(steps).toEqual(['phones', 'runtime-pool']); expect(handle.admitting).toBe(false)
    expect(await getHubStatus({ paths })).toBeNull(); expect(await Bun.file(paths.pidPath).exists()).toBe(false)
  })

  test('concurrent starts spawn only once and the second reports the verified live Hub', async () => {
    const { paths } = await fixture()
    let spawns = 0
    const spawn = async () => { spawns++; handles.push(await runHub({ paths, installSignalHandlers: false })); return { pid: process.pid } }
    const outcomes = await Promise.all([startHub({ paths, spawn }), startHub({ paths, spawn })])
    expect(spawns).toBe(1); expect(outcomes.map(o => o.alreadyRunning).sort()).toEqual([false, true])
    await expect(runHub({ paths, installSignalHandlers: false })).rejects.toBeInstanceOf(HubLifecycleError)
  })

  test('a stale record naming a live non-Hub pid is reclaimed without ever signalling it or a daemon', async () => {
    const { paths } = await fixture(), signals: number[] = []
    await ensureHubDirectories(paths)
    await writeFile(paths.pidPath, JSON.stringify({ pid: process.pid, started_at: '2026-01-01T00:00:00.000Z', version: '0', build_id: 'not-hub', instance_id: 'stale-instance', hostname: 'test', control_socket: paths.controlSocketPath }))
    expect(await stopHub({ paths, processProbe: () => true, signal: pid => { signals.push(pid) } })).toEqual({ stopped: false })
    handles.push(await runHub({ paths, installSignalHandlers: false }))
    expect((await getHubStatus({ paths }))?.pid).toBe(process.pid); expect(signals).toEqual([])
  })

  test('start timeout reports the log tail, not success', async () => {
    const { paths } = await fixture()
    await expect(startHub({ paths, timeoutMs: 20, spawn: async req => { await writeFile(req.logPath, 'startup failed: bind denied\n', { mode: 0o600 }); return { pid: 99999999 } } })).rejects.toThrow('startup failed: bind denied')
  })

  test('shutdown continues through hook failures, closes admission first and cleans ownership', async () => {
    const { paths } = await fixture(), steps: string[] = []
    let handle: HubHandle
    handle = await runHub({ paths, installSignalHandlers: false, shutdownHooks: [() => { expect(handle.admitting).toBe(false); steps.push('first'); throw new Error('hook failed') }, () => { steps.push('second') }] })
    handles.push(handle)
    await expect(handle.stop()).rejects.toThrow('hook failed'); await expect(handle.closed).rejects.toThrow('hook failed')
    expect(steps).toEqual(['first', 'second']); expect(await getHubStatus({ paths })).toBeNull(); expect(await Bun.file(paths.pidPath).exists()).toBe(false)
  })

  test('SIGTERM fallback revalidates the complete identity and never signals a replaced process', async () => {
    const { paths } = await fixture()
    await ensureHubDirectories(paths)
    const status: HubStatus = { service: 'xerxes-hub', pid: 12345, started_at: '2026-01-01T00:00:00.000Z', version: 'test', build_id: 'test', instance_id: 'original', hostname: 'test', listeners: { control: true, http: false }, workspaces: [] }
    const { service: _s, listeners: _l, workspaces: _w, ...identity } = status
    await writeFile(paths.pidPath, JSON.stringify({ ...identity, control_socket: paths.controlSocketPath }))
    let now = 0, probes = 0, live = true
    const signals: number[] = [], methods: string[] = []
    const opts = { paths, clock: { now: () => now, sleep: async (ms: number) => { now += ms } }, timeoutMs: 30, processProbe: () => live, signal: (pid: number) => { signals.push(pid); live = false } }
    await expect(stopHub({ ...opts, controlRequest: async (_p, m) => { methods.push(m); return m === 'stop' ? { ok: true } : (++probes > 1 ? { ...status, instance_id: 'reused' } : status) } })).rejects.toMatchObject({ code: 'stop_failed' })
    expect(signals).toEqual([]); expect(methods).toEqual(['status', 'stop', 'status'])
    expect(await stopHub({ ...opts, controlRequest: async (_p, m) => m === 'status' ? status : { ok: true } })).toEqual({ stopped: true })
    expect(signals).toEqual([12345])
  })

  test('real detached CLI child starts, answers status, and stops without a daemon', async () => {
    const { home, paths } = await fixture()
    const options = { paths, environment: { ...process.env, XERXES_HOME: home, XERXES_HUB_PORT: '0' }, scriptPath: resolve(import.meta.dir, '../src/cli.ts'), timeoutMs: 10000 }
    try {
      const started = await startHub(options)
      expect(started.status.pid).not.toBe(process.pid); expect(started.alreadyRunning).toBe(false)
      expect((await stat(started.logPath!)).mode & 0o777).toBe(0o600); expect((await getHubStatus({ paths }))?.instance_id).toBe(started.status.instance_id)
      expect(await stopHub({ paths })).toEqual({ stopped: true }); expect(await getHubStatus({ paths })).toBeNull()
    } finally { await stopHub({ paths }) }
  }, 20000)

  test('CLI status supports JSON and unknown subcommands fail with usage', async () => {
    const { paths } = await fixture(), out: string[] = [], err: string[] = []
    const io = { stdout: (l: string) => { out.push(l) }, stderr: (l: string) => { err.push(l) } }
    expect(await runHubCli(['status', '--json'], { paths, ...io })).toBe(1); expect(JSON.parse(out[0]!)).toEqual({ running: false })
    expect(await runHubCli(['not-a-command'], { paths, ...io })).toBe(1); expect(err.join('\n')).toContain('Usage: xerxes hub')
  })
})
