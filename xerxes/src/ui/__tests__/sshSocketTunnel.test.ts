// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { EventEmitter } from 'node:events'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import type { spawn } from 'node:child_process'
import { expect, it, vi } from 'vitest'
import { startSshSocketTunnel } from '../lib/sshSocketTunnel.js'

type FakeProc = EventEmitter & { stderr: EventEmitter; kill: ReturnType<typeof vi.fn> }
async function withTunnel(fn: (ctx: { processes: FakeProc[]; launch: ReturnType<typeof vi.fn>; failure: ReturnType<typeof vi.fn>; controlPath: string; localSocket: string; remoteSocket: string; tunnel: { close(): void } }) => Promise<void>, startupTimeoutMs = 100) {
  const dir = mkdtempSync(join(tmpdir(), 'xr-tunnel-')), processes: FakeProc[] = []
  const launch = vi.fn(() => { const p = Object.assign(new EventEmitter(), { stderr: new EventEmitter(), kill: vi.fn() }); processes.push(p); return p })
  const failure = vi.fn(), controlPath = join(dir, 'control.sock'), localSocket = join(dir, 'rpc.sock'), remoteSocket = '/remote/daemon.sock'
  const tunnel = startSshSocketTunnel({ ssh: ['-F', '/private/config'], target: 'saved-alias', controlPath, localSocket, remoteSocket, onFailure: failure, spawnProcess: launch as unknown as typeof spawn, startupTimeoutMs })
  try { await fn({ processes, launch, failure, controlPath, localSocket, remoteSocket, tunnel }) }
  finally { tunnel.close(); rmSync(dir, { recursive: true, force: true }) }
}

it.concurrent('adds only the daemon socket through the owned master and keeps that master live', () => withTunnel(async ({ processes, launch, failure, controlPath, localSocket, remoteSocket }) => {
  expect(launch.mock.calls).toHaveLength(1)
  const masterArgs = (launch.mock.calls[0] as unknown as [string, string[]])[1]
  expect(masterArgs).toEqual(expect.arrayContaining(['-M', '-S', controlPath, 'ClearAllForwardings=yes', 'ControlPersist=no']))
  expect(masterArgs).not.toContain('-L')
  writeFileSync(controlPath, '')
  await vi.waitFor(() => expect(launch).toHaveBeenCalledTimes(2), { interval: 5 })
  expect((launch.mock.calls[1] as unknown as [string, string[]])[1]).toEqual(['-F', '/dev/null', '-S', controlPath, '-o', 'ControlMaster=no', '-O', 'forward', '-L', `${localSocket}:${remoteSocket}`, '--', 'saved-alias'])
  writeFileSync(localSocket, ''); processes[1]!.emit('close', 0)
  expect(failure).not.toHaveBeenCalled(); expect(processes[0]!.kill).not.toHaveBeenCalled()
  processes[0]!.stderr.emit('data', 'Permission denied sensitive-sentinel'); processes[0]!.emit('close', 255)
  expect(failure).toHaveBeenCalledOnce()
  expect(failure.mock.calls[0]![0].message).toContain('authentication failed')
  expect(failure.mock.calls[0]![0].message).not.toContain('sensitive-sentinel')
}))
it.concurrent('cancellation before master readiness prevents a late control request', () => withTunnel(async ({ processes, launch, failure, controlPath, tunnel }) => {
  tunnel.close(); writeFileSync(controlPath, ''); await new Promise(r => setTimeout(r, 30))
  expect(launch).toHaveBeenCalledOnce(); expect(processes[0]!.kill).toHaveBeenCalledWith('SIGTERM'); expect(failure).not.toHaveBeenCalled()
}))
it.concurrent('missing master readiness times out and releases the owned process', () => withTunnel(async ({ processes, failure }) => {
  await vi.waitFor(() => expect(failure).toHaveBeenCalledOnce(), { interval: 5 })
  expect(failure.mock.calls[0]![0].message).toContain('timed out'); expect(processes[0]!.kill).toHaveBeenCalledWith('SIGTERM')
}, 15))
it.concurrent('forward refusal closes the master without echoing diagnostics or opening another connection', () => withTunnel(async ({ processes, launch, failure, controlPath }) => {
  writeFileSync(controlPath, ''); await vi.waitFor(() => expect(launch).toHaveBeenCalledTimes(2), { interval: 5 })
  processes[1]!.stderr.emit('data', 'sensitive-forward-diagnostic'); processes[1]!.emit('close', 255)
  expect(failure).toHaveBeenCalledOnce(); expect(failure.mock.calls[0]![0].message).not.toContain('sensitive-forward-diagnostic')
  expect(processes[0]!.kill).toHaveBeenCalledWith('SIGTERM'); expect(launch).toHaveBeenCalledTimes(2)
}))
