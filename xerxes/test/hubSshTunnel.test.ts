// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFile, writeFile } from 'node:fs/promises'
import { HubOperatorError, type SshPort, type SshProcess } from '../src/hub/ports.js'
import { openSshTunnel } from '../src/hub/sshTunnel.js'

function fakeSsh(failure?: string) {
  const calls: Array<{ command: string; args: readonly string[]; killed: boolean }> = []
  let emit: ((text: string) => void) | undefined
  const port: SshPort = { spawn(command, args): SshProcess {
    const call = { command, args, killed: false }; calls.push(call)
    let controller!: ReadableStreamDefaultController<Uint8Array>, closed = false
    const { promise: exited, resolve } = Promise.withResolvers<number>()
    const stderr = new ReadableStream<Uint8Array>({ start(v) { controller = v } })
    const finish = (code: number) => { if (!closed) { closed = true; controller.close(); resolve(code) } }
    emit = text => { if (!closed) controller.enqueue(new TextEncoder().encode(text)) }
    if (calls.length === 1) {
      if (failure) queueMicrotask(() => { emit?.(failure); finish(255) })
      else void writeFile(args[args.indexOf('-S') + 1]!, '').catch(() => finish(1))
    } else {
      const fwd = args[args.indexOf('-L') + 1]!
      void writeFile(fwd.slice(0, fwd.indexOf(':')), '').then(() => finish(0), () => finish(1))
    }
    return { stderr, exited, kill() { call.killed = true; finish(0) } }
  } }
  return { port, calls, emit: (t: string) => emit?.(t) }
}

test('SSH master uses a private config, strict host keys, no agent/X11/env forwarding, and one explicit socket forward', async () => {
  const fake = fakeSsh(), tunnel = await openSshTunnel({ sshAlias: 'prod', remoteSocketPath: '/tmp/xerxes.sock', port: fake.port, startupTimeoutMs: 500 })
  try {
    expect(fake.calls).toHaveLength(2)
    const [master, forward] = fake.calls as [typeof fake.calls[0], typeof fake.calls[0]]
    for (const v of ['BatchMode=yes', 'StrictHostKeyChecking=yes', 'ForwardAgent=no', 'ForwardX11=no', 'ClearAllForwardings=yes', 'ServerAliveInterval=15', 'ServerAliveCountMax=3', 'ControlPersist=no']) expect(master.args).toContain(v)
    expect(master.args).not.toContain('-A'); expect(master.args).not.toContain('ForwardAgent=yes')
    const cfg = await readFile(master.args[master.args.indexOf('-F') + 1]!, 'utf8')
    for (const line of ['SendEnv -*', 'PermitLocalCommand no', 'SetEnv XERXES_SSH=1']) expect(cfg).toContain(line)
    for (const arg of ['/dev/null', 'forward', `${tunnel.socketPath}:/tmp/xerxes.sock`]) expect(forward.args).toContain(arg)
    expect(tunnel).not.toHaveProperty('healthy')
  } finally { await tunnel.close() }
  expect(fake.calls.every(c => c.killed)).toBe(true)
})

test('host-key and authentication failures require an operator, with no internal retry storm', async () => {
  for (const failure of ['Host key verification failed.', 'Permission denied (publickey).']) {
    const fake = fakeSsh(failure)
    await expect(openSshTunnel({ sshAlias: 'prod', remoteSocketPath: '/tmp/d.sock', port: fake.port, startupTimeoutMs: 500 })).rejects.toBeInstanceOf(HubOperatorError)
    expect(fake.calls).toHaveLength(1); expect(fake.calls[0]?.killed).toBe(true)
  }
})

test('missing socket without explicit bootstrap consent is actionable and never bootstraps', async () => {
  const fake = fakeSsh()
  await expect(openSshTunnel({ sshAlias: 'prod', port: fake.port })).rejects.toThrow('consent'); expect(fake.calls).toHaveLength(0)
  const missing = fakeSsh('channel 2: open failed: connect failed: No such file or directory')
  await expect(openSshTunnel({ sshAlias: 'prod', remoteSocketPath: '/tmp/d.sock', port: missing.port })).rejects.toBeInstanceOf(HubOperatorError)
  expect(missing.calls).toHaveLength(1)
})

test('abort cleans up the owned tunnel and unsafe alias/socket values are refused', async () => {
  const fake = fakeSsh(), abort = new AbortController()
  const tunnel = await openSshTunnel({ sshAlias: 'prod', remoteSocketPath: '/tmp/d.sock', port: fake.port, signal: abort.signal })
  abort.abort(); await tunnel.close()
  expect(fake.calls.every(c => c.killed)).toBe(true)
  await expect(openSshTunnel({ sshAlias: '-evil', remoteSocketPath: '/tmp/d.sock', port: fake.port })).rejects.toBeInstanceOf(HubOperatorError)
  await expect(openSshTunnel({ sshAlias: 'prod', remoteSocketPath: '/tmp/bad:socket', port: fake.port })).rejects.toBeInstanceOf(HubOperatorError)
})

test('an unresponsive SSH child has a bounded startup and is killed on timeout', async () => {
  let killed = false
  const { promise: exited, resolve } = Promise.withResolvers<number>()
  const port: SshPort = { spawn: () => ({ stderr: new ReadableStream<Uint8Array>(), exited, kill() { killed = true; resolve(0) } }) }
  await expect(openSshTunnel({ sshAlias: 'prod', remoteSocketPath: '/tmp/d.sock', port, startupTimeoutMs: 20 })).rejects.toThrow('timed out')
  expect(killed).toBe(true)
})
