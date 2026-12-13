// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createServer, type Socket } from 'node:net'
import { join } from 'node:path'
import { runCaptured } from '../src/desktop/main/remote.js'
import { remoteResumeProgram } from '../src/desktop/main/remoteResume.js'
import { withTempDir } from './support/tempWorkspace.js'

const skipWin = test.skipIf(process.platform === 'win32')
const runProbe = (path: string, signal = new AbortController().signal) => runCaptured(process.execPath, ['-e', remoteResumeProgram(path)], signal, 7000)

const probeFixture = (reply: string | null, exercise: (path: string, connected: Promise<void>) => Promise<void>) => withTempDir(async root => {
  const path = join(root, "daemon's socket.sock"), sockets = new Set<Socket>()
  let accepted!: () => void
  const connected = new Promise<void>(r => { accepted = r })
  const server = createServer(s => {
    sockets.add(s); s.on('error', () => {}); s.on('close', () => sockets.delete(s))
    s.once('data', data => { expect(JSON.parse(data.toString())).toMatchObject({ method: 'runtime.status', params: {} }); accepted(); if (reply !== null) s.end(reply) })
  })
  await new Promise<void>(r => server.listen(path, r))
  try { await exercise(path, connected) } finally {
    for (const s of sockets) s.destroy()
    await new Promise<void>(r => server.close(() => r()))
  }
}, 'remote-resume-')

skipWin('SSH reconnect probe recognizes an existing daemon without setup', () => probeFixture('{"jsonrpc":"2.0","id":1,"result":{"ok":true}}\n', async path => {
  expect((await runProbe(path)).trim()).toBe('XERXES_REMOTE_ALIVE')
}))

skipWin('SSH reconnect probe distinguishes a missing daemon from protocol failures', async () => {
  await withTempDir(async root => { expect((await runProbe(join(root, 'absent.sock'))).trim()).toBe('XERXES_REMOTE_MISSING') }, 'remote-missing-')
  for (const reply of ['not json\n', 'null\n', '{"id":1,"error":{"message":"authentication required"}}\n', '{"id":1,"result":{"ok":false}}\n']) {
    await probeFixture(reply, async path => { await expect(runProbe(path)).rejects.toThrow() })
  }
})

skipWin('SSH reconnect probe bounds an unresponsive daemon without treating it as missing', () => probeFixture(null, async path => {
  await expect(runProbe(path)).rejects.toThrow('did not answer')
}), 10000)

skipWin('SSH reconnect probe cancellation closes its socket', () => probeFixture(null, async (path, connected) => {
  const ac = new AbortController(), op = runProbe(path, ac.signal)
  await connected; ac.abort()
  await expect(op).rejects.toThrow('cancelled')
}))
