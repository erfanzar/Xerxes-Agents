// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { enrollOnLocalDaemon } from '../src/hub/cli.js'

test('enrolling the Hub never opens the folder it was started from as a project', async () => {
  const root = await mkdtemp(join(tmpdir(), 'xh-enroll-')), socketPath = join(root, 'd.sock')
  const calls: { method: string; params: Record<string, unknown> }[] = []
  let buffered = ''
  const daemon = Bun.listen({ unix: socketPath, socket: {
    data(socket, bytes) {
      buffered += bytes.toString()
      const lines = buffered.split('\n'); buffered = lines.pop() ?? ''
      for (const line of lines) {
        const request = JSON.parse(line) as { id: number; method: string; params: Record<string, unknown> }
        calls.push(request)
        socket.write(`${JSON.stringify({ jsonrpc: '2.0', id: request.id, result: { ok: true, daemon_protocol: 35 } })}\n`)
      }
    },
  } })
  try {
    await enrollOnLocalDaemon({ socketPath, hubId: 'hub-1', publicKeyPem: 'pem' })
    expect(calls.map(c => c.method)).toEqual(['initialize', 'runtime.status', 'hub.enroll'])
    expect(process.cwd()).not.toBe('/')
    expect(calls[0]!.params.project_dir).toBe('/')
  } finally { daemon.stop(true); await rm(root, { recursive: true, force: true }) }
})
