// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'

import { DaemonAcpBridgeHost } from '../src/daemon/acpBridgeHost.js'
import { enableLocalOnly } from '../src/runtime/localOnly.js'

let restore: (() => void) | undefined
afterEach(() => {
  restore?.()
  restore = undefined
})

function hostCountingStarts(): { host: DaemonAcpBridgeHost; starts: () => number } {
  let started = 0
  const host = new DaemonAcpBridgeHost({
    discoverAgents: () => [{
      id: 'claude-code',
      name: 'Claude Code',
      provider: 'claude-code',
      transport: 'claude-stream-json',
      available: true,
      command: '/usr/local/bin/claude',
      binaryPath: '/usr/local/bin/claude',
      description: 'Claude CLI',
    }],
    createClaudeRunner: () => {
      started += 1
      throw new Error('the external runtime must not start')
    },
  })
  return { host, starts: () => started }
}

test('Private mode refuses an external runtime, which would send the work to its own cloud', async () => {
  const { host, starts } = hostCountingStarts()
  // A scratch environment, so the switch does not leak into other tests' process.env.
  restore = enableLocalOnly({})
  for (const agentId of ['claude-code', 'codex', 'custom']) {
    const result = await host.connect({ sessionId: `private-${agentId}`, agentId, cwd: '/workspace', ...(agentId === 'custom' ? { command: '/usr/local/bin/my-agent' } : {}) })
    expect(result.ok).toBe(false)
    expect(result.ok ? '' : result.error).toContain('fully local mode refuses')
  }
  expect(starts()).toBe(0)
})
