// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { afterEach, describe, expect, it, vi } from 'vitest'

import { getOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { agentRetryCommands } from '../app/slash/commands/agentRetry.js'
import type { SlashRunCtx } from '../app/slash/types.js'
import { subagentFailed, subagentRetryable } from '../lib/agentRetry.js'
import { AgentPanelOverlay } from '../opentui/agentPanel.js'
import { DEFAULT_THEME } from '../theme.js'
import type { SubagentProgress } from '../types.js'
import { expectFrame, makeAgentPanelFixtures, pressKey, settle, withGateway, type RpcFn } from './support/overlayRenderHarness.js'

const { agent: baseAgent } = makeAgentPanelFixtures()
const agent = (overrides: Partial<SubagentProgress> = {}): SubagentProgress =>
  baseAgent({ name: 'dead-worker', status: 'failed', toolCount: 1, tools: ['ReadFile'], ...overrides })
const openPanel = (liveAgents: SubagentProgress[], rpc: RpcFn, fn: Parameters<typeof withGateway>[1], height = 24) =>
  withGateway(<AgentPanelOverlay history={[]} liveAgents={liveAgents} onClose={() => undefined} t={DEFAULT_THEME} />, async ctx => { await settle(ctx.screen); return fn(ctx) }, { height, width: 80, rpc })

describe('agent retry model', () => {
  it('treats every terminal state as retryable and active states as off-limits', () => {
    for (const s of ['failed', 'error', 'interrupted', 'timeout', 'completed']) expect(subagentRetryable(s)).toBe(true)
    expect(subagentRetryable('running')).toBe(false); expect(subagentRetryable('queued')).toBe(false)
    expect(subagentFailed('failed')).toBe(true); expect(subagentFailed('completed')).toBe(false)
  })
})

describe('OpenTUI agents overlay retry action', () => {
  it('retries the selected dead agent through the subagent.retry RPC', () =>
    openPanel([agent()], async () => ({ ok: true, agent: { name: 'dead-worker', status: 'idle' } }), async ({ screen, rpc }) => {
      expectFrame(screen, ['r retry'])
      await pressKey(screen, 'r')
      expect(rpc).toHaveBeenCalledWith('subagent.retry', { task: 'dead-worker' }); expectFrame(screen, ['retry accepted'])
    }))

  it('shows the daemon error honestly when the retry is rejected', () =>
    openPanel([agent()], async () => ({ ok: false, error: 'spawned agent not found' }), async ({ screen, rpc }) => {
      await pressKey(screen, 'r')
      expect(rpc).toHaveBeenCalledWith('subagent.retry', { task: 'dead-worker' }); expectFrame(screen, ['retry failed: spawned agent not found'])
    }))

  it('refuses to retry a running agent without calling the daemon', () =>
    openPanel([agent({ status: 'running' })], async () => ({ ok: true, agent: { status: 'idle' } }), async ({ screen, rpc }) => {
      await pressKey(screen, 'r')
      expect(rpc).not.toHaveBeenCalled(); expectFrame(screen, ['cannot retry: agent is still running'])
    }))

  it('prefers the dead agent for selection and moves with arrow keys', () => {
    const liveAgents = [
      agent({ id: 'agent-done', name: 'done-worker', status: 'completed', title: 'Done worker' }),
      agent({ id: 'agent-dead', name: 'dead-worker', status: 'failed', title: 'Dead worker' }),
    ]
    return openPanel(liveAgents, async () => ({ ok: true, agent: { status: 'idle' } }), async ({ screen, rpc }) => {
      expectFrame(screen, ['r retry'])
      await pressKey(screen, 'ARROW_UP'); expectFrame(screen, ['r run again'])
      await pressKey(screen, 'r'); expect(rpc).toHaveBeenCalledWith('subagent.retry', { task: 'done-worker' })
    }, 30)
  })
})

const agentsCommand = agentRetryCommands.find(command => command.name === 'agents')!
const flush = async () => { await Promise.resolve(); await Promise.resolve() }

function makeSlashCtx(rpc: ReturnType<typeof vi.fn>) {
  const sys: string[] = []
  const ctx = {
    gateway: { gw: { request: vi.fn(async () => ({ output: 'daemon agents output' })) }, rpc },
    guarded: (fn: (value: never) => void) => (value: never) => fn(value),
    guardedErr: (error: unknown) => { throw error instanceof Error ? error : new Error(String(error)) },
    stale: () => false, transcript: { page: () => undefined, sys: (text: string) => sys.push(text) },
  } as unknown as SlashRunCtx
  return { ctx, sys }
}

describe('/agents retry slash command', () => {
  afterEach(() => resetOverlayState())

  it('prints usage when the retry target is missing', async () => {
    const rpc = vi.fn(), { ctx, sys } = makeSlashCtx(rpc)
    agentsCommand.run('retry', ctx, '/agents retry'); await flush()
    expect(sys).toEqual(['usage: /agents retry <name-or-id> [follow-up message]']); expect(rpc).not.toHaveBeenCalled()
  })

  it('retries a dead agent by name and reports the resumed status', async () => {
    const rpc = vi.fn(async () => ({ ok: true, agent: { name: 'dead-worker', status: 'idle', title: 'Dead worker' } })), { ctx, sys } = makeSlashCtx(rpc)
    agentsCommand.run('retry dead-worker', ctx, '/agents retry dead-worker'); await flush()
    expect(rpc).toHaveBeenCalledWith('subagent.retry', { task: 'dead-worker' })
    expect(sys[0]).toContain('retrying agent `dead-worker`'); expect(sys[1]).toContain('agent `Dead worker` resumed (idle)')
  })

  it('forwards an optional follow-up message with the retry', async () => {
    const rpc = vi.fn(async () => ({ ok: true, agent: { name: 'dead-worker', status: 'running' } })), { ctx } = makeSlashCtx(rpc)
    agentsCommand.run('retry dead-worker focus on the auth boundary', ctx, '/agents retry dead-worker …'); await flush()
    expect(rpc).toHaveBeenCalledWith('subagent.retry', { message: 'focus on the auth boundary', task: 'dead-worker' })
  })

  it('surfaces a daemon rejection as an honest error', async () => {
    const rpc = vi.fn(async () => ({ ok: false, error: 'spawned agent not found' })), { ctx, sys } = makeSlashCtx(rpc)
    agentsCommand.run('retry ghost', ctx, '/agents retry ghost'); await flush()
    expect(sys.at(-1)).toBe('retry failed: spawned agent not found')
  })

  it('keeps the stock dashboard behavior for non-retry forms', async () => {
    const { ctx, sys } = makeSlashCtx(vi.fn())
    agentsCommand.run('', ctx, '/agents'); expect(getOverlayState().agents).toBe(true)
    agentsCommand.run('status', ctx, '/agents status'); await flush()
    expect(ctx.gateway.gw.request).toHaveBeenCalledWith('slash.exec', expect.objectContaining({ command: 'agents' }))
    expect(sys).toContain('daemon agents output')
    agentsCommand.run('bogus', ctx, '/agents bogus'); expect(sys.at(-1)).toContain('usage: /agents')
  })
})
