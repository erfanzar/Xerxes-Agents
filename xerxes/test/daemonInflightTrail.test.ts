// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

import type { DaemonEvent, TurnRunner } from '../src/daemon/runtime.js'
import { withInMemoryDaemon } from './support/daemonHarness.js'
import { deferred } from './support/tempWorkspace.js'

test('session.open mid-turn exposes the in-flight thinking and tool trail', () => {
  const called = deferred(), settleGate = deferred(), settledPhase = deferred(), finishGate = deferred()
  const runner: TurnRunner & { readonly managesSessionState: true } = {
    managesSessionState: true,
    async *run(): AsyncGenerator<DaemonEvent> {
      called.resolve(); yield { type: 'think_part', payload: { think: 'mid-turn reasoning' } }
      yield { type: 'tool_call', payload: { id: 'call-1', name: 'ReadFile', arguments: '{"path":"a.ts"}' } }
      yield { type: 'tool_call', payload: { id: 'call-2', name: 'SpawnAgents', arguments: JSON.stringify({ agents: [{ title: 'Analyze structure', prompt: 'inspect architecture '.repeat(40) }, { title: 'Audit security', prompt: 'inspect security '.repeat(40) }] }) } }
      await settleGate.promise; settledPhase.resolve()
      yield { type: 'tool_result', payload: { tool_call_id: 'call-1', name: 'ReadFile', return_value: 'file body', duration_ms: 42, permitted: true } }
      yield { type: 'tool_result', payload: { tool_call_id: 'call-2', name: 'SpawnAgents', return_value: 'agents completed', duration_ms: 184_300, permitted: true } }
      await finishGate.promise; yield { type: 'text_part', payload: { text: 'done' } }
    },
  }
  return withInMemoryDaemon(async ({ client, dir }) => {
    try {
      expect((await client.call('initialize', { project_dir: dir, session_key: 'main' })).ok).toBe(true)
      await client.call('turn.submit', { text: 'inspect the trail' }); await called.promise
      const session = (await client.call('session.open', { session_key: 'main' })).session as Record<string, unknown>; expect(session.messages).toBe(0); const inflight = session.inflight as Record<string, unknown>; expect(inflight.user).toBe('inspect the trail'); expect(inflight.streaming).toBe(true); expect(typeof inflight.started_at).toBe('number'); expect(inflight.started_at as number).toBeGreaterThan(0)
      expect(inflight.thinking).toBe('mid-turn reasoning'); const tools = inflight.tools as Array<Record<string, unknown>>
      expect(tools[0]).toEqual({ id: 'call-1', name: 'ReadFile', arguments: '{"path":"a.ts"}', context: 'a.ts' })
      expect(tools[1]).toMatchObject({ id: 'call-2', name: 'SpawnAgents', context: '2 agents: Analyze structure, Audit security' })
      expect(String(tools[1]?.arguments)).toEndWith('…'); expect(() => JSON.parse(String(tools[1]?.arguments))).toThrow(); settleGate.resolve(); await settledPhase.promise
      const settledInflight = ((await client.call('session.open', { session_key: 'main' })).session as Record<string, unknown>).inflight as Record<string, unknown>
      expect(settledInflight.tools).toEqual([
        { id: 'call-1', name: 'ReadFile', arguments: '{"path":"a.ts"}', context: 'a.ts', duration_ms: 42, ok: true },
        expect.objectContaining({ id: 'call-2', name: 'SpawnAgents', context: '2 agents: Analyze structure, Audit security', duration_ms: 184_300, ok: true }),
      ])
      finishGate.resolve(); await client.nextEvent('turn_end')
      expect(((await client.call('session.open', { session_key: 'main' })).session as Record<string, unknown>).inflight).toBeUndefined()
    } finally { settleGate.resolve(); finishGate.resolve() }
  }, { prefix: 'xerxes-daemon-inflight-trail-', runner, runtimeOptions: { model: 'gpt-4o', workspaceRoot: join('/tmp', 'agents') } })
})
