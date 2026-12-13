// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'

import { mergePersistedSubagentSnapshots } from '../src/agents/subagentPersistence.js'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import type { SpawnedAgentManagerPort, SpawnedAgentSnapshot } from '../src/operators/subagents.js'
import { ClaudeAgentTools } from '../src/tools/claudeTools/agentOps.js'
import { ClaudeWorkflowTools } from '../src/tools/claudeTools/workflow.js'
import { withTempDir } from './support/tempWorkspace.js'

const sampleSnapshot = (overrides: Partial<SpawnedAgentSnapshot> = {}): SpawnedAgentSnapshot => {
  const now = new Date().toISOString()
  return { id: 'sub-1', name: 'step', title: 'step', agentId: 'default', status: 'completed', promptProfile: 'default', createdAt: now, updatedAt: now, queueSize: 0, closed: false, ...overrides }
}

const baseManager = (overrides: Partial<SpawnedAgentManagerPort> = {}): SpawnedAgentManagerPort => ({
  spawn: async () => { throw new Error('unused') },
  wait: async () => ({ completed: [], pending: [] }),
  sendInput: async () => { throw new Error('unused') },
  close: () => ({ ...sampleSnapshot({ closed: true, status: 'closed' }), previousStatus: 'completed' }),
  resume: id => sampleSnapshot({ id }),
  listHandles: () => [],
  ...overrides,
})

describe('session continuity across leave, switch, and resume', () => {
  test('openSession duplicate-key fold preserves live subagents instead of evicting and cancelling them', () => withTempDir(async dir => {
    const evictedIds: string[] = []
    let liveId = ''
    const runtime = new InMemoryDaemonRuntime(undefined, {
      sessionDirectory: dir, runningSubagents: id => (id === liveId ? 2 : 0), onSessionEvict: id => void evictedIds.push(id),
    })
    const first = await runtime.openSession('tab-1', 'default', { cwd: dir })
    liveId = first.id
    first.metadata.title = 'Live agents'
    first.messages.push({ role: 'user', content: 'run agents' })
    first.turnCount = 1
    await runtime.flushSessions('append', undefined, 'tab-1')

    const reopened = await runtime.openSession('tab-2', 'default', { cwd: dir, resume: true, resumeSessionId: first.id })
    expect(reopened).toMatchObject({ id: first.id, sessionKey: 'tab-2', metadata: { title: 'Live agents' } })
    expect(evictedIds).toEqual([])
    expect(runtime.hasRunningSubagents(first.id)).toBe(true)
  }, 'xerxes-continuity-'))

  test('TaskListTool and TaskOutputTool still reach completed subagents evicted from the live manager LRU via persisted metadata', async () => {
    const tools = new ClaudeAgentTools({ manager: baseManager() }), metadata: Record<string, unknown> = {}
    mergePersistedSubagentSnapshots(metadata, [sampleSnapshot({
      id: 'sub-evicted-1', name: 'Researcher', title: 'Researcher', agentId: 'research', sourceAgentId: 'sess-main',
      status: 'completed', createdAt: '2026-12-10T00:00:00.000Z', updatedAt: '2026-12-10T00:01:00.000Z',
      lastInput: 'Audit storage', lastOutput: 'Found 6.3 GB across sessions and logs.',
    })])
    const ctx = { sessionId: 'sess-main', agentId: 'default', metadata }
    expect(((await tools.execute('TaskListTool', {}, ctx)) as Array<{ id: string }>).map(t => t.id)).toContain('sub-evicted-1')
    expect(await tools.execute('TaskOutputTool', { task_id: 'sub-evicted-1', block: false }, ctx) as string).toContain('Found 6.3 GB')
  })

  test('PlanTool tags spawned subagents with caller sourceAgentId and group so they survive UI re-attach', async () => {
    const spawns: Array<Record<string, unknown>> = []
    const mgr = baseManager({
      spawn: async opts => {
        spawns.push((opts ?? {}) as unknown as Record<string, unknown>)
        return sampleSnapshot({ id: 'plan-child-1', name: opts?.nickname ?? 'step', title: opts?.nickname ?? 'step', agentId: opts?.agent?.id ?? 'default', ...(opts?.sourceAgentId ? { sourceAgentId: opts.sourceAgentId } : {}), ...(opts?.group ? { group: opts.group } : {}), lastOutput: 'done' })
      },
      wait: async ids => ({ completed: ids.map(id => sampleSnapshot({ id, lastOutput: 'done' })), pending: [] }),
    })
    const wf = new ClaudeWorkflowTools({ planGenerator: { generate: async () => [{ id: 's1', agent: 'default', description: 'Check build', depends: [] }] }, subagentManager: mgr }, new ToolRegistry())
    await wf.execute('PlanTool', { objective: 'Verify release build', execute: true }, { sessionId: 'sess-owner-42', agentId: 'default', metadata: {} })
    expect(spawns).toHaveLength(1)
    expect(spawns[0]).toMatchObject({ sourceAgentId: 'sess-owner-42', creatorAgentId: 'default', group: { label: 'Verify release build' } })
  })
})
