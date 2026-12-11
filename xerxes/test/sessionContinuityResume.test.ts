// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { mergePersistedSubagentSnapshots } from '../src/agents/subagentPersistence.js'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import type { SpawnedAgentManagerPort, SpawnedAgentSnapshot } from '../src/operators/subagents.js'
import { ClaudeAgentTools } from '../src/tools/claudeTools/agentOps.js'
import { ClaudeWorkflowTools } from '../src/tools/claudeTools/workflow.js'

function sampleSnapshot(overrides: Partial<SpawnedAgentSnapshot> = {}): SpawnedAgentSnapshot {
  const now = new Date().toISOString()
  return {
    id: 'sub-1',
    name: 'step',
    title: 'step',
    agentId: 'default',
    status: 'completed',
    promptProfile: 'default',
    createdAt: now,
    updatedAt: now,
    queueSize: 0,
    closed: false,
    ...overrides,
  }
}

describe('session continuity across leave, switch, and resume', () => {
  test('openSession duplicate-key fold preserves live subagents instead of evicting and cancelling them', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'xerxes-continuity-'))
    const evictedIds: string[] = []
    try {
      let liveId = ''
      const runtime = new InMemoryDaemonRuntime(undefined, {
        sessionDirectory: dir,
        runningSubagents: sessionId => (sessionId === liveId ? 2 : 0),
        onSessionEvict: sessionId => { evictedIds.push(sessionId) },
      })
      const first = await runtime.openSession('tab-1', 'default', { cwd: dir })
      liveId = first.id
      first.metadata.title = 'Live agents'
      first.messages.push({ role: 'user', content: 'run agents' })
      first.turnCount = 1
      await runtime.flushSessions('append', undefined, 'tab-1')

      // Reopen the exact same session under a new connection/tab key while its subagents run.
      const reopened = await runtime.openSession('tab-2', 'default', { cwd: dir, resume: true, resumeSessionId: first.id })
      expect(reopened.id).toBe(first.id)
      expect(reopened.sessionKey).toBe('tab-2')
      expect(reopened.metadata.title).toBe('Live agents')
      expect(evictedIds).toEqual([])
      expect(runtime.hasRunningSubagents(first.id)).toBe(true)
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })

  test('TaskListTool and TaskOutputTool still reach completed subagents evicted from the live manager LRU via persisted metadata', async () => {
    const emptyManager: SpawnedAgentManagerPort = {
      spawn: async () => { throw new Error('unused') },
      wait: async () => ({ completed: [], pending: [] }),
      sendInput: async () => { throw new Error('unused') },
      close: () => ({ ...sampleSnapshot({ closed: true, status: 'closed' }), previousStatus: 'completed' }),
      resume: id => sampleSnapshot({ id }),
      listHandles: () => [],
    }
    const tools = new ClaudeAgentTools({ manager: emptyManager })
    const metadata: Record<string, unknown> = {}
    const evictedSnapshot = sampleSnapshot({
      id: 'sub-evicted-1',
      name: 'Researcher',
      title: 'Researcher',
      agentId: 'research',
      sourceAgentId: 'sess-main',
      status: 'completed',
      createdAt: '2026-12-10T00:00:00.000Z',
      updatedAt: '2026-12-10T00:01:00.000Z',
      lastInput: 'Audit storage',
      lastOutput: 'Found 6.3 GB across sessions and logs.',
    })
    mergePersistedSubagentSnapshots(metadata, [evictedSnapshot])
    const context = { sessionId: 'sess-main', agentId: 'default', metadata }

    const list = await tools.execute('TaskListTool', {}, context) as Array<{ id: string; status: string }>
    expect(list.map(t => t.id)).toContain('sub-evicted-1')

    const output = await tools.execute('TaskOutputTool', { task_id: 'sub-evicted-1', block: false }, context) as string
    expect(output).toContain('Found 6.3 GB')
  })

  test('PlanTool tags spawned subagents with caller sourceAgentId and group so they survive UI re-attach', async () => {
    const spawns: Array<Record<string, unknown>> = []
    const fakeManager: SpawnedAgentManagerPort = {
      spawn: async opts => {
        spawns.push((opts ?? {}) as unknown as Record<string, unknown>)
        return sampleSnapshot({
          id: 'plan-child-1',
          name: opts?.nickname ?? 'step',
          title: opts?.nickname ?? 'step',
          agentId: opts?.agent?.id ?? 'default',
          ...(opts?.sourceAgentId ? { sourceAgentId: opts.sourceAgentId } : {}),
          ...(opts?.group ? { group: opts.group } : {}),
          lastOutput: 'done',
        })
      },
      wait: async ids => ({
        completed: ids.map(id => sampleSnapshot({ id, lastOutput: 'done' })),
        pending: [],
      }),
      sendInput: async () => { throw new Error('unused') },
      close: () => ({ ...sampleSnapshot({ closed: true, status: 'closed' }), previousStatus: 'completed' }),
      resume: id => sampleSnapshot({ id }),
      listHandles: () => [],
    }
    const wfTools = new ClaudeWorkflowTools(
      {
        planGenerator: {
          generate: async () => [{ id: 's1', agent: 'default', description: 'Check build', depends: [] }],
        },
        subagentManager: fakeManager,
      },
      new ToolRegistry(),
    )
    await wfTools.execute(
      'PlanTool',
      { objective: 'Verify release build', execute: true },
      { sessionId: 'sess-owner-42', agentId: 'default', metadata: {} },
    )
    expect(spawns).toHaveLength(1)
    expect(spawns[0]?.sourceAgentId).toBe('sess-owner-42')
    expect(spawns[0]?.creatorAgentId).toBe('default')
    expect(spawns[0]?.group).toMatchObject({ label: 'Verify release build' })
  })
})
