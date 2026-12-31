// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import {
  DEFAULT_MAX_ARCHIVED_TERMINAL_TASKS,
  DEFAULT_MAX_RETAINED_TERMINAL_TASKS,
} from '../src/agents/subagentManager.js'
import { stripTurnContext } from '../src/context/assembly.js'
import { persistedSubagentSnapshotValues } from '../src/agents/subagentPersistence.js'
import { DaemonSubagentEventBus } from '../src/daemon/subagentEvents.js'
import { createNativeSubagentHost } from '../src/daemon/subagentHost.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import type { CompletionRequest, LlmClient, LlmDelta } from '../src/llms/client.js'
import type { SpawnedAgentManagerPort, SpawnedAgentSnapshot } from '../src/operators/subagents.js'
import { AgentEventMailbox, ClaudeAgentTools } from '../src/tools/claudeTools/agentOps.js'
import { makeAgentDefinition, makeSubagentSnapshot } from './support/desktopHarness.js'
import { withTempDir } from './support/tempWorkspace.js'

const worker = makeAgentDefinition('worker', { description: 'retention test', systemPrompt: 'Answer.' })

class EchoClient implements LlmClient {
  async *stream(request: CompletionRequest): AsyncGenerator<LlmDelta> {
    const prompt = request.messages.findLast(message => message.role === 'user')?.content
    yield { content: `done:${typeof prompt === 'string' ? stripTurnContext(prompt) : ''}` }
  }
}

function makeHost(cwd: string, retainedTerminalTasks?: number) {
  const tools = new ToolRegistry()
  const host = createNativeSubagentHost({
    agentDefinitions: new Map([['worker', worker]]),
    autoCompactThreshold: 0,
    cwd,
    eventBus: new DaemonSubagentEventBus(),
    llm: new EchoClient(),
    model: 'test-model',
    permissionMode: 'accept-all',
    toolExecutor: tools,
    tools: tools.definitions(),
  })
  if (retainedTerminalTasks !== undefined) {
    Reflect.set(host.manager, 'maxRetainedTerminalTasks', retainedTerminalTasks)
  }
  return host
}

function snapshot(id: string, status: SpawnedAgentSnapshot['status'] = 'completed'): SpawnedAgentSnapshot {
  return makeSubagentSnapshot({
    id,
    status,
    createdAt: '2026-01-01T00:00:00.000Z',
    updatedAt: '2026-01-01T00:00:00.000Z',
    lastOutput: `output:${id}`,
    sourceAgentId: 'session-1',
  })
}

async function burst(host: ReturnType<typeof makeHost>, count: number, waveSize: number): Promise<void> {
  for (let start = 0; start < count; start += waveSize) {
    const end = Math.min(count, start + waveSize)
    const tasks = await Promise.all(
      Array.from({ length: end - start }, (_, offset) =>
        host.managerPort.spawn({
          message: `filler ${start + offset}`,
          promptProfile: 'worker',
          sourceAgentId: 'other-session',
        }),
      ),
    )
    await host.managerPort.wait(tasks.map(task => task.id), 30_000)
  }
}

test('an agent tool call keeps manifest rows for agents the live view no longer lists', async () => {
  let handles = [snapshot('a'), snapshot('b'), snapshot('c')]
  const manager: SpawnedAgentManagerPort = {
    close: () => { throw new Error('unused') },
    listHandles: () => handles,
    resume: () => { throw new Error('unused') },
    sendInput: async () => { throw new Error('unused') },
    spawn: async () => { throw new Error('unused') },
    wait: async () => ({ completed: [], pending: [] }),
  }
  const tools = new ClaudeAgentTools({ manager })
  const metadata: Record<string, unknown> = {}
  await tools.execute('TaskListTool', {}, { metadata, sessionId: 'session-1' })
  handles = [snapshot('c')]
  await tools.execute('TaskListTool', {}, { metadata, sessionId: 'session-1' })
  expect(persistedSubagentSnapshotValues(metadata).map(row => [row.id, row.last_output])).toEqual([
    ['a', 'output:a'], ['b', 'output:b'], ['c', 'output:c'],
  ])
})

test('a rolled-back spawn batch still leaves no manifest rows behind', async () => {
  const live: SpawnedAgentSnapshot[] = []
  let spawned = 0
  const manager: SpawnedAgentManagerPort = {
    close: id => {
      const index = live.findIndex(candidate => candidate.id === id)
      const closed = { ...live[index]!, closed: true, status: 'closed' as const }
      live[index] = closed
      return { ...closed, previousStatus: 'running' }
    },
    listHandles: () => live,
    resume: () => { throw new Error('unused') },
    sendInput: async () => { throw new Error('unused') },
    spawn: async () => {
      spawned += 1
      if (spawned === 2) throw new Error('second spawn refused')
      const created = snapshot(`spawned-${spawned}`, 'running')
      live.push(created)
      return created
    },
    wait: async () => ({ completed: [], pending: [] }),
  }
  const tools = new ClaudeAgentTools({ manager, spawnConcurrency: 1 })
  const metadata: Record<string, unknown> = {}
  await expect(tools.execute('SpawnAgents', {
    agents: [{ title: 'One', prompt: 'one' }, { title: 'Two', prompt: 'two' }],
    wait: false,
  }, { metadata, sessionId: 'session-1' })).rejects.toThrow('second spawn refused')
  expect(persistedSubagentSnapshotValues(metadata)).toEqual([])
})

test('a result a parent turn is waiting for survives a workspace-wide burst of completions', async () => {
  await withTempDir(async dir => {
    const retentionCap = 8
    const host = makeHost(dir)
    expect(Reflect.get(host.manager, 'maxRetainedTerminalTasks')).toBe(DEFAULT_MAX_RETAINED_TERMINAL_TASKS)
    Reflect.set(host.manager, 'maxRetainedTerminalTasks', retentionCap)
    try {
      const cohort = host.turnCoordinator.begin('parent')
      const awaited = await host.managerPort.spawn({ message: 'background work', promptProfile: 'worker', sourceAgentId: 'parent' })
      host.turnCoordinator.track([awaited])
      await host.managerPort.wait([awaited.id], 5_000)
      // Overflow the terminal retention cap from another session; the awaited
      // task must stay pinned until the parent cohort consumes it.
      await burst(host, retentionCap + 4, retentionCap - 1)
      const results = await cohort.waitForResults()
      expect(results.map(result => [result.id, result.lastOutput])).toEqual([[awaited.id, 'done:background work']])
      cohort.close()
    } finally { await host.manager.shutdown() }
  }, 'xrx-sub-ret-')
}, 30_000)

test('per-task handle state is released once the manager forgets a task', async () => {
  await withTempDir(async dir => {
    const retentionCap = 16
    const host = makeHost(dir, retentionCap)
    try {
      // Overflow both live terminal retention (16) and archived retry retention (256)
      // so eviction fires and releases forgotten handle entries.
      await burst(host, retentionCap + DEFAULT_MAX_ARCHIVED_TERMINAL_TASKS + 4, retentionCap)
      const retained = new Set(host.manager.listRetryTasks().map(task => task.id))
      const live = Reflect.get(host.managerPort, 'live') as object
      const handles = Reflect.get(live, 'handles') as Map<string, unknown>
      expect(handles.size).toBe(retained.size)
      expect([...handles.keys()].every(id => retained.has(id))).toBeTrue()
    } finally { await host.manager.shutdown() }
  }, 'xrx-sub-evict-')
}, 30_000)

test('the event mailbox forgets agents that left the manager view', () => {
  const mailbox = new AgentEventMailbox()
  mailbox.capture([snapshot('a'), snapshot('b')])
  mailbox.capture([snapshot('b')])
  const observed = Reflect.get(mailbox, 'observed') as Map<string, unknown>
  expect([...observed.keys()]).toEqual(['b'])
  const before = mailbox.latestSeq()
  mailbox.capture([snapshot('b')])
  expect(mailbox.latestSeq()).toBe(before)
})
