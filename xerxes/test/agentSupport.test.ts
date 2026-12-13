// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, spyOn, test } from 'bun:test'
import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { AutoCompactAgent } from '../src/agents/autoCompactAgent.js'
import { CompactionAgent } from '../src/agents/compactionAgent.js'
import { loadAgentDefinitions, type AgentDefinition } from '../src/agents/definitions.js'
import { ProfileAgent } from '../src/agents/profileAgent.js'
import { SubAgentManager, filterSubagentTools, type SubagentTaskRunRequest } from '../src/agents/subagentManager.js'
import { UserProfileStore } from '../src/memory/userProfile.js'
import { deferred, withTempDir } from './support/tempWorkspace.js'

const def: AgentDefinition = {
  name: 'researcher', description: 'Inspect a bounded implementation question.', systemPrompt: 'Inspect the task and report concrete findings.',
  model: 'gpt-test', tools: ['ReadFile', 'WriteFile'], allowedTools: ['ReadFile', 'WriteFile'], excludeTools: ['WriteFile'], source: 'test', maxDepth: 3, isolation: '',
}

test('compaction and automatic compaction use caller-owned model and compactor ports', async () => {
  const requests: string[] = []
  const agent = new CompactionAgent({ model: 'gpt-test', completion: req => { requests.push(req.prompt); return { choices: [{ message: { content: 'durable summary of the resolved request' } }] } } })
  const msgs = [
    { role: 'system', content: 'Remain factual.' },
    { role: 'user', content: 'old request '.repeat(100) },
    { role: 'assistant', content: 'old result '.repeat(100) },
    { role: 'user', content: 'latest request' },
  ]
  const compacted = await agent.summarizeMessages(msgs)
  expect(requests).toHaveLength(1)
  expect(requests[0]).toContain('CONTEXT TO SUMMARIZE:')
  expect(compacted[0]).toEqual(msgs[0])
  expect(compacted.at(-1)).toEqual(msgs.at(-1))
  expect(compacted.some(m => String(m.content).includes('durable summary'))).toBeTrue()

  const auto = new AutoCompactAgent({ maxContextTokens: 20, compactThreshold: 0.5, compactor: agent })
  expect((await auto.compact(msgs)).metadata.summaryCreated).toBeTrue()
  expect(auto.getStatistics()).toMatchObject({ compactionCount: 1 })
  expect((await new AutoCompactAgent({ maxContextTokens: 20, compactThreshold: 0.5 }).compact(msgs)).metadata).toMatchObject({ summaryCreated: false, reason: 'no_summary_agent' })
  const unknown = new AutoCompactAgent({ compactor: agent })
  expect(unknown.shouldCompact(msgs)).toBeFalse()
  expect((await unknown.compact(msgs)).metadata).toMatchObject({ summaryCreated: false, reason: 'unknown_context' })
})

test('profile agent persists heuristic domains, preferences, feedback, and injected summaries', async () => {
  const store = new UserProfileStore()
  const agent = new ProfileAgent({ store, llmSummarizer: () => 'the user prefers concise technical answers', nerExtractor: () => ({ technologies: ['TypeScript'] }) })
  const res = await agent.update('alice', { userPrompt: 'Please use TypeScript and pytest, I prefer concise responses.', agentResponse: 'I will keep it concise.', signals: ['correction'] })
  const profile = store.get('alice')
  expect(res.domainsAdded).toEqual(expect.arrayContaining(['python', 'javascript']))
  expect(res.prefsAdded.some(p => p.toLowerCase().includes('prefer'))).toBeTrue()
  expect(profile?.feedbackHistory.map(e => e.signal)).toContain('correction')
  expect(profile?.notes).toContain('the user prefers concise technical answers')
  expect(agent.extractEntities('TypeScript')).toEqual({ technologies: ['TypeScript'] })
})

test('subagent manager layers definitions, queues native runner input, reports tools, and requires a worktree port', async () => {
  const calls: SubagentTaskRunRequest[] = []
  const ids = ['task-1', 'task-2']
  const mgr = new SubAgentManager({
    idFactory: () => ids.shift() ?? `task-${crypto.randomUUID()}`, maxConcurrent: 1, pathResolver: p => `/workspace/${p}`,
    runner: async req => {
      calls.push(req)
      req.report.text(`working:${req.prompt}`)
      req.report.toolStart({ toolCallId: `read-${calls.length}`, name: 'ReadFile', inputs: { file_path: 'src/service.ts' } })
      req.report.toolEnd({ toolCallId: `read-${calls.length}`, name: 'ReadFile', permitted: true, result: 'source' })
      await Bun.sleep(5)
      return { content: `done:${req.prompt}` }
    },
  })
  const task = await mgr.spawn({ prompt: 'inspect the service', systemPrompt: 'base system', agentDefinition: def, name: 'research' })
  expect(await mgr.sendMessage('research', 'inspect tests too')).toBeTrue()
  expect((await mgr.wait(task.id, 1_000))?.status).toBe('completed')
  expect(calls.map(c => c.prompt)).toEqual(['inspect the service', 'inspect tests too'])
  for (const s of ['You are now running as a subagent', 'The filesystem is shared with the parent and other agents.', 'Return a distilled final summary']) {
    expect(calls[0]?.systemPrompt).toContain(s)
  }
  expect(calls[0]?.config).toMatchObject({ model: 'gpt-test', _toolsAllowed: ['ReadFile', 'WriteFile'] })
  expect(task.readFiles).toEqual(new Set(['/workspace/src/service.ts']))
  expect(mgr.peekMailbox().map(e => e.type)).toEqual(expect.arrayContaining(['spawn', 'tool_start', 'tool_end', 'done']))
  expect(await mgr.spawn({ prompt: 'isolated task', isolation: 'worktree' })).toMatchObject({ status: 'failed', error: "isolation='worktree' requires a configured worktree port" })
  await mgr.close()
})

test('subagent manager coalesces thinking bursts and flushes the latest bounded preview at lifecycle boundaries', async () => {
  const mgr = new SubAgentManager({
    idFactory: () => 'thinking-task', thinkingFlushIntervalMs: 10,
    runner: async req => {
      for (let i = 0; i < 80; i += 1) req.report.thinking(`first-${i}|`)
      req.report.toolStart({ toolCallId: 'read-1', name: 'ReadFile', inputs: { file_path: 'src/a.ts' } })
      for (let i = 0; i < 80; i += 1) req.report.thinking(`second-${i}|`)
      req.report.toolEnd({ toolCallId: 'read-1', name: 'ReadFile', permitted: true, result: 'ok' })
      for (let i = 0; i < 80; i += 1) req.report.thinking(`final-${i}|`)
      return { content: 'finished' }
    },
  })
  const task = await mgr.spawn({ prompt: 'exercise thinking coalescing' })
  await mgr.wait(task.id, 1_000)
  const events = mgr.peekMailbox()
  const thinking = events.filter(e => e.type === 'thinking')
  const previews = thinking.map(e => String(e.data.preview ?? ''))
  expect(thinking).toHaveLength(3)
  expect(previews.every(p => p.length <= 400)).toBeTrue()
  expect(previews).toEqual([expect.stringContaining('first-79|'), expect.stringContaining('second-79|'), expect.stringContaining('final-79|')])
  expect(events.findIndex(e => e.type === 'thinking')).toBeLessThan(events.findIndex(e => e.type === 'tool_start'))
  expect(events.findLastIndex(e => e.type === 'thinking')).toBeLessThan(events.findIndex(e => e.type === 'done'))
  await mgr.close()
})

test('subagent manager limits free-running thinking to one event per cadence and clears cancellation timers', async () => {
  const secondBurst = deferred<void>()
  const running = deferred<void>()
  const ids = ['paced-task', 'cancelled-task']
  const mgr = new SubAgentManager({
    idFactory: () => ids.shift() ?? crypto.randomUUID(), thinkingFlushIntervalMs: 15,
    runner: async req => {
      if (req.task.id === 'cancelled-task') {
        req.report.thinking('cancelled preview'); running.resolve()
        await new Promise<void>((_r, rej) => req.cancelSignal.addEventListener('abort', () => rej(req.cancelSignal.reason), { once: true }))
      }
      for (let i = 0; i < 100; i += 1) req.report.thinking(`a${i}|`)
      await Bun.sleep(35)
      for (let i = 0; i < 100; i += 1) req.report.thinking(`b${i}|`)
      secondBurst.resolve()
      await Bun.sleep(35)
      return { content: 'paced' }
    },
  })
  const paced = await mgr.spawn({ prompt: 'pace live reasoning' })
  await secondBurst.promise
  await mgr.wait(paced.id, 1_000)
  const pacedEvents = mgr.peekMailbox().filter(e => e.taskId === paced.id && e.type === 'thinking')
  expect(pacedEvents).toHaveLength(2)
  expect(String(pacedEvents[0]?.data.preview)).toContain('a99|')
  expect(String(pacedEvents[1]?.data.preview)).toContain('b99|')

  const cancelled = await mgr.spawn({ prompt: 'cancel live reasoning' })
  await running.promise
  expect(mgr.cancel(cancelled.id)).toBeTrue()
  await Bun.sleep(35)
  const cancelEvents = mgr.peekMailbox().filter(e => e.taskId === cancelled.id)
  expect(cancelEvents.filter(e => e.type === 'thinking')).toHaveLength(1)
  expect(cancelEvents.findIndex(e => e.type === 'thinking')).toBeLessThan(cancelEvents.findIndex(e => e.type === 'cancelled'))
  await mgr.close()
})

test('subagent manager flushes pending thinking before failure events', async () => {
  const mgr = new SubAgentManager({ idFactory: () => 'failed-task', thinkingFlushIntervalMs: 1_000, runner: req => { req.report.thinking('last reasoning before failure'); throw new Error('runner failed') } })
  const task = await mgr.spawn({ prompt: 'fail after reasoning' })
  await mgr.wait(task.id, 1_000)
  const types = mgr.peekMailbox().filter(e => e.taskId === task.id).map(e => e.type)
  expect(task.status).toBe('failed')
  expect(types.indexOf('thinking')).toBeLessThan(types.indexOf('error'))
  expect(types.indexOf('error')).toBeLessThan(types.indexOf('done'))
  await mgr.close()
})

test('subagent manager reports an empty final response as a failed task', async () => {
  const mgr = new SubAgentManager({ idFactory: () => 'empty-response-task', runner: () => ({ content: '   \n\t' }) })
  const task = await mgr.spawn({ prompt: 'return a useful result' })
  await mgr.wait(task.id, 1_000)
  expect(task).toMatchObject({ status: 'failed', error: 'Subagent completed without a final response', result: 'Error: Subagent completed without a final response' })
  expect(mgr.peekMailbox().filter(e => e.taskId === task.id).map(e => e.type)).toEqual(expect.arrayContaining(['error', 'done']))
  await mgr.close()
})

test('subagent tool filtering prevents recursive delegation and parent-mode mutation', async () => {
  const calls: string[] = []
  const filtered = filterSubagentTools({
    isSubagent: true, toolSchemas: [{ name: 'ReadFile' }, { name: 'SetInteractionModeTool' }, { name: 'SpawnAgents' }, { name: 'WriteFile' }],
    config: { _toolsAllowed: ['ReadFile', 'SetInteractionModeTool', 'SpawnAgents'] },
    toolExecutor: n => { calls.push(n); return 'ok' },
  })
  expect(filtered.toolSchemas.map(s => s.name)).toEqual(['ReadFile'])
  expect(await filtered.execute?.('ReadFile', {})).toBe('ok')
  expect(await filtered.execute?.('SetInteractionModeTool', {})).toBe("Error: tool 'SetInteractionModeTool' is not allowed for this agent.")
  expect(await filtered.execute?.('SpawnAgents', {})).toBe("Error: tool 'SpawnAgents' is not allowed for this agent.")
  expect(calls).toEqual(['ReadFile'])
})

test('subagent manager enforces explicit and definition depth limits with explicit errors', async () => {
  const depths: number[] = []
  const mgr = new SubAgentManager({ maxDepth: 5, runner: req => { depths.push(req.depth); return { content: 'ok' } } })
  expect(await mgr.spawn({ prompt: 'too deep', depth: 5 })).toMatchObject({ status: 'failed', error: 'Max depth (5, from manager default) exceeded: cannot spawn at depth 5' })
  const shallow = await mgr.spawn({ prompt: 'shallow child', depth: 4 })
  await mgr.wait(shallow.id, 1_000)
  expect(shallow.status).toBe('completed')
  expect(depths).toEqual([5])
  expect(await mgr.spawn({ prompt: 'blocked child', depth: 1, agentDefinition: { ...def, maxDepth: 1 } }))
    .toMatchObject({ status: 'failed', error: "Max depth (1, from agent definition 'researcher') exceeded: cannot spawn at depth 1" })
  const allowed = await mgr.spawn({ prompt: 'allowed child', depth: 2, agentDefinition: def })
  await mgr.wait(allowed.id, 1_000)
  expect(allowed.status).toBe('completed')
  await mgr.close()
})

test('subagent manager defaults to unbounded depth and concurrency', async () => {
  const mgr = new SubAgentManager({ runner: () => ({ content: 'ok' }) })
  expect(mgr.maxDepth).toBe(Number.POSITIVE_INFINITY)
  expect(mgr.maxConcurrent).toBe(Number.POSITIVE_INFINITY)
  const deep = await mgr.spawn({ prompt: 'deep spawn', depth: 25 })
  await mgr.wait(deep.id, 1_000)
  expect(deep.status).toBe('completed')
  await mgr.close()
})

test('subagent manager enforces YAML max_depth loaded through the definition catalog', () => withTempDir(async root => {
  const proj = join(root, '.xerxes', 'agents'); await mkdir(proj, { recursive: true })
  await writeFile(join(proj, 'nested.yaml'), 'version: 1\nagent:\n  name: nested\n  system_prompt: nested worker\n  max_depth: 2\n', 'utf8')
  const nested = loadAgentDefinitions({ builtinDefinitions: new Map(), cwd: root, userDirectory: join(root, 'user'), projectDirectory: proj }).get('nested')!
  expect(nested.maxDepth).toBe(2)
  const mgr = new SubAgentManager({ runner: () => ({ content: 'ok' }) })
  expect(await mgr.spawn({ prompt: 'too deep', depth: 2, agentDefinition: nested }))
    .toMatchObject({ status: 'failed', error: "Max depth (2, from agent definition 'nested') exceeded: cannot spawn at depth 2" })
  const allowed = await mgr.spawn({ prompt: 'shallow', depth: 1, agentDefinition: nested })
  await mgr.wait(allowed.id, 1_000)
  expect(allowed.status).toBe('completed')
  await mgr.close()
}))

test('subagent manager contains event sink failures so healthy turns still complete', async () => {
  const errors: unknown[][] = []
  const spy = spyOn(console, 'error').mockImplementation((...args: unknown[]) => { errors.push(args) })
  try {
    const mgr = new SubAgentManager({
      runner: async req => { req.report.toolStart({ toolCallId: 't1', name: 'ReadFile', inputs: {} }); req.report.toolEnd({ toolCallId: 't1', name: 'ReadFile', permitted: true, result: 'ok' }); return { content: 'survived' } },
      onEvent: () => { throw new Error('sink exploded') },
    })
    const task = await mgr.spawn({ prompt: 'resilient turn' })
    await mgr.wait(task.id, 1_000)
    expect(task).toMatchObject({ status: 'completed', result: 'survived' })
    expect(errors.length).toBeGreaterThan(0)
    expect(String(errors[0]?.[0])).toContain('sink exploded')
    await mgr.close()
  } finally { spy.mockRestore() }
})

test('subagent manager drainMailbox drops only events at or below the drained cursor', async () => {
  const mgr = new SubAgentManager({ runner: () => ({ content: 'ok' }) })
  const task = await mgr.spawn({ prompt: 'mailbox' })
  await mgr.wait(task.id, 1_000)
  const all = mgr.peekMailbox()
  expect(all.length).toBeGreaterThan(0)
  const first = mgr.drainMailbox(0)
  expect(first.map(e => e.sequence)).toEqual(all.map(e => e.sequence))
  expect(mgr.peekMailbox(0)).toHaveLength(all.length)
  expect(mgr.drainMailbox(0).map(e => e.sequence)).toEqual(first.map(e => e.sequence))
  expect(mgr.drainMailbox(mgr.latestSequence())).toEqual([])
  expect(mgr.peekMailbox(0)).toHaveLength(0)
  await mgr.close()
})
