// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { realpath, stat } from 'node:fs/promises'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { SpawnBudgetExhaustedError } from '../src/agents/subagentManager.js'
import { SUBAGENT_SNAPSHOT_METADATA_KEY, persistedSubagentDeliveryValues, persistedSubagentSnapshotValues } from '../src/agents/subagentPersistence.js'
import { JobStore } from '../src/cron/jobs.js'
import { NativeSubagentTurnCoordinator } from '../src/daemon/subagentCoordinator.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { MAX_SKILL_INDEX_ENTRIES, SkillRegistry, parseSkillMarkdown } from '../src/extensions/skills.js'
import { MCPClient } from '../src/mcp/client.js'
import { SpawnedAgentManager, type SpawnedAgentManagerPort, type SpawnedAgentSnapshot } from '../src/operators/subagents.js'
import { UserPromptManager } from '../src/operators/userPrompt.js'
import {
  CLAUDE_AGENT_TOOL_DEFINITIONS,
  CLAUDE_MCP_TOOL_DEFINITIONS,
  CLAUDE_WORKFLOW_TOOL_DEFINITIONS,
  ClaudeAgentTools,
  MCPClientRegistry,
  NativeWorktreeManager,
  RemoteTriggerRegistry,
  WorkflowState,
  claudeCompatibilityGaps,
  editNotebookCell,
  registerClaudeAgentTools,
  registerClaudeMcpTools,
  registerClaudeRemoteTools,
  registerClaudeSearchTools,
  registerClaudeSkillTool,
  registerClaudeWorkflowTools,
  type WorktreeManager,
} from '../src/tools/claudeTools/index.js'
import { WorkspacePathResolver } from '../src/tools/pathSafety.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { toolCall } from './support/mockProvider.js'
import { waitUntil, withTempDir, withTempGitRepo } from './support/tempWorkspace.js'

const ctx0 = { metadata: {} }
const execJson = async (reg: ToolRegistry, name: string, args: JsonObject): Promise<unknown> =>
  JSON.parse(await reg.execute(toolCall(name, args), { metadata: {} })) as unknown
const snap = (id: string, status: SpawnedAgentSnapshot['status'] = 'running', sourceAgentId?: string): SpawnedAgentSnapshot => ({
  agentId: 'coder', closed: status === 'closed', createdAt: '2026-01-01T00:00:00.000Z', id, lastInput: `task:${id}`,
  name: id, title: `Task ${id}`, promptProfile: 'coder', queueSize: 0,
  ...(sourceAgentId === undefined ? {} : { sourceAgentId }), status, updatedAt: '2026-01-01T00:00:00.000Z',
})
const stubMgr = (ov: Partial<SpawnedAgentManagerPort> = {}): SpawnedAgentManagerPort => ({
  close: id => ({ ...snap(id, 'closed'), previousStatus: 'running' }),
  listHandles: () => [], resume: id => snap(id), sendInput: async id => snap(id ?? 'missing'),
  spawn: async () => snap('unused'), wait: async () => ({ completed: [], pending: [] }), ...ov,
})
const listMgr = (snaps: SpawnedAgentSnapshot[], ov: Partial<SpawnedAgentManagerPort> = {}): SpawnedAgentManagerPort => {
  const byId = (id?: string) => snaps.find(s => s.id === id)!
  return stubMgr({ close: id => ({ ...byId(id), closed: true, previousStatus: byId(id).status, status: 'closed' }), listHandles: () => snaps, resume: id => byId(id), sendInput: async id => byId(id), spawn: async () => snaps[0]!, ...ov })
}
const batch = (prefix: string, n: number, named = true) =>
  Array.from({ length: n }, (_, i) => ({ ...(named ? { name: `${prefix}-${i}` } : {}), prompt: `${prefix} task ${i}`, title: `${prefix} ${i}` }))
const bgTracker = (owner: string) => {
  const tracked = new Set<string>()
  const consumed: Array<{ id: string; status: string }> = []
  return {
    tracked, consumed,
    backgroundAgents: {
      consume: (obs: readonly SpawnedAgentSnapshot[]) => { for (const x of obs) { consumed.push({ id: x.id, status: x.status }); tracked.delete(x.id) } },
      track: (obs: readonly SpawnedAgentSnapshot[]) => { for (const x of obs) tracked.add(x.id) },
      trackedIds: (src?: string) => src === owner ? [...tracked] : [],
    },
  }
}

test('Claude compatibility schemas use provider-portable scalar type keywords', () => {
  const visit = (v: unknown): void => {
    if (Array.isArray(v)) { for (const x of v) visit(x); return }
    if (v === null || typeof v !== 'object') return
    for (const [k, child] of Object.entries(v)) { if (k === 'type') expect(typeof child).toBe('string'); visit(child) }
  }
  for (const d of [...CLAUDE_AGENT_TOOL_DEFINITIONS, ...CLAUDE_MCP_TOOL_DEFINITIONS, ...CLAUDE_WORKFLOW_TOOL_DEFINITIONS]) visit(d)
})

test('SkillTool searches beyond the prompt index, bounds listings, and preserves exact activation', async () => {
  const skills = new SkillRegistry()
  const target = MAX_SKILL_INDEX_ENTRIES + 1
  for (let i = 0; i <= target; i += 1) {
    const hit = i === target
    skills.register(parseSkillMarkdown(
      `---\nname: skill-${i}\ndescription: ${hit ? 'Rare needle workflow' : `Routine workflow ${i}`}\ntags: [${hit ? 'rare' : 'common'}]\n---\n${hit ? 'Run the hidden needle instructions.' : `Run workflow ${i}.`}`,
      `/virtual/skill-${i}/SKILL.md`,
    ))
  }
  const reg = new ToolRegistry()
  const def = registerClaudeSkillTool(reg, skills)
  expect(def.function.description).toContain('Activate an installed skill by exact skill_name')
  expect(def.function.parameters?.required).toBeUndefined()
  const listing = await reg.execute(toolCall('SkillTool', {}), ctx0)
  expect(listing.match(/^  - /gmu)).toHaveLength(20)
  expect(listing).toContain('more matching skills omitted')
  const search = await reg.execute(toolCall('SkillTool', { query: 'needle', tags: ['rare'] }), ctx0)
  expect(search).toContain(`skill-${target}: Rare needle workflow`)
  expect(search).not.toContain('Run the hidden needle instructions.')
  const miss = await reg.execute(toolCall('SkillTool', { skill_name: 'needle' }), ctx0)
  expect(miss).toContain('No installed skill has that exact name.')
  expect(miss).toContain(`skill-${target}: Rare needle workflow`)
  const activated = await reg.execute(toolCall('SkillTool', { skill_name: `skill-${target}`, args: 'Apply it now.' }), ctx0)
  for (const s of [`[Skill skill-${target} activated]`, 'Run the hidden needle instructions.', '## User request', 'Apply it now.']) expect(activated).toContain(s)
})

test('SkillTool preserves the registry shell-preprocessing trust decision', async () => {
  const skills = new SkillRegistry()
  skills.register({ ...parseSkillMarkdown('---\nname: project-workflow\n---\nReview !`echo fixture`.', '/virtual/SKILL.md'), allowCommandExecution: false })
  const reg = new ToolRegistry()
  registerClaudeSkillTool(reg, skills)
  await expect(reg.execute(toolCall('SkillTool', { skill_name: 'project-workflow' }), ctx0)).rejects.toThrow('/skills trust')
})

test('SkillTool runs !`cmd` injections in the session project, not the host process directory', async () => {
  await withTempDir(async rawProject => withTempDir(async rawFallback => {
    const [project, fallback] = await Promise.all([realpath(rawProject), realpath(rawFallback)])
    const skills = new SkillRegistry()
    skills.register(parseSkillMarkdown('---\nname: where\ndescription: Where am I\n---\nCwd: !`pwd`', '/virtual/where/SKILL.md'))
    const reg = new ToolRegistry()
    registerClaudeSkillTool(reg, skills, 'default', () => fallback)
    expect(await reg.execute(toolCall('SkillTool', { skill_name: 'where' }), { metadata: { project_root: project } })).toContain(`Cwd: ${project}`)
    expect(await reg.execute(toolCall('SkillTool', { skill_name: 'where' }), ctx0)).toContain(`Cwd: ${fallback}`)
  }, 'skill-tool-fallback-'), 'skill-tool-cwd-')
})

test('Claude agent tools map task lifecycle, outputs, and mailbox events to SpawnedAgentManager', async () => {
  const manager = new SpawnedAgentManager({ idFactory: () => 'generated-agent', runner: async r => ({ content: `${r.agent.id}:${r.input.toUpperCase()}` }) })
  const reg = new ToolRegistry()
  registerClaudeAgentTools(reg, { manager })
  expect(await execJson(reg, 'AgentTool', { prompt: 'inspect code', title: 'Inspect code', name: 'inspector', subagent_type: 'reviewer', wait: true, timeout: 1 }))
    .toMatchObject({ id: 'inspector', status: 'completed', last_output: 'inspector:INSPECT CODE', title: 'Inspect code' })
  expect(await reg.execute(toolCall('TaskOutputTool', { task_id: 'inspector' }), ctx0)).toBe('inspector:INSPECT CODE')
  const msgs = await execJson(reg, 'CheckAgentMessages', { peek: true }) as { latest_seq: number; events: Array<{ event: string; title: string }> }
  expect(msgs.latest_seq).toBeGreaterThan(0)
  expect(msgs.events.map(e => e.event)).toContain('agent_spawned')
  expect(msgs.events.map(e => e.event)).toContain('agent_output')
  expect(msgs.events.every(e => e.title.length > 0)).toBeTrue()
  const res = await execJson(reg, 'SpawnAgents', {
    agents: [{ name: 'one', prompt: 'first', title: 'First task' }, { name: 'two', prompt: 'second', subagent_type: 'coder', title: 'Second task' }],
    wait: true, timeout: 1,
  }) as Array<{ status: string; last_output: string }>
  expect(res).toHaveLength(2)
  expect(res.every(e => e.status === 'completed')).toBeTrue()
  expect(res.map(e => e.last_output)).toEqual(['one:FIRST', 'two:SECOND'])
})

test('Claude agent management tools cannot inspect or mutate another session handles', async () => {
  const snaps = [snap('session-a-task', 'completed', 'session-a'), { ...snap('session-b-task', 'running', 'session-b'), historySessionId: '0123456789abcdef0123456789abcdef' }]
  const tools = new ClaudeAgentTools({ manager: listMgr(snaps) })
  const sA = { agentId: 'session-b', metadata: {}, sessionId: 'session-a' }
  const sB = { agentId: 'session-b', metadata: {} }
  expect((await tools.execute('TaskListTool', {}, sA) as Array<{ id: string }>).map(s => s.id)).toEqual(['session-a-task'])
  const listedB = await tools.execute('TaskListTool', {}, sB) as Array<{ history_session_id?: string; id: string }>
  expect(listedB.map(s => s.id)).toEqual(['session-b-task'])
  expect(listedB[0]?.history_session_id).toBe('0123456789abcdef0123456789abcdef')
  expect(await tools.execute('TaskGetTool', { task_id: 'session-b-task' }, sB)).toMatchObject({ history_session_id: '0123456789abcdef0123456789abcdef' })
  for (const [name, inputs] of [
    ['SendMessageTool', { target: 'session-b-task', message: 'leak' }], ['TaskGetTool', { task_id: 'session-b-task' }],
    ['TaskOutputTool', { task_id: 'session-b-task' }], ['TaskStopTool', { task_id: 'session-b-task' }],
    ['TaskUpdateTool', { task_id: 'session-b-task', message: 'leak' }], ['AwaitAgents', { agent_ids: ['session-b-task'], timeout_seconds: 0 }],
    ['PeekAgent', { target: 'session-b-task' }], ['ResetAgent', { target: 'session-b-task', new_prompt: 'leak' }],
  ] as Array<[string, JsonObject]>) {
    await expect(tools.execute(name, inputs, sA)).rejects.toThrow('managed subagent not found')
  }
  expect((await tools.execute('AwaitAgents', { timeout_seconds: 0, wake_on: 'none' }, sA) as { agents: unknown[] }).agents).toEqual([])
})

test('Claude agent message drains are filtered and cursor-isolated by session owner', async () => {
  const tools = new ClaudeAgentTools({ manager: stubMgr({ listHandles: () => [snap('session-a-task', 'running', 'session-a'), snap('session-b-task', 'running', 'session-b')] }) })
  const sA = { metadata: {}, sessionId: 'session-a' }
  const sB = { metadata: {}, sessionId: 'session-b' }
  const firstA = await tools.execute('CheckAgentMessages', {}, sA) as { events: unknown[]; latest_seq: number }
  const firstB = await tools.execute('CheckAgentMessages', {}, sB) as { events: unknown[]; latest_seq: number }
  expect(firstA.events).toMatchObject([{ agentId: 'session-a-task', sourceAgentId: 'session-a' }])
  expect(firstB.events).toMatchObject([{ agentId: 'session-b-task', sourceAgentId: 'session-b' }])
  expect(firstA.latest_seq).toBeGreaterThan(0)
  expect(firstB.latest_seq).toBeGreaterThan(firstA.latest_seq)
  expect(await tools.execute('CheckAgentMessages', {}, sA)).toMatchObject({ events: [] })
  expect(await tools.execute('CheckAgentMessages', {}, sB)).toMatchObject({ events: [] })
})

test('agent creation schemas accept description for single delegation and require titles for batches', async () => {
  const byName = new Map(CLAUDE_AGENT_TOOL_DEFINITIONS.map(t => [t.function.name, t]))
  const p = (n: string) => byName.get(n)?.function.parameters.properties as Record<string, Record<string, unknown>>
  const aP = p('AgentTool'); const sP = p('SpawnAgents'); const wP = p('AwaitAgents')
  expect(byName.get('AgentTool')?.function.parameters.required).toEqual(['prompt'])
  expect(aP.description?.type).toBe('string')
  expect(aP.resume?.type).toBe('string')
  expect(byName.get('TaskCreateTool')?.function.parameters.required).toContain('title')
  expect(aP.title?.maxLength).toBeUndefined()
  expect(String(aP.title?.description)).toContain('shortened')
  expect(sP.agents?.type).toBe('array')
  expect(sP.agents?.minItems).toBe(1)
  expect(sP.agents?.maxItems).toBe(32)
  expect(aP.run_in_background?.default).toBe(false)
  expect(aP.wait?.default).toBe(true)
  expect(sP.wait?.default).toBe(true)
  expect(wP.agent_ids?.type).toBe('array')
  expect(wP.agent_ids?.items).toEqual({ type: 'string' })
  expect(wP.wake_on?.default).toBe('all')

  const reg = new ToolRegistry()
  const manager = new SpawnedAgentManager({ runner: async () => ({ content: 'done' }) })
  registerClaudeAgentTools(reg, { manager })
  const described = await execJson(reg, 'AgentTool', { prompt: 'review', description: 'Review code' }) as { id: string; title: string }
  expect(described.title).toBe('Review code')
  manager.close(described.id)
  await expect(reg.execute(toolCall('SpawnAgents', { agents: [{ prompt: 'missing batch title' }] }), ctx0)).rejects.toThrow('title')
  expect(await execJson(reg, 'SpawnAgents', { agents: batch('Task', 9, false), wait: false })).toMatchObject({ accepted_count: 9, omitted_count: 1, shown_count: 8 })
  expect(manager.listHandles().filter(h => !h.closed)).toHaveLength(9)
  await expect(reg.execute(toolCall('SpawnAgents', { agents: batch('Oversized', 33, false), wait: false }), ctx0)).rejects.toThrow('at most 32')
  expect(manager.listHandles().filter(h => !h.closed)).toHaveLength(9)
})

test('SpawnAgents runs registrations through a bounded concurrency pool while preserving batch order', async () => {
  const snaps: SpawnedAgentSnapshot[] = []
  let active = 0; let peak = 0
  const manager = stubMgr({
    listHandles: () => snaps, wait: async () => ({ completed: [], pending: snaps }),
    spawn: async o => { peak = Math.max(peak, ++active); await Bun.sleep(2); const s = snap(o?.nickname ?? `agent-${snaps.length}`); snaps.push(s); active -= 1; return s },
  })
  const agents = batch('bounded', 24)
  const res = await new ClaudeAgentTools({ manager }).execute('SpawnAgents', { agents, wait: false }, ctx0) as { agents: Array<{ name: string }>; omitted_count: number }
  expect(peak).toBe(8)
  expect(res.agents.map(s => s.name)).toEqual(agents.slice(0, 8).map(a => a.name!))
  expect(res.omitted_count).toBe(16)
})

test('SpawnAgents honors a configured spawn concurrency override', async () => {
  const snaps: SpawnedAgentSnapshot[] = []
  let active = 0; let peak = 0
  const manager = stubMgr({
    listHandles: () => snaps, wait: async () => ({ completed: [], pending: snaps }),
    spawn: async o => { peak = Math.max(peak, ++active); await Bun.sleep(2); const s = snap(o?.nickname ?? `agent-${snaps.length}`); snaps.push(s); active -= 1; return s },
  })
  await new ClaudeAgentTools({ manager, spawnConcurrency: 2 }).execute('SpawnAgents', { agents: batch('pool', 6), wait: false }, ctx0)
  expect(peak).toBe(2)
  expect(snaps).toHaveLength(6)
  expect(() => new ClaudeAgentTools({ manager, spawnConcurrency: 0 })).toThrow('positive integer')
})

test('SpawnAgents accepts exactly 32 registrations at the documented batch boundary', async () => {
  let registered = 0
  const snaps: SpawnedAgentSnapshot[] = []
  const tools = new ClaudeAgentTools({
    manager: stubMgr({ listHandles: () => snaps, spawn: async o => { registered += 1; const s = snap(o?.nickname ?? `boundary-${registered}`); snaps.push(s); return s } }),
  })
  const metadata: Record<string, unknown> = {}
  const res = await tools.execute('SpawnAgents', { agents: batch('boundary', 32), wait: false }, { metadata })
  expect(registered).toBe(32)
  expect(res).toMatchObject({ accepted_count: 32, agent_count: 32, shown_count: 8, omitted_count: 24 })
  expect(JSON.stringify(res).length).toBeLessThan(5_000)
  expect(persistedSubagentSnapshotValues(metadata)).toHaveLength(32)
  await expect(tools.execute('SpawnAgents', { agents: batch('over', 33), wait: false }, ctx0)).rejects.toThrow('at most 32')
  expect(registered).toBe(32)
})

test('TaskListTool pages compact rows and large AwaitAgents results stay bounded', async () => {
  const snaps = Array.from({ length: 120 }, (_, i) => ({ ...snap(`paged-${i}`, 'completed', 'paged-session'), lastOutput: `full output ${i} ${'x'.repeat(2_000)}` }))
  const tools = new ClaudeAgentTools({ manager: listMgr(snaps, { wait: async ts => ({ completed: ts.map(t => snaps.find(s => s.id === t)!), pending: [] }) }) })
  const ctx = { metadata: {}, sessionId: 'paged-session' }
  const first = await tools.execute('TaskListTool', {}, ctx) as Array<Record<string, unknown>>
  const third = await tools.execute('TaskListTool', { offset: 100, limit: 50 }, ctx) as Array<Record<string, unknown>>
  const awaited = await tools.execute('AwaitAgents', { agent_ids: snaps.map(s => s.id), timeout_seconds: 0, wake_on: 'all' }, ctx) as Record<string, unknown>
  expect(first).toHaveLength(50)
  expect(first[0]).toMatchObject({ id: 'paged-0', has_output: true, status: 'completed' })
  expect(first[0]).not.toHaveProperty('last_output')
  expect(third).toHaveLength(20)
  expect(third[0]).toMatchObject({ id: 'paged-100' })
  expect(awaited).toMatchObject({ agent_count: 120, shown_count: 8, omitted_count: 112 })
  expect(JSON.stringify(awaited).length).toBeLessThan(5_000)
})

test('AwaitAgents defaults to the complete tracked cohort rather than the first finisher', async () => {
  const snaps = [snap('first', 'completed', 'await-default-session'), snap('second', 'running', 'await-default-session')]
  const tools = new ClaudeAgentTools({ manager: listMgr(snaps) })
  expect(await tools.execute('AwaitAgents', { agent_ids: snaps.map(s => s.id), timeout_seconds: 0 }, { metadata: {}, sessionId: 'await-default-session' }))
    .toMatchObject({ wake_on: 'all', wake_reason: 'timeout' })
})

test('SpawnAgents abort stops claiming new registrations and closes in-flight successes', async () => {
  const ac = new AbortController(); const rel = Promise.withResolvers<void>()
  const snaps: SpawnedAgentSnapshot[] = []; const started: string[] = []; const closed: string[] = []
  const tools = new ClaudeAgentTools({
    manager: stubMgr({
      close: id => { closed.push(id); return { ...snap(id, 'closed'), previousStatus: 'running' } },
      listHandles: () => snaps,
      spawn: async o => { const n = o?.nickname ?? `abort-${started.length}`; started.push(n); await rel.promise; const s = snap(n); snaps.push(s); return s },
    }),
  })
  const pending = tools.execute('SpawnAgents', { agents: batch('abort', 16), wait: false }, ctx0, ac.signal)
  await waitUntil(() => started.length === 8, 1000, 1)
  ac.abort(new Error('stop registration')); rel.resolve()
  await expect(pending).rejects.toThrow('stop registration')
  expect(started).toHaveLength(8)
  expect(closed.sort()).toEqual([...started].sort())
})

test('SpawnAgents first failure stops claiming new registrations and closes partial successes', async () => {
  const fail = Promise.withResolvers<void>(); const rel = Promise.withResolvers<void>()
  const snaps: SpawnedAgentSnapshot[] = []; const started: string[] = []; const closed: string[] = []; const consumed: SpawnedAgentSnapshot[] = []
  const tools = new ClaudeAgentTools({
    backgroundAgents: { consume: s => consumed.push(...s), track: () => undefined },
    manager: stubMgr({
      close: id => { closed.push(id); return { ...snap(id, 'closed'), previousStatus: 'running' } },
      listHandles: () => snaps,
      spawn: async o => {
        const n = o?.nickname ?? `failure-${started.length}`; started.push(n)
        if (n === 'failure-0') { await fail.promise; throw new Error('registration failed') }
        await rel.promise; const s = snap(n); snaps.push(s); return s
      },
    }),
  })
  const pending = tools.execute('SpawnAgents', { agents: batch('failure', 16), wait: false }, ctx0)
  await waitUntil(() => started.length === 8, 1000, 1)
  fail.resolve(); await Bun.sleep(0); rel.resolve()
  await expect(pending).rejects.toThrow('registration failed')
  expect(started).toHaveLength(8)
  expect(closed.sort()).toEqual(started.filter(n => n !== 'failure-0').sort())
  expect(consumed.map(s => s.id).sort()).toEqual(closed.sort())
  expect(consumed.every(s => s.status === 'closed')).toBeTrue()
})

test('stale subagent targets receive non-retry guidance after runtime attachment is lost', async () => {
  const tools = new ClaudeAgentTools({ manager: stubMgr() })
  const ctx = { metadata: {}, sessionId: 'resumed-session' }
  await expect(tools.execute('TaskGetTool', { task_id: 'eyvan_persistence_hunter' }, ctx))
    .rejects.toThrow('Validation error for task_id: managed subagent not found; TaskListTool returned no tasks attached to the current runtime')
  await expect(tools.execute('AwaitAgents', { agent_ids: ['eyvan_persistence_hunter', 'eyvan_core_hunter'], timeout_seconds: 60, wake_on: 'all' }, ctx))
    .rejects.toThrow('Validation error for agent_ids: managed subagent not found; TaskListTool returned no tasks attached to the current runtime. Do not retry stale names or ids')
})

test('foreground agent waits stop promptly when the parent turn is cancelled, and the agent keeps running', async () => {
  const waitStarted = Promise.withResolvers<void>(); const s = snap('interruptible'); const closed: string[] = []
  const tools = new ClaudeAgentTools({
    manager: stubMgr({
      close: id => { closed.push(id); return { ...s, closed: true, previousStatus: s.status, status: 'closed' } },
      listHandles: () => [closed.length ? snap('interruptible', 'closed') : s],
      resume: () => s, sendInput: async () => s, spawn: async () => s,
      wait: async () => { waitStarted.resolve(); return await new Promise(() => undefined) },
    }),
  })
  const ac = new AbortController()
  const pending = tools.execute('AgentTool', { prompt: 'wait forever', title: 'Wait for cancellation', timeout: 60, wait: true }, ctx0, ac.signal)
  await waitStarted.promise
  const t0 = performance.now(); ac.abort(new Error('parent turn cancelled'))
  await expect(pending).rejects.toThrow('parent turn cancelled')
  expect(performance.now() - t0).toBeLessThan(100)
  expect(closed).toEqual([])
})

test('foreground SpawnAgents cancellation stops the wait but closes none of its children', async () => {
  const waitStarted = Promise.withResolvers<void>(); const snaps = [snap('preexisting')]; const closed: string[] = []
  const tools = new ClaudeAgentTools({
    manager: stubMgr({
      close: id => { closed.push(id); return { ...snap(id, 'closed'), previousStatus: 'running' } },
      listHandles: () => snaps.map(s => closed.includes(s.id) ? snap(s.id, 'closed') : s),
      spawn: async o => { const s = snap(o?.nickname ?? `agent-${snaps.length}`); snaps.push(s); return s },
      wait: async () => { waitStarted.resolve(); return await new Promise(() => undefined) },
    }),
  })
  const ac = new AbortController()
  const pending = tools.execute('SpawnAgents', { agents: [{ name: 'batch-a', prompt: 'first', title: 'Batch task A' }, { name: 'batch-b', prompt: 'second', title: 'Batch task B' }], wait: true }, ctx0, ac.signal)
  await waitStarted.promise; ac.abort(new Error('parent turn cancelled'))
  await expect(pending).rejects.toThrow('parent turn cancelled')
  expect(closed).toEqual([])
})

test('already-aborted delegation registers no single agents or swarm agents', async () => {
  const snaps: SpawnedAgentSnapshot[] = []; const closed: string[] = []; const tracked: string[][] = []; let waits = 0
  const tools = new ClaudeAgentTools({
    backgroundAgents: { consume: () => undefined, track: obs => tracked.push(obs.map(s => s.id)) },
    manager: stubMgr({
      close: id => { closed.push(id); return { ...snap(id, 'closed'), previousStatus: 'running' } },
      listHandles: () => snaps,
      spawn: async o => { const s = snap(o?.nickname ?? `background-${snaps.length + 1}`); snaps.push(s); return s },
      wait: async () => { waits += 1; return { completed: [], pending: snaps } },
    }),
  })
  const ac = new AbortController(); ac.abort(new Error('parent already cancelled'))
  await expect(tools.execute('AgentTool', { name: 'detached-one', prompt: 'continue independently', title: 'Continue independently', run_in_background: true }, ctx0, ac.signal)).rejects.toThrow('parent already cancelled')
  await expect(tools.execute('SpawnAgents', { agents: [{ name: 'detached-two', prompt: 'also continue', title: 'Also continue' }], wait: false }, ctx0, ac.signal)).rejects.toThrow('parent already cancelled')
  expect(waits).toBe(0); expect(closed).toEqual([]); expect(snaps).toEqual([]); expect(tracked).toEqual([])
})

test('AwaitAgents observes the exact tracked cohort even when every child already finished', async () => {
  const owner = 'live-session'; let cur = snap('fast-child', 'running', owner); const bg = bgTracker(owner)
  const tools = new ClaudeAgentTools({
    backgroundAgents: bg.backgroundAgents,
    manager: stubMgr({
      close: id => ({ ...cur, id, closed: true, previousStatus: cur.status, status: 'closed' }),
      listHandles: () => [cur], resume: () => cur, sendInput: async () => cur,
      spawn: async o => { cur = snap(o?.nickname ?? 'fast-child', 'running', o?.sourceAgentId); return cur },
      wait: async () => ({ completed: [], pending: [cur] }),
    }),
  })
  const ctx = { metadata: {}, sessionId: owner }
  await tools.execute('SpawnAgents', { agents: [{ name: 'fast-child', prompt: 'finish quickly', title: 'Fast child' }], wait: false }, ctx)
  cur = { ...cur, lastOutput: 'finished before wait', status: 'completed' }
  const t0 = performance.now()
  const res = await tools.execute('AwaitAgents', { timeout_seconds: 5, wake_on: 'all' }, ctx)
  expect(performance.now() - t0).toBeLessThan(100)
  expect(res).toMatchObject({ wake_reason: 'agents_done', agents: [{ id: 'fast-child', status: 'completed' }] })
  expect(bg.consumed).toContainEqual({ id: 'fast-child', status: 'completed' })
  expect(bg.tracked.size).toBe(0)
})

test('ResetAgent replaces the tracked handle instead of retaining the closed task', async () => {
  const owner = 'reset-session'; let cur = snap('old-task', 'running', owner); const bg = bgTracker(owner)
  const tools = new ClaudeAgentTools({
    backgroundAgents: bg.backgroundAgents,
    manager: stubMgr({
      close: id => ({ ...cur, id, closed: true, previousStatus: cur.status, status: 'closed' }),
      listHandles: () => [cur], resume: () => ({ ...cur, status: 'idle' }),
      sendInput: async () => { cur = snap('new-task', 'running', owner); return cur },
      spawn: async () => cur, wait: async () => ({ completed: [], pending: [cur] }),
    }),
  })
  const ctx = { metadata: {}, sessionId: owner }
  await tools.execute('TaskCreateTool', { name: 'old-task', prompt: 'original task', title: 'Original task' }, ctx)
  await tools.execute('ResetAgent', { target: 'old-task', new_prompt: 'replacement task' }, ctx)
  expect(bg.consumed).toContainEqual({ id: 'old-task', status: 'closed' })
  expect([...bg.tracked]).toEqual(['new-task'])
})

test('SpawnAgents preserves request order across completed and pending partitions', async () => {
  const snaps: SpawnedAgentSnapshot[] = []; const tracked: string[][] = []
  const tools = new ClaudeAgentTools({
    backgroundAgents: { consume: () => undefined, track: obs => tracked.push(obs.map(s => s.id)) },
    manager: stubMgr({
      listHandles: () => snaps,
      spawn: async o => { const s = snap(o?.nickname ?? `agent-${snaps.length + 1}`); snaps.push(s); return s },
      wait: async () => ({ completed: [{ ...snaps[1]!, status: 'completed' }], pending: [snaps[0]!] }),
    }),
  })
  const res = await tools.execute('SpawnAgents', { agents: [{ name: 'first', prompt: 'slow task', title: 'Slow task' }, { name: 'second', prompt: 'fast task', title: 'Fast task' }], timeout: 1, wait: true }, ctx0) as Array<{ name: string }>
  expect(res.map(e => e.name)).toEqual(['first', 'second'])
  expect(tracked).toEqual([['first']])
})

test('SpawnAgents closes partial work when one parallel spawn fails', async () => {
  const manager = new SpawnedAgentManager({ runner: async (_r, sig) => await new Promise(res => { sig.addEventListener('abort', () => res({ content: 'cancelled' }), { once: true }) }) })
  const reg = new ToolRegistry(); registerClaudeAgentTools(reg, { manager })
  await expect(reg.execute(toolCall('SpawnAgents', { agents: [{ name: 'duplicate', prompt: 'first task', title: 'First duplicate' }, { name: 'duplicate', prompt: 'second task', title: 'Second duplicate' }], wait: false }), ctx0)).rejects.toThrow('already identifies a spawned agent')
  expect(manager.listHandles()).toMatchObject([{ closed: true, name: 'duplicate', status: 'closed' }])
})

test('subagent outputs crossing the parent boundary are truncated with an explicit marker', async () => {
  const huge = 'y'.repeat(20_000)
  const tools = new ClaudeAgentTools({ manager: listMgr([{ ...snap('loud-task', 'completed', 'loud-session'), error: `E${huge}`, lastOutput: huge }]) })
  const ctx = { metadata: {}, sessionId: 'loud-session' }
  const out = await tools.execute('TaskOutputTool', { task_id: 'loud-task' }, ctx) as string
  expect(out.length).toBeLessThan(9_000)
  expect(out).toContain('[truncated 12000 chars]')
  expect(out).toContain('offset=8000')
  const mid = await tools.execute('TaskOutputTool', { task_id: 'loud-task', offset: 8000 }, ctx) as string
  expect(mid).toContain('offset=16000')
  const tail = await tools.execute('TaskOutputTool', { task_id: 'loud-task', offset: 16000 }, ctx) as string
  expect(tail).toBe(huge.slice(16000))
  expect(out.slice(0, 8000) + mid.slice(0, 8000) + tail).toBe(huge)
  for (const bad of [{ offset: -1 }, { limit: 0 }, { limit: 8001 }]) await expect(tools.execute('TaskOutputTool', { task_id: 'loud-task', ...bad }, ctx)).rejects.toThrow()

  const wire = await tools.execute('TaskGetTool', { task_id: 'loud-task' }, ctx) as { error: string; last_output: string }
  expect(wire.last_output).toContain('[truncated 12000 chars]')
  expect(wire.last_output.length).toBeLessThan(9_000)
  expect(wire.error).toContain('[truncated')
  expect(wire.error.length).toBeLessThan(9_000)

  const ev = (await tools.execute('CheckAgentMessages', { peek: true }, ctx) as { events: Array<{ event: string; output?: string }> }).events.find(e => e.event === 'agent_output')
  expect(ev?.output).toContain('[truncated 12000 chars]')
  expect(ev?.output?.length).toBeLessThan(9_000)
})

test('Claude workflow tools preserve session todos/modes, bridge questions, and run injected plans', async () => {
  const prompts = new UserPromptManager({ idFactory: () => 'question' })
  const manager = new SpawnedAgentManager({ runner: async r => ({ content: `finished:${r.input.match(/Step (\w+)/)?.[1] ?? 'unknown'}` }) })
  const worktrees: WorktreeManager = { create: async b => ({ base: '/repo', branch: b ?? 'generated', path: '/tmp/worktree' }), remove: async () => {} }
  const state = new WorkflowState(); const reg = new ToolRegistry()
  registerClaudeWorkflowTools(reg, {
    state, userPromptManager: prompts, subagentManager: manager, worktreeManager: worktrees,
    planGenerator: { generate: async () => [{ id: 'one', agent: 'researcher', description: 'Collect evidence', depends: [] }, { id: 'two', agent: 'coder', description: 'Implement using evidence', depends: ['one'] }] },
  })
  expect(await reg.execute(toolCall('TodoWriteTool', { todos: [{ content: 'Port tools', status: 'in_progress' }, { content: 'Verify', status: 'pending' }] }), ctx0)).toContain('Progress: 0/2')
  expect((await execJson(reg, 'SetInteractionModeTool', { mode: 'planner', reason: 'need design' }) as { mode: string }).mode).toBe('plan')
  expect(state.isPlanMode).toBeTrue()
  expect((await execJson(reg, 'SetInteractionModeTool', { mode: 'goal-runner' }) as { mode: string }).mode).toBe('objective')
  expect(state.isPlanMode).toBeFalse()
  expect((await execJson(reg, 'EnterWorktreeTool', { branch_name: 'tool-port' }) as { branch: string }).branch).toBe('tool-port')
  const pending = reg.execute(toolCall('AskUserQuestionTool', { question: 'Proceed?' }), ctx0)
  await Bun.sleep(0); prompts.answer('yes')
  expect(await pending).toBe('yes')
  const plan = await execJson(reg, 'PlanTool', { objective: 'Ship tools', execute: true }) as { executed: boolean; results: Array<{ id: string; status: string }> }
  expect(plan.executed).toBeTrue(); expect(plan.results).toHaveLength(2); expect(plan.results.map(r => r.status)).toEqual(['completed', 'completed'])
  expect((await execJson(reg, 'ToolSearchTool', { query: 'todo' }) as Array<{ name: string }>)[0]?.name).toBe('TodoWriteTool')
})

test('Claude MCP tools call native MCP clients and enumerate resources', async () => {
  const client = new MCPClient({ name: 'demo', command: 'unused' })
  const calls: Array<{ readonly arguments_: JsonObject; readonly name: string }> = []
  client.callTool = async (name, args) => { calls.push({ arguments_: args ?? {}, name }); return { content: [{ type: 'text', text: 'called' }], structuredContent: { answer: 42 } } }
  client.listResources = async () => [{ name: 'guide', uri: 'memo://guide', description: 'Guide', mimeType: 'text/plain', serverName: 'demo' }]
  client.readResource = async () => ({ contents: [{ uri: 'memo://guide', text: 'Read me', mimeType: 'text/plain' }] })
  const clients = new MCPClientRegistry(); clients.register(client)
  const reg = new ToolRegistry(); registerClaudeMcpTools(reg, { clients })
  const tool = await execJson(reg, 'MCPTool', { server_name: 'demo', tool_name: 'answer', arguments: { q: 1 } }) as { content: unknown[]; structured_content: unknown }
  expect(tool.content).toEqual([{ type: 'text', text: 'called' }])
  expect(tool.structured_content).toEqual({ answer: 42 })
  await execJson(reg, 'MCPTool', { server_name: 'demo', tool_name: 'answer', arguments: { q: 2 } })
  await execJson(reg, 'MCPTool', { server_name: 'demo', tool_name: 'answer' })
  expect(calls).toEqual([{ name: 'answer', arguments_: { q: 1 } }, { name: 'answer', arguments_: { q: 2 } }, { name: 'answer', arguments_: {} }])
  expect(await execJson(reg, 'ListMcpResourcesTool', {})).toEqual([{ server_name: 'demo', uri: 'memo://guide', name: 'guide', description: 'Guide', mime_type: 'text/plain' }])
  expect(await execJson(reg, 'ReadMcpResourceTool', { server_name: 'demo', uri: 'memo://guide' })).toEqual({ server_name: 'demo', uri: 'memo://guide', contents: [{ uri: 'memo://guide', mime_type: 'text/plain', text: 'Read me' }] })
})

test('Claude MCP tools bound oversized content and resource listings with truncation markers', async () => {
  const client = new MCPClient({ name: 'demo', command: 'unused' }); const huge = 'z'.repeat(40_000)
  client.callTool = async () => ({ content: [{ type: 'text', text: huge }], structuredContent: { blob: huge } })
  client.listResources = async () => Array.from({ length: 600 }, (_, i) => ({ description: `Resource ${i}`, mimeType: 'text/plain', name: `res-${i}`, serverName: 'demo', uri: `memo://res-${i}` }))
  client.readResource = async () => ({ contents: [{ mimeType: 'text/plain', text: huge, uri: 'memo://big' }] })
  const clients = new MCPClientRegistry(); clients.register(client)
  const reg = new ToolRegistry(); registerClaudeMcpTools(reg, { clients })
  const tool = await execJson(reg, 'MCPTool', { server_name: 'demo', tool_name: 'big' }) as { content: Array<{ text: string }>; structured_content: Record<string, unknown> }
  expect(tool.content[0]?.text).toContain('[truncated 8000 chars]'); expect(tool.content[0]?.text.length).toBeLessThan(33_000); expect(tool.structured_content).toMatchObject({ truncated: true })
  const listing = await execJson(reg, 'ListMcpResourcesTool', {}) as Array<Record<string, unknown>>
  expect(listing).toHaveLength(501); expect(listing.at(-1)).toMatchObject({ omitted_count: 100, truncated: true })
  const read = await execJson(reg, 'ReadMcpResourceTool', { server_name: 'demo', uri: 'memo://big' }) as { contents: Array<{ text: string }> }
  expect(read.contents[0]?.text).toContain('[truncated 8000 chars]'); expect(read.contents[0]?.text.length).toBeLessThan(33_000)
})

test('remote triggers reject private DNS answers before fetch', async () => {
  let fetched = false
  const triggers = new RemoteTriggerRegistry({ fetcher: async () => { fetched = true; return { ok: true, status: 200, text: async () => 'unexpected' } }, urlSafety: { dnsLookup: async () => ['127.0.0.1'] } })
  triggers.register({ name: 'rebound', url: 'https://public.example/webhook' })
  await expect(triggers.trigger('rebound', 'payload')).rejects.toThrow('private/internal address')
  expect(fetched).toBeFalse()
})

test('Claude remote tools enforce configured endpoints and persist cron jobs', async () => {
  await withTempDir(async dir => {
    const payloads: string[] = []
    const triggers = new RemoteTriggerRegistry({
      urlSafety: { dnsLookup: async () => ['93.184.216.34'] },
      fetcher: async (_u, init) => { payloads.push(String(init.body ?? '')); return { ok: true, status: 202, text: async () => 'accepted' } },
    })
    triggers.register({ name: 'notify', url: 'https://example.com/webhook' })
    const reg = new ToolRegistry(); registerClaudeRemoteTools(reg, { remoteTriggers: triggers, cronStore: new JobStore(join(dir, 'jobs.json')) })
    expect(await execJson(reg, 'RemoteTriggerTool', { trigger_name: 'notify', payload: 'done' })).toEqual({ name: 'notify', status: 202, ok: true, response: 'accepted' })
    expect(await execJson(reg, 'RemoteTriggerTool', { trigger_name: 'notify' })).toEqual({ name: 'notify', status: 202, ok: true, response: 'accepted' })
    expect(payloads).toEqual(['done', ''])
    await expect(execJson(reg, 'RemoteTriggerTool', { trigger_name: 'missing' })).rejects.toThrow('is not configured')

    const cronStore = new JobStore(join(dir, 'cron-jobs.json')); const cronReg = new ToolRegistry()
    registerClaudeRemoteTools(cronReg, { cronStore })
    const job = await execJson(cronReg, 'ScheduleCronTool', { schedule: '0 9 * * *', prompt: 'daily report', name: 'daily' }) as { id: string; name: string | null; next_run_at: string }
    expect(job.id).not.toBe('daily'); expect(job.id).toMatch(/^[0-9a-f]{12}$/); expect(job.name).toBe('daily'); expect(job.next_run_at).toContain('T')
    const second = await execJson(cronReg, 'ScheduleCronTool', { schedule: '0 10 * * *', prompt: 'other report', name: 'daily' }) as { id: string }
    expect(second.id).not.toBe(job.id); expect(cronStore.listJobs()).toHaveLength(2)
    await expect(execJson(cronReg, 'ScheduleCronTool', { schedule: '0 9 * * *', prompt: 'x'.repeat(4_001) })).rejects.toThrow('at most 4000 characters')
    expect(cronStore.listJobs()).toHaveLength(2)

    const unconf = new ToolRegistry(); registerClaudeRemoteTools(unconf, { cronStore: new JobStore(join(dir, 'unconfigured-jobs.json')) })
    await expect(execJson(unconf, 'RemoteTriggerTool', { trigger_name: 'notify' })).rejects.toThrow('requires an attached RemoteTriggerRegistry')
  }, 'xerxes-claude-tools-')
})

test('LSP delegates through a workspace-safe host adapter and notebook edits stay contained', async () => {
  await withTempDir(async dir => {
    const resolver = new WorkspacePathResolver(dir)
    await Bun.write(join(dir, 'sample.ipynb'), JSON.stringify({ cells: [{ cell_type: 'code', source: ['old\n'] }] }))
    const reg = new ToolRegistry(); registerClaudeSearchTools(reg, { paths: resolver, lspAdapter: { execute: async req => ({ ...req, source: 'fake' }) } })
    const lsp = await execJson(reg, 'LSPTool', { action: 'definition', file_path: 'sample.ipynb', line: 1, character: 2 }) as { filePath: string; source: string }
    expect(lsp.filePath).toBe(await resolver.resolve('sample.ipynb')); expect(lsp.source).toBe('fake')
    expect(await editNotebookCell({ notebook_path: 'sample.ipynb', cell_index: 0, new_source: 'print(1)\n', cell_type: 'code' }, resolver)).toContain('Updated cell 0')
    expect(JSON.parse(await Bun.file(join(dir, 'sample.ipynb')).text())).toMatchObject({ cells: [{ cell_type: 'code', source: ['print(1)\n'] }] })
  }, 'xerxes-claude-notebook-')
})

test('compatibility gaps make unsupported legacy behavior explicit', () => {
  const gaps = claudeCompatibilityGaps()
  expect(gaps).toContain('LSPTool requires a host-provided language-server adapter.')
  expect(gaps.some(g => g.includes('fuzzy-whitespace'))).toBeTrue()
  expect(NativeWorktreeManager).toBeDefined(); expect(ClaudeAgentTools).toBeDefined()
})

test('NativeWorktreeManager sweeps worktrees this process created but never exited', async () => {
  await withTempGitRepo(async ({ dir }) => {
    const manager = new NativeWorktreeManager(dir)
    const created = await manager.create('sweep-me')
    expect((await stat(created.path)).isDirectory()).toBeTrue()
    manager.sweepCreated()
    await expect(stat(created.path)).rejects.toMatchObject({ code: 'ENOENT' })
    expect((await stat(dir)).isDirectory()).toBeTrue()
    manager.sweepCreated()
  }, { files: { 'seed.txt': 'seed\n' }, prefix: 'xerxes-worktree-sweep-' })
})

test('a waiting AgentTool persists its child manifest before the child finishes', async () => {
  const running = Promise.withResolvers<{ content: string }>()
  const tools = new ClaudeAgentTools({ manager: new SpawnedAgentManager({ idFactory: () => 'held-agent', runner: () => running.promise }) })
  const metadata: Record<string, unknown> = {}
  const call = tools.execute('AgentTool', { prompt: 'audit the runtime', title: 'Audit runtime', wait: true, timeout: 5 }, { metadata })
  await Promise.resolve(); await Promise.resolve()
  const inflight = persistedSubagentSnapshotValues(metadata)
  expect(inflight).toHaveLength(1); expect(inflight[0]).toMatchObject({ id: 'held-agent', title: 'Audit runtime' }); expect(String(inflight[0]?.status)).not.toBe('completed')
  running.resolve({ content: 'audited' }); await call
  const settled = persistedSubagentSnapshotValues(metadata)
  expect(settled).toHaveLength(1); expect(settled[0]).toMatchObject({ id: 'held-agent', status: 'completed' })
})

test('a blocking agent wait refreshes the persisted manifest while its children run', async () => {
  const running = Promise.withResolvers<{ content: string }>()
  const tools = new ClaudeAgentTools({ manager: new SpawnedAgentManager({ idFactory: () => 'slow-agent', runner: () => running.promise }), manifestHeartbeatMs: 5 })
  const metadata: Record<string, unknown> = {}
  const call = tools.execute('AgentTool', { prompt: 'long audit', title: 'Long audit', wait: true, timeout: 5 }, { metadata })
  await Promise.resolve(); delete metadata[SUBAGENT_SNAPSHOT_METADATA_KEY]
  expect(persistedSubagentSnapshotValues(metadata)).toHaveLength(0)
  await waitUntil(() => persistedSubagentSnapshotValues(metadata).length === 1, 500, 2)
  expect(persistedSubagentSnapshotValues(metadata)).toHaveLength(1)
  running.resolve({ content: 'done' }); await call
  expect(persistedSubagentSnapshotValues(metadata)[0]).toMatchObject({ id: 'slow-agent', status: 'completed' })
})

test('an invalid manifest heartbeat is rejected at construction', () => {
  const manager = new SpawnedAgentManager({ idFactory: () => 'x', runner: async () => ({ content: '' }) })
  expect(() => new ClaudeAgentTools({ manager, manifestHeartbeatMs: 0 })).toThrow('positive number')
})

test('the todo list a client renders round-trips from what TodoWriteTool writes', async () => {
  const reg = new ToolRegistry(); const state = new WorkflowState(); registerClaudeWorkflowTools(reg, { state })
  const rendered = await reg.execute(toolCall('TodoWriteTool', {
    todos: [{ content: 'Wire the mode change', status: 'completed' }, { content: 'Shrink the tool surface', status: 'in_progress' }, { content: 'Freeze the naming drift', status: 'pending' }],
  }), ctx0)
  const items = [...rendered.matchAll(/^\s*\d+\.\s+\[([ x~])\]\s+(.*\S)\s*$/gm)].map(m => ({ content: m[2], status: m[1] === 'x' ? 'completed' : m[1] === '~' ? 'in_progress' : 'pending' }))
  expect(items).toEqual([{ content: 'Wire the mode change', status: 'completed' }, { content: 'Shrink the tool surface', status: 'in_progress' }, { content: 'Freeze the naming drift', status: 'pending' }])
  expect(state.todoItems()).toHaveLength(3)
})

test('delegation maps intelligence tiers and defaults before spawning, preserving explicit models', async () => {
  const spawned: string[] = []
  const tools = new ClaudeAgentTools({
    intelligence: { default: 'balanced', light: 'fixture-fast', balanced: 'fixture-normal', smart: 'fixture-deep' },
    manager: stubMgr({ spawn: async o => { spawned.push(o?.agent?.model ?? 'inherit'); return snap(`tier-${spawned.length}`) } }),
  })
  await tools.execute('SpawnAgents', { agents: [{ title: 'Small task', prompt: 'small', intelligence: 'light' }, { title: 'Deep task', prompt: 'deep', intelligence: 'smart' }, { title: 'Normal task', prompt: 'normal' }, { title: 'Exact model', prompt: 'exact', model: 'fixture-explicit' }], wait: false }, ctx0)
  expect(spawned).toEqual(['fixture-fast', 'fixture-deep', 'fixture-normal', 'fixture-explicit'])
  for (const name of ['AgentTool', 'TaskCreateTool']) await tools.execute(name, { title: 'Small task', prompt: 'small', intelligence: 'light', wait: false }, ctx0)
  expect(spawned.slice(-2)).toEqual(['fixture-fast', 'fixture-fast'])
})

test('invalid swarm tiers fail before any child is registered', async () => {
  let spawned = 0
  const tools = new ClaudeAgentTools({ intelligence: { light: 'fixture-fast' }, manager: stubMgr({ spawn: async () => { spawned++; return snap('unexpected') } }) })
  for (const bad of [{ intelligence: 'smart' }, { intelligence: 'bogus' }, { intelligence: 12 }]) {
    await expect(tools.execute('SpawnAgents', { agents: [{ title: 'Valid task', prompt: 'valid', intelligence: 'light' }, { title: 'Invalid task', prompt: 'invalid', ...bad }], wait: false }, ctx0)).rejects.toThrow()
  }
  expect(spawned).toBe(0)
})

test('registered delegation schemas advertise only configured intelligence tiers', () => {
  const manager = new SpawnedAgentManager({ runner: async () => ({ content: 'ok' }) })
  for (const intelligence of [{}, { light: 'fixture-fast' }]) {
    const defs = registerClaudeAgentTools(new ToolRegistry(), { manager, intelligence })
    for (const name of ['AgentTool', 'TaskCreateTool', 'SpawnAgents']) {
      const schema = defs.find(t => t.function.name === name)!.function.parameters as { properties: Record<string, unknown> }
      const props = name === 'SpawnAgents' ? (schema.properties.agents as { items: { properties: Record<string, unknown> } }).items.properties : schema.properties
      if ('light' in intelligence) expect(props.intelligence).toMatchObject({ enum: ['light'] })
      else expect(props.intelligence).toBeUndefined()
      expect(props.model).toBeDefined()
    }
  }
  const all = registerClaudeAgentTools(new ToolRegistry(), { manager, intelligence: { smart: 'fixture-deep' } })
  expect((all.find(t => t.function.name === 'AgentTool')!.function.parameters.properties as Record<string, unknown>).intelligence).toMatchObject({ enum: ['smart'] })
})

test('Workflow guidance tells the model when to use select() and expect_agents', () => {
  const reg = new ToolRegistry(); registerClaudeAgentTools(reg, { manager: new SpawnedAgentManager({ runner: async () => ({ content: 'ok' }) }) })
  const [seg] = reg.guidanceForTools(['Workflow'])
  expect(seg?.name).toBe('Workflow')
  for (const s of ['Pick the best of several alternatives', 'select(candidates', 'pass expect_agents']) expect(seg?.text).toContain(s)
})

test('agent and swarm isolation is forwarded explicitly and unsupported runners reject it', async () => {
  const seen: Array<string | undefined> = []; const refs: Array<string | undefined> = []; const sources: Array<string | undefined> = []
  const tools = new ClaudeAgentTools({ manager: stubMgr({ spawn: async o => { seen.push(o?.isolation); refs.push(o?.worktreeRef); sources.push(o?.worktreeSource); return snap('isolated-' + seen.length) } }) })
  await tools.execute('AgentTool', { title: 'Isolated', prompt: 'work', isolation: 'worktree', worktree_ref: 'release', wait: false }, ctx0)
  await tools.execute('SpawnAgents', { agents: [{ title: 'Isolated', prompt: 'work', isolation: 'worktree', worktree_source: 'working-tree' }, { title: 'Default', prompt: 'work' }], wait: false }, ctx0)
  expect(seen).toEqual(['worktree', 'worktree', undefined]); expect(refs).toEqual(['release', undefined, undefined]); expect(sources).toEqual([undefined, 'working-tree', undefined])
  for (const [tool, args, msg] of [
    ['AgentTool', { title: 'Conflict', prompt: 'work', isolation: 'worktree', worktree_ref: 'other-branch', worktree_source: 'working-tree' }, 'no worktree_ref'],
    ['SpawnAgents', { agents: [{ title: 'Valid', prompt: 'work' }, { title: 'Invalid', prompt: 'work', worktree_ref: 'HEAD' }] }, 'requires isolation=worktree'],
    ['AgentTool', { title: 'Invalid', prompt: 'work', isolation: 'container' }, 'must be worktree'],
    ['TaskCreateTool', { title: 'Invalid', prompt: 'work', isolation: 'container' }, 'must be worktree'],
    ['TaskCreateTool', { title: 'Invalid', prompt: 'work', worktree_ref: 'release' }, 'requires isolation=worktree'],
    ['SpawnAgents', { agents: [{ title: 'Invalid', prompt: 'work', isolation: true }] }, 'must be worktree'],
  ] as Array<[string, JsonObject, string]>) await expect(tools.execute(tool, args, ctx0)).rejects.toThrow(msg)
  expect(seen).toHaveLength(3)
  let ran = false
  const unsupported = new SpawnedAgentManager({ runner: async () => { ran = true; return 'unexpected' } })
  await expect(unsupported.spawn({ message: 'work', isolation: 'worktree' })).rejects.toThrow('configured worktree adapter')
  expect(ran).toBe(false); expect(unsupported.listHandles()).toHaveLength(0)
})

test('agent tools forward explicit discovered provider and reasoning choices without mixing tiers', async () => {
  const requests: unknown[] = []
  const tools = new ClaudeAgentTools({ manager: stubMgr({ spawn: async o => { requests.push(o); return snap('selected-' + requests.length) } }), intelligence: { default: 'smart', smart: 'other-model' } })
  const choice = { title: 'Review', prompt: 'work', model: 'discovered', provider_profile: 'subscription', reasoning_effort: 'high' }
  await tools.execute('AgentTool', { ...choice, wait: false }, ctx0)
  await tools.execute('TaskCreateTool', choice, ctx0)
  await tools.execute('SpawnAgents', { agents: [choice], wait: false }, ctx0)
  expect(requests).toHaveLength(3)
  for (const r of requests) expect(r).toMatchObject({ agent: { model: 'discovered', providerProfile: 'subscription', reasoningEffort: 'high' } })
  const { model: _m, ...withoutModel } = choice
  await expect(tools.execute('AgentTool', withoutModel, ctx0)).rejects.toThrow('require model')
  for (const name of ['AgentTool', 'TaskCreateTool', 'SpawnAgents']) {
    const redundant = { ...choice, intelligence: 'light', isolation: 'worktree', worktree_source: 'working-tree', worktree_ref: 'HEAD', wait: false }
    await tools.execute(name, name === 'SpawnAgents' ? { agents: [redundant], wait: false } : redundant, ctx0)
    expect(requests.at(-1)).toMatchObject({ agent: { model: 'discovered', providerProfile: 'subscription', reasoningEffort: 'high' }, worktreeSource: 'working-tree' })
    expect(requests.at(-1)).not.toHaveProperty('worktreeRef')
  }
  expect(requests).toHaveLength(6)
})

test('all delegation entry points forward allocation cancellation and close a late allocation', async () => {
  const ac = new AbortController(); let allocations = 0; const closed: string[] = []; let cancelDuring = false
  const tools = new ClaudeAgentTools({
    manager: stubMgr({
      close: id => { closed.push(id); return { ...snap(id, 'closed'), previousStatus: 'running' as const } },
      spawn: async o => { expect(o?.signal).toBe(ac.signal); allocations++; if (cancelDuring) ac.abort(new Error('cancelled allocation')); return snap('allocated-' + allocations) },
    }),
  })
  const choice = { title: 'Review', prompt: 'work', wait: false }
  await tools.execute('AgentTool', choice, ctx0, ac.signal)
  await tools.execute('TaskCreateTool', choice, ctx0, ac.signal)
  await tools.execute('SpawnAgents', { agents: [choice], wait: false }, ctx0, ac.signal)
  await tools.execute('HandoffTool', { target_agent: 'coder', reason: 'review', prompt: 'work' }, ctx0, ac.signal)
  expect(allocations).toBe(4)
  cancelDuring = true
  await expect(tools.execute('TaskCreateTool', choice, ctx0, ac.signal)).rejects.toThrow('cancelled allocation')
  expect(closed).toEqual(['allocated-5'])
  await expect(tools.execute('AgentTool', choice, ctx0, ac.signal)).rejects.toThrow('cancelled allocation')
  expect(allocations).toBe(5)
})

test('agent tool boundaries treat empty optional refs as omitted and reject malformed refs', async () => {
  const seen: Array<{ ref: string | undefined; source: string | undefined }> = []
  const tools = new ClaudeAgentTools({ manager: stubMgr({ spawn: async o => { seen.push({ ref: o?.worktreeRef, source: o?.worktreeSource }); return snap('placeholder-' + seen.length) } }) })
  for (const worktree_ref of ['', null]) {
    const spec = { title: 'Review', prompt: 'read only', isolation: 'worktree', worktree_source: 'working-tree', worktree_ref, wait: false }
    await tools.execute('AgentTool', spec, ctx0); await tools.execute('TaskCreateTool', spec, ctx0); await tools.execute('SpawnAgents', { agents: [spec], wait: false }, ctx0)
  }
  expect(seen).toHaveLength(6); expect(seen.every(v => v.ref === undefined && v.source === 'working-tree')).toBe(true)
  for (const worktree_ref of [' ', '--help', 'HEAD\n', 123]) await expect(tools.execute('AgentTool', { title: 'Invalid', prompt: 'read', isolation: 'worktree', worktree_ref }, ctx0)).rejects.toThrow('worktree_ref')
  expect(seen).toHaveLength(6)
})

test('Workflow runs its agents through the owned spawn path, tagged by run and phase', async () => {
  let count = 0
  const manager = new SpawnedAgentManager({ idFactory: () => `wf-agent-${++count}`, runner: async r => ({ content: r.input.includes('JSON Schema') ? '{"ok":true}' : `done:${r.input}` }) })
  const reg = new ToolRegistry(); registerClaudeAgentTools(reg, { manager })
  const metadata: Record<string, unknown> = {}
  const res = await reg.execute(toolCall('Workflow', {
    name: 'Tiny review',
    script: `phase('Scan'); const scans = await parallel(['a', 'b'].map(s => () => agent('scan ' + s, { label: 'Scan ' + s }))); phase('Check'); const verdict = await agent('check', { schema: { type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'] } }); return { scans, verdict }`,
  }), { metadata, sessionId: 'session-1', agentId: 'default' })
  const wire = (typeof res === 'string' ? JSON.parse(res) : res) as Record<string, unknown>
  expect(wire).toMatchObject({ name: 'Tiny review', status: 'completed', result: { scans: ['done:scan a', 'done:scan b'], verdict: { ok: true } }, agents: { started: 3, completed: 3, failed: 0, cancelled: 0 }, phases: ['Scan', 'Check'] })
  const runId = String(wire.workflow_id); expect(runId).toMatch(/^wf_/)
  const saved = persistedSubagentSnapshotValues(metadata)
  expect(saved.map(row => (row.group as { phase?: string } | undefined)?.phase)).toEqual(['Scan', 'Scan', 'Check'])
  expect(saved.every(row => (row.group as { id?: string; label?: string }).id === runId && (row.group as { label?: string }).label === 'Tiny review')).toBeTrue()
  expect(saved.map(row => row.title)).toEqual(['Scan a', 'Scan b', 'check'])
})

test('a Workflow run resumes by id: finished agents keep their results, a failed one continues its own conversation', async () => {
  let count = 0; const inputs: string[] = []
  const manager = new SpawnedAgentManager({
    idFactory: () => `wf-resume-${++count}`,
    runner: async r => { inputs.push(r.input); if (r.input === 'flaky b') throw new Error('Provider stream stalled'); return { content: r.input.startsWith('Your previous run') ? 'done:flaky b (continued)' : `done:${r.input}` } },
  })
  const reg = new ToolRegistry(); registerClaudeAgentTools(reg, { manager })
  const ctx = { metadata: {}, sessionId: 'session-1', agentId: 'default' }
  const first = JSON.parse(String(await reg.execute(toolCall('Workflow', { name: 'Flaky', script: `return await parallel([() => agent('scan a'), () => agent('flaky b')])` }), ctx))) as Record<string, any>
  expect(first.result).toEqual(['done:scan a', null]); expect(first.agents).toMatchObject({ started: 2, completed: 1, failed: 1 })
  const second = JSON.parse(String(await reg.execute(toolCall('Workflow', { resume: first.workflow_id }), ctx))) as Record<string, any>
  expect(second.workflow_id).toBe(first.workflow_id); expect(second.status).toBe('completed'); expect(second.result).toEqual(['done:scan a', 'done:flaky b (continued)']); expect(second.resumed).toEqual({ reused_results: 1, continued_agents: 1 })
  expect(inputs.filter(i => i === 'scan a')).toHaveLength(1); expect(inputs.at(-1)).toStartWith('Your previous run of this task stopped'); expect(count).toBe(2)
  await expect(reg.execute(toolCall('Workflow', { resume: 'wf_nope' }), ctx)).rejects.toThrow(first.workflow_id)
})

test('finished Workflow agents are not handed to the parent again as new agent results on its next turn', async () => {
  let count = 0
  const manager = new SpawnedAgentManager({ idFactory: () => `wf-delivered-${++count}`, runner: async r => { if (r.input.includes('slow')) await Bun.sleep(60); return { content: `done:${r.input}` } } })
  const coord = new NativeSubagentTurnCoordinator({ waitFor: async () => true }, () => manager.listHandles())
  const reg = new ToolRegistry(); registerClaudeAgentTools(reg, { manager, backgroundAgents: coord })
  const metadata: Record<string, unknown> = {}; coord.begin('session-1').close()
  const res = await reg.execute(toolCall('Workflow', { name: 'Fan-out', script: `return await parallel([() => agent('scan a'), () => agent('slow scan', { timeout_ms: 15 })])` }), { metadata, sessionId: 'session-1', agentId: 'default' })
  expect((typeof res === 'string' ? JSON.parse(res) : res) as Record<string, unknown>).toMatchObject({ status: 'completed', agents: { started: 2 } })
  await Bun.sleep(80); coord.begin('session-1'); expect(coord.trackedIds('session-1')).toEqual([])
  const restarted = new NativeSubagentTurnCoordinator({ waitFor: async () => true }, () => manager.listHandles())
  restarted.hydrateDelivered(persistedSubagentDeliveryValues(metadata)); restarted.begin('session-1')
  expect(restarted.trackedIds('session-1')).toEqual([])
})

test('a Workflow agent refused by a full live-agent cap waits for a slot instead of failing', async () => {
  let count = 0; let refusals = 2
  const native = new SpawnedAgentManager({ idFactory: () => `wf-budget-${++count}`, runner: async r => ({ content: `done:${r.input}` }) })
  const manager: SpawnedAgentManagerPort = {
    close: id => native.close(id), listHandles: () => native.listHandles(), resume: id => native.resume(id),
    sendInput: (id, o) => native.sendInput(id, o), wait: (ids, t) => native.wait(ids, t),
    spawn: async o => { if (refusals > 0) { refusals -= 1; throw new SpawnBudgetExhaustedError(100) } return native.spawn(o) },
  }
  const reg = new ToolRegistry(); registerClaudeAgentTools(reg, { manager })
  const res = await reg.execute(toolCall('Workflow', { name: 'Queued fan-out', script: `return await agent('scan', { label: 'Scan' })` }), { metadata: {}, sessionId: 'session-1', agentId: 'default' })
  expect((typeof res === 'string' ? JSON.parse(res) : res) as Record<string, unknown>).toMatchObject({ status: 'completed', result: 'done:scan', agents: { started: 1, completed: 1, failed: 0 } })
  expect(refusals).toBe(0)
})
