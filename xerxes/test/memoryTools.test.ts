// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readdir, rm } from 'node:fs/promises'
import { join } from 'node:path'

import { recallMemoryDirectory } from '../src/daemon/paths.js'
import { memoryWipePaths } from '../src/daemon/wipe.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { AgentMemory } from '../src/memory/agentMemory.js'
import { ContextualMemory } from '../src/memory/contextualMemory.js'
import { LongTermMemory } from '../src/memory/longTermMemory.js'
import { SimpleStorage } from '../src/memory/storage.js'
import { createMemoryToolContextResolver } from '../src/tools/memoryToolContext.js'
import { MEMORY_TOOL_DEFINITIONS, deleteMemory, getMemoryStatistics, getMemoryTagsAndTerms, registerMemoryTools, saveMemory } from '../src/tools/memoryTools.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { withEnv, withTempDir } from './support/tempWorkspace.js'

const contextualMemory = () => new ContextualMemory({ longTerm: new LongTermMemory({ storage: new SimpleStorage() }) })
const runTool = async (r: ToolRegistry, name: string, args: JsonObject, ctx: { agentId?: string; sessionId?: string; metadata: Record<string, unknown> } = { metadata: {} }): Promise<Record<string, unknown>> =>
  JSON.parse(await r.execute({ id: crypto.randomUUID(), type: 'function', function: { name, arguments: args } }, ctx)) as Record<string, unknown>

test('memory tools require an injected store and register every legacy public name', async () => {
  const r = new ToolRegistry()
  registerMemoryTools(r)
  expect(r.definitions().map(d => d.function.name)).toEqual(MEMORY_TOOL_DEFINITIONS.map(d => d.function.name))
  expect(await runTool(r, 'save_memory', { content: 'unavailable' })).toEqual({ status: 'error', message: 'Memory store not available' })
})

test('memory tools preserve requested types, route durable values to long-term memory, and honor scoped search', async () => {
  const memory = contextualMemory(), r = new ToolRegistry(), exec = { agentId: 'planner', metadata: {} }
  registerMemoryTools(r, { resolveContext: () => ({ memory, now: () => new Date('2026-07-13T10:00:00.000Z') }) })

  expect((await runTool(r, 'save_memory', { content: 'Bun should own the daemon runtime.', memory_type: 'semantic', tags: ['architecture', 'runtime'], metadata: { note_source: 'migration' } }, exec)).status).toBe('success')
  expect(memory.longTerm.size).toBe(1)
  expect(memory.shortTerm.size).toBe(0)

  const search = await runTool(
    r, 'search_memory', { query: 'daemon', memory_types: ['semantic'], tags: ['architecture'], time_range: { start: '2026-07-13T09:00:00.000Z', end: '2026-07-13T11:00:00.000Z' } }, exec) as { count: number; memories: Array<{ memory_type: string; metadata: JsonObject; tags: string[] }>; status: string }
  expect(search).toMatchObject({ status: 'success', count: 1 })
  expect(search.memories[0]).toMatchObject({
    memory_type: 'semantic', tags: ['architecture', 'runtime'],
    metadata: { created_by: 'planner', note_source: 'migration', requested_memory_type: 'semantic', timestamp: '2026-07-13T10:00:00.000Z' },
  })
  expect(await runTool(r, 'search_memory', { query: 'daemon', time_range: { start: '2026-07-13T10:00:01.000Z' } }, exec))
    .toEqual({ status: 'success', count: 0, memories: [], query: 'daemon' })
})

test('memory tools consolidate, count tags, report statistics, and delete filtered long-term entries', async () => {
  const memory = contextualMemory(), ctx = { agentId: 'assistant', memory, now: () => new Date('2026-07-13T10:00:00.000Z') }
  const durable = saveMemory({ content: 'Keep the JSON RPC daemon protocol at version 35.', memoryType: 'long_term', tags: ['protocol', 'temporary'] }, ctx) as { memory_id: string }
  saveMemory({ content: 'The project prefers Bun for the TypeScript runtime.', memoryType: 'working', tags: ['runtime', 'protocol'] }, ctx)
  saveMemory({ content: 'Another protocol note.', memoryType: 'episodic', tags: ['protocol'] }, ctx)

  expect(getMemoryTagsAndTerms({}, ctx)).toMatchObject({
    tags_by_type: { episodic: ['protocol'], long_term: ['protocol', 'temporary'], working: ['protocol', 'runtime'] },
    tag_frequency: { protocol: 3, runtime: 1, temporary: 1 },
    all_tags: ['protocol', 'runtime', 'temporary'],
    total_unique_tags: 3,
  })

  const r = new ToolRegistry()
  registerMemoryTools(r, { context: ctx })
  const consolidated = await runTool(r, 'consolidate_agent_memories', { agent_id: 'assistant', max_items: 10 }) as { statistics: JsonObject; summary: string; status: string }
  expect(consolidated.status).toBe('success')
  expect(consolidated.summary).toContain('Total memories: 3')
  expect(consolidated.summary).toContain('PROTOCOL:')
  expect(consolidated.statistics).toMatchObject({ total_items: 3, total_memories: 3, memory_types: { long_term: 1, working: 1, episodic: 1 } })
  expect((getMemoryStatistics({ agentId: 'assistant' }, ctx) as { statistics: JsonObject }).statistics).toMatchObject({ total_items: 3, agent_memory_count: 3 })
  expect(deleteMemory({ tags: ['temporary'] }, ctx)).toEqual({ status: 'success', message: 'Successfully deleted 1 memories', deleted_count: 1 })
  expect(memory.longTerm.retrieve(durable.memory_id)).toBeUndefined()
})

test('long_term saves through the host resolver survive session eviction and restart, scoped by project', () =>
  withTempDir(root => withEnv({ WRITE_MEMORY: undefined }, async () => {
    const projectA = join(root, 'project-a'), projectB = join(root, 'project-b'), opts = { directory: join(root, 'recall'), defaultProjectRoot: projectA }
    const makeReg = (resolver: ReturnType<typeof createMemoryToolContextResolver>) => { const r = new ToolRegistry(); registerMemoryTools(r, { resolveContext: resolver.resolve }); return r }
    const search = async (resolver: ReturnType<typeof createMemoryToolContextResolver>, sessionId: string, projectRoot: string) =>
      await runTool(makeReg(resolver), 'search_memory', { query: 'pnpm' }, { agentId: 'default', sessionId, metadata: { project_root: projectRoot } }) as { count: number }

    const first = createMemoryToolContextResolver(opts)
    expect((await runTool(makeReg(first), 'save_memory', { content: 'This repo builds with pnpm', memory_type: 'long_term' }, { agentId: 'default', sessionId: 'session-1', metadata: { project_root: projectA } })).status).toBe('success')
    first.prune('session-1')
    expect((await search(first, 'session-2', projectA)).count).toBe(1)
    expect((await search(first, 'session-3', projectB)).count).toBe(0)
    expect((await search(createMemoryToolContextResolver(opts), 'session-4', projectA)).count).toBe(1)
  }), 'xerxes-recall-'))

test('durable recall databases stay outside AgentMemory scopes and the memory wipe removes them', () =>
  withTempDir(home => withEnv({ XERXES_HOME: home }, async () => {
    const projectA = join(home, 'work', 'project-a'), projectB = join(home, 'work', 'project-b')
    const r = new ToolRegistry()
    registerMemoryTools(r, { resolveContext: createMemoryToolContextResolver({ directory: recallMemoryDirectory(), defaultProjectRoot: projectA }).resolve })
    await runTool(r, 'save_memory', { content: 'SECRET project A uses pnpm', memory_type: 'long_term' }, { agentId: 'default', sessionId: 'session-1', metadata: { project_root: projectA } })
    expect((await readdir(recallMemoryDirectory())).some(n => n.endsWith('.sqlite'))).toBe(true)
    const memory = new AgentMemory({ projectRoot: projectB })
    expect((await memory.listFiles()).filter(f => f.path.includes('sqlite'))).toEqual([])
    expect(await memory.search('SECRET project A')).toEqual([])
    expect(memoryWipePaths(home, undefined)).toContain(recallMemoryDirectory(home))
  }), 'xerxes-recall-home-'))

test('a memory wipe under a live resolver reopens the recall store instead of writing to the deleted file', () => withTempDir(async root => {
  const projectA = join(root, 'project-a'), opts = { directory: join(root, 'recall'), defaultProjectRoot: projectA }
  const ctx = { agentId: 'default', sessionId: 'session-1', metadata: { project_root: projectA } }
  const makeReg = () => { const r = new ToolRegistry(); registerMemoryTools(r, { resolveContext: createMemoryToolContextResolver(opts).resolve }); return r }
  const searchCount = async (r: ToolRegistry, query: string) => (await runTool(r, 'search_memory', { query }, ctx) as { count: number }).count

  const r = makeReg()
  await runTool(r, 'save_memory', { content: 'before the wipe uses yarn', memory_type: 'long_term' }, ctx)
  expect(await searchCount(r, 'yarn')).toBe(1)
  await rm(opts.directory, { recursive: true, force: true })
  expect(await searchCount(r, 'yarn')).toBe(0)
  await runTool(r, 'save_memory', { content: 'after the wipe uses bun', memory_type: 'long_term' }, ctx)
  const restarted = makeReg()
  expect(await searchCount(restarted, 'bun')).toBe(1)
  expect(await searchCount(restarted, 'yarn')).toBe(0)
}, 'xerxes-recall-wipe-'))
