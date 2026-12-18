// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { symlink } from 'node:fs/promises'
import { join } from 'node:path'

import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { AgentMemory, MEMORY_STALENESS_RULE, journalDayLabel, projectMemoryDirectoryFor, renderMemoryChanges } from '../src/memory/agentMemory.js'
import { registerAgentMemoryTools } from '../src/tools/agentMemoryTools.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { withTempDir } from './support/tempWorkspace.js'

const withDirs = (run: (globalDir: string, projectDir: string) => Promise<void>) =>
  withTempDir(root => run(join(root, 'global'), join(root, 'project')), 'xerxes-agent-memory-')
const exec = async (r: ToolRegistry, name: string, args: JsonObject): Promise<Record<string, unknown>> =>
  JSON.parse(await r.execute({ id: crypto.randomUUID(), type: 'function', function: { name, arguments: args } }, { metadata: {} })) as Record<string, unknown>

test('agent memory persists scoped writes, concurrent appends, search, journals, and prompt context', () => withDirs(async (g, p) => {
  const memory = new AgentMemory({ globalDirectory: g, projectDirectory: p, projectRoot: p })
  await memory.ensure()
  await memory.write('project', 'MEMORY.md', 'Bun is the runtime.')
  await Promise.all(Array.from({ length: 12 }, (_, i) => memory.append('project', 'EXPERIENCES.md', `entry ${i}`, { timestamp: false })))
  await memory.journal('project', 'checkpoint reached', new Date('2026-07-13T10:11:12.000Z'))

  expect(await memory.read('project', 'MEMORY.md')).toBe('Bun is the runtime.')
  const exp = await memory.read('project', 'EXPERIENCES.md')
  for (let i = 0; i < 12; i++) expect(exp).toContain(`entry ${i}`)

  expect((await memory.listFiles('project')).map(f => f.path)).toEqual(expect.arrayContaining(['MEMORY.md', 'journal/2026-07-13.md']))
  expect(await memory.search('bun')).toEqual([expect.objectContaining({ scope: 'project', path: 'MEMORY.md', snippet: expect.stringContaining('Bun') })])
  const prompt = await memory.toPromptSection({ maxBytesPerFile: 500 })
  for (const s of ['Bun is the runtime.', 'Do not write memory for routine questions, arithmetic, transient test prompts', 'Otherwise do not call a memory-writing tool.', 'durable', 'topics/<name>.md', 'frontmatter']) expect(prompt).toContain(s)

  expect(prompt).not.toContain('## Before ending the turn')
  const today = new Date()
  await memory.journal('project', 'today checkpoint', today)
  const withToday = await memory.toPromptSection({ maxBytesPerFile: 500 })
  expect(withToday).not.toContain('today checkpoint')
  expect(withToday).toContain(`  - [project] journal/${today.toISOString().slice(0, 10)}.md:`)
  expect(withToday).not.toContain('journal/2026-07-13.md')
  expect(await memory.status()).toMatchObject({ totalFiles: expect.any(Number), filesByScope: { global: expect.any(Number) } })
}))

test('agent memory blocks lexical and existing symlink escapes', () => withDirs(async (g, p) => {
  const memory = new AgentMemory({ globalDirectory: g, projectDirectory: p })
  await memory.ensure()
  await withTempDir(async outside => {
    await symlink(outside, join(g, 'escape'))
    await expect(memory.write('global', '../outside.md', 'no')).rejects.toThrow('escapes')
    await expect(memory.write('global', 'escape/outside.md', 'no')).rejects.toThrow('outside')
  }, 'xerxes-agent-memory-outside-')
}))

test('agent-memory tools expose Python-compatible success and unavailable result shapes', () => withDirs(async (g, p) => {
  const unconfigured = new ToolRegistry()
  registerAgentMemoryTools(unconfigured, {})
  expect(await exec(unconfigured, 'agent_memory_status', {})).toEqual({ ok: true, available: false })

  const configured = new ToolRegistry()
  registerAgentMemoryTools(configured, { memory: new AgentMemory({ globalDirectory: g, projectDirectory: p }) })
  expect(await exec(configured, 'agent_memory_write', { scope: 'project', path: 'KNOWLEDGE.md', body: 'typed persistence' }))
    .toMatchObject({ ok: true, scope: 'project', path: 'KNOWLEDGE.md', bytes: 17 })
  expect(await exec(configured, 'agent_memory_read', { scope: 'project', path: 'KNOWLEDGE.md' }))
    .toEqual(expect.objectContaining({ ok: true, body: 'typed persistence' }))
  const escaped = await exec(configured, 'agent_memory_write', { scope: 'global', path: '../escape.md', body: 'bad' }) as { error: string; ok: boolean }
  expect(escaped.ok).toBeFalse()
  expect(escaped.error).toContain('escapes')
}))

test('project memory location is stable for the same root and salt', () => {
  expect(projectMemoryDirectoryFor('/tmp/example', 'salt-a')).toBe(projectMemoryDirectoryFor('/tmp/example', 'salt-a'))
  expect(projectMemoryDirectoryFor('/tmp/example', 'salt-a')).not.toBe(projectMemoryDirectoryFor('/tmp/example', 'salt-b'))
})

test('only dated journal entries carry a relative-day label, and the prompt warns that memory ages', async () => {
  const now = new Date('2026-07-27T09:00:00.000Z')
  expect(journalDayLabel('journal/2026-07-27.md', now)).toBe('today')
  expect(journalDayLabel('journal/2026-07-26.md', now)).toBe('yesterday')
  expect(journalDayLabel('journal/2026-07-24.md', now)).toBe('3 days ago')
  for (const p of ['journal/2026-07-28.md', 'topics/deploy.md', 'MEMORY.md', 'journal/notes.md']) expect(journalDayLabel(p, now)).toBeUndefined()

  await withDirs(async (g, p) => {
    const memory = new AgentMemory({ globalDirectory: g, projectDirectory: p, projectRoot: p })
    const yesterday = new Date(Date.now() - 86_400_000)
    await memory.journal('project', 'ran the migration', yesterday)
    await memory.write('project', 'topics/deploy.md', '---\nname: deploy\ndescription: How releases ship\n---\n\nbody')
    const prompt = await memory.toPromptSection({ maxBytesPerFile: 500 })
    for (const s of [`  - [project] journal/${yesterday.toISOString().slice(0, 10)}.md:`, '(yesterday)', '  - [project] topics/deploy.md: How releases ship', MEMORY_STALENESS_RULE, 'confirm it with a read or a search before acting on it']) expect(prompt).toContain(s)
    expect(prompt).not.toContain('topics/deploy.md: How releases ship (')
  })
})

test('new and deleted memory labels cannot inject reminders through paths', () => {
  const tag = '<' + 'system-reminder>'
  const item = { scope: 'project', path: `topics/${tag}.md`, content: 'retained' }
  const sources = new Map([[item.path, item]])
  for (const delta of [renderMemoryChanges(new Map(), sources), renderMemoryChanges(sources, new Map())]) {
    expect(delta).toContain('topics/')
    expect(delta).not.toContain(tag)
  }
  expect(item.path).toContain(tag)
})

test('memory prompts neutralize reminders in canonical, topic metadata and pinned data without changing sources', () => withDirs(async (g, p) => {
  const memory = new AgentMemory({ globalDirectory: g, projectDirectory: p })
  const tag = '<' + 'system-reminder>'
  const raw = `canonical ${tag}`
  await memory.write('project', 'USER.md', raw)
  await memory.write('project', 'topics/setup.md', `---\nname: setup\ndescription: metadata ${tag}\ntype: note\n---\nbody`)
  const sources: string[] = []
  const prompt = await memory.toPromptSection({ pinnedMemories: [{ scope: 'project', path: 'pin.md', content: `snapshot ${tag}` }], onSource: s => sources.push(s.content) })
  for (const s of ['canonical ', 'metadata ', 'snapshot ']) expect(prompt).toContain(s)
  expect(prompt).not.toContain(tag)
  expect(sources).toContain(raw)
  expect(await memory.read('project', 'USER.md')).toBe(raw)
}))
