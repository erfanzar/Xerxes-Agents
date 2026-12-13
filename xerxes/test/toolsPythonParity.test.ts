// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { MarkdownAgentWorkspace } from '../src/channels/workspace.js'
import { SpawnedAgentManager } from '../src/operators/subagents.js'
import { ClaudeAgentTools } from '../src/tools/claudeTools/agentOps.js'
import { readFile as codingReadFile } from '../src/tools/codingTools.js'
import { readFile as standaloneReadFile } from '../src/tools/fileTools.js'
import {
  WorkspaceFileNotFoundError, workspaceAppend, workspaceDiff, workspaceList, workspaceRead, workspaceWrite,
} from '../src/tools/workspaceTools.js'
import { withTempDir, withTempWorkspace } from './support/tempWorkspace.js'

test('ReadFile and read_file treat JSON null chunk arguments as omitted defaults', () =>
  withTempWorkspace(async ({ paths, write }) => {
    await write('big.txt', Array.from({ length: 1_000 }, (_, i) => `payload-${i}\n`).join(''))
    const standalone = await standaloneReadFile({ file_path: 'big.txt', offset: null, limit: null }, paths)
    expect(standalone).toContain('payload-0')
    expect(standalone).toContain('payload-399')
    expect(standalone).not.toContain('payload-400')
    expect(standalone).toContain('Continue with offset=400, limit=400')
    expect(await standaloneReadFile({ file_path: 'big.txt', limit: -1 }, paths)).toContain('payload-999')
    const coding = await codingReadFile({ file_path: 'big.txt', start_line: null, end_line: null }, paths)
    expect(coding).toContain('payload-0')
    expect(coding).toContain('payload-399')
    expect(coding).not.toContain('payload-400')
    expect(coding).toContain('Continue with start_line=401')
  }, 'xerxes-tools-python-parity-'))

test('ReadFile and read_file refuse a whole-file read past the cap, and any read past the windowed bound', () =>
  withTempWorkspace(async ({ dir, paths }) => {
    await Bun.write(join(dir, 'huge.txt'), 'x'.repeat(10_000_001))
    await expect(standaloneReadFile({ file_path: 'huge.txt', limit: -1 }, paths)).rejects.toThrow('whole-file ReadFile read')
    await expect(codingReadFile({ file_path: 'huge.txt', end_line: -1 }, paths)).rejects.toThrow('whole-file read_file read')
    await Bun.write(join(dir, 'enormous.txt'), 'x'.repeat(33_554_433))
    await expect(standaloneReadFile({ file_path: 'enormous.txt' }, paths)).rejects.toThrow('too large for ReadFile')
    await expect(codingReadFile({ file_path: 'enormous.txt' }, paths)).rejects.toThrow('too large for read_file')
  }, 'xerxes-tools-python-parity-'))

test('SpawnAgents accepts safe common JSON-adjacent agent payloads without evaluating text', async () => {
  const mgr = new SpawnedAgentManager({ runner: async r => ({ content: `done:${r.input}` }) })
  const tools = new ClaudeAgentTools({ manager: mgr })
  for (const agents of [
    '```json\n[{"name":"fenced","prompt":"fenced task","title":"Fenced task"}]\n```',
    '{"name":"solo","prompt":"solo task","title":"Solo task"}',
    '[{“name”: “smart”, “prompt”: “smart task”, “title”: “Smart task”}]',
    "[{'name': 'single', 'prompt': 'single task', 'title': 'Single task'}]",
  ]) {
    const res = await tools.execute('SpawnAgents', { agents, timeout: 1, wait: true }, { metadata: {} }) as Array<{ last_output: string; status: string }>
    expect(res).toHaveLength(1)
    expect(res[0]).toMatchObject({ status: 'completed', last_output: expect.stringContaining('task') })
  }
  await expect(tools.execute('SpawnAgents', { agents: 'this is not JSON', wait: false }, { metadata: {} })).rejects.toThrow('agents')
  for (const h of mgr.listHandles()) mgr.close(h.id)
})

test('markdown workspace list/read/write/append/diff preserve the Python workspace-tools contract', () =>
  withTempDir(async dir => {
    const ws = new MarkdownAgentWorkspace(join(dir, 'agent'))
    expect((await workspaceList(ws)).map(e => e.path)).toEqual(expect.arrayContaining(['AGENTS.md', 'SOUL.md', 'USER.md', 'MEMORY.md', 'TOOLS.md']))
    expect(await workspaceRead('SOUL.md', ws)).toContain('Xerxes')
    await expect(workspaceRead('missing.md', ws)).rejects.toBeInstanceOf(WorkspaceFileNotFoundError)
    await expect(workspaceRead('../../outside.md', ws)).rejects.toThrow('workspace root')
    expect(await workspaceWrite('notes/entry.md', 'first line', ws)).toEqual({ path: 'notes/entry.md', bytes: 10, created: true })
    expect(await workspaceWrite('notes/entry.md', 'second', ws)).toEqual({ path: 'notes/entry.md', bytes: 6, created: false })
    expect(await workspaceAppend('notes/entry.md', 'third', ws)).toEqual({ path: 'notes/entry.md', appendedBytes: 6, created: false })
    expect(await workspaceRead('notes/entry.md', ws)).toBe('second\nthird')
    await workspaceWrite('diff.md', 'hello\nworld\n', ws)
    const diff = await workspaceDiff('diff.md', 'hello\nuniverse\n', ws)
    expect(diff).toContain('-world')
    expect(diff).toContain('+universe')
    expect(await workspaceDiff('diff.md', 'hello\nworld\n', ws)).toBe('')
    expect(await workspaceDiff('new.md', 'fresh\n', ws)).toContain('+fresh')
    await workspaceWrite('large.md', 'x'.repeat(1_000), ws)
    expect(await workspaceRead('large.md', ws, { maxBytes: 100 })).toContain('truncated')
  }, 'xerxes-tools-python-parity-'))
