// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { rm, symlink } from 'node:fs/promises'
import { join } from 'node:path'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { registerWorkspaceMemoryTools, WorkspaceMemoryStore } from '../src/tools/workspaceMemory.js'
import { toolCall } from './support/mockProvider.js'
import { withTempDir } from './support/tempWorkspace.js'

test('workspace line memory preserves Python-compatible CRUD results and serializes concurrent additions', async () => {
  await withTempDir(async root => {
    const store = new WorkspaceMemoryStore({ workspaceRoot: root })
    const added = await Promise.all(Array.from({ length: 10 }, (_, i) => store.add('memory', 'entry ' + i)))
    expect(added.every(r => r.ok)).toBeTrue()
    expect((await store.list('memory')).items).toHaveLength(10)
    expect(await store.replace('memory', 2, 'updated')).toEqual({ ok: true, id: 2, content: 'updated' })
    expect(await store.remove('memory', 2)).toEqual({ ok: true, id: 2, content: 'updated' })
    expect(await store.list('memory', 3)).toMatchObject({ ok: true, items: [{ id: 7 }, { id: 8 }, { id: 9 }] })
    expect(await store.add('user', 'terse answers')).toEqual({ ok: true, id: 1, content: 'terse answers' })
  }, 'xerxes-workspace-memory-')
})

test('workspace line memory rejects multi-line content instead of corrupting line-based entries', async () => {
  await withTempDir(async root => {
    const store = new WorkspaceMemoryStore({ workspaceRoot: root })
    expect(await store.add('memory', 'first\nsecond')).toEqual({ ok: false, error: 'content must be a single line' })
    expect(await store.add('memory', 'carriage\rreturn')).toEqual({ ok: false, error: 'content must be a single line' })
    expect(await store.add('memory', 'kept')).toEqual({ ok: true, id: 1, content: 'kept' })
    expect(await store.replace('memory', 1, 'a\nb')).toEqual({ ok: false, error: 'content must be a single line' })
    expect(await store.list('memory')).toEqual({ ok: true, items: [{ content: 'kept', id: 1 }] })
  }, 'xerxes-workspace-memory-')
})

test('workspace line-memory tools return structured failures and preserve workspace containment', async () => {
  await withTempDir(async root => {
    await withTempDir(async outside => {
      const registry = new ToolRegistry(), context = { metadata: {} }
      registerWorkspaceMemoryTools(registry, { workspaceRoot: root })
      expect(JSON.parse(await registry.execute(toolCall('memory_add', { content: 'fact' }), context))).toEqual({ ok: true, id: 1, content: 'fact' })
      expect(JSON.parse(await registry.execute(toolCall('memory_remove', { entry_id: 99 }), context))).toEqual({ ok: false, error: 'id 99 not found' })
      await rm(join(root, 'MEMORY.md'))
      await symlink(outside, join(root, 'MEMORY.md'))
      await expect(new WorkspaceMemoryStore({ workspaceRoot: root }).list('memory')).rejects.toThrow('outside workspace root')
    }, 'xerxes-workspace-memory-outside-')
  }, 'xerxes-workspace-memory-')
})
