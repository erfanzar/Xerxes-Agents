// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { CODING_TOOL_DEFINITIONS, copyFile, listDirectory, moveFile, registerCodingTools } from '../src/tools/codingTools.js'
import { WorkspacePathResolver } from '../src/tools/pathSafety.js'

test('coding read tools declare read-only and concurrent execution; writers stay fail-closed', () => {
  const registry = new ToolRegistry()
  registerCodingTools(registry, new WorkspacePathResolver('.'))
  // read_file only records session freshness (like ReadFile); git status refreshes the index opportunistically.
  const reads = new Set([
    'list_directory', 'analyze_code_structure', 'create_diff', 'apply_diff', 'read_file', 'git_diff', 'git_status', 'git_log',
  ])
  for (const { function: { name, description } } of CODING_TOOL_DEFINITIONS) {
    expect(description.length).toBeGreaterThan(240)
    expect(registry.capabilities(name)).toMatchObject({
      readOnly: reads.has(name), concurrencySafe: reads.has(name), destructive: !reads.has(name),
    })
  }
})

test('copy merges trees while move replaces the destination; recursive * only matches direct children', async () => {
  const root = await mkdtemp(join(tmpdir(), 'xerxes-coding-audit-'))
  try {
    const paths = new WorkspacePathResolver(root)
    await Bun.write(join(root, 'source', 'incoming'), 'new')
    await Bun.write(join(root, 'dest', 'existing'), 'old')
    const args = { source: 'source', destination: 'dest', overwrite: true }
    await copyFile(args, paths)
    expect(await Bun.file(join(root, 'dest', 'existing')).text()).toBe('old')
    expect(await listDirectory({ recursive: true }, paths)).not.toContain('dest/incoming')
    expect(await listDirectory({ pattern: '**', recursive: true }, paths)).toContain('dest/incoming')
    await moveFile(args, paths)
    expect(await Bun.file(join(root, 'dest', 'existing')).exists()).toBe(false)
    expect(await Bun.file(join(root, 'dest', 'incoming')).text()).toBe('new')
  } finally {
    await rm(root, { recursive: true, force: true })
  }
})
