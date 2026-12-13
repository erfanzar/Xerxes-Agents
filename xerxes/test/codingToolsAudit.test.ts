// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { CODING_TOOL_DEFINITIONS, copyFile, listDirectory, moveFile, registerCodingTools } from '../src/tools/codingTools.js'
import { WorkspacePathResolver } from '../src/tools/pathSafety.js'
import { withTempWorkspace } from './support/tempWorkspace.js'

test('coding read tools declare read-only and concurrent execution; writers stay fail-closed', () => {
  const reg = new ToolRegistry()
  registerCodingTools(reg, new WorkspacePathResolver('.'))
  const reads = new Set(['list_directory', 'analyze_code_structure', 'create_diff', 'apply_diff', 'read_file', 'git_diff', 'git_status', 'git_log'])
  for (const { function: { name, description } } of CODING_TOOL_DEFINITIONS) {
    expect(description.length).toBeGreaterThan(240)
    expect(reg.capabilities(name)).toMatchObject({ readOnly: reads.has(name), concurrencySafe: reads.has(name), destructive: !reads.has(name) })
  }
})

test('copy merges trees while move replaces the destination; recursive * only matches direct children', () =>
  withTempWorkspace(async ({ dir, paths, write }) => {
    await write('source/incoming', 'new')
    await write('dest/existing', 'old')
    const args = { source: 'source', destination: 'dest', overwrite: true }
    await copyFile(args, paths)
    expect(await Bun.file(join(dir, 'dest', 'existing')).text()).toBe('old')
    expect(await listDirectory({ recursive: true }, paths)).not.toContain('dest/incoming')
    expect(await listDirectory({ pattern: '**', recursive: true }, paths)).toContain('dest/incoming')
    await moveFile(args, paths)
    expect(await Bun.file(join(dir, 'dest', 'existing')).exists()).toBe(false)
    expect(await Bun.file(join(dir, 'dest', 'incoming')).text()).toBe('new')
  }, 'xerxes-coding-audit-'))
