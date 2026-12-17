// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { workerCoreToolOptions } from '../src/daemon/swarmHost.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { LEGACY_FILE_TOOL_DUPLICATES, registerCoreTools } from '../src/tools/index.js'

const MAIN_FILE_TOOLS = ['ReadFile', 'WriteFile', 'FileEditTool', 'ApplyPatchTool', 'GlobTool', 'GrepTool', 'ListDir']
// Each group is one job; a worker must see exactly one tool per job.
const OVERLAPS: readonly (readonly string[])[] = [
  ['ReadFile', 'read_file'], ['WriteFile', 'write_file'], ['ListDir', 'list_directory'],
  ['FileEditTool', 'find_and_replace'], ['ApplyPatchTool', 'git_apply_patch'],
]

const names = (legacy: boolean | undefined): Set<string> => {
  const registry = new ToolRegistry({ onDuplicateRegistration: () => undefined })
  registerCoreTools(registry, {
    workspaceRoot: mkdtempSync(join(tmpdir(), 'xerxes-worker-tools-')), includeCodingTools: true,
    includeWebTools: false, ...(legacy === undefined ? {} : { includeLegacyFileTools: legacy }),
  })
  return new Set(registry.definitions().map(d => d.function.name))
}

test('a swarm worker registry has one file-tool set: the main-agent tools, no legacy duplicates', () => {
  const worker = names(false)
  for (const tool of MAIN_FILE_TOOLS) expect(worker.has(tool)).toBe(true)
  for (const tool of LEGACY_FILE_TOOL_DUPLICATES) expect(worker.has(tool)).toBe(false)
  for (const group of OVERLAPS) expect(group.filter(t => worker.has(t))).toHaveLength(1)
  // Non-overlapping coding tools stay available to workers.
  for (const tool of ['git_status', 'git_diff', 'copy_file', 'move_file', 'delete_file']) expect(worker.has(tool)).toBe(true)
})

test('other includeCodingTools callers keep the legacy set unless they opt out', () => {
  const legacy = names(undefined)
  for (const tool of LEGACY_FILE_TOOL_DUPLICATES) expect(legacy.has(tool)).toBe(true)
})

test('the swarm host worker options build a registry with one file-tool set', () => {
  const registry = new ToolRegistry({ onDuplicateRegistration: () => undefined })
  const workspace = mkdtempSync(join(tmpdir(), 'xerxes-worker-host-'))
  registerCoreTools(registry, { ...workerCoreToolOptions(workspace), includeWebTools: false })
  const worker = new Set(registry.definitions().map(d => d.function.name))
  for (const tool of MAIN_FILE_TOOLS) expect(worker.has(tool)).toBe(true)
  for (const tool of LEGACY_FILE_TOOL_DUPLICATES) expect(worker.has(tool)).toBe(false)
  for (const group of OVERLAPS) expect(group.filter(t => worker.has(t))).toHaveLength(1)
})
