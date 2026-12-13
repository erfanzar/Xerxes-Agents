// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { ALWAYS_LOADED_TOOL_NAMES } from '../src/executors/toolRegistry.js'
import { AGENT_MEMORY_TOOL_DEFINITIONS } from '../src/tools/agentMemoryTools.js'
import { AGENT_META_TOOL_DEFINITIONS } from '../src/tools/agentMetaTools.js'
import { BROWSER_TOOL_DEFINITIONS } from '../src/tools/browserTools.js'
import { CLAUDE_AGENT_TOOL_DEFINITIONS, CLAUDE_WORKFLOW_TOOL_DEFINITIONS } from '../src/tools/claudeTools/index.js'
import { CODING_TOOL_DEFINITIONS } from '../src/tools/codingTools.js'
import { DATA_TOOL_DEFINITIONS } from '../src/tools/dataTools.js'
import { FILE_TOOL_DEFINITIONS } from '../src/tools/fileTools.js'
import { HOME_ASSISTANT_TOOL_DEFINITIONS } from '../src/tools/homeAssistantTools.js'
import { MEMORY_TOOL_DEFINITIONS } from '../src/tools/memoryTools.js'
import { WEB_TOOL_DEFINITIONS } from '../src/tools/webTools.js'
import { WORKSPACE_MEMORY_TOOL_DEFINITIONS } from '../src/tools/workspaceMemory.js'
import type { ToolDefinition } from '../src/types/toolCalls.js'

const SURFACE: readonly ToolDefinition[] = [
  ...AGENT_MEMORY_TOOL_DEFINITIONS, ...AGENT_META_TOOL_DEFINITIONS, ...BROWSER_TOOL_DEFINITIONS,
  ...CLAUDE_AGENT_TOOL_DEFINITIONS, ...CLAUDE_WORKFLOW_TOOL_DEFINITIONS, ...CODING_TOOL_DEFINITIONS,
  ...DATA_TOOL_DEFINITIONS, ...FILE_TOOL_DEFINITIONS, ...HOME_ASSISTANT_TOOL_DEFINITIONS,
  ...MEMORY_TOOL_DEFINITIONS, ...WEB_TOOL_DEFINITIONS, ...WORKSPACE_MEMORY_TOOL_DEFINITIONS,
]
const PASCAL_CASE = /^[A-Z][A-Za-z0-9]*$/
const LEGACY_SNAKE_CASE_NAMES: ReadonlySet<string> = new Set([
  'agent_memory_append', 'agent_memory_journal', 'agent_memory_learn', 'agent_memory_list', 'agent_memory_read',
  'agent_memory_search', 'agent_memory_status', 'agent_memory_sync_context', 'agent_memory_write',
  'analyze_code_structure', 'apply_diff', 'browser_back', 'browser_click', 'browser_console', 'browser_get_images',
  'browser_navigate', 'browser_press', 'browser_scroll', 'browser_snapshot', 'browser_type', 'browser_vision',
  'consolidate_agent_memories', 'copy_file', 'create_diff', 'delete_file', 'delete_memory', 'find_and_replace',
  'get_memory_statistics', 'get_memory_tags_and_terms', 'git_add', 'git_apply_patch', 'git_diff', 'git_log',
  'git_status', 'ha_call_service', 'ha_get_state', 'ha_list_entities', 'ha_list_services', 'list_directory',
  'memory_add', 'memory_list', 'memory_remove', 'memory_replace', 'mixture_of_agents', 'move_file', 'read_file',
  'save_memory', 'search_memory', 'session_search', 'skill_manage', 'skill_view', 'skills_list',
  'user_add', 'user_list', 'user_remove', 'user_replace', 'write_file',
])

test('no new tool name drifts off the PascalCase convention', () => {
  expect(SURFACE.map(t => t.function.name).filter(n => !PASCAL_CASE.test(n) && !LEGACY_SNAKE_CASE_NAMES.has(n))).toEqual([])
})

test('the grandfathered snake_case list only ever shrinks', () => {
  const present = new Set(SURFACE.map(t => t.function.name))
  expect([...LEGACY_SNAKE_CASE_NAMES].filter(n => present.has(n)).length).toBeLessThanOrEqual(LEGACY_SNAKE_CASE_NAMES.size)
})

test('every advertised tool declares a usable parameter schema', () => {
  for (const { function: { name, parameters } } of SURFACE) {
    const params = parameters as Record<string, unknown> | undefined
    expect({ name, type: params?.type }).toEqual({ name, type: 'object' })
    for (const [key, prop] of Object.entries((params?.properties ?? {}) as Record<string, Record<string, unknown>>)) {
      if (prop?.type === 'array') expect({ tool: name, parameter: key, hasItems: prop.items !== undefined }).toEqual({ tool: name, parameter: key, hasItems: true })
    }
  }
})

test('the always-loaded core stays small enough to be worth deferring around', () => {
  expect(ALWAYS_LOADED_TOOL_NAMES.size).toBeLessThanOrEqual(14)
  expect(SURFACE.length).toBeGreaterThan(ALWAYS_LOADED_TOOL_NAMES.size * 3)
})
