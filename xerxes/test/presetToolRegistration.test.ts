// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { loadAgentDefinitions } from '../src/agents/definitions.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { registerCoreTools } from '../src/tools/index.js'

/**
 * Tools a shipped preset may name that registerCoreTools does not register on
 * its own, because a host port (daemon, Hub supervisor, creator, advisor
 * profile, env credential) must be attached first. Adding a name here is a
 * claim that production registers it; check its register* call has a caller
 * outside xerxes/test. DuckDuckGoSearch sat in every allow-list for a long
 * time with no production registration, and nothing failed.
 */
const HOST_REGISTERED_TOOLS = new Set([
  // Agent orchestration and workflow (claudeTools/agentOps, workflow, notebook).
  'AgentTool', 'AwaitAgents', 'CheckAgentMessages', 'EnterWorktreeTool', 'ExitWorktreeTool', 'HandoffTool',
  'NotebookEditTool', 'PeekAgent', 'PlanTool', 'ResetAgent', 'SendMessageTool', 'SpawnAgents', 'TaskCreateTool',
  'TaskGetTool', 'TaskListTool', 'TaskOutputTool', 'TaskStopTool', 'TaskUpdateTool', 'Workflow', 'SkillTool',
  'ArtifactTool', 'TodoWriteTool', 'ToolSearchTool', 'AskUserQuestionTool',
  // Modes, goals, schedules and monitors (runtime/interactionModeTool, goalTools, scheduleTools, monitorTools).
  'SetInteractionModeTool', 'EnterPlanModeTool', 'ExitPlanModeTool', 'get_goal', 'create_goal', 'update_goal',
  'manage_schedule', 'list_schedules', 'monitor_terminal', 'monitor_file', 'monitor_websocket',
  'list_monitor_sources', 'monitor_webhook', 'list_monitors', 'stop_monitor',
  // Memory, lessons and skills (agentMemoryTools, lessonTools, agentMetaTools).
  'agent_memory_append', 'agent_memory_journal', 'agent_memory_list', 'agent_memory_read', 'agent_memory_search',
  'agent_memory_status', 'agent_memory_write', 'lesson_list', 'lesson_recall', 'skill_view', 'skills_list',
  // Host-attached ports: PTY manager, computer use, advisor profile, Google CSE env credentials.
  'pty_close', 'pty_list', 'pty_open', 'pty_write', 'computer_use', 'AskAdvisor', 'GoogleSearch',
  // XERXES_MEDIA_* env credentials & image generation (mediaToolsFromEnv, imageGen).
  'generate_image', 'vision_analyze', 'text_to_speech', 'transcribe_audio',
  // Creator mode (agentPresets, creatorForge).
  'AgentPresetInspectTool', 'AgentPresetTool', 'CreatorRuntimeTool',
  // Hub supervisor (hub/supervisor/schemas.ts providerName).
  'agent_message', 'goal_set', 'model_set', 'notify_user', 'task_digest', 'task_search', 'task_start',
  'task_steer', 'task_stop', 'task_tail', 'tasks_list', 'workspace_list',
])

test('every tool a shipped preset names is registered by core tools or a declared host port', () => {
  const registry = new ToolRegistry()
  registerCoreTools(registry, { workspaceRoot: '/workspace' })
  const core = new Set(registry.definitions().map(definition => definition.function.name))
  const definitions = loadAgentDefinitions({ cwd: '/nonexistent-xerxes-preset-probe' })
  const unknown: string[] = []
  for (const [name, definition] of definitions) {
    if (definition.source !== 'built-in') continue
    for (const tool of [...definition.tools, ...(definition.allowedTools ?? [])]) {
      if (tool.endsWith('*') || core.has(tool) || HOST_REGISTERED_TOOLS.has(tool)) continue
      unknown.push(`${name}: ${tool}`)
    }
  }
  expect(unknown).toEqual([])
})

test('host-registered tool names are not also core tools, so the list stays honest', () => {
  const registry = new ToolRegistry()
  registerCoreTools(registry, { workspaceRoot: '/workspace' })
  const core = new Set(registry.definitions().map(definition => definition.function.name))
  expect([...HOST_REGISTERED_TOOLS].filter(name => core.has(name))).toEqual([])
})
