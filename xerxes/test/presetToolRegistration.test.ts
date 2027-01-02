// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { loadAgentDefinitions } from '../src/agents/definitions.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { registerGoogleTools } from '../src/mcp/googleTools.js'
import { registerCoreTools } from '../src/tools/index.js'

const HOST_REGISTERED_TOOLS = new Set([
  'AgentTool', 'AwaitAgents', 'CheckAgentMessages', 'EnterWorktreeTool', 'ExitWorktreeTool', 'HandoffTool',
  'NotebookEditTool', 'PeekAgent', 'PlanTool', 'ResetAgent', 'SendMessageTool', 'SpawnAgents', 'TaskCreateTool',
  'TaskGetTool', 'TaskListTool', 'TaskOutputTool', 'TaskStopTool', 'TaskUpdateTool', 'Workflow', 'SkillTool',
  'ArtifactTool', 'TodoWriteTool', 'ToolSearchTool', 'AskUserQuestionTool',
  'SetInteractionModeTool', 'EnterPlanModeTool', 'ExitPlanModeTool', 'get_goal', 'create_goal', 'update_goal',
  'manage_schedule', 'list_schedules', 'monitor_terminal', 'monitor_file', 'monitor_websocket',
  'list_monitor_sources', 'monitor_webhook', 'list_monitors', 'stop_monitor',
  'agent_memory_append', 'agent_memory_journal', 'agent_memory_list', 'agent_memory_read', 'agent_memory_search',
  'agent_memory_status', 'agent_memory_write', 'RememberAboutUser', 'lesson_list', 'lesson_recall', 'skill_view', 'skills_list',
  'pty_close', 'pty_list', 'pty_open', 'pty_write', 'computer_use', 'AskAdvisor', 'GoogleSearch',
  'generate_image', 'vision_analyze', 'text_to_speech', 'transcribe_audio',
  'AgentPresetInspectTool', 'AgentPresetTool', 'CreatorRuntimeTool',
  'agent_message', 'goal_set', 'model_set', 'notify_user', 'task_digest', 'task_search', 'task_start',
  'task_steer', 'task_stop', 'task_tail', 'tasks_list', 'workspace_list',
])

// cli/daemon.ts registers these only for a local macOS Desktop daemon outside local-only mode.
// Read the names from the real registrar so a renamed or added Google tool is not silently allowed.
const googleHostToolNames = () => {
  const reg = new ToolRegistry()
  registerGoogleTools(reg, async () => { throw new Error('not called') })
  return new Set(reg.definitions().map(d => d.function.name))
}

const coreToolNames = () => {
  const reg = new ToolRegistry()
  registerCoreTools(reg, { workspaceRoot: '/workspace' })
  return new Set(reg.definitions().map(d => d.function.name))
}

test('every tool a shipped preset names is registered by core tools or a declared host port', () => {
  const core = coreToolNames(), google = googleHostToolNames(), unknown: string[] = []
  for (const [name, def] of loadAgentDefinitions({ cwd: '/nonexistent-xerxes-preset-probe' })) {
    if (def.source !== 'built-in') continue
    for (const tool of [...def.tools, ...(def.allowedTools ?? [])]) {
      if (!tool.endsWith('*') && !core.has(tool) && !HOST_REGISTERED_TOOLS.has(tool) && !google.has(tool)) unknown.push(`${name}: ${tool}`)
    }
  }
  expect(unknown).toEqual([])
})

test('host-registered tool names are not also core tools, so the list stays honest', () => {
  const core = coreToolNames()
  expect([...HOST_REGISTERED_TOOLS].filter(n => core.has(n))).toEqual([])
  expect([...googleHostToolNames()].filter(n => core.has(n) || HOST_REGISTERED_TOOLS.has(n))).toEqual([])
})
