// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ToolRegistry } from '../../executors/toolRegistry.js'
import { WorkspacePathResolver } from '../pathSafety.js'
import { registerClaudeAgentTools, type ClaudeAgentToolsOptions } from './agentOps.js'
import { registerClaudeMcpTools, type ClaudeMcpToolsOptions } from './mcpOps.js'
import { registerClaudeNotebookTools } from './notebook.js'
import { registerClaudeRemoteTools, type ClaudeRemoteToolsOptions } from './remote.js'
import { registerClaudeSearchTools, type ClaudeSearchToolsOptions } from './search.js'
import { registerClaudeWorkflowTools, type ClaudeWorkflowToolsOptions } from './workflow.js'
export * from './agentOps.js'; export * from './mcpOps.js'; export * from './notebook.js'; export * from './remote.js'; export * from './search.js'; export * from './workflow.js'
export interface ClaudeCompatibilityToolsOptions {
  readonly agentId?: string; readonly agents?: ClaudeAgentToolsOptions; readonly mcp?: ClaudeMcpToolsOptions
  readonly notebookPaths?: WorkspacePathResolver; readonly remote?: ClaudeRemoteToolsOptions; readonly search?: ClaudeSearchToolsOptions; readonly workflow?: ClaudeWorkflowToolsOptions
}

export function registerClaudeCompatibilityTools(registry: ToolRegistry, o: ClaudeCompatibilityToolsOptions = {}): void {
  const id = o.agentId ?? 'default'
  if (o.agents !== undefined) registerClaudeAgentTools(registry, o.agents, id)
  if (o.mcp !== undefined) registerClaudeMcpTools(registry, o.mcp, id)
  if (o.remote !== undefined) registerClaudeRemoteTools(registry, o.remote, id)
  if (o.search !== undefined) registerClaudeSearchTools(registry, o.search, id)
  if (o.workflow !== undefined) registerClaudeWorkflowTools(registry, o.workflow, id)
  if (o.notebookPaths !== undefined) registerClaudeNotebookTools(registry, o.notebookPaths, id)
}

const STATIC_GAPS: readonly string[] = [
  'AgentTool isolation/worktree execution depends on a host-provided isolated subagent runner.', 'AwaitAgents supports terminal-agent status, timeout, and AbortSignal cancellation, but not Python session steer/user-input wakeups.',
  'CheckAgentMessages observes managed snapshot lifecycle/output changes; it does not receive Python-only per-tool streamed mailbox events.', 'PeekAgent exposes the managed snapshot but not Python-only current-tool, tool-call-count, or recent-stream diagnostics.',
  'ResetAgent restarts the existing managed handle rather than constructing a new Python SubAgentManager task object.', 'Plan and interaction mode state do not independently enforce a mutation gate; the host permission layer must apply that policy.',
  'Existing FileEditTool has workspace-safe exact replacement but does not yet reproduce Python fuzzy-whitespace replacement or unified-diff output.', 'Existing GlobTool and GrepTool intentionally use Bun workspace-safe search semantics rather than Python pathlib/ripgrep absolute-path output.',
  'Native worktree removal is limited to worktrees created by the current Bun runtime process.', 'Cron registration persists jobs, but a daemon must separately attach a CronScheduler runner and delivery target.',
]

export function claudeCompatibilityGaps(o: ClaudeCompatibilityToolsOptions = {}): readonly string[] {
  const cond: readonly [boolean, string][] = [
    [o.search?.lspAdapter === undefined, 'LSPTool requires a host-provided language-server adapter.'], [o.workflow?.userPromptManager === undefined, 'AskUserQuestionTool requires a host-provided UserPromptManager.'],
    [o.workflow?.planGenerator === undefined, 'PlanTool requires a host-provided WorkflowPlanGenerator backed by an LLM planner.'], [o.agents === undefined, 'Claude subagent tools require an attached SpawnedAgentManager.'],
    [o.mcp === undefined, 'Claude MCP tools require connected MCP clients supplied by the host.'], [o.remote?.remoteTriggers === undefined, 'RemoteTriggerTool requires explicitly configured remote endpoints.'],
    [o.remote?.cronStore === undefined, 'ScheduleCronTool requires an attached persistent JobStore.'],
  ]
  return Object.freeze([...STATIC_GAPS, ...cond.filter(([m]) => m).map(([, msg]) => msg)])
}
