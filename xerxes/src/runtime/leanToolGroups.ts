// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Lean tool areas, shared by the lean catalog and lean ToolSearchTool results. No imports, so any layer can use it. */
interface LeanToolGroup { readonly label: string; readonly names?: readonly string[]; readonly pattern?: RegExp }
// First match wins. Every unmatched name lands in "other", so no permitted tool is ever left out.
const LEAN_TOOL_GROUPS: readonly LeanToolGroup[] = Object.freeze([
  { label: 'ask the user (a question with optional choices)', names: ['AskUserQuestionTool', 'ask_user', 'clarify'] },
  { label: 'desktop control (see the screen, click, type, use apps)', names: ['computer_use'], pattern: /^(?:browser|cua)/iu },
  { label: 'web (search, read pages, call APIs, feeds)', names: ['WebScraper', 'APIClient', 'RSSReader', 'URLAnalyzer', 'DuckDuckGoSearch', 'GoogleSearch'], pattern: /^(?:web[._]|google)/iu },
  { label: 'memory (remember and recall facts across sessions)', pattern: /memor/iu },
  { label: 'helper agents and team (delegate, run in parallel, coordinate)', names: ['AgentTool', 'SpawnAgents', 'AwaitAgents', 'PeekAgent', 'ResetAgent', 'SendMessageTool', 'CheckAgentMessages', 'HandoffTool', 'PlanTool', 'Workflow', 'swarm', 'post_message', 'read_board', 'swarm_wait', 'list_available_models', 'AskAdvisor'], pattern: /^Task[A-Za-z]*Tool$|agent/iu },
  { label: 'skills, plugins and project setup', names: ['SkillTool', 'create_project_setup', 'PluginManageTool'], pattern: /^plugin_|forge|preset|skill/iu },
  { label: 'schedules and watchers (timers, recurring jobs, watch files, terminals, feeds)', names: ['schedule', 'manage_schedule', 'list_schedules', 'manage_task', 'list_monitors', 'stop_monitor', 'list_monitor_sources', 'read_terminal_output'], pattern: /^monitor_|schedul/iu },
  { label: 'planning (todo list, documents, modes, goals)', names: ['TodoWriteTool', 'ArtifactTool', 'EnterPlanModeTool', 'ExitPlanModeTool', 'SetInteractionModeTool'], pattern: /goal/iu },
  { label: 'files and code (list, outline, patch, copy, move, delete, worktrees)', names: ['AppendFile', 'ListDir', 'FileOutlineTool', 'ApplyPatchTool', 'NotebookEditTool', 'copy_file', 'move_file', 'delete_file', 'analyze_code_structure', 'create_diff', 'apply_diff', 'EnterWorktreeTool', 'ExitWorktreeTool', 'ReadFile', 'WriteFile', 'FileEditTool', 'GlobTool', 'GrepTool'], pattern: /^lsp|file|diff/iu },
  { label: 'data (JSON, CSV, text, dates, encodings, Excel)', names: ['JSONProcessor', 'CSVProcessor', 'TextProcessor', 'DataConverter', 'DateTimeProcessor'], pattern: /^Xlsx/u },
  { label: 'commands (background jobs, interactive terminals)', names: ['exec_command', 'check_command', 'kill_command', 'list_commands', 'write_stdin'], pattern: /^pty_/u },
  { label: 'git (status, diff, log, stage)', pattern: /^git_/u },
  { label: 'images and media', pattern: /image|media|audio|video|speech/iu },
  { label: 'connected (MCP) tools', pattern: /^mcp_/u },
])
const OTHER = 'other'
const LEAN_SEARCH_TOOL = 'ToolSearchTool'

export const byCodePoint = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0)

/** The area a tool belongs to in the lean catalog. */
export function leanToolAreaLabel(name: string): string {
  return LEAN_TOOL_GROUPS.find(g => g.names?.includes(name) || g.pattern?.test(name))?.label ?? OTHER
}

/** Unique names, sorted by code point, minus ToolSearchTool itself. */
export const leanCatalogNames = (names: readonly string[]): string[] =>
  [...new Set(names.filter(n => n && n !== LEAN_SEARCH_TOOL))].sort(byCodePoint)

/** One "- area: names" line per non-empty area, in fixed area order. Deterministic for a given set of names. */
export function leanToolAreaLines(names: readonly string[]): string[] {
  const buckets = new Map<string, string[]>()
  for (const name of leanCatalogNames(names)) {
    const label = leanToolAreaLabel(name)
    buckets.set(label, [...(buckets.get(label) ?? []), name])
  }
  return [...LEAN_TOOL_GROUPS.map(g => g.label), OTHER].filter(l => buckets.has(l)).map(l => `- ${l}: ${buckets.get(l)!.join(', ')}`)
}

/** The one example the lean catalog and search results show: list_commands when loadable, else the first name. */
export function leanSearchExample(names: readonly string[], short = false): string | undefined {
  const sorted = leanCatalogNames(names)
  const name = sorted.includes('list_commands') ? 'list_commands' : sorted[0]
  return name === undefined ? undefined : `ToolSearchTool {"query":"${name}"}${short ? '' : ` loads ${name}`}`
}

/** Lean ToolSearchTool result when nothing new loaded: never imply the current list is everything. */
export function leanNothingMatchedNote(loadable: readonly string[], visible: readonly string[]): string {
  const shown = new Set(visible), hidden = leanCatalogNames(loadable).filter(n => !shown.has(n))
  if (!hidden.length) return `Nothing new matched your query, and every tool you can use is already in your tool list: ${visible.join(', ')}.`
  return [
    'Nothing new matched your query. Your tool list is not everything you can use: these tools load by exact name, by area:',
    ...leanToolAreaLines(hidden),
    `Call ToolSearchTool again with one of these exact names, e.g. ${leanSearchExample(hidden)}; then call it.`,
  ].join('\n')
}
