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
  { label: 'data (JSON, CSV, text, dates, encodings, Excel, Word, PowerPoint, PDF)', names: ['JSONProcessor', 'CSVProcessor', 'TextProcessor', 'DataConverter', 'DateTimeProcessor', 'PdfWriter', 'PdfEditor', 'DocxWriter', 'SlidesWriter', 'OfficeEditor'], pattern: /^Xlsx/u },
  { label: 'commands (background jobs, interactive terminals)', names: ['exec_command', 'check_command', 'kill_command', 'list_commands', 'write_stdin'], pattern: /^pty_/u },
  { label: 'git (status, diff, log, stage)', pattern: /^git_/u },
  { label: 'images and media', pattern: /image|media|audio|video|speech/iu },
  { label: 'connected (MCP) tools', pattern: /^mcp_/u },
])
const OTHER = 'other'
const LEAN_SEARCH_TOOL = 'ToolSearchTool'

// Visibility hints only. Prefer discovery to guessing from keywords in code, quotes, or instructions about a tool.
const DIRECT_READS = ['list_commands', 'ListDir', 'list_schedules', 'list_monitors', 'git_status', 'pty_list']
export function leanDirectRead(request: string): string | undefined {
  if (!request || request.length > 512 || /["“”`]|\b(?:not|never|without|avoid|instead|if|unless|example|quote|don't|don’t)\b/iu.test(request)) return
  // A capabilities question can be followed by an independent action. Only consider a complete final request.
  const action = request.trim().toLowerCase().split(/[.?!,;]\s+(?:and )?then\s+/u).at(-1)!
    .replace(/^(?:(?:can|could|would) you )?(?:please )?/u, '').replace(/[.!?]+$/u, '')
    .replace(/ (?:and (?:report|show|return) (?:its |the )?(?:results?|output)|and tell me what is running)$/u, '')
    .replace(/ (?:now|please|in this session|for this session)$/u, '')
  const exact = action.replace(/^(?:call|run|use|invoke) (?:the )?/u, '').replace(/ tool$/u, '')
  const named = DIRECT_READS.find(name => name.toLowerCase() === exact)
  if (named) return named
  const question = action.replace(/^tell me /u, '')
  if (/^(?:what|which) background (?:commands|jobs) (?:(?:are|is)|(?:this session|you) (?:currently )?(?:has|have)) (?:currently )?(?:running|active)$/u.test(question)
    || /^(?:what|which) (?:commands|jobs) are (?:currently )?running in the background$/u.test(question)) return 'list_commands'
  const list = /^(?:list|show|display|enumerate|check) (?:me )?(?:all )?(?:the |my )?(?:active |running |current )?(.+)$/u.exec(action)?.[1]
  switch (list) {
    case 'background jobs': case 'background commands': return 'list_commands'
    case 'files in this directory': case 'files in the current directory': case 'directory contents': return 'ListDir'
    case 'schedules': case 'scheduled jobs': return 'list_schedules'
    case 'monitors': return 'list_monitors'
    case 'git status': return 'git_status'
    case 'pty sessions': return 'pty_list'
    default: return undefined
  }
}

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
