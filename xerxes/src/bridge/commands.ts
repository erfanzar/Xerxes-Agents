// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const CATEGORIES = [
  'activity', 'session', 'config', 'tools', 'skills', 'info',
  'feedback', 'memory', 'voice', 'snapshots', 'messaging', 'exit',
] as const

export type CommandCategory = (typeof CATEGORIES)[number]
export type CommandSurface = 'all' | 'cli' | 'gateway'

export interface CommandDefinition {
  readonly aliases: readonly string[]
  readonly argsHint: string
  readonly category: CommandCategory
  readonly cliOnly: boolean
  readonly deprecated: boolean
  readonly description: string
  readonly examples: readonly string[]
  readonly gatewayOnly: boolean
  readonly name: string
}
export type CommandDef = CommandDefinition
export interface CommandListOptions { readonly category?: CommandCategory; readonly includeDeprecated?: boolean; readonly surface?: CommandSurface }
export interface CommandResolveOptions { readonly surface?: CommandSurface }

interface CommandOptions {
  readonly aliases?: readonly string[]; readonly argsHint?: string; readonly cliOnly?: boolean
  readonly deprecated?: boolean; readonly examples?: readonly string[]; readonly gatewayOnly?: boolean
}

const COMMAND_NAME = /^[a-z0-9][a-z0-9-]*$/
const TELEGRAM_COMMAND_NAME = /^[a-z0-9_]{1,32}$/

const cmd = (name: string, description: string, category: CommandCategory, opts: CommandOptions = {}): CommandDefinition => {
  const normalizedName = name.trim().toLowerCase()
  if (!COMMAND_NAME.test(normalizedName)) throw new TypeError('invalid command name: ' + name)
  if (!description.trim()) throw new TypeError('command description must not be empty')
  const aliases = [...(opts.aliases ?? [])].map(a => a.trim().toLowerCase())
  if (aliases.some(a => !a || /\s/.test(a))) throw new TypeError('command aliases must be non-empty single tokens')
  return Object.freeze({
    name: normalizedName, description, category, aliases: Object.freeze(aliases),
    argsHint: opts.argsHint ?? '', cliOnly: opts.cliOnly ?? false, gatewayOnly: opts.gatewayOnly ?? false,
    deprecated: opts.deprecated ?? false, examples: Object.freeze([...(opts.examples ?? [])]),
  })
}

export const COMMAND_REGISTRY: readonly CommandDefinition[] = Object.freeze([
  cmd('new', 'Start a fresh conversation', 'session', { aliases: ['reset'] }),
  cmd('clear', 'Clear the visible scrollback', 'session'),
  cmd('history', 'Show or search conversation history', 'session'),
  cmd('save', 'Save the session by name', 'session', { argsHint: '<name>' }),
  cmd('retry', 'Re-run the last turn', 'session'),
  cmd('retry-connection', 'Retry the last failed provider connection', 'session'),
  cmd('undo', 'Undo the last turn', 'session'),
  cmd('title', 'Generate or set the session title', 'session', { argsHint: '[title]' }),
  cmd('goal', 'Set or view the goal for a long-running task', 'activity', { argsHint: '[<objective>|clear|edit <objective>|pause|resume|milestone [<text>|clear]]' }),
  cmd('immortals', 'Coordinate a parallel multi-agent Immortals force on a shared message board or open the Immortals Board', 'activity', { aliases: ['swarm'], argsHint: '[<task>|board|status|channels|kill <name|all>|stop]' }),
  cmd('branch', 'Fork this session through a completed retained turn or its current end', 'session', { argsHint: '[--through-turn N] [label]' }),
  cmd('branches', 'List branches of this session', 'session'),
  cmd('compact', 'Compress the conversation', 'session', { aliases: ['compress'] }),
  cmd('rollback', 'Preview or restore filesystem to a snapshot', 'snapshots', { argsHint: '[diff <id>|apply <id> <revision>|<id>]' }),
  cmd('remove-memory', 'Wipe ALL Xerxes agent memory (global)', 'memory'),
  cmd('remove-history', 'Wipe ALL saved chat history and snapshots (global)', 'memory'),
  cmd('snapshot', 'Take a filesystem snapshot', 'snapshots', { argsHint: '[label]' }),
  cmd('snapshots', 'List filesystem snapshots', 'snapshots'),
  cmd('stop', 'Cancel the in-flight tool call', 'session', { aliases: ['cancel'] }),
  cmd('cancel-all', 'Cancel every queued action', 'session'),
  cmd('background', 'Detach the current chat into Agent View', 'session', { aliases: ['bg'], argsHint: '[prompt]', cliOnly: true }),
  cmd('btw', 'Ask an ephemeral side question without interrupting or polluting the conversation', 'session', { aliases: ['side'], argsHint: '[--model <model>] [question]' }),
  cmd('queue', 'Show or manage queued prompts', 'session', { cliOnly: true }),
  cmd('status', 'Show platform / session status', 'info'),
  cmd('resume', 'Resume a saved session', 'session', { argsHint: '<id|name>' }),
  cmd('steer', 'Course-correct mid-stream', 'session', { cliOnly: true }),
  cmd('config', 'Inspect runtime config or edit agents/MCP/LSP settings', 'config', { argsHint: '[agents|mcp|lsp]' }),
  cmd('model', 'List provider models or switch model', 'config', { argsHint: '[provider:model]' }),
  cmd('provider', 'Setup or switch provider profile', 'config'),
  cmd('sampling', 'Get or set sampling params', 'config'),
  cmd('local-model', "Show the active model's settings card and what overrides it", 'config', { aliases: ['bonsai'] }),
  cmd('personality', 'Choose a SOUL.md preset', 'config', { argsHint: '[name]' }),
  cmd('statusbar', 'Toggle the status bar', 'config', { cliOnly: true }),
  cmd('verbose', 'Toggle verbose event logging', 'config', { cliOnly: true }),
  cmd('yolo', 'Toggle accept-all permissions mode', 'config'),
  cmd('reasoning', 'Pick thinking effort from the levels this model supports', 'config', { aliases: ['thinking', 'effort'], argsHint: '[level]' }),
  cmd('fast', 'Use the aux model for the next turn', 'config'),
  cmd('skin', 'Change theme/skin', 'config', { argsHint: '[name]', cliOnly: true }),
  cmd('voice', 'Toggle voice mode', 'voice', { argsHint: 'on|off|play', cliOnly: true }),
  cmd('permissions', 'View / set permission mode', 'config'),
  cmd('debug', 'Toggle debug output', 'config', { cliOnly: true }),
  cmd('acp', 'Connect or manage external ACP agents (Claude Code, Antigravity, or custom stdio ACP)', 'tools', { argsHint: '[list|status|catalog|use <claude-code|antigravity|xerxes>|model <id>|mode <id>|thinking <level>|config <id> <value>|disconnect]' }),
  cmd('mcp', 'Inspect MCP connection health or reconnect a server', 'tools', { argsHint: '[status|reconnect <name>]' }),
  cmd('lsp', 'Inspect language-server health or release a workspace host', 'tools', { argsHint: '[status|release <name>]' }),
  cmd('tools', 'Inspect registered tools and session exposure', 'tools'),
  cmd('toolsets', 'List configured toolsets', 'tools'),
  cmd('skills', 'List, inspect or trust skills and project commands', 'skills', { argsHint: '[list|inspect <name>|diagnostics|lint|trust <name>]' }),
  cmd('xerxes', 'Learn from this task on Desktop or review reflection proposals and lessons', 'skills', { argsHint: '[help|learn <skill-name>|proposals|show <id> [--json]|approve <id> [reason]|reject <id> <reason>|lessons [cue|share|sync|approve <id> [reason]|reject <id> <reason>|rollback <id> <reason>]|improve …]' }),
  cmd('xerxes-sync', 'Sync lessons, project memory and skills through the project .xerxes/ folder', 'skills', { argsHint: '[lessons|memory|skills] [skill <name>] [--dry-run]' }),
  cmd('skill', 'Invoke a skill by name', 'skills', { argsHint: '<name>' }),
  cmd('skill-create', 'Scaffold a new skill directory', 'skills', { argsHint: '<name>' }),
  cmd('loop', 'Manage bounded follow-ups for this conversation', 'activity', { argsHint: '[list|pause|resume|cancel|run <id>]' }),
  cmd('runs', 'Inspect run history and unread results', 'activity', { argsHint: '[list|unread|inspect <id>|ack <id> <revision>]' }),
  cmd('activity', 'Inspect background shells, watches and schedules', 'activity'),
  cmd('monitors', 'Create and inspect terminal, file, WebSocket and webhook watches', 'activity', { argsHint: '[list|stop <id>]' }),
  cmd('schedules', 'Create and manage workspace schedules', 'activity', { argsHint: '[list|add|pause|resume|run|remove|legacy|migrate]' }),
  cmd('cron', 'Manage scheduled tasks', 'tools', { argsHint: 'list|add|remove|run' }),
  cmd('reload', 'Rediscover agents, skills, commands and tools', 'tools'),
  cmd('reload-mcp', 'Reload MCP servers', 'tools'),
  cmd('browser', 'Manage browser sessions', 'tools'),
  cmd('plugins', 'List registered plugins or inspect sources and capabilities', 'tools', { argsHint: '[list|inspect <name>]' }),
  cmd('init', 'Inspect the repo and create instructions, specialists, skills and commands', 'tools', { argsHint: '[focus or additional instructions]' }),
  cmd('channels', 'List/enable/disable channel gateways', 'tools', { argsHint: '[list|enable <name>|disable <name>]' }),
  cmd('providers', 'Manage provider profiles', 'config', { argsHint: '[list|use <name>|add …|remove <name>]' }),
  cmd('worktree', 'Create a git worktree for this session', 'tools', { argsHint: 'create [name]' }),
  cmd('creator-trace', 'Show the declarative-forge trace for this session', 'tools'),
  cmd('workspace', 'Inspect or initialize project .agents workspace', 'tools', { argsHint: '[status|init]' }),
  cmd('soul', 'Show or edit SOUL.md', 'tools'),
  cmd('agents', 'List or select sub-agents', 'activity'),
  cmd('machine', 'Open a saved remote workspace over SSH', 'tools'),
  cmd('custom-agents', 'Create and edit project specialists in the TUI', 'config'),
  cmd('forge', 'Manage reusable text-template packages', 'tools'),
  cmd('file', 'Preview a workspace text file', 'tools', { argsHint: '<path>' }),
  cmd('undo-edits', 'Reverse recorded agent edits after review', 'tools', { argsHint: '<path|--all> [--confirm]' }),
  cmd('help', 'Show help', 'info', { aliases: ['?'] }),
  cmd('features', 'Explore capabilities, entry points and current limitations', 'info'),
  cmd('commands', 'List every available command', 'info'),
  cmd('restart', 'Restart the agent process', 'info'),
  cmd('usage', 'Show token, cost & subscription usage', 'info'),
  cmd('insights', 'Show usage analytics', 'info', { argsHint: '[--days N]' }),
  cmd('platforms', 'List configured messaging platforms', 'info'),
  cmd('paste', 'Paste from clipboard', 'info', { cliOnly: true }),
  cmd('image', 'Attach a clipboard image to the next message', 'info', { cliOnly: true }),
  cmd('update', 'Update Xerxes', 'info'),
  cmd('cost', 'Show running cost', 'info'),
  cmd('context', 'Inspect context layers, pin memory and exclude stale recall', 'info'),
  cmd('doctor', 'Diagnose configuration', 'info'),
  cmd('memory', 'Manage memory backends', 'memory', { argsHint: 'backend list|use NAME|status' }),
  cmd('feedback', 'Give compaction / behavior feedback', 'feedback'),
  cmd('nudge', 'Toggle proactive nudges', 'feedback', { argsHint: 'on|off' }),
  cmd('budget', 'Set or show per-session budget', 'feedback', { argsHint: 'set <amount>' }),
  cmd('exit', 'Quit', 'exit', { aliases: ['quit', 'q'] }),
])

const commandByToken = new Map<string, CommandDefinition>()
for (const def of COMMAND_REGISTRY) {
  if (commandByToken.has(def.name)) throw new TypeError('duplicate command name: ' + def.name)
  commandByToken.set(def.name, def)
  for (const alias of def.aliases) {
    if (commandByToken.has(alias)) throw new TypeError('duplicate command alias: ' + alias)
    commandByToken.set(alias, def)
  }
}

export function listCommands(options: CommandCategory | CommandListOptions = {}): CommandDefinition[] {
  const r = typeof options === 'string' ? { category: options } : options
  const surface = r.surface ?? 'all'
  return COMMAND_REGISTRY.filter(d => (r.category === undefined || d.category === r.category) && ((r.includeDeprecated ?? true) || !d.deprecated) && commandAvailableOnSurface(d, surface))
}

export function resolveCommand(text: string, options: CommandResolveOptions = {}): CommandDefinition | undefined {
  const token = ((text.trim().replace(/^\/+/, '').split(/\s+/, 1)[0] ?? '').split('@', 1)[0] ?? '').toLowerCase()
  const def = token ? commandByToken.get(token) : undefined
  return def && commandAvailableOnSurface(def, options.surface ?? 'all') ? def : undefined
}

export function commandAvailableOnSurface(def: CommandDefinition, surface: CommandSurface): boolean {
  return surface === 'all' ? true : surface === 'cli' ? !def.gatewayOnly : !def.cliOnly
}

export function normalizeTelegramCommandName(name: string): string | undefined {
  const normalized = (name.trim().replace(/^\/+/, '').split('@', 1)[0] ?? '').toLowerCase().replaceAll('-', '_')
  return TELEGRAM_COMMAND_NAME.test(normalized) ? normalized : undefined
}

export function telegramBotCommands(commands: Iterable<CommandDefinition> = COMMAND_REGISTRY): Array<{ readonly command: string; readonly description: string }> {
  const result: Array<{ readonly command: string; readonly description: string }> = []
  const seen = new Set<string>()
  for (const def of commands) {
    if (def.cliOnly) continue
    const name = normalizeTelegramCommandName(def.name)
    if (!name || seen.has(name)) continue
    seen.add(name)
    result.push({ command: name, description: def.description.slice(0, 256) })
  }
  return result
}
