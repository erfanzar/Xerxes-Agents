// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { BrowserManageResponse } from '../../../gatewayTypes.js'
import type { OverlayState } from '../../interfaces.js'
import { patchOverlayState } from '../../overlayStore.js'
import { getSpawnHistory, setDiffPair, type SpawnSnapshot } from '../../spawnHistoryStore.js'
import { runNativeSlash } from '../nativeSlash.js'
import type { SlashCommand } from '../types.js'
import { type CommandMeta, nativeCmd, nativeUnavailable, overlayCmd, panelOrNative, rpcCall, words } from './helpers.js'

const CONFIG_OVERLAYS: Record<string, Partial<OverlayState>> = {
  '': { agentSettings: true }, agents: { agentSettings: true }, lsp: { lspSettings: true }, mcp: { mcpSettings: true }
}
const SKILL_SUB_TITLES: Record<string, string> = {
  inspect: 'Skill inspection', trust: 'Trust skill', diagnostics: 'Skill diagnostics',
  search: 'Skills', install: 'Skills', browse: 'Skills', lint: 'Skills'
}
const openAgents = (idx = 0) => patchOverlayState({ agents: true, agentsInitialHistoryIndex: idx, agentsInspectId: null })
const PANEL_OR_NATIVE_SPECS: [string, string, Partial<OverlayState>, string, CommandMeta][] = [
  ['loop', 'manage bounded follow-ups for this conversation', { loops: true, schedules: false }, 'Follow-ups', { group: 'activity' }],
  ['workspaces', 'review retained agent workspaces [list|after <cursor>|inspect <id>]', { workspaces: true }, 'Agent workspaces', { group: 'activity' }],
  ['schedules', 'manage workspace schedules [list|add|pause|resume|run|remove|legacy|migrate]', { schedules: true, loops: false }, 'Schedules', { group: 'activity' }],
  ['monitors', 'create and inspect terminal, file, WebSocket and webhook watches', { monitors: true }, 'Monitors', { group: 'activity' }],
  ['runs', 'inspect durable runs and unread results [list|unread|inspect|ack]', { runs: true }, 'Runs', { group: 'activity' }],
  ['xerxes', 'open the review overlay; /xerxes help lists typed subcommands', { learning: true }, 'Xerxes review', { group: 'skills' }]
]
const NATIVE_SPECS: [string, string, string, (CommandMeta & { cmd?: string; fixed?: boolean })?][] = [
  ['mcp', 'inspect MCP health [status|reconnect <name>]', 'MCP connections'],
  ['lsp', 'inspect workspace language servers [status|release <name>]', 'Language servers'],
  ['hooks', 'inspect hooks [list|preview <event> [tool-name]|failures [event]]', 'Hooks'],
  ['stop', 'cancel the active native turn', 'Stop', { fixed: true }],
  ['reload-mcp', 'reconnect native MCP servers', 'Reload MCP', { aliases: ['reload_mcp'] }],
  ['reload', 'reload native runtime configuration and rediscover skills', 'Reload', { fixed: true }],
  ['reload-skills', 'rediscover native skills by reloading the runtime', 'Reload', { aliases: ['reload_skills'], cmd: 'reload', fixed: true }],
  ['xerxes-sync', 'sync lessons, project memory and skills through the project .xerxes/ folder [lessons|memory|skills] [skill <name>] [--dry-run]', 'Project sync', { group: 'skills' }],
  ['boundary', 'data boundary: show, switch off|private|hybrid|cloud, or `log` what left the machine', 'Data boundary'],
  ['sources', 'list or clear the research sources this session recorded', 'Sources'],
  ['route', 'routing status, or `explain [kind] [--private]` which route a step would take', 'Routing'],
  ['plans', 'list, show or remove saved hybrid plans', 'Plans'],
  ['calibration', 'measured outcomes per strategy for a workload on this hardware', 'Calibration']
]

export const opsCommands: SlashCommand[] = [
  { name: 'artifacts', aliases: ['artifact'], group: 'session', help: 'browse and read session and goal artifacts [id-or-name]', run: arg => patchOverlayState({ artifacts: arg.trim() || true }) },
  overlayCmd('context', 'inspect context, pin memory and exclude stale recall', { contextInspector: true }, { group: 'info', rejectArgs: 'trim' }),
  overlayCmd('activity', 'inspect background shells, watches and schedules; stop or pause work', { activity: true }, { group: 'activity' }),
  ...PANEL_OR_NATIVE_SPECS.map(s => panelOrNative(...s)),
  ...NATIVE_SPECS.map(s => nativeCmd(...s)),
  {
    name: 'snapshots', group: 'session', help: 'browse snapshot timeline [list]',
    run: (arg, ctx) => { const s = arg.trim(); !s ? patchOverlayState({ snapshots: true }) : s === 'list' ? runNativeSlash(ctx, 'snapshots', 'Snapshots') : ctx.transcript.sys('usage: /snapshots [list]') }
  },
  {
    name: 'config', group: 'config', help: 'configure agents, MCP or LSP servers [agents|mcp|lsp]',
    run: (arg, ctx) => { const p = CONFIG_OVERLAYS[arg.trim()]; p ? patchOverlayState(p) : runNativeSlash(ctx, 'config', 'Runtime configuration') }
  },
  {
    name: 'browser', help: 'manage a live Chromium CDP connection [connect|disconnect|status]',
    run: (arg, ctx) => {
      const [rawAction = 'status', ...rest] = words(arg), action = rawAction.toLowerCase()
      if (!['connect', 'disconnect', 'status'].includes(action)) return ctx.transcript.sys('usage: /browser [connect <http(s)://host:port|ws(s)://…>|disconnect|status]')
      const url = action === 'connect' ? rest.join(' ').trim() : undefined
      if (action === 'connect' && !url) return ctx.transcript.sys('usage: /browser connect <http(s)://host:port|ws(s)://browser-endpoint>')
      if (url) ctx.transcript.sys(`checking Chromium-family browser remote debugging at ${url}...`)
      rpcCall<BrowserManageResponse>(ctx, 'browser.manage', { action, ...(url ? { url } : {}) }, r => {
        if (action === 'status') return ctx.transcript.sys(r.connected ? `browser connected: ${r.url || '(url unavailable)'}` : 'browser not connected (run /browser connect <CDP endpoint>)')
        if (action === 'disconnect') return ctx.transcript.sys('browser disconnected')
        if (r.connected) for (const line of ['Browser connected to live Chromium-family browser via CDP', `Endpoint: ${r.url || '(url unavailable)'}`, `Pages: ${(r.pages ?? []).length}`, 'next browser tool call will use this CDP endpoint']) ctx.transcript.sys(line)
      })
    }
  },
  {
    name: 'rollback', help: 'list snapshots, preview with diff <id>, or restore one',
    run: (arg, ctx) => {
      const [command = '', ...rest] = words(arg), lower = command.toLowerCase()
      if (!command || lower === 'list' || lower === 'ls') return runNativeSlash(ctx, 'snapshots', 'Snapshots')
      if (lower === 'diff') return rest.length === 1 ? runNativeSlash(ctx, `rollback diff ${rest[0]}`, 'Snapshot restore preview') : ctx.transcript.sys('usage: /rollback diff <snapshot-id>')
      if (lower === 'apply') return rest.length === 2 && /^[a-f0-9]{64}$/.test(rest[1]!) ? runNativeSlash(ctx, `rollback apply ${rest[0]} ${rest[1]}`, 'Restore reviewed snapshot') : ctx.transcript.sys('usage: /rollback apply <snapshot-id> <preview-revision>')
      const id = lower === 'restore' ? rest[0] : command
      if (!id || (lower !== 'restore' && rest.length > 0) || (lower === 'restore' && rest.length > 1)) return ctx.transcript.sys('usage: /rollback <snapshot-id>  (list with /snapshots)')
      runNativeSlash(ctx, `rollback ${id}`, 'Rollback')
    }
  },
  {
    name: 'agents', aliases: ['tasks'], help: 'open the live spawn-tree dashboard',
    run: (arg, ctx) => {
      const sub = arg.trim().toLowerCase()
      if (sub === 'pause' || sub === 'resume' || sub === 'unpause') return nativeUnavailable(ctx, 'per-subagent pause and resume are not exposed. Use /stop to cancel the active turn.')
      if (sub === 'status' || sub === 'list') return runNativeSlash(ctx, 'agents', 'Agents')
      if (sub) return ctx.transcript.sys('usage: /agents [status]  (open /agents with no argument for the live dashboard)')
      openAgents()
    }
  },
  {
    name: 'replay', help: 'replay a completed spawn tree from this TUI session',
    run: (arg, ctx) => {
      const history = getSpawnHistory(), raw = arg.trim(), lower = raw.toLowerCase()
      if (lower === 'list' || lower === 'ls' || lower.startsWith('load ')) return nativeUnavailable(ctx, 'saved spawn-tree replay is not exposed. Only completed trees from this TUI session can be replayed.')
      if (!history.length) return ctx.transcript.sys('no completed spawn trees in this TUI session')
      const idx = !raw || lower === 'last' ? 1 : Number.parseInt(raw, 10)
      if (Number.isNaN(idx) || idx < 1 || idx > history.length) return ctx.transcript.sys(`replay: index out of range 1..${history.length}`)
      openAgents(idx)
    }
  },
  {
    name: 'replay-diff', help: 'diff two completed spawn trees from this TUI session',
    run: (arg, ctx) => {
      const parts = words(arg)
      if (parts.length !== 2) return ctx.transcript.sys('usage: /replay-diff <a> <b>  (e.g. /replay-diff 1 2 for last two)')
      const history = getSpawnHistory()
      const at = (tok: string): null | SpawnSnapshot => { const n = Number.parseInt(tok, 10); return Number.isFinite(n) && n >= 1 && n <= history.length ? (history[n - 1] ?? null) : null }
      const baseline = at(parts[0]!), candidate = at(parts[1]!)
      if (!baseline || !candidate) return ctx.transcript.sys(`replay-diff: could not resolve indices · history has ${history.length} entries`)
      setDiffPair({ baseline, candidate }); openAgents()
    }
  },
  {
    name: 'skills', help: 'list, search, install local skills, inspect, lint or trust skills and commands',
    run: (arg, ctx) => {
      const [sub = '', ...rest] = words(arg), lower = sub.toLowerCase()
      if (!sub || lower === 'list') return runNativeSlash(ctx, 'skills', 'Skills')
      const title = SKILL_SUB_TITLES[lower]
      if (!title) return ctx.transcript.sys('usage: /skills [list|inspect <name>|diagnostics|lint|trust <name>]  (activate with /skill <name>)')
      runNativeSlash(ctx, lower === 'inspect' || lower === 'trust' || lower === 'diagnostics' ? `skills ${lower} ${rest.join(' ')}`.trim() : `skills ${arg.trim()}`, title)
    }
  },
  {
    name: 'plugins', help: 'list, inspect, install local tool modules; enable, disable, reload or uninstall plugins',
    run: (arg, ctx) => {
      const sub = arg.trim().split(/\s+/, 1)[0]?.toLowerCase()
      runNativeSlash(ctx, !sub || sub === 'list' ? 'plugins' : `plugins ${arg.trim()}`, sub === 'inspect' ? 'Plugin inspection' : 'Plugins')
    }
  },
  {
    name: 'tools', help: 'inspect loaded, deferred and filtered native tools',
    run: (arg, ctx) => {
      const sub = arg.trim().split(/\s+/, 1)[0]?.toLowerCase()
      if (!sub || sub === 'list') return runNativeSlash(ctx, 'tools', 'Tools')
      if (sub === 'enable' || sub === 'disable') return nativeUnavailable(ctx, 'tool enable/disable configuration is not exposed. Use /tools to inspect the active native tool catalogue.')
      ctx.transcript.sys('usage: /tools [list]')
    }
  }
]
