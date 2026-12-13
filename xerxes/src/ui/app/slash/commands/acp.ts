// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { AcpSessionBinding } from '../../../gatewayTypes.js'
import type { CompletionItem } from '../../interfaces.js'
import type { SlashCommand } from '../types.js'
import { nativeCmd } from './helpers.js'

export interface AcpSubcommandSpec { readonly arg: string; readonly meta: string }

export const ACP_SUBCOMMANDS: readonly AcpSubcommandSpec[] = ([
  ['status', 'show active ACP runtime binding and available agents'],
  ['list', 'list discovered external ACP agents'],
  ['use', 'connect an external ACP runtime (use <agent> [cmd ...])'],
  ['connect', 'connect an external ACP runtime (connect <agent> [cmd ...])'],
  ['disconnect', 'disconnect external ACP runtime and return to native Xerxes'],
  ['model', 'inspect or switch the active ACP runtime model'],
  ['mode', 'inspect or switch the active ACP runtime mode'],
  ['config', 'inspect or update an ACP runtime config option'],
  ['catalog', 'inspect ACP commands, skills, capabilities, and config options'],
  ['skills', 'inspect ACP runtime skills and commands'],
  ['capabilities', 'inspect ACP runtime prompt, session, MCP, and auth capabilities'],
  ['sessions', 'list sessions reported by the connected ACP runtime'],
  ['fork', 'fork the current ACP session'],
  ['auth', 'authenticate using an ACP runtime auth method']
] as const).map(([arg, meta]) => ({ arg, meta }))

const ACP_AGENT_SUGGESTIONS = [
  { id: 'antigravity', meta: 'Google Antigravity CLI (agy acp)' },
  { id: 'claude-code', meta: 'Claude Code external runtime' },
  { id: 'codex', meta: 'Codex external runtime' },
  { id: 'xerxes', meta: 'Native Xerxes runtime' }
] as const

const toItems = (sub: string, prefix: string, entries: readonly { id: string; meta: string; match?: string }[] | undefined): CompletionItem[] =>
  (entries ?? [])
    .filter(e => !prefix || e.id.toLowerCase().startsWith(prefix) || (e.match?.toLowerCase().startsWith(prefix) ?? false))
    .map(e => ({ display: `acp ${sub} ${e.id}`, group: 'config', meta: e.meta, text: `/acp ${sub} ${e.id}` }))

const optList = (list?: readonly { id: string; name: string; description?: string }[]) =>
  list?.map(x => ({ id: x.id, match: x.name, meta: x.description || x.name }))

/** Local `/acp <subcommand>` and second-token completions matching daemon `handleAcpSlashCommand`. */
export function acpSubcommandCompletions(input: string, binding?: AcpSessionBinding | null): CompletionItem[] {
  const first = input.match(/^\/acp\s+(\S*)$/i)
  if (first) {
    const prefix = (first[1] ?? '').toLowerCase()
    return ACP_SUBCOMMANDS.filter(s => !prefix || s.arg.startsWith(prefix))
      .map(s => ({ display: `acp ${s.arg}`, group: 'config', meta: s.meta, text: `/acp ${s.arg}` }))
  }
  const second = input.match(/^\/acp\s+(use|connect|model|mode|config|auth)\s+(\S*)$/i)
  if (!second) return []
  const sub = (second[1] ?? '').toLowerCase(), prefix = (second[2] ?? '').toLowerCase()
  const entries = sub === 'use' || sub === 'connect' ? ACP_AGENT_SUGGESTIONS
    : sub === 'model' ? optList(binding?.models)
    : sub === 'mode' ? optList(binding?.modes)
    : sub === 'config' ? binding?.config_options?.map(o => ({ id: o.id, match: o.name, meta: `${o.name} (${String(o.current_value)})` }))
    : optList(binding?.capabilities?.auth_methods)
  return toItems(sub, prefix, entries)
}

export const acpCommands: SlashCommand[] = [
  nativeCmd('acp', 'manage external ACP runtimes (tip: use /model for interactive ACP setup & model picking)', 'ACP', {
    bare: 'acp status', group: 'config',
    usage: '/acp [status|list|use <agent>|connect <agent>|disconnect|model [id]|mode [id]|config [id value]|catalog|skills|capabilities|sessions|fork|auth [method]]'
  })
]
