// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { SlashCommand } from '../types.js'
import { rpcCall, words } from './helpers.js'

interface ChannelListResponse {
  channels?: { adapter_name?: string; enabled?: boolean; last_error?: string; name?: string }[]
  channels_available?: boolean; channels_configured?: boolean; error?: string; ok?: boolean
}
interface ProviderListResponse {
  error?: string; ok?: boolean; profiles?: { active?: boolean; base_url?: string; model?: string; name?: string; provider?: string }[]
}
interface ProviderTypesResponse { ok?: boolean; types?: { api_key_env?: string; base_url?: string; name?: string }[] }
interface CreatorTraceResponse { error?: string; ok?: boolean; trace?: { action?: string; at?: number | string; detail?: string; name?: string; status?: string; version?: string }[] }
interface WorktreeResponse { error?: string; ok?: boolean; path?: string; worktree?: string }

const PROVIDER_FLAGS: Record<string, string> = { '--type': 'provider', '--model': 'model', '--key': 'api_key', '--base-url': 'base_url' }

function renderChannels(r: ChannelListResponse): string {
  const rows = r.channels ?? []
  if (!rows.length) return 'no channel gateways known to the daemon'
  return [
    `channels: ${r.channels_configured ? 'configured' : 'not configured'} · manager ${r.channels_available ? 'available' : 'unavailable'}`,
    ...rows.map(row => `${row.enabled ? '●' : '○'} ${row.name ?? '?'}${row.adapter_name && row.adapter_name !== row.name ? ` (${row.adapter_name})` : ''} — ${row.enabled ? 'enabled' : 'disabled'}${row.last_error ? `\n    last error: ${row.last_error}` : ''}`),
    '', 'toggle with /channels enable <name> or /channels disable <name>'
  ].join('\n')
}

function renderProviders(r: ProviderListResponse): string {
  const rows = r.profiles ?? []
  if (!rows.length) return 'no provider profiles saved — add one with /providers add <name> --type <type> --model <model> [--key <key>] [--base-url <url>]'
  const w = Math.max(...rows.map(row => (row.name ?? '?').length))
  return rows.map(row => `${row.active ? '● active  ' : '          '}${(row.name ?? '?').padEnd(w)}  ${row.provider ?? 'custom'}  ${row.model ?? '(no model)'}  ${row.base_url ?? ''}`).join('\n')
}

function parseProviderAdd([name, ...flags]: string[]): null | Record<string, string> {
  if (!name) return null
  const out: Record<string, string> = { name }
  for (let i = 0; i < flags.length; i += 2) {
    const key = PROVIDER_FLAGS[flags[i] ?? ''], val = flags[i + 1]
    if (!key || !val || val.startsWith('--')) return null
    out[key] = val
  }
  return out
}

export const integrationCommands: SlashCommand[] = [
  {
    name: 'channels', help: 'list, enable, or disable channel gateways [list|enable <name>|disable <name>]',
    run: (arg, ctx) => {
      const [sub = 'list', ...rest] = words(arg), lower = sub.toLowerCase()
      if (!arg.trim() || lower === 'list' || lower === 'ls' || lower === 'status') {
        return rpcCall<ChannelListResponse>(ctx, 'channel.list', {}, r => ctx.transcript.page(renderChannels(r), 'Channels'))
      }
      if (lower === 'enable' || lower === 'disable') {
        const name = rest.join(' ').trim()
        if (!name) return ctx.transcript.sys(`usage: /channels ${lower} <name>`)
        return rpcCall<ChannelListResponse>(ctx, `channel.${lower}`, { name }, r =>
          r.ok === false ? ctx.transcript.sys(`channel ${lower} failed: ${r.error ?? 'unknown error'}`) : ctx.transcript.page(renderChannels(r), 'Channels')
        )
      }
      ctx.transcript.sys('usage: /channels [list|enable <name>|disable <name>]')
    }
  },
  {
    name: 'providers', help: 'manage provider profiles [list|use <name>|add <name> --type … --model … [--key …] [--base-url …]|remove <name>|types]',
    run: (arg, ctx) => {
      const [sub = 'list', ...rest] = words(arg), lower = sub.toLowerCase()
      const list = () => rpcCall<ProviderListResponse>(ctx, 'provider_list', {}, r => ctx.transcript.page(renderProviders(r), 'Providers'))
      if (!arg.trim() || lower === 'list' || lower === 'ls') return list()
      if (lower === 'types') {
        return rpcCall<ProviderTypesResponse>(ctx, 'provider_types', {}, r => ctx.transcript.page(
          (r.types ?? []).map(t => `${(t.name ?? '?').padEnd(16)} ${t.base_url ?? ''}${t.api_key_env ? `  (env: ${t.api_key_env})` : ''}`).join('\n') || 'no provider types registered',
          'Provider types'
        ))
      }
      if (lower === 'use' || lower === 'select' || lower === 'remove' || lower === 'delete' || lower === 'rm') {
        const isUse = lower === 'use' || lower === 'select', name = rest.join(' ').trim()
        if (!name) return ctx.transcript.sys(`usage: /providers ${isUse ? 'use' : 'remove'} <name>`)
        return rpcCall(ctx, isUse ? 'provider_select' : 'provider_delete', { name }, list)
      }
      if (lower === 'add') {
        const payload = parseProviderAdd(rest)
        return payload
          ? rpcCall(ctx, 'provider_save', payload, list)
          : ctx.transcript.sys('usage: /providers add <name> --type <type> [--model <model>] [--key <api-key>] [--base-url <url>]')
      }
      ctx.transcript.sys('usage: /providers [list|use <name>|add <name> --type … [--model …]|remove <name>|types]')
    }
  },
  {
    name: 'worktree', help: 'create a git worktree for this session [create [name]]',
    run: (arg, ctx) => {
      const [sub = 'create', ...rest] = words(arg)
      if (sub.toLowerCase() !== 'create') return ctx.transcript.sys('usage: /worktree create [name]')
      const name = rest.join(' ').trim()
      rpcCall<WorktreeResponse>(ctx, 'workspace.worktree', { action: 'create', session_id: ctx.sid, ...(name ? { name } : {}) }, r =>
        ctx.transcript.sys(r.ok === false ? `worktree: ${r.error ?? 'unknown error'}` : `worktree ready: ${r.path ?? r.worktree ?? '(path unavailable)'}`)
      )
    }
  },
  {
    name: 'creator-trace', help: 'show the declarative-forge trace for this session',
    run: (_arg, ctx) => rpcCall<CreatorTraceResponse>(ctx, 'creator_trace', { session_id: ctx.sid }, r => {
      const rows = r.trace ?? []
      if (!rows.length) return ctx.transcript.sys(r.ok === false ? `creator trace: ${r.error ?? 'unavailable'}` : 'no forge activity this session')
      ctx.transcript.page(rows.map(row => `${String(row.at ?? '').padEnd(13)} ${row.action ?? '?'} ${row.name ?? ''}${row.version ? `@${row.version}` : ''}\n  status: ${row.status ?? '?'}${row.detail ? ` — ${row.detail}` : ''}`).join('\n'), 'Creator trace')
    })
  }
]
