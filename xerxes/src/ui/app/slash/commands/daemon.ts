// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { SlashCommand, SlashRunCtx } from '../types.js'
import { confirmAction, rpcCall } from './helpers.js'

const HIDDEN_KEYS = new Set(['ok', 'pid', 'daemon_protocol', 'daemon_build_id', 'runtime_ready'])

export function formatDaemonStatus(result: Record<string, unknown>): string {
  const lines = [
    'Global daemon',
    `Process: ${result.pid ?? 'unknown'} · protocol ${result.daemon_protocol ?? 'unknown'}`,
    `Build: ${result.daemon_build_id ?? 'unknown'}`,
    `Provider: ${result.runtime_ready ? 'ready' : 'configuration required'}`
  ]
  const append = (key: string, value: unknown, depth = 0) => {
    const pad = '  '.repeat(depth), label = key.replaceAll('_', ' ')
    if (Array.isArray(value)) {
      lines.push(`${pad}${label}: ${value.length ? '' : 'none'}`)
      value.forEach((item, i) => append(String(i + 1), item, depth + 1))
    } else if (value && typeof value === 'object') {
      lines.push(`${pad}${label}`)
      for (const [child, field] of Object.entries(value)) append(child, field, depth + 1)
    } else lines.push(`${pad}${label}: ${value === true ? 'yes' : value === false ? 'no' : (value ?? 'not set')}`)
  }
  for (const [k, v] of Object.entries(result)) if (!HIDDEN_KEYS.has(k)) append(k, v)
  return lines.join('\n')
}

function lifecycle(action: 'restart' | 'stop', ctx: SlashRunCtx): void {
  const isRestart = action === 'restart'
  confirmAction({
    title: isRestart ? 'Restart the shared daemon when idle?' : 'Stop the shared daemon?',
    detail: isRestart
      ? 'This affects every attached workspace. The daemon refuses while any workspace has active work. After shutdown, reconnect or run xerxes to launch the updated runtime.'
      : 'This stops the runtime for every workspace and interrupts active work. Quitting this TUI alone leaves that work running. Saved sessions remain on disk.',
    danger: true, confirmLabel: isRestart ? 'Restart if idle' : 'Stop all workspaces',
    onConfirm: () => {
      if (ctx.stale()) return
      rpcCall(ctx, isRestart ? 'runtime.restart_if_idle' : 'shutdown', { requested_by: `/daemon ${action} in a TUI` }, r => {
        if (r.busy) return ctx.transcript.sys('Daemon is busy in one or more workspaces. Nothing was stopped. Retry when all work is idle.')
        if (r.ok !== true) throw new Error(String(r.error ?? 'Daemon rejected the request'))
        ctx.transcript.sys('Daemon accepted shutdown. Run xerxes to reconnect when it exits; saved sessions are retained.')
        ctx.session.die()
      })
    }
  })
}

export const daemonCommands: SlashCommand[] = [
  {
    name: 'daemon', group: 'info', help: 'inspect or control the shared daemon [status|restart|stop]',
    run: (argument, ctx) => {
      const action = argument.trim() || 'status'
      if (action === 'restart' || action === 'stop') return lifecycle(action, ctx)
      if (action !== 'status') return ctx.transcript.sys('Usage: /daemon [status|restart|stop]')
      rpcCall(ctx, 'runtime.status', {}, r => {
        if (r.ok !== true) throw new Error(String(r.error ?? 'Cannot inspect daemon'))
        ctx.transcript.page(formatDaemonStatus(r), 'Daemon')
      })
    }
  },
  { name: 'restart', group: 'info', help: 'restart the shared daemon only when every workspace is idle', run: (_arg, ctx) => lifecycle('restart', ctx) }
]
