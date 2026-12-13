// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { retrySubagent } from '../../../lib/agentRetry.js'
import { patchOverlayState } from '../../overlayStore.js'
import { runNativeSlash } from '../nativeSlash.js'
import type { SlashCommand } from '../types.js'
import { words } from './helpers.js'

const AGENTS_USAGE = 'usage: /agents [status]  ·  /agents retry <name-or-id> [follow-up message]  ·  bare /agents opens the live dashboard'

export const agentRetryCommands: SlashCommand[] = [
  {
    name: 'agents', group: 'activity', usage: '/agents [edit|status|retry <name-or-id> [message]]',
    help: 'open the agents dashboard · retry a failed agent in place',
    run: (arg, ctx) => {
      const parts = words(arg), sub = parts[0]?.toLowerCase() ?? ''
      if (sub === 'edit') return patchOverlayState({ customAgentEditor: true })
      if (sub === 'retry') {
        const target = parts[1]?.trim()
        if (!target) return ctx.transcript.sys('usage: /agents retry <name-or-id> [follow-up message]')
        ctx.transcript.sys(`retrying agent \`${target}\` — same identity, prior conversation retained when available…`)
        retrySubagent(ctx.gateway.rpc, target, parts.slice(2).join(' ').trim() || undefined)
          .then(ctx.guarded(res => {
            if (res.ok === false) return ctx.transcript.sys(`retry failed: ${res.error?.trim() || 'the daemon rejected the retry'}`)
            const label = res.agent?.title?.trim() || res.agent?.name?.trim() || target
            ctx.transcript.sys(`agent \`${label}\` resumed (${res.agent?.status?.trim() || 'running'}) — watch the agents panel for progress`)
          }))
          .catch(ctx.guardedErr)
        return
      }
      if (sub === 'pause' || sub === 'resume' || sub === 'unpause') {
        return ctx.transcript.sys('unavailable in the native Bun daemon: per-subagent pause and resume are not exposed. Use /agents retry <name-or-id> to resume a dead agent, or /stop to cancel the active turn.')
      }
      if (sub === 'status' || sub === 'list') return runNativeSlash(ctx, 'agents', 'Agents')
      if (sub) return ctx.transcript.sys(AGENTS_USAGE)
      patchOverlayState({ agents: true, agentsInitialHistoryIndex: 0, agentsInspectId: null })
    }
  }
]
