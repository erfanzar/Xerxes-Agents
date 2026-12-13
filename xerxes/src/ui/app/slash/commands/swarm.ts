// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { SessionSteerResponse, SwarmActivateResponse, SwarmKillResponse } from '../../../gatewayTypes.js'
import { promoteSlashToUserMessage } from '../../../lib/messages.js'
import { formatSwarmChannelsPage, formatSwarmStatusPage, normalizeSwarmStatus } from '../../../lib/swarmFormat.js'
import type { Msg } from '../../../types.js'
import { patchOverlayState } from '../../overlayStore.js'
import { applySwarmStatus, refreshSwarmSession } from '../../swarmStore.js'
import { getUiState } from '../../uiStore.js'
import type { SlashCommand, SlashRunCtx } from '../types.js'
import { rpcCall } from './helpers.js'

const SWARM_MEMBER_TARGET_RE = /^(?:all|[a-z0-9][a-z0-9_-]{0,23})$/i
const sessionParam = (ctx: SlashRunCtx): { session_id?: string } => (ctx.sid ? { session_id: ctx.sid } : {})
const refreshQuietly = (ctx: SlashRunCtx) => { void refreshSwarmSession(ctx.gateway.rpc, ctx.sid, { reportError: false }).catch(() => {}) }

function dropTrailingSlashRow(prev: readonly Msg[], command: string): Msg[] {
  for (let i = prev.length - 1; i >= 0; i -= 1) {
    if (prev[i]?.kind === 'slash' && prev[i]?.text === command) return [...prev.slice(0, i), ...prev.slice(i + 1)]
  }
  return [...prev]
}

function runSwarmKill(target: string, ctx: SlashRunCtx): void {
  rpcCall<SwarmKillResponse>(ctx, 'swarm.kill', { ...sessionParam(ctx), name: target }, result => {
    if (result.ok === false) return ctx.transcript.sys(`error: ${result.error || `failed to kill ${target}`}`)
    refreshQuietly(ctx)
    const killed = Array.isArray(result.killed) ? result.killed.filter(Boolean) : []
    ctx.transcript.sys(
      killed.length > 0
        ? `Killed Immortals member${killed.length === 1 ? '' : 's'}: ${killed.map(n => `@${n}`).join(', ')}`
        : target.toLowerCase() === 'all' ? 'Stopped all active Immortals workers.' : `Killed Immortals member @${target}.`
    )
  })
}

export const swarmCommands: SlashCommand[] = [
  {
    name: 'immortals', aliases: ['swarm'], group: 'activity',
    help: 'coordinate a parallel multi-agent Immortals force or open the Immortals Board [<task>|board|status|channels|kill <name|all>|stop]',
    run: (arg, ctx, cmd) => {
      const trimmed = arg.trim(), lower = trimmed.toLowerCase()
      if (!trimmed || lower === 'board') { patchOverlayState({ swarm: true }); refreshQuietly(ctx); return }
      if (lower === 'status') {
        void refreshSwarmSession(ctx.gateway.rpc, ctx.sid, { reportError: false }).then(({ status, board }) => {
          if (ctx.stale()) return
          if (!status) return ctx.transcript.sys('error: could not inspect Immortals status')
          if (!status.active && !status.members.length && !(board?.messages.length ?? 0)) {
            return ctx.transcript.sys('No active Immortals run in this session. Run /immortals <task> to start one or /immortals board to open the Immortals UI.')
          }
          ctx.transcript.page(formatSwarmStatusPage(status, board?.messages ?? []), 'Immortals')
        }).catch(ctx.guardedErr)
        return
      }
      if (lower === 'channels') {
        return rpcCall<Record<string, unknown>>(ctx, 'swarm.status', sessionParam(ctx), raw => {
          if (raw.ok === false) return ctx.transcript.sys(`error: ${String(raw.error ?? 'could not list Immortals channels')}`)
          const formatted = formatSwarmChannelsPage(applySwarmStatus(normalizeSwarmStatus(raw, ctx.sid ?? ''), ctx.sid))
          formatted.split('\n').filter(Boolean).length > 2 ? ctx.transcript.page(formatted, 'Immortals Channels') : ctx.transcript.sys(formatted)
        })
      }
      if (lower === 'stop') return runSwarmKill('all', ctx)
      const tokens = trimmed.split(/\s+/)
      if (tokens[0]?.toLowerCase() === 'kill' && tokens.length <= 2) {
        const target = tokens[1]?.trim() ?? ''
        return !target || !SWARM_MEMBER_TARGET_RE.test(target) ? ctx.transcript.sys('usage: /immortals kill <name|all>') : runSwarmKill(target, ctx)
      }
      const fullPrompt = cmd.trim() || `/immortals ${trimmed}`
      const submitAuthoredPrompt = () => {
        ctx.transcript.setHistoryItems(items => dropTrailingSlashRow(items, fullPrompt))
        ctx.transcript.send(fullPrompt)
      }
      rpcCall<SwarmActivateResponse>(ctx, 'swarm.activate', { ...sessionParam(ctx), enabled: true }, result => {
        if (result.ok === false) return ctx.transcript.sys(`error: ${result.error || 'failed to activate Immortals coordinator'}`)
        refreshQuietly(ctx)
        const liveUi = getUiState()
        if (liveUi.busy && ctx.sid && liveUi.busyInputMode === 'steer') {
          ctx.gateway.rpc<SessionSteerResponse>('session.steer', { session_id: ctx.sid, text: fullPrompt })
            .then(ctx.guarded<SessionSteerResponse>(s =>
              s.ok === true || s.status === 'queued' ? ctx.transcript.setHistoryItems(items => promoteSlashToUserMessage(items, fullPrompt)) : submitAuthoredPrompt()
            ))
            .catch(() => { if (!ctx.stale()) submitAuthoredPrompt() })
          return
        }
        submitAuthoredPrompt()
      })
    }
  }
]
