// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { compactObj, intNum, isPlainObject, mapFiltered, num, str } from '../../client/wireSchema.js'
import type { GatewayRpc } from '../app/interfaces.js'

export interface RunSummary {
  id: string; ownerSessionId: string; title: string; kind: string; state: string; revision: number
  unread: boolean; startedAt: number; workspace: string; sourceId: string
  endedAt?: number; terminalKind?: string; exitCode?: number
}
export interface ReactionHealthView { usage?: { inputTokens: number; outputTokens: number; complete: boolean }; state: string; attempts: number; maxReactions: number; pendingEvents: number; lastError: string | null }
export interface RunDetail extends RunSummary { tokenUsage?: { inputTokens: number; outputTokens: number; complete: boolean }; cancelLabel?: string; reactionHealth?: ReactionHealthView; output: string; outputTruncated: boolean; error: string | null }
export interface UpcomingRun { id: string; title: string; nextRunAt: string; timezone: string; executionState: string }
export interface RunAttention { id: string; kind: 'approval' | 'question'; title: string }

interface Response { attention?: unknown; attention_total?: unknown; upcoming?: unknown; upcoming_total?: unknown; has_more?: boolean; ok?: boolean; error?: string; runs?: unknown; run?: unknown }
const RUN_STATES = new Set(['running', 'succeeded', 'failed', 'cancelled', 'interrupted'])
const HEALTH_STATES = new Set(['waiting', 'queued', 'running', 'cancelling', 'awaiting-cleanup', 'cancelled', 'expired', 'exhausted'])

function parseTokenUsage(raw: unknown, snake: boolean): { inputTokens: number; outputTokens: number; complete: boolean } | undefined {
  if (!isPlainObject(raw)) return undefined
  const inp = intNum(snake ? raw.input_tokens : raw.inputTokens, 0), out = intNum(snake ? raw.output_tokens : raw.outputTokens, 0)
  return inp !== undefined && out !== undefined && typeof raw.complete === 'boolean' ? { inputTokens: inp, outputTokens: out, complete: raw.complete } : undefined
}

function row(value: unknown): RunSummary | null {
  if (!isPlainObject(value)) return null
  const rev = intNum(value.revision, 1)
  if (typeof value.id !== 'string' || !value.id || typeof value.title !== 'string' || typeof value.kind !== 'string' ||
      typeof value.state !== 'string' || !RUN_STATES.has(value.state) || rev === undefined) return null
  return {
    id: value.id, ownerSessionId: str(value.ownerSessionId) ?? '', title: value.title, kind: value.kind,
    state: value.state, revision: rev, unread: value.unread === true,
    startedAt: typeof value.startedAt === 'number' ? value.startedAt : 0,
    workspace: str(value.workspace) ?? '', sourceId: str(value.sourceId) ?? '',
    ...compactObj({ endedAt: num(value.endedAt), terminalKind: typeof value.terminalKind === 'string' ? value.terminalKind : undefined, exitCode: typeof value.exitCode === 'number' ? value.exitCode : undefined }),
  }
}

export async function listRunPage(rpc: GatewayRpc, unreadOnly = false, scope: 'session' | 'workspace' = 'session', scheduleId?: string, before?: { startedAt: number; id: string }, filters?: { kind?: string; state?: string }): Promise<{ runs: RunSummary[]; hasMore: boolean; upcoming: UpcomingRun[]; upcomingTotal: number; attention: RunAttention[]; attentionTotal: number }> {
  const res = await rpc<Response>('run.list', { unread_only: unreadOnly, scope, ...filters, ...(before ? { before_started_at: before.startedAt, before_id: before.id } : {}), ...(scheduleId ? { source_id: scheduleId, kind: 'schedule' } : {}) })
  if (!res?.ok || !Array.isArray(res.runs)) throw new Error(res?.error || 'Run history unavailable')
  const upcoming = mapFiltered<UpcomingRun>(res.upcoming, v => isPlainObject(v) && typeof v.id === 'string' && v.id && typeof v.title === 'string' && typeof v.next_run_at === 'string' && Number.isFinite(Date.parse(v.next_run_at))
    ? { id: v.id, title: v.title, nextRunAt: v.next_run_at, timezone: typeof v.timezone === 'string' ? v.timezone : 'UTC', executionState: typeof v.execution_state === 'string' ? v.execution_state : 'unknown' } : undefined)
  const attention = mapFiltered<RunAttention>(res.attention, v => isPlainObject(v) && typeof v.id === 'string' && typeof v.title === 'string' && (v.kind === 'approval' || v.kind === 'question')
    ? { id: v.id, title: v.title, kind: v.kind } : undefined)
  const totalOr = (raw: unknown, min: number) => intNum(raw, min) ?? min
  return { attention, attentionTotal: totalOr(res.attention_total, attention.length), upcoming, upcomingTotal: totalOr(res.upcoming_total, upcoming.length), runs: mapFiltered(res.runs, v => row(v) ?? undefined), hasMore: res.has_more ?? res.runs.length === 100 }
}

export async function inspectRun(rpc: GatewayRpc, id: string, scope: 'session' | 'workspace' = 'session'): Promise<RunDetail> {
  const res = await rpc<Response>('run.inspect', { run_id: id, scope }), summary = row(res?.run)
  if (!res?.ok || !summary || summary.id !== id) throw new Error(res?.error || 'Run details unavailable')
  const detail = res.run as Record<string, unknown>, tokenUsage = parseTokenUsage(detail.tokenUsage, true), raw = detail.reaction_health
  let reactionHealth: ReactionHealthView | undefined
  if (isPlainObject(raw) && typeof raw.state === 'string' && HEALTH_STATES.has(raw.state)) {
    const attempts = intNum(raw.attempts, 0), maxReactions = intNum(raw.maxReactions, 1), pendingEvents = intNum(raw.pendingEvents, 0)
    if (attempts !== undefined && maxReactions !== undefined && pendingEvents !== undefined) {
      const usage = parseTokenUsage(raw.usage, false)
      reactionHealth = { ...compactObj({ usage }), state: raw.state, attempts, maxReactions, pendingEvents, lastError: typeof raw.lastError === 'string' ? raw.lastError : null }
    }
  }
  return {
    ...summary, ...compactObj({ tokenUsage, cancelLabel: str(detail.cancel_label), reactionHealth }),
    output: typeof detail.output === 'string' ? detail.output : '', outputTruncated: detail.outputTruncated === true,
    error: typeof detail.error === 'string' ? detail.error : null,
  }
}

export async function acknowledgeRun(rpc: GatewayRpc, run: RunSummary, scope: 'session' | 'workspace' = 'session'): Promise<void> {
  const res = await rpc<Response>('run.acknowledge', { run_id: run.id, revision: run.revision, scope })
  if (!res?.ok) throw new Error(res?.error || 'Could not acknowledge run')
}

export const listRuns = async (rpc: GatewayRpc, unreadOnly = false, scope: 'session' | 'workspace' = 'session', scheduleId?: string): Promise<RunSummary[]> =>
  (await listRunPage(rpc, unreadOnly, scope, scheduleId)).runs

export async function cancelRun(rpc: GatewayRpc, run: RunDetail, scope: 'session' | 'workspace'): Promise<void> {
  const res = await rpc<Response>('run.cancel', { run_id: run.id, revision: run.revision, scope })
  if (!res?.ok) throw new Error(res?.error || 'Run cancellation failed')
}
