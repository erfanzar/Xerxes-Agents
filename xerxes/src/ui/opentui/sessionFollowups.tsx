// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useEffect, useState } from 'react'
import { intNum, isPlainObject } from '../../client/wireSchema.js'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { parseScheduleTokens, scheduleTokensLabel, type ScheduleTokens } from '../lib/scheduleTokens.js'
import type { Theme } from '../theme.js'
import { Box, Text } from './primitives.js'

interface Followup {
  id: string; prompt: string; paused: boolean; execution: 'idle' | 'running' | 'cancelling'; used: number; maximum: number
  expires: number; next: number | null; last: number | null; recovery: boolean; outcome: string | null; completed: boolean; tokens: ScheduleTokens | undefined
}
const EXEC_STATES = new Set(['idle', 'running', 'cancelling'])
const OUTCOMES = new Set(['running', 'succeeded', 'failed', 'cancelled', 'interrupted'])
const asObj = (v: unknown): Record<string, unknown> => { if (!isPlainObject(v)) throw new Error('Invalid follow-up response'); return v }
const parseTime = (v: unknown): number | null => { if (v == null) return null; if (typeof v !== 'string' || !Number.isFinite(Date.parse(v))) throw new Error('Invalid follow-up time'); return Date.parse(v) }

function parse(value: unknown, owner: string): Followup[] {
  const res = asObj(value)
  if (res.ok !== true) throw new Error(typeof res.error === 'string' ? res.error : 'Follow-ups unavailable')
  if (res.owner_session_id !== owner) throw new Error('Conversation changed; refreshing follow-ups')
  if (!Array.isArray(res.jobs)) throw new Error('Invalid follow-up list')
  return res.jobs.map(item => {
    const r = asObj(item), used = intNum(r.runs_started, 0), maximum = intNum(r.max_runs, 1)
    if (typeof r.id !== 'string' || typeof r.prompt !== 'string' || typeof r.paused !== 'boolean' || r.target_session_id !== owner || !EXEC_STATES.has(String(r.execution_state)) || used === undefined || maximum === undefined) throw new Error('Invalid bounded follow-up')
    const expires = parseTime(r.expires_at); if (expires === null) throw new Error('Follow-up expiry missing')
    const outcome = r.latest_attempt == null ? null : asObj(r.latest_attempt).state
    if (outcome !== null && !OUTCOMES.has(String(outcome))) throw new Error('Invalid follow-up outcome')
    const meta = r.metadata != null ? asObj(r.metadata) : null
    return { id: r.id, tokens: parseScheduleTokens(r.token_budget), prompt: r.prompt, paused: r.paused, execution: r.execution_state as Followup['execution'], used, maximum, expires, next: parseTime(r.next_run_at), last: parseTime(r.last_run_at), outcome: outcome as string | null, completed: meta?.followup_completion != null, recovery: meta?.execution_recovery_required === true }
  })
}
const status = (j: Followup, now: number): string =>
  j.execution === 'cancelling' ? 'Cancelling' : j.execution === 'running' ? 'Running or queued for conversation'
    : j.completed ? 'Condition met · model reported' : j.recovery ? 'Needs review after interruption'
      : j.expires <= now ? 'Expired' : j.used >= j.maximum ? 'Attempt limit reached'
        : j.tokens?.blocked ? (j.tokens.complete ? 'Token threshold reached' : 'Token usage incomplete · needs review')
          : j.paused ? 'Paused' : j.next === null ? 'No next wake scheduled' : j.next <= now ? 'Due · waiting for scheduler' : `Next ${new Date(j.next).toLocaleString()}`

export function openSessionFollowups(): void { patchOverlayState({ goal: false, schedules: false, loops: true }) }

export function SessionFollowups({ t, sessionId, expanded = false }: { t: Theme; sessionId?: string | null; expanded?: boolean }) {
  const gateway = useOptionalGateway()
  const [snapshot, setSnapshot] = useState<{ owner: string; jobs: Followup[]; now: number; error: string } | null>(null)
  useEffect(() => {
    if (!gateway || !sessionId) return
    let alive = true, timer: ReturnType<typeof setTimeout> | undefined
    const load = async () => {
      try {
        const res = await gateway.rpc<{ ok: boolean; owner_session_id?: string; jobs?: unknown; error?: string }>('schedule.list', { scope: 'session', owner_session_id: sessionId, summary: true }, { reportError: false })
        const jobs = parse(res, sessionId); if (alive) setSnapshot({ owner: sessionId, jobs, now: Date.now(), error: '' })
      } catch (e) { if (alive) setSnapshot({ owner: sessionId, jobs: [], now: Date.now(), error: String(e) }) }
      finally { if (alive) timer = setTimeout(() => { void load() }, 5000) }
    }
    void load(); return () => { alive = false; if (timer) clearTimeout(timer) }
  }, [gateway, sessionId])
  if (!gateway || !sessionId) return null
  const cur = snapshot?.owner === sessionId ? snapshot : null
  if (!cur) return expanded ? <Text color={t.ds.secondary}>Loading follow-ups…</Text> : null
  if (cur.error) return <Text color={t.color.warn} wrap={expanded ? 'wrap' : 'truncate-end'}>{expanded ? cur.error : 'Follow-ups unavailable · /loop to retry'}</Text>
  if (!cur.jobs.length) return expanded ? <Text color={t.ds.secondary}>No follow-ups · L to create</Text> : null
  const prio = (j: Followup) => j.execution !== 'idle' ? 0 : j.recovery || j.tokens?.blocked ? 1 : !j.paused && j.expires > cur.now && j.used < j.maximum ? 2 : 3
  const jobs = [...cur.jobs].sort((a, b) => prio(a) - prio(b) || (a.next ?? Infinity) - (b.next ?? Infinity) || a.id.localeCompare(b.id))
  const wrap = expanded ? 'wrap' : 'truncate-end'
  return (
    <Box flexDirection="column" flexShrink={0} onClick={openSessionFollowups}>
      {(expanded ? jobs : jobs.slice(0, 1)).map(j => (
        <Box key={j.id} flexDirection="column" flexShrink={0} marginTop={expanded ? 1 : 0}>
          <Text color={t.color.accent} wrap={wrap}>{expanded ? j.prompt : 'Follow-ups'} · {status(j, cur.now)}</Text>
          <Text color={t.ds.secondary} wrap={wrap}>{j.used}/{j.maximum} attempts · {Math.max(0, j.maximum - j.used)} remaining{j.outcome ? ` · Latest: ${j.outcome}` : ''}{expanded ? '' : ` · ${jobs.length} total · /loop controls`}</Text>
          {expanded ? <Text color={t.ds.secondary} wrap="wrap">Last run: {j.last === null ? 'none recorded' : new Date(j.last).toLocaleString()} · L for output history and pause/cancel</Text> : null}
          {expanded && j.tokens ? <Text color={j.tokens.blocked ? t.color.warn : t.ds.secondary} wrap="wrap">{scheduleTokensLabel(j.tokens)}</Text> : null}
        </Box>
      ))}
    </Box>
  )
}
