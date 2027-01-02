// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
// Parsers for Superagent jobs, memory, schedules, dots, watches, and inbox.

import { compactObj, isPlainObject, mapFiltered, num, oneOf, trimStr } from '../../client/wireSchema.js'

export type SuperagentJobStatus = 'open' | 'running' | 'verifying' | 'done' | 'escalated' | 'cancelled'
export interface SuperagentJobEvidence { readonly attempt: number; readonly verdict: 'done' | 'retry' | 'escalate'; readonly summary: string; readonly at: string }
export interface SuperagentJobArtifact { readonly label: string; readonly summary: string; readonly path?: string; readonly at?: number | string }

export interface SuperagentJob {
  readonly id: string; readonly workspaceId: string; readonly objective: string; readonly criteria: readonly string[]
  readonly status: SuperagentJobStatus; readonly attempt: number; readonly maxAttempts: number; readonly strategy: string
  readonly taskId: string | null; readonly verifierTaskId: string | null; readonly evidence: readonly SuperagentJobEvidence[]
  readonly updatedAt: string; readonly dependsOn?: readonly string[]; readonly blockedBy?: readonly string[]
  readonly runtime?: string; readonly model?: string; readonly artifacts?: readonly SuperagentJobArtifact[]
}

export interface SuperagentMemoryEntry {
  readonly key: string; readonly kind: string; readonly text: string; readonly tags: readonly string[]
  readonly workspaceHint?: string; readonly source?: string; readonly updatedAt?: number | string
}

export interface SuperagentScheduleEntry {
  readonly id: string; readonly name: string; readonly workspace?: string; readonly cronExpr: string
  readonly timezone?: string; readonly reason: string; readonly enabled: boolean; readonly nextRunAt?: number | string
  readonly lastRunAt?: number | string | null; readonly lastStatus?: string | null; readonly runCount?: number
  /** Why the last run failed, and whether repeated failures paused the schedule. */
  readonly lastError?: string; readonly autoPaused?: boolean
}

export type SuperagentDotStatus = 'active' | 'paused' | 'retired'
export type SuperagentDotOutcome = 'silent_noop' | 'notified' | 'acted' | 'error'
export interface SuperagentDotEntry {
  readonly id: string; readonly name: string; readonly charter: string; readonly status: SuperagentDotStatus
  readonly workspaceId: string | null; readonly cadenceCron: string | null; readonly timezone: string
  readonly nextWakeAt: number | null; readonly lastWakeAt: number | null; readonly lastOutcome: SuperagentDotOutcome | null
  readonly lastSummary: string | null; readonly silentTicks: number; readonly wakeCount: number; readonly depth: number; readonly memoryCount: number
}

export type SuperagentWatchKind = 'github' | 'web' | 'webhook'
export interface SuperagentWatchEntry {
  readonly id: string; readonly dotId: string | null; readonly name: string; readonly kind: SuperagentWatchKind
  readonly target: string; readonly view: string | null; readonly intervalSeconds: number; readonly enabled: boolean
  readonly lastCheckedAt: number | null; readonly lastChangedAt: number | null; readonly changeCount: number
  readonly lastPreview: string | null; readonly lastError: string | null
}

export type SuperagentInboxKind = 'briefing' | 'alert' | 'decision' | 'result'
export interface SuperagentInboxEntry {
  readonly id: string; readonly dotId: string | null; readonly dotName: string; readonly kind: SuperagentInboxKind
  readonly title: string; readonly body: string; readonly read: boolean; readonly createdAt: number
}

const STATUSES = new Set(['open', 'running', 'verifying', 'done', 'escalated', 'cancelled'])
const VERDICTS = new Set(['done', 'retry', 'escalate'])
const DOT_STATUSES = new Set(['active', 'paused', 'retired'])
const DOT_OUTCOMES = new Set(['silent_noop', 'notified', 'acted', 'error'])
const WATCH_KINDS = new Set(['github', 'web', 'webhook'])
const INBOX_KINDS = new Set(['briefing', 'alert', 'decision', 'result'])

const record = (v: unknown): Record<string, unknown> | undefined => (isPlainObject(v) ? v : undefined)
const numOrStr = (v: unknown): number | string | undefined => (typeof v === 'number' || typeof v === 'string' ? v : undefined)
const nullableNum = (v: unknown): number | null => num(v) ?? null
const nullableStr = (v: unknown): string | null => trimStr(v) ?? null
const nonNegInt = (v: unknown, fallback = 0): number => { const n = num(v); return n === undefined ? fallback : Math.max(0, Math.floor(n)) }
const strList = (v: unknown): readonly string[] | undefined => {
  if (!Array.isArray(v)) return undefined
  const items = v.map(trimStr).filter((s): s is string => s !== undefined)
  return items.length ? items : undefined
}

function parseArtifacts(v: unknown): readonly SuperagentJobArtifact[] | undefined {
  if (!Array.isArray(v)) return undefined
  const rows = mapFiltered<SuperagentJobArtifact>(v, item => {
    const a = record(item), label = trimStr(a?.label)
    if (!a || !label) return undefined
    return { label, summary: typeof a.summary === 'string' ? a.summary.trim() : '', ...compactObj({ path: trimStr(a.path), at: numOrStr(a.at) }) }
  })
  return rows.length ? rows : undefined
}

function parseJob(raw: unknown): SuperagentJob | undefined {
  const j = record(raw)
  if (!j || typeof j.id !== 'string' || typeof j.workspace_id !== 'string' || typeof j.objective !== 'string') return undefined
  if (typeof j.status !== 'string' || !STATUSES.has(j.status) || typeof j.attempt !== 'number' || typeof j.max_attempts !== 'number' || typeof j.strategy !== 'string') return undefined
  const evidence = mapFiltered<SuperagentJobEvidence>(j.evidence, item => {
    const e = record(item)
    if (!e || typeof e.attempt !== 'number' || typeof e.summary !== 'string' || typeof e.at !== 'string' || typeof e.verdict !== 'string' || !VERDICTS.has(e.verdict)) return undefined
    return { attempt: e.attempt, verdict: e.verdict as SuperagentJobEvidence['verdict'], summary: e.summary, at: e.at }
  })
  return {
    id: j.id, workspaceId: j.workspace_id, objective: j.objective,
    criteria: Array.isArray(j.criteria) ? j.criteria.filter((x): x is string => typeof x === 'string') : [],
    status: j.status as SuperagentJobStatus, attempt: j.attempt, maxAttempts: j.max_attempts, strategy: j.strategy,
    taskId: typeof j.task_id === 'string' ? j.task_id : null,
    verifierTaskId: typeof j.verifier_task_id === 'string' ? j.verifier_task_id : null,
    evidence, updatedAt: typeof j.updated_at === 'string' ? j.updated_at : '',
    ...compactObj({ dependsOn: strList(j.depends_on), blockedBy: strList(j.blocked_by), runtime: trimStr(j.runtime), model: trimStr(j.model), artifacts: parseArtifacts(j.artifacts) })
  }
}

export function parseSuperagentJobs(value: unknown): readonly SuperagentJob[] {
  const r = record(value)
  if (!r || !Array.isArray(r.jobs)) throw new Error('The Hub answered the jobs list with something this terminal cannot read.')
  return mapFiltered(r.jobs, parseJob)
}

export function parseSuperagentMemory(value: unknown): readonly SuperagentMemoryEntry[] {
  const r = record(value), list = r?.entries ?? r?.memory ?? r?.items
  if (!r || !Array.isArray(list)) throw new Error('The Hub answered the memory list with something this terminal cannot read.')
  return mapFiltered<SuperagentMemoryEntry>(list, raw => {
    const m = record(raw), key = trimStr(m?.key), text = trimStr(m?.text)
    if (!m || !key || !text) return undefined
    return {
      key, kind: trimStr(m.kind) ?? 'fact', text, tags: strList(m.tags) ?? [],
      ...compactObj({ workspaceHint: trimStr(m.workspace_hint ?? m.workspaceHint), source: trimStr(m.source), updatedAt: numOrStr(m.updated_at ?? m.updatedAt) })
    }
  })
}

export function parseSuperagentSchedules(value: unknown): readonly SuperagentScheduleEntry[] {
  const r = record(value)
  if (!r || !Array.isArray(r.schedules)) throw new Error('The Hub answered the schedules list with something this terminal cannot read.')
  return mapFiltered<SuperagentScheduleEntry>(r.schedules, raw => {
    const s = record(raw), id = trimStr(s?.id), name = trimStr(s?.name), cronExpr = trimStr(s?.cron_expr ?? s?.cronExpr)
    if (!s || !id || !name || !cronExpr) return undefined
    const lastRaw = s.last_run_at ?? s.lastRunAt, lastStatusRaw = s.last_status ?? s.lastStatus, rc = s.run_count ?? s.runCount
    return {
      id, name, cronExpr, reason: typeof s.reason === 'string' ? s.reason.trim() : '',
      enabled: typeof s.enabled === 'boolean' ? s.enabled : s.enabled !== 0,
      ...compactObj({
        workspace: trimStr(s.workspace ?? s.workspace_id), timezone: trimStr(s.timezone), nextRunAt: numOrStr(s.next_run_at ?? s.nextRunAt),
        lastRunAt: lastRaw === null ? null : numOrStr(lastRaw),
        lastStatus: lastStatusRaw === null ? null : typeof lastStatusRaw === 'string' ? lastStatusRaw : undefined,
        runCount: typeof rc === 'number' ? rc : undefined,
        lastError: trimStr(s.last_error), autoPaused: s.auto_paused === true ? true : undefined
      })
    }
  })
}

export function parseSuperagentDot(raw: unknown): SuperagentDotEntry | undefined {
  const d = record(raw), id = trimStr(d?.id), name = trimStr(d?.name)
  if (!d || !id || !name) return undefined
  const outcomeRaw = d.last_outcome ?? d.lastOutcome
  return {
    id, name, charter: typeof d.charter === 'string' ? d.charter.trim() : '',
    status: oneOf<SuperagentDotStatus>(d.status, DOT_STATUSES, 'active'),
    workspaceId: nullableStr(d.workspace_id ?? d.workspaceId), cadenceCron: nullableStr(d.cadence_cron ?? d.cadenceCron),
    timezone: trimStr(d.timezone) ?? 'UTC', nextWakeAt: nullableNum(d.next_wake_at ?? d.nextWakeAt), lastWakeAt: nullableNum(d.last_wake_at ?? d.lastWakeAt),
    lastOutcome: typeof outcomeRaw === 'string' && DOT_OUTCOMES.has(outcomeRaw) ? (outcomeRaw as SuperagentDotOutcome) : null,
    lastSummary: nullableStr(d.last_summary ?? d.lastSummary),
    silentTicks: nonNegInt(d.silent_ticks ?? d.silentTicks), wakeCount: nonNegInt(d.wake_count ?? d.wakeCount),
    depth: nonNegInt(d.depth, 1), memoryCount: nonNegInt(d.memory_count ?? d.memoryCount)
  }
}

export function parseSuperagentDots(value: unknown): readonly SuperagentDotEntry[] {
  const list = Array.isArray(value) ? value : record(value)?.dots
  if (!Array.isArray(list)) throw new Error('The Hub answered the agents list with something this terminal cannot read.')
  return mapFiltered(list, parseSuperagentDot)
}

export function parseSuperagentWatches(value: unknown): readonly SuperagentWatchEntry[] {
  const list = Array.isArray(value) ? value : record(value)?.watches
  if (!Array.isArray(list)) throw new Error('The Hub answered the world watchers list with something this terminal cannot read.')
  return mapFiltered<SuperagentWatchEntry>(list, raw => {
    const w = record(raw), id = trimStr(w?.id), name = trimStr(w?.name), target = trimStr(w?.target)
    if (!w || !id || !name || !target || typeof w.kind !== 'string' || !WATCH_KINDS.has(w.kind)) return undefined
    const interval = num(w.interval_seconds ?? w.intervalSeconds)
    return {
      id, dotId: nullableStr(w.dot_id ?? w.dotId), name, kind: w.kind as SuperagentWatchKind, target,
      view: nullableStr(w.view), intervalSeconds: interval === undefined ? 900 : Math.max(1, Math.floor(interval)),
      enabled: typeof w.enabled === 'boolean' ? w.enabled : w.enabled !== 0,
      lastCheckedAt: nullableNum(w.last_checked_at ?? w.lastCheckedAt), lastChangedAt: nullableNum(w.last_changed_at ?? w.lastChangedAt),
      changeCount: nonNegInt(w.change_count ?? w.changeCount),
      lastPreview: nullableStr(w.last_preview ?? w.lastPreview), lastError: nullableStr(w.last_error ?? w.lastError)
    }
  })
}

export function parseSuperagentInboxItem(raw: unknown): SuperagentInboxEntry | undefined {
  const m = record(raw), id = trimStr(m?.id), title = trimStr(m?.title)
  if (!m || !id || !title) return undefined
  return {
    id, dotId: nullableStr(m.dot_id ?? m.dotId), dotName: trimStr(m.dot_name ?? m.dotName) ?? 'Superagent',
    kind: oneOf<SuperagentInboxKind>(m.kind, INBOX_KINDS, 'result'), title,
    body: typeof m.body === 'string' ? m.body.trim() : '',
    read: typeof m.read === 'boolean' ? m.read : Boolean(m.read),
    createdAt: num(m.created_at ?? m.createdAt) ?? 0
  }
}

export function parseSuperagentInbox(value: unknown): { readonly items: readonly SuperagentInboxEntry[]; readonly unreadCount: number } {
  const r = record(value), rawList = Array.isArray(value) ? value : r?.items
  if (!Array.isArray(rawList)) throw new Error('The Hub answered the inbox list with something this terminal cannot read.')
  const items = mapFiltered(rawList, parseSuperagentInboxItem)
  const reported = num(r?.unread_count ?? r?.unreadCount)
  return { items, unreadCount: reported === undefined ? items.filter(i => !i.read).length : Math.max(0, Math.floor(reported)) }
}

export function isUnsupportedSuperagentRpc(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')
  return /method[_\s-]?not[_\s-]?found|unknown\s+(?:rpc\s+)?method|unsupported|not\s+implemented|-32601/i.test(message)
}

export function jobStatusLabel(job: Pick<SuperagentJob, 'status' | 'attempt' | 'maxAttempts'>): string {
  switch (job.status) {
    case 'open': return `queued · attempt ${job.attempt}/${job.maxAttempts}`
    case 'running': return `working · attempt ${job.attempt}/${job.maxAttempts}`
    case 'verifying': return `verifying · attempt ${job.attempt}/${job.maxAttempts}`
    case 'done': return 'done'
    case 'escalated': return 'needs you'
    case 'cancelled': return 'cancelled'
  }
}
