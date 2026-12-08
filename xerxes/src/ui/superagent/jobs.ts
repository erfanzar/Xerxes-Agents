// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * The owner's superagent jobs, operator memory, and recurring schedules as
 * returned by the Hub. Any malformed row is dropped, never guessed; an
 * unreadable answer is an error.
 */

export type SuperagentJobStatus = 'open' | 'running' | 'verifying' | 'done' | 'escalated' | 'cancelled'

export interface SuperagentJobEvidence {
  readonly attempt: number
  readonly verdict: 'done' | 'retry' | 'escalate'
  readonly summary: string
  readonly at: string
}

export interface SuperagentJobArtifact {
  readonly label: string
  readonly summary: string
  readonly path?: string
  readonly at?: number | string
}

export interface SuperagentJob {
  readonly id: string
  readonly workspaceId: string
  readonly objective: string
  readonly criteria: readonly string[]
  readonly status: SuperagentJobStatus
  readonly attempt: number
  readonly maxAttempts: number
  readonly strategy: string
  readonly taskId: string | null
  readonly verifierTaskId: string | null
  readonly evidence: readonly SuperagentJobEvidence[]
  readonly updatedAt: string
  readonly dependsOn?: readonly string[]
  readonly blockedBy?: readonly string[]
  readonly runtime?: string
  readonly model?: string
  readonly artifacts?: readonly SuperagentJobArtifact[]
}

export interface SuperagentMemoryEntry {
  readonly key: string
  readonly kind: string
  readonly text: string
  readonly tags: readonly string[]
  readonly workspaceHint?: string
  readonly source?: string
  readonly updatedAt?: number | string
}

export interface SuperagentScheduleEntry {
  readonly id: string
  readonly name: string
  readonly workspace?: string
  readonly cronExpr: string
  readonly timezone?: string
  readonly reason: string
  readonly enabled: boolean
  readonly nextRunAt?: number | string
  readonly lastRunAt?: number | string | null
  readonly lastStatus?: string | null
  readonly runCount?: number
}

export type SuperagentDotStatus = 'active' | 'paused' | 'retired'
export type SuperagentDotOutcome = 'silent_noop' | 'notified' | 'acted' | 'error'

export interface SuperagentDotEntry {
  readonly id: string
  readonly name: string
  readonly charter: string
  readonly status: SuperagentDotStatus
  readonly workspaceId: string | null
  readonly cadenceCron: string | null
  readonly timezone: string
  readonly nextWakeAt: number | null
  readonly lastWakeAt: number | null
  readonly lastOutcome: SuperagentDotOutcome | null
  readonly lastSummary: string | null
  readonly silentTicks: number
  readonly wakeCount: number
  readonly depth: number
  readonly memoryCount: number
}

export type SuperagentWatchKind = 'github' | 'web' | 'webhook'

export interface SuperagentWatchEntry {
  readonly id: string
  readonly dotId: string | null
  readonly name: string
  readonly kind: SuperagentWatchKind
  readonly target: string
  readonly view: string | null
  readonly intervalSeconds: number
  readonly enabled: boolean
  readonly lastCheckedAt: number | null
  readonly lastChangedAt: number | null
  readonly changeCount: number
  readonly lastPreview: string | null
  readonly lastError: string | null
}

export type SuperagentInboxKind = 'briefing' | 'alert' | 'decision' | 'result'

export interface SuperagentInboxEntry {
  readonly id: string
  readonly dotId: string | null
  readonly dotName: string
  readonly kind: SuperagentInboxKind
  readonly title: string
  readonly body: string
  readonly read: boolean
  readonly createdAt: number
}

const STATUSES: ReadonlySet<string> = new Set(['open', 'running', 'verifying', 'done', 'escalated', 'cancelled'])

function record(value: unknown): Record<string, unknown> | undefined {
  return typeof value === 'object' && value !== null && !Array.isArray(value) ? value as Record<string, unknown> : undefined
}

function nonEmptyString(value: unknown): string | undefined {
  return typeof value === 'string' && value.trim().length > 0 ? value.trim() : undefined
}

function stringList(value: unknown): readonly string[] | undefined {
  if (!Array.isArray(value)) return undefined
  const items = value
    .filter((item): item is string => typeof item === 'string' && item.trim().length > 0)
    .map(item => item.trim())
  return items.length > 0 ? items : undefined
}

function verdictOf(value: unknown): SuperagentJobEvidence['verdict'] | undefined {
  return value === 'done' || value === 'retry' || value === 'escalate' ? value : undefined
}

function parseArtifacts(value: unknown): readonly SuperagentJobArtifact[] | undefined {
  if (!Array.isArray(value)) return undefined
  const rows = value.flatMap(item => {
    const a = record(item)
    const label = nonEmptyString(a?.label)
    const summary = typeof a?.summary === 'string' ? a.summary.trim() : ''
    if (a === undefined || label === undefined) return []
    const path = nonEmptyString(a.path)
    const at = typeof a.at === 'number' || typeof a.at === 'string' ? a.at : undefined
    const artifact: SuperagentJobArtifact = {
      label,
      summary,
      ...(path === undefined ? {} : { path }),
      ...(at === undefined ? {} : { at })
    }
    return [artifact]
  })
  return rows.length > 0 ? rows : undefined
}

function parseJob(raw: unknown): SuperagentJob | undefined {
  const j = record(raw)
  if (j === undefined) return undefined
  if (typeof j.id !== 'string' || typeof j.workspace_id !== 'string' || typeof j.objective !== 'string') return undefined
  if (typeof j.status !== 'string' || !STATUSES.has(j.status)) return undefined
  if (typeof j.attempt !== 'number' || typeof j.max_attempts !== 'number' || typeof j.strategy !== 'string') return undefined
  const criteria = Array.isArray(j.criteria) ? j.criteria.filter((item): item is string => typeof item === 'string') : []
  const evidence = Array.isArray(j.evidence) ? j.evidence.flatMap(item => {
    const e = record(item)
    if (e === undefined || typeof e.attempt !== 'number' || typeof e.summary !== 'string' || typeof e.at !== 'string') return []
    const verdict = verdictOf(e.verdict)
    if (verdict === undefined) return []
    const row: SuperagentJobEvidence = { attempt: e.attempt, verdict, summary: e.summary, at: e.at }
    return [row]
  }) : []
  const dependsOn = stringList(j.depends_on)
  const blockedBy = stringList(j.blocked_by)
  const runtime = nonEmptyString(j.runtime)
  const model = nonEmptyString(j.model)
  const artifacts = parseArtifacts(j.artifacts)
  return {
    id: j.id,
    workspaceId: j.workspace_id,
    objective: j.objective,
    criteria,
    status: j.status as SuperagentJobStatus,
    attempt: j.attempt,
    maxAttempts: j.max_attempts,
    strategy: j.strategy,
    taskId: typeof j.task_id === 'string' ? j.task_id : null,
    verifierTaskId: typeof j.verifier_task_id === 'string' ? j.verifier_task_id : null,
    evidence,
    updatedAt: typeof j.updated_at === 'string' ? j.updated_at : '',
    ...(dependsOn === undefined ? {} : { dependsOn }),
    ...(blockedBy === undefined ? {} : { blockedBy }),
    ...(runtime === undefined ? {} : { runtime }),
    ...(model === undefined ? {} : { model }),
    ...(artifacts === undefined ? {} : { artifacts })
  }
}

export function parseSuperagentJobs(value: unknown): readonly SuperagentJob[] {
  const result = record(value)
  if (result === undefined || !Array.isArray(result.jobs)) {
    throw new Error('The Hub answered the jobs list with something this terminal cannot read.')
  }
  return result.jobs.flatMap(raw => { const job = parseJob(raw); return job ? [job] : [] })
}

function parseMemoryEntry(raw: unknown): SuperagentMemoryEntry | undefined {
  const m = record(raw)
  const key = nonEmptyString(m?.key)
  const text = nonEmptyString(m?.text)
  if (m === undefined || key === undefined || text === undefined) return undefined
  const kind = nonEmptyString(m.kind) ?? 'fact'
  const tags = stringList(m.tags) ?? []
  const workspaceHint = nonEmptyString(m.workspace_hint) ?? nonEmptyString(m.workspaceHint)
  const source = nonEmptyString(m.source)
  const updatedRaw = m.updated_at ?? m.updatedAt
  const updatedAt = typeof updatedRaw === 'number' || typeof updatedRaw === 'string' ? updatedRaw : undefined
  return {
    key,
    kind,
    text,
    tags,
    ...(workspaceHint === undefined ? {} : { workspaceHint }),
    ...(source === undefined ? {} : { source }),
    ...(updatedAt === undefined ? {} : { updatedAt })
  }
}

export function parseSuperagentMemory(value: unknown): readonly SuperagentMemoryEntry[] {
  const result = record(value)
  const list = result?.entries ?? result?.memory ?? result?.items
  if (result === undefined || !Array.isArray(list)) {
    throw new Error('The Hub answered the memory list with something this terminal cannot read.')
  }
  return list.flatMap(raw => { const entry = parseMemoryEntry(raw); return entry ? [entry] : [] })
}

function parseScheduleEntry(raw: unknown): SuperagentScheduleEntry | undefined {
  const s = record(raw)
  const id = nonEmptyString(s?.id)
  const name = nonEmptyString(s?.name)
  const cronExpr = nonEmptyString(s?.cron_expr) ?? nonEmptyString(s?.cronExpr)
  if (s === undefined || id === undefined || name === undefined || cronExpr === undefined) return undefined
  const workspace = nonEmptyString(s.workspace) ?? nonEmptyString(s.workspace_id)
  const timezone = nonEmptyString(s.timezone)
  const reason = typeof s.reason === 'string' ? s.reason.trim() : ''
  const enabled = typeof s.enabled === 'boolean' ? s.enabled : s.enabled !== 0
  const nextRaw = s.next_run_at ?? s.nextRunAt
  const nextRunAt = typeof nextRaw === 'number' || typeof nextRaw === 'string' ? nextRaw : undefined
  const lastRaw = s.last_run_at ?? s.lastRunAt
  const lastRunAt = typeof lastRaw === 'number' || typeof lastRaw === 'string' ? lastRaw : lastRaw === null ? null : undefined
  const lastStatusRaw = s.last_status ?? s.lastStatus
  const lastStatus = typeof lastStatusRaw === 'string' ? lastStatusRaw : lastStatusRaw === null ? null : undefined
  const runCountRaw = s.run_count ?? s.runCount
  const runCount = typeof runCountRaw === 'number' ? runCountRaw : undefined
  return {
    id,
    name,
    cronExpr,
    reason,
    enabled,
    ...(workspace === undefined ? {} : { workspace }),
    ...(timezone === undefined ? {} : { timezone }),
    ...(nextRunAt === undefined ? {} : { nextRunAt }),
    ...(lastRunAt === undefined ? {} : { lastRunAt }),
    ...(lastStatus === undefined ? {} : { lastStatus }),
    ...(runCount === undefined ? {} : { runCount })
  }
}

export function parseSuperagentSchedules(value: unknown): readonly SuperagentScheduleEntry[] {
  const result = record(value)
  if (result === undefined || !Array.isArray(result.schedules)) {
    throw new Error('The Hub answered the schedules list with something this terminal cannot read.')
  }
  return result.schedules.flatMap(raw => { const row = parseScheduleEntry(raw); return row ? [row] : [] })
}

const DOT_STATUSES: ReadonlySet<string> = new Set(['active', 'paused', 'retired'])
const DOT_OUTCOMES: ReadonlySet<string> = new Set(['silent_noop', 'notified', 'acted', 'error'])
const WATCH_KINDS: ReadonlySet<string> = new Set(['github', 'web', 'webhook'])
const INBOX_KINDS: ReadonlySet<string> = new Set(['briefing', 'alert', 'decision', 'result'])

function nullableNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

function nullableString(value: unknown): string | null {
  return typeof value === 'string' && value.trim().length > 0 ? value.trim() : null
}

export function parseSuperagentDot(raw: unknown): SuperagentDotEntry | undefined {
  const d = record(raw)
  const id = nonEmptyString(d?.id)
  const name = nonEmptyString(d?.name)
  if (d === undefined || id === undefined || name === undefined) return undefined
  const statusRaw = typeof d.status === 'string' ? d.status : 'active'
  const status: SuperagentDotStatus = DOT_STATUSES.has(statusRaw) ? (statusRaw as SuperagentDotStatus) : 'active'
  const outcomeRaw = d.last_outcome ?? d.lastOutcome
  const lastOutcome: SuperagentDotOutcome | null =
    typeof outcomeRaw === 'string' && DOT_OUTCOMES.has(outcomeRaw) ? (outcomeRaw as SuperagentDotOutcome) : null
  const charter = typeof d.charter === 'string' ? d.charter.trim() : ''
  const silentRaw = d.silent_ticks ?? d.silentTicks
  const wakeRaw = d.wake_count ?? d.wakeCount
  const depthRaw = d.depth
  const memRaw = d.memory_count ?? d.memoryCount
  return {
    id,
    name,
    charter,
    status,
    workspaceId: nullableString(d.workspace_id ?? d.workspaceId),
    cadenceCron: nullableString(d.cadence_cron ?? d.cadenceCron),
    timezone: nonEmptyString(d.timezone) ?? 'UTC',
    nextWakeAt: nullableNumber(d.next_wake_at ?? d.nextWakeAt),
    lastWakeAt: nullableNumber(d.last_wake_at ?? d.lastWakeAt),
    lastOutcome,
    lastSummary: nullableString(d.last_summary ?? d.lastSummary),
    silentTicks: typeof silentRaw === 'number' && Number.isFinite(silentRaw) ? Math.max(0, Math.floor(silentRaw)) : 0,
    wakeCount: typeof wakeRaw === 'number' && Number.isFinite(wakeRaw) ? Math.max(0, Math.floor(wakeRaw)) : 0,
    depth: typeof depthRaw === 'number' && Number.isFinite(depthRaw) ? Math.max(0, Math.floor(depthRaw)) : 1,
    memoryCount: typeof memRaw === 'number' && Number.isFinite(memRaw) ? Math.max(0, Math.floor(memRaw)) : 0
  }
}

export function parseSuperagentDots(value: unknown): readonly SuperagentDotEntry[] {
  const list = Array.isArray(value) ? value : record(value)?.dots
  if (!Array.isArray(list)) {
    throw new Error('The Hub answered the agents list with something this terminal cannot read.')
  }
  return list.flatMap(raw => { const row = parseSuperagentDot(raw); return row ? [row] : [] })
}

function parseWatchEntry(raw: unknown): SuperagentWatchEntry | undefined {
  const w = record(raw)
  const id = nonEmptyString(w?.id)
  const name = nonEmptyString(w?.name)
  const target = nonEmptyString(w?.target)
  const kindRaw = typeof w?.kind === 'string' ? w.kind : ''
  if (w === undefined || id === undefined || name === undefined || target === undefined || !WATCH_KINDS.has(kindRaw)) {
    return undefined
  }
  const intervalRaw = w.interval_seconds ?? w.intervalSeconds
  const changeRaw = w.change_count ?? w.changeCount
  const enabled = typeof w.enabled === 'boolean' ? w.enabled : w.enabled !== 0
  return {
    id,
    dotId: nullableString(w.dot_id ?? w.dotId),
    name,
    kind: kindRaw as SuperagentWatchKind,
    target,
    view: nullableString(w.view),
    intervalSeconds: typeof intervalRaw === 'number' && Number.isFinite(intervalRaw) ? Math.max(1, Math.floor(intervalRaw)) : 900,
    enabled,
    lastCheckedAt: nullableNumber(w.last_checked_at ?? w.lastCheckedAt),
    lastChangedAt: nullableNumber(w.last_changed_at ?? w.lastChangedAt),
    changeCount: typeof changeRaw === 'number' && Number.isFinite(changeRaw) ? Math.max(0, Math.floor(changeRaw)) : 0,
    lastPreview: nullableString(w.last_preview ?? w.lastPreview),
    lastError: nullableString(w.last_error ?? w.lastError)
  }
}

export function parseSuperagentWatches(value: unknown): readonly SuperagentWatchEntry[] {
  const list = Array.isArray(value) ? value : record(value)?.watches
  if (!Array.isArray(list)) {
    throw new Error('The Hub answered the world watchers list with something this terminal cannot read.')
  }
  return list.flatMap(raw => { const row = parseWatchEntry(raw); return row ? [row] : [] })
}

export function parseSuperagentInboxItem(raw: unknown): SuperagentInboxEntry | undefined {
  const m = record(raw)
  const id = nonEmptyString(m?.id)
  const title = nonEmptyString(m?.title)
  if (m === undefined || id === undefined || title === undefined) return undefined
  const kindRaw = typeof m.kind === 'string' ? m.kind : 'result'
  const kind: SuperagentInboxKind = INBOX_KINDS.has(kindRaw) ? (kindRaw as SuperagentInboxKind) : 'result'
  const body = typeof m.body === 'string' ? m.body.trim() : ''
  const dotName = nonEmptyString(m.dot_name ?? m.dotName) ?? 'Superagent'
  const read = typeof m.read === 'boolean' ? m.read : Boolean(m.read)
  const createdRaw = m.created_at ?? m.createdAt
  const createdAt = typeof createdRaw === 'number' && Number.isFinite(createdRaw) ? createdRaw : 0
  return {
    id,
    dotId: nullableString(m.dot_id ?? m.dotId),
    dotName,
    kind,
    title,
    body,
    read,
    createdAt
  }
}

export function parseSuperagentInbox(value: unknown): {
  readonly items: readonly SuperagentInboxEntry[]
  readonly unreadCount: number
} {
  const result = record(value)
  const rawList = Array.isArray(value) ? value : result?.items
  if (!Array.isArray(rawList)) {
    throw new Error('The Hub answered the inbox list with something this terminal cannot read.')
  }
  const items = rawList.flatMap(raw => { const row = parseSuperagentInboxItem(raw); return row ? [row] : [] })
  const reported = result?.unread_count ?? result?.unreadCount
  const unreadCount =
    typeof reported === 'number' && Number.isFinite(reported)
      ? Math.max(0, Math.floor(reported))
      : items.filter(item => !item.read).length
  return { items, unreadCount }
}

/** True when a Hub rejects an optional RPC because it predates that feature. */
export function isUnsupportedSuperagentRpc(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')
  return /method[_\s-]?not[_\s-]?found|unknown\s+(?:rpc\s+)?method|unsupported|not\s+implemented|-32601/i.test(message)
}

/** One status word for a row. */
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
