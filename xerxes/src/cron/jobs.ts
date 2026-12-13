// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { Database } from 'bun:sqlite'
import { mkdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'
import { atomicWriteJsonSync, isAlreadyExistsError } from '../core/atomicFs.js'
import { isRecord, stringValue } from '../core/parse.js'
import { ActivityChanges } from '../runtime/activityChanges.js'
import { parseScheduleTime } from './time.js'
import { cronTimezone, dayOffsets, wallInstants, wallTime, zoneFormatter } from './timezone.js'

export interface CronJobOptions {
  readonly deliver?: string; readonly id: string; readonly lastRunAt?: string
  readonly metadata?: Readonly<Record<string, unknown>>; readonly nextRunAt?: string
  readonly oneshot?: boolean; readonly paused?: boolean; readonly prompt: string
  readonly projectRoot?: string; readonly recipient?: string; readonly timezone?: string
  readonly schedule?: string; readonly workspaceId?: string; readonly timeoutMs?: number
  readonly maxRetries?: number; readonly targetSessionId?: string; readonly stopCondition?: string
  readonly expiresAt?: string; readonly maxRuns?: number; readonly runsStarted?: number
  readonly maxModelCalls?: number; readonly maxTotalTokens?: number; readonly intervalSeconds?: number
  readonly missedRunPolicy?: 'coalesce' | 'skip'; readonly misfireGraceSeconds?: number
}

const SNAKE_KEYS: Record<string, string> = {
  lastRunAt: 'last_run_at', nextRunAt: 'next_run_at', projectRoot: 'project_root', workspaceId: 'workspace_id',
  timeoutMs: 'timeout_ms', maxRetries: 'max_retries', targetSessionId: 'target_session_id', stopCondition: 'stop_condition',
  maxTotalTokens: 'max_total_tokens', expiresAt: 'expires_at', maxRuns: 'max_runs', runsStarted: 'runs_started',
  maxModelCalls: 'max_model_calls', intervalSeconds: 'interval_seconds', missedRunPolicy: 'missed_run_policy',
  misfireGraceSeconds: 'misfire_grace_seconds',
}
const INT_FIELDS: readonly [keyof CronJobOptions, string, number, number][] = [
  ['misfireGraceSeconds', 'misfire_grace_seconds', 1, 86400], ['intervalSeconds', 'interval_seconds', 1, 86400],
  ['timeoutMs', 'timeout_ms', 1, 3_600_000], ['maxRetries', 'max_retries', 0, 10],
  ['maxRuns', 'max_runs', 1, 10000], ['runsStarted', 'runs_started', 0, Number.MAX_SAFE_INTEGER],
  ['maxModelCalls', 'max_model_calls', 1, 10000], ['maxTotalTokens', 'max_total_tokens', 1, Number.MAX_SAFE_INTEGER],
]
const OPT_STR_FIELDS: readonly [keyof CronJobOptions, string][] = [
  ['lastRunAt', 'last_run_at'], ['nextRunAt', 'next_run_at'], ['projectRoot', 'project_root'], ['workspaceId', 'workspace_id'],
]
const boundOpt = (v: unknown, min: number, max: number, name: string): number | undefined => {
  if (v === undefined) return undefined
  if (typeof v !== 'number' || !Number.isSafeInteger(v) || v < min || v > max) throw new Error(`${name} must be an integer from ${min} to ${max}`)
  return v
}
const jobRevision = (job: CronJob): string => Bun.hash(JSON.stringify(job.toRecord())).toString(16)

/** A persisted recurring or one-shot agent prompt. */
export class CronJob {
  deliver: string; readonly id: string; lastRunAt: string | undefined; metadata: Record<string, unknown>
  nextRunAt: string | undefined; oneshot: boolean; paused: boolean; readonly prompt: string
  projectRoot: string | undefined; recipient: string; readonly timezone: string; schedule: string
  workspaceId: string | undefined; readonly timeoutMs: number | undefined; readonly maxRetries: number | undefined
  readonly targetSessionId: string | undefined; readonly stopCondition: string | undefined
  readonly expiresAt: string | undefined; readonly maxRuns: number | undefined; readonly runsStarted: number
  readonly maxModelCalls: number | undefined; readonly maxTotalTokens: number | undefined
  readonly intervalSeconds: number | undefined; readonly missedRunPolicy: 'coalesce' | 'skip'
  readonly misfireGraceSeconds: number

  constructor(o: CronJobOptions) {
    if (o.missedRunPolicy !== undefined && o.missedRunPolicy !== 'coalesce' && o.missedRunPolicy !== 'skip') throw new Error('missedRunPolicy must be coalesce or skip')
    if (o.targetSessionId !== undefined && (typeof o.targetSessionId !== 'string' || !/^[a-zA-Z0-9_-]{1,128}$/.test(o.targetSessionId))) throw new Error('Invalid target session ID')
    if (o.stopCondition !== undefined && (typeof o.stopCondition !== 'string' || !o.stopCondition.trim() || o.stopCondition.length > 4000)) throw new Error('stopCondition must contain 1–4000 characters')
    this.missedRunPolicy = o.missedRunPolicy ?? 'coalesce'
    this.misfireGraceSeconds = boundOpt(o.misfireGraceSeconds, 1, 86400, 'misfireGraceSeconds') ?? 300
    this.timeoutMs = boundOpt(o.timeoutMs, 1, 3_600_000, 'timeoutMs')
    this.maxRetries = boundOpt(o.maxRetries, 0, 10, 'maxRetries')
    this.targetSessionId = o.targetSessionId
    this.stopCondition = o.stopCondition?.trim()
    if (this.stopCondition && !this.targetSessionId) throw new Error('Stop conditions require a session follow-up')
    this.expiresAt = o.expiresAt === undefined ? undefined : parseScheduleTime(o.expiresAt).toISOString()
    this.maxRuns = boundOpt(o.maxRuns, 1, 10000, 'maxRuns')
    this.runsStarted = boundOpt(o.runsStarted, 0, Number.MAX_SAFE_INTEGER, 'runsStarted') ?? 0
    this.maxModelCalls = boundOpt(o.maxModelCalls, 1, 10000, 'maxModelCalls')
    this.maxTotalTokens = boundOpt(o.maxTotalTokens, 1, Number.MAX_SAFE_INTEGER, 'maxTotalTokens')
    this.intervalSeconds = boundOpt(o.intervalSeconds, 1, 86400, 'intervalSeconds')
    if (this.intervalSeconds !== undefined && (o.oneshot || o.schedule?.trim())) throw new Error('Interval schedules cannot also be cron or one-shot')
    this.timezone = cronTimezone(o.timezone); this.id = o.id; this.prompt = o.prompt; this.schedule = o.schedule ?? ''
    this.deliver = o.deliver ?? 'none'; this.recipient = o.recipient ?? ''; this.paused = o.paused ?? false
    this.oneshot = o.oneshot ?? false; this.lastRunAt = o.lastRunAt; this.nextRunAt = o.nextRunAt
    this.projectRoot = o.projectRoot; this.workspaceId = o.workspaceId; this.metadata = { ...(o.metadata ?? {}) }
  }

  toRecord(): Record<string, unknown> {
    return {
      id: this.id, prompt: this.prompt, schedule: this.schedule, timezone: this.timezone, deliver: this.deliver,
      recipient: this.recipient, paused: this.paused, oneshot: this.oneshot, last_run_at: this.lastRunAt ?? null,
      next_run_at: this.nextRunAt ?? null, project_root: this.projectRoot ?? null, workspace_id: this.workspaceId ?? null,
      metadata: { ...this.metadata }, timeout_ms: this.timeoutMs ?? null, max_retries: this.maxRetries ?? null,
      target_session_id: this.targetSessionId ?? null, stop_condition: this.stopCondition ?? null, expires_at: this.expiresAt ?? null,
      max_runs: this.maxRuns ?? null, runs_started: this.runsStarted, max_model_calls: this.maxModelCalls ?? null,
      max_total_tokens: this.maxTotalTokens ?? null, interval_seconds: this.intervalSeconds ?? null,
      missed_run_policy: this.missedRunPolicy, misfire_grace_seconds: this.misfireGraceSeconds,
    }
  }

  static fromRecord(v: Record<string, unknown>): CronJob {
    const id = stringValue(v.id), prompt = stringValue(v.prompt)
    if (!id || !prompt) throw new Error('Cron job records require id and prompt')
    if (v.expires_at != null && typeof v.expires_at !== 'string') throw new Error('expires_at must be an ISO timestamp')
    const opts: Record<string, unknown> = {
      id, prompt, schedule: stringValue(v.schedule), timezone: v.timezone == null ? 'UTC' : v.timezone,
      deliver: stringValue(v.deliver) || 'none', recipient: stringValue(v.recipient), paused: v.paused === true, oneshot: v.oneshot === true,
    }
    if (v.missed_run_policy != null) opts.missedRunPolicy = v.missed_run_policy
    if (v.target_session_id != null) opts.targetSessionId = v.target_session_id
    if (v.stop_condition != null) opts.stopCondition = v.stop_condition
    if (v.expires_at != null) opts.expiresAt = v.expires_at
    if (isRecord(v.metadata)) opts.metadata = v.metadata
    for (const [camel, snake, min, max] of INT_FIELDS) if (v[snake] != null) opts[camel] = boundOpt(v[snake], min, max, snake)
    for (const [camel, snake] of OPT_STR_FIELDS) if (typeof v[snake] === 'string' && v[snake]) opts[camel] = v[snake]
    return new CronJob(opts as unknown as CronJobOptions)
  }
}

export interface JobStoreOptions { readonly projectRoot?: string }

/** JSON-backed persistence with an OS-released SQLite writer lock. */
export class JobStore {
  readonly activityChanges = new ActivityChanges()
  readonly projectRoot: string | undefined
  constructor(readonly path: string, options: JobStoreOptions = {}) {
    this.projectRoot = options.projectRoot
    mkdirSync(dirname(path), { recursive: true })
    try { readFileSync(path, 'utf8') } catch (error) {
      if ((error as NodeJS.ErrnoException | undefined)?.code !== 'ENOENT') throw error
      try { writeFileSync(path, '[]\n', { encoding: 'utf8', flag: 'wx', mode: 0o600 }) }
      catch (err) { if (!isAlreadyExistsError(err)) throw err }
    }
  }
  add(job: CronJob): CronJob {
    return this.mutate(() => {
      job.projectRoot ??= this.projectRoot
      const record = job.toRecord()
      CronJob.fromRecord(record)
      this.save([...this.loadEntries().filter(e => e.job.id !== job.id).map(e => e.record), record])
      return job
    })
  }
  get(jobId: string): CronJob | undefined { return this.listJobs().find(j => j.id === jobId) }
  listJobs(): CronJob[] { return this.loadEntries().map(e => e.job) }
  newId(): string { return crypto.randomUUID().replaceAll('-', '').slice(0, 12) }
  remove(jobId: string, expectedRevision?: string): boolean {
    return this.mutate(() => {
      const entries = this.loadEntries(), existing = entries.find(e => e.job.id === jobId)
      if (!existing) return false
      if (expectedRevision !== undefined && jobRevision(existing.job) !== expectedRevision) throw new Error('Schedule changed; refresh before removing')
      this.save(entries.filter(e => e.job.id !== jobId).map(e => e.record))
      return true
    })
  }
  update(jobId: string, changes: Readonly<Record<string, unknown>>, expectedRevision?: string): CronJob | undefined {
    return this.mutate(() => {
      const entries = this.loadEntries(), pos = entries.findIndex(e => e.job.id === jobId), existing = pos >= 0 ? entries[pos] : undefined
      if (!existing) return undefined
      if (expectedRevision !== undefined && jobRevision(existing.job) !== expectedRevision) throw new Error('Schedule changed; refresh before editing')
      const updated = { ...existing.record, ...Object.fromEntries(Object.entries(changes).map(([k, v]) => [SNAKE_KEYS[k] ?? k, v])) }
      const job = CronJob.fromRecord(updated)
      const records = entries.map(e => e.record); records[pos] = updated
      this.save(records)
      return job
    })
  }
  private mutate<T>(op: () => T): T {
    const lock = new Database(`${realpathSync(this.path)}.writer.sqlite`, { create: true })
    try { lock.exec('PRAGMA busy_timeout = 0'); return lock.transaction(op).immediate() } finally { lock.close() }
  }
  private loadEntries(): { record: Record<string, unknown>; job: CronJob }[] {
    const parsed: unknown = JSON.parse(readFileSync(this.path, 'utf8'))
    if (!Array.isArray(parsed)) throw new Error(`Invalid cron job store ${this.path}: expected an array`)
    const ids = new Set<string>()
    return parsed.map((record: unknown, index: number) => {
      if (!isRecord(record)) throw new Error(`Invalid cron job record ${index} in ${this.path}`)
      const job = CronJob.fromRecord(record)
      if (ids.has(job.id)) throw new Error(`Duplicate cron job ${job.id} in ${this.path}`)
      ids.add(job.id)
      return { record, job }
    })
  }
  private save(records: readonly Record<string, unknown>[]): void { atomicWriteJsonSync(this.path, records); this.activityChanges.notify() }
}

/** Calculate the first UTC minute strictly after `now` matching a 5-field POSIX cron expression. */
export function nextFireAt(schedule: string, now = new Date(), timezone = 'UTC'): Date {
  const zone = cronTimezone(timezone), formatter = zone === 'UTC' ? undefined : zoneFormatter(zone)
  const parts = schedule.trim().split(/\s+/)
  if (parts.length !== 5) throw new Error(`expected 5-field cron expression, got ${JSON.stringify(schedule)}`)
  const daySpec = parts[2] ?? '', weekDaySpec = parts[4] ?? ''
  const minutes = [...parseCronField(parts[0] ?? '', 0, 59)].sort((a, b) => a - b)
  const hours = [...parseCronField(parts[1] ?? '', 0, 23)].sort((a, b) => a - b)
  const day = parseCronField(daySpec, 1, 31), month = parseCronField(parts[3] ?? '', 1, 12)
  const weekDay = new Set([...parseCronField(weekDaySpec, 0, 7)].map(v => v === 7 ? 0 : v))
  const bothDays = daySpec !== '*' && weekDaySpec !== '*'
  const earliest = new Date(now); earliest.setUTCSeconds(0, 0); earliest.setUTCMinutes(earliest.getUTCMinutes() + 1)
  const local = formatter ? wallTime(earliest, formatter) : earliest
  const cursor = new Date(Date.UTC(local.getUTCFullYear(), local.getUTCMonth(), local.getUTCDate()))
  for (let offset = 0; offset <= 366 * 4 + 1; offset += 1) {
    const dom = day.has(cursor.getUTCDate()), dow = weekDay.has(cursor.getUTCDay())
    if (month.has(cursor.getUTCMonth() + 1) && (bothDays ? dom || dow : dom && dow)) {
      const offsets = formatter ? dayOffsets(cursor, formatter) : []
      let best: Date | undefined
      for (const hour of hours) for (const minute of minutes) {
        const c = new Date(cursor); c.setUTCHours(hour, minute, 0, 0)
        if (!formatter) { if (c >= earliest) return c; continue }
        if (best && c.getTime() - Math.max(...offsets) >= best.getTime()) break
        for (const instant of wallInstants(c, formatter, offsets)) if (instant >= earliest && (!best || instant < best)) best = instant
      }
      if (best) return best
    }
    cursor.setUTCDate(cursor.getUTCDate() + 1)
  }
  throw new Error(`no fire time found within four years for ${JSON.stringify(schedule)}`)
}
function parseCronField(spec: string, low: number, high: number): Set<number> {
  if (!spec) throw new Error('empty cron field')
  const values = new Set<number>(), int = (v: string) => { if (!/^\d+$/.test(v)) throw new Error(`invalid cron integer ${JSON.stringify(v)}`); return Number(v) }
  for (const part of spec.split(',')) {
    const [rangeSpec, stepSpec] = part.split('/', 2), step = stepSpec === undefined ? 1 : int(stepSpec)
    if (step <= 0) throw new Error(`invalid cron step ${JSON.stringify(part)}`)
    const seg = (rangeSpec ?? '').split('-', 2)
    const start = rangeSpec === '*' ? low : int(seg[0] ?? ''), end = rangeSpec === '*' ? high : seg.length === 1 ? start : int(seg[1] ?? '')
    if (start < low || end > high || start > end) throw new Error(`cron value ${JSON.stringify(rangeSpec)} outside ${low}-${high}`)
    for (let v = start; v <= end; v += step) values.add(v)
  }
  return values
}
/** Explicit operator resume acknowledges possible effects of an interrupted occurrence. */
export function resumedCronMetadata(job: CronJob): Record<string, unknown> {
  const { execution_receipt, execution_recovery_required: _r, followup_completion: _c, ...remaining } = job.metadata
  return execution_receipt == null ? remaining : { ...remaining, previous_execution_receipt: execution_receipt, execution_reviewed_at: new Date().toISOString() }
}
