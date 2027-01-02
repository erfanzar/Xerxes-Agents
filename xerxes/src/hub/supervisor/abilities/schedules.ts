// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database } from 'bun:sqlite'
import { randomUUID } from 'node:crypto'

import type { NotebookScope } from './memory.js'
import { assertScopeFields, CONTROL_CHAR_RE, requireBoundedBytes, ScheduledTimer, StmtCache } from './storeUtils.js'
import { ensureWakeOrigin, type StoredOrigin, type WakeScope } from './wakes.js'

export interface Schedule extends WakeScope {
  readonly id: string; readonly name: string; readonly cronExpr: string; readonly timezone: string
  readonly reason: string; readonly enabled: boolean; readonly nextRunAt: number
  readonly lastRunAt: number | null; readonly lastStatus: string | null; readonly runCount: number
  readonly createdAt: number; readonly updatedAt: number
  /** Failed checks in a row, and why the last run failed. A good run or Resume clears both. */
  readonly failures: number; readonly lastError: string | null
}
/** The check itself could not be done. Other errors, such as an unreachable model, say nothing about the schedule. */
export class CheckFailedError extends Error {}
export interface CreateScheduleInput { readonly name: string; readonly cronExpr: string; readonly timezone?: string; readonly reason: string; readonly enabled?: boolean }
export interface ScheduleOptions {
  readonly clock?: () => number; readonly paused?: () => boolean; readonly authorized: (scope: NotebookScope) => boolean
  readonly deliver: (schedule: Schedule) => Promise<void>; readonly onError?: (error: unknown) => void
  /** Called once when repeated failed checks pause a schedule. */
  readonly onAutoPaused?: (schedule: Schedule) => void
}
export interface ParsedCron {
  readonly minutes: ReadonlySet<number>; readonly hours: ReadonlySet<number>; readonly daysOfMonth: ReadonlySet<number>
  readonly months: ReadonlySet<number>; readonly daysOfWeek: ReadonlySet<number>; readonly domWildcard: boolean; readonly dowWildcard: boolean
}
interface ScheduleRow {
  origin: StoredOrigin
  id: string; owner: string; thread: string; workspace: string; name: string; cron_expr: string; timezone: string
  reason: string; enabled: number; next_run_at: number; last_run_at: number | null; last_status: string | null
  run_count: number; created_at: number; updated_at: number; failures: number; last_error: string | null
}

export const MIN_CRON_INTERVAL_MS = 5 * 60_000
export const MAX_ACTIVE_SCHEDULES_PER_OWNER = 50
export const MAX_FAILED_CHECKS = 3
/** Paused by its own failures, not by a person. */
export const autoPaused = (s: Pick<Schedule, 'enabled' | 'failures'>): boolean => !s.enabled && s.failures >= MAX_FAILED_CHECKS
const WEEKDAY: Readonly<Record<string, number>> = { Sun: 0, Mon: 1, Tue: 2, Wed: 3, Thu: 4, Fri: 5, Sat: 6 }
const FORMATTERS = new Map<string, Intl.DateTimeFormat>()

function getFormatter(timeZone: string): Intl.DateTimeFormat {
  let fmt = FORMATTERS.get(timeZone)
  if (!fmt) {
    fmt = new Intl.DateTimeFormat('en-US', { timeZone, year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', weekday: 'short', hourCycle: 'h23' })
    if (FORMATTERS.size < 128) FORMATTERS.set(timeZone, fmt)
  }
  return fmt
}

export function validateTimeZone(timeZone: string): string {
  const tz = timeZone.trim()
  if (!tz || tz.length > 100 || CONTROL_CHAR_RE.test(tz)) throw new Error('Invalid IANA timezone')
  try { getFormatter(tz) } catch { throw new Error(`Invalid IANA timezone: ${tz}`) }
  return tz
}

function parseIntToken(token: string, field: string): number {
  if (!/^\d+$/.test(token)) throw new Error(`Invalid integer "${token}" in cron ${field} field`)
  const v = Number.parseInt(token, 10)
  if (!Number.isSafeInteger(v)) throw new Error(`Invalid integer "${token}" in cron ${field} field`)
  return v
}

function parseField(field: string, min: number, max: number, name: string, norm?: (v: number) => number) {
  if (!field) throw new Error(`Empty cron ${name} field`)
  const values = new Set<number>()
  for (const seg of field.split(',')) {
    if (!seg) throw new Error(`Empty list entry in cron ${name} field`)
    const slash = seg.split('/')
    if (slash.length > 2) throw new Error(`Invalid step syntax "${seg}" in cron ${name} field`)
    const base = slash[0], stepStr = slash[1]
    if (!base) throw new Error(`Missing range in cron ${name} field`)
    const step = stepStr === undefined ? 1 : parseIntToken(stepStr, name)
    if (step < 1 || step > max - min + 1) throw new Error(`Invalid step "${stepStr}" in cron ${name} field`)
    let start: number, end: number
    if (base === '*') { start = min; end = max }
    else if (base.includes('-')) {
      const r = base.split('-')
      if (r.length !== 2 || !r[0] || !r[1]) throw new Error(`Invalid range "${base}" in cron ${name} field`)
      start = parseIntToken(r[0], name); end = parseIntToken(r[1], name)
      if (start < min || end > max || start > end) throw new Error(`Range "${base}" out of bounds (${min}..${max}) in cron ${name} field`)
    } else {
      if (stepStr !== undefined) throw new Error(`Step requires "*" or range in cron ${name} field (got "${seg}")`)
      const v = parseIntToken(base, name)
      if (v < min || v > max) throw new Error(`Value "${v}" out of bounds (${min}..${max}) in cron ${name} field`)
      start = end = v
    }
    for (let c = start; c <= end; c += step) values.add(norm ? norm(c) : c)
  }
  if (!values.size) throw new Error(`Cron ${name} field matched no values`)
  return { values, isWildcard: field === '*' }
}

function canMatchConsecutiveDays(p: ParsedCron): boolean {
  if (p.domWildcard && p.dowWildcard) return true
  const domAdj = (): boolean => {
    const s = [...p.daysOfMonth].sort((a, b) => a - b)
    for (let i = 1; i < s.length; i++) if (s[i]! - s[i - 1]! === 1) return true
    return p.daysOfMonth.has(1) && [28, 29, 30, 31].some(d => p.daysOfMonth.has(d))
  }
  const dowAdj = (): boolean => [0, 1, 2, 3, 4, 5, 6].some(d => p.daysOfWeek.has(d) && p.daysOfWeek.has((d + 1) % 7))
  if (!p.domWildcard && !p.dowWildcard) return domAdj() || dowAdj() || (p.daysOfMonth.size > 0 && p.daysOfWeek.size > 0)
  return p.domWildcard ? dowAdj() : domAdj()
}

export function parseCronExpression(expr: string): ParsedCron {
  const trimmed = expr.trim()
  if (!trimmed || trimmed.length > 200 || CONTROL_CHAR_RE.test(trimmed)) throw new Error('Invalid cron expression')
  const parts = trimmed.split(/\s+/)
  if (parts.length !== 5) throw new Error('Cron expression must have exactly 5 fields: min hour dom month dow')
  const [mS, hS, domS, monS, dowS] = parts as [string, string, string, string, string]
  const minutes = parseField(mS, 0, 59, 'minute'), hours = parseField(hS, 0, 23, 'hour')
  const dom = parseField(domS, 1, 31, 'day-of-month'), months = parseField(monS, 1, 12, 'month')
  const dow = parseField(dowS, 0, 7, 'day-of-week', v => (v === 7 ? 0 : v))
  const parsed: ParsedCron = { minutes: minutes.values, hours: hours.values, daysOfMonth: dom.values, months: months.values, daysOfWeek: dow.values, domWildcard: dom.isWildcard, dowWildcard: dow.isWildcard }
  const sortedM = [...parsed.minutes].sort((a, b) => a - b), sortedH = [...parsed.hours].sort((a, b) => a - b)
  if (sortedM.length > 12) throw new Error('Cron schedule interval must be at least 5 minutes')
  const slots = sortedH.flatMap(h => sortedM.map(m => h * 60 + m))
  for (let i = 1; i < slots.length; i++) if (slots[i]! - slots[i - 1]! < 5) throw new Error('Cron schedule interval must be at least 5 minutes')
  if (slots.length >= 1 && (1440 - slots[slots.length - 1]! + slots[0]!) < 5 && canMatchConsecutiveDays(parsed)) throw new Error('Cron schedule interval must be at least 5 minutes')
  return parsed
}

const stepHM = (h: number, m: number): number => h < 21 ? (21 - h) * 3_600_000 : h < 23 ? 30 * 60_000 : (m < 55 ? 55 - m : 1) * 60_000

/** Deterministic, zero-dependency 5-field cron matcher supporting IANA timezones. */
export function nextCronMatch(expr: string, afterMs: number, timeZone = 'UTC'): number {
  if (!Number.isFinite(afterMs)) throw new Error('Invalid afterMs timestamp')
  const fmt = getFormatter(validateTimeZone(timeZone)), parsed = parseCronExpression(expr)
  const sortedMin = [...parsed.minutes].sort((a, b) => a - b)
  let cand = Math.floor(afterMs / 60_000) * 60_000 + 60_000
  const deadline = cand + 4 * 366 * 86_400_000
  for (let i = 0; i < 250_000 && cand <= deadline; i++) {
    let month = 0, day = 0, hour = 0, minute = 0, weekday = 0
    for (const p of fmt.formatToParts(new Date(cand))) {
      if (p.type === 'month') month = Number.parseInt(p.value, 10)
      else if (p.type === 'day') day = Number.parseInt(p.value, 10)
      else if (p.type === 'hour') { const h = Number.parseInt(p.value, 10); hour = h === 24 ? 0 : h }
      else if (p.type === 'minute') minute = Number.parseInt(p.value, 10)
      else if (p.type === 'weekday') weekday = WEEKDAY[p.value] ?? 0
    }
    if (!parsed.months.has(month)) { cand += day < 27 ? (27 - day) * 86_400_000 : stepHM(hour, minute); continue }
    const domOk = parsed.daysOfMonth.has(day), dowOk = parsed.daysOfWeek.has(weekday)
    if (!((!parsed.domWildcard && !parsed.dowWildcard) ? (domOk || dowOk) : (domOk && dowOk))) { cand += stepHM(hour, minute); continue }
    if (!parsed.hours.has(hour)) { cand += (minute < 25 ? 25 - minute : minute < 55 ? 55 - minute : 1) * 60_000; continue }
    if (!parsed.minutes.has(minute)) {
      const next = sortedMin.find(m => m > minute)
      cand += Math.max(1, Math.min(next === undefined ? 60 - minute : next - minute, 15)) * 60_000; continue
    }
    return cand
  }
  throw new Error('Cron expression has no valid occurrence within the next 4 years')
}

const toSchedule = (r: ScheduleRow): Schedule => ({
  id: r.id, origin: r.origin, owner: r.owner, thread: r.thread, workspace: r.workspace, name: r.name, cronExpr: r.cron_expr,
  timezone: r.timezone, reason: r.reason, enabled: r.enabled === 1, nextRunAt: r.next_run_at,
  lastRunAt: r.last_run_at, lastStatus: r.last_status, runCount: r.run_count, createdAt: r.created_at, updatedAt: r.updated_at,
  failures: r.failures, lastError: r.last_error,
})

/** Durable recurring cron schedules scoped by (owner, thread, workspace). Data-only triggers. */
export class SupervisorSchedules {
  private readonly s: StmtCache
  private readonly clock: () => number
  private readonly paused: () => boolean
  private readonly timer = new ScheduledTimer()
  private started = false
  private disposed = false
  private activeTick: Promise<readonly Schedule[]> | undefined

  constructor(db: Database, private readonly options: ScheduleOptions) {
    this.clock = options.clock ?? Date.now
    this.paused = options.paused ?? (() => false)
    this.s = new StmtCache(db)
    db.exec(`CREATE TABLE IF NOT EXISTS hub_superagent_schedules (
      id TEXT PRIMARY KEY, owner TEXT NOT NULL, thread TEXT NOT NULL, workspace TEXT NOT NULL,
      name TEXT NOT NULL, cron_expr TEXT NOT NULL, timezone TEXT NOT NULL, reason TEXT NOT NULL,
      enabled INTEGER NOT NULL CHECK(enabled IN (0, 1)), next_run_at INTEGER NOT NULL,
      last_run_at INTEGER, last_status TEXT, run_count INTEGER NOT NULL DEFAULT 0, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL);
      CREATE INDEX IF NOT EXISTS hub_superagent_schedules_due ON hub_superagent_schedules(enabled, next_run_at);
      CREATE INDEX IF NOT EXISTS hub_superagent_schedules_owner ON hub_superagent_schedules(owner, updated_at DESC);`)
    ensureWakeOrigin(db, 'schedules')
    const columns = new Set(db.query<{ name: string }, []>('PRAGMA table_info(hub_superagent_schedules)').all().map(c => c.name))
    if (!columns.has('failures')) db.exec('ALTER TABLE hub_superagent_schedules ADD COLUMN failures INTEGER NOT NULL DEFAULT 0')
    if (!columns.has('last_error')) db.exec('ALTER TABLE hub_superagent_schedules ADD COLUMN last_error TEXT')
  }

  private assertActiveBudget(owner: string): void {
    const active = this.s.q<{ n: number }, [string]>('SELECT COUNT(*) AS n FROM hub_superagent_schedules WHERE owner=? AND enabled=1').get(owner)?.n ?? 0
    if (active >= MAX_ACTIVE_SCHEDULES_PER_OWNER) throw new Error(`Active schedule budget exceeded (max ${MAX_ACTIVE_SCHEDULES_PER_OWNER} per owner)`)
  }

  create(scope: WakeScope, input: CreateScheduleInput): Schedule {
    this.check(scope)
    if (!this.options.authorized(scope)) throw new Error('Owner no longer authorized')
    const name = input.name.trim()
    if (!name || name.length > 80 || CONTROL_CHAR_RE.test(name)) throw new Error('Schedule name must be 1..80 printable characters')
    const reason = requireBoundedBytes(input.reason, 2000, 'Schedule reason'), timezone = validateTimeZone(input.timezone ?? 'UTC')
    const cronExpr = input.cronExpr.trim()
    parseCronExpression(cronExpr)
    const now = this.clock(), nextRunAt = nextCronMatch(cronExpr, now, timezone), enabled = input.enabled ?? true, id = `sched-${randomUUID()}`
    this.s.tx(() => {
      if (enabled) this.assertActiveBudget(scope.owner)
      this.s.q(`INSERT INTO hub_superagent_schedules (id,owner,thread,workspace,name,cron_expr,timezone,reason,enabled,next_run_at,last_run_at,last_status,run_count,created_at,updated_at,origin)
        VALUES (?,?,?,?,?,?,?,?,?,?,NULL,NULL,0,?,?,?)`).run(id, scope.owner, scope.thread, scope.workspace, name, cronExpr, timezone, reason, enabled ? 1 : 0, nextRunAt, now, now, scope.origin ?? 'untrusted')
    })
    this.refresh()
    return this.require(scope, id)
  }

  get(scope: NotebookScope, id: string): Schedule | undefined {
    this.check(scope)
    const row = this.s.q<ScheduleRow, [string, string, string, string]>('SELECT * FROM hub_superagent_schedules WHERE id=? AND owner=? AND thread=? AND workspace=?')
      .get(id, scope.owner, scope.thread, scope.workspace)
    return row ? toSchedule(row) : undefined
  }

  list(scope: NotebookScope): readonly Schedule[] {
    this.check(scope)
    return this.s.q<ScheduleRow, [string, string, string]>('SELECT * FROM hub_superagent_schedules WHERE owner=? AND thread=? AND workspace=? ORDER BY next_run_at ASC, id ASC LIMIT 200')
      .all(scope.owner, scope.thread, scope.workspace).map(toSchedule)
  }

  listForOwner(owner: string, limit = 100): readonly Schedule[] {
    if (this.disposed || !owner.trim() || owner.length > 200 || CONTROL_CHAR_RE.test(owner)) throw new Error('Invalid schedule owner')
    if (!Number.isInteger(limit)) throw new Error('Schedule limit must be an integer')
    return this.s.q<ScheduleRow, [string, number]>('SELECT * FROM hub_superagent_schedules WHERE owner=? ORDER BY enabled DESC, next_run_at ASC, id ASC LIMIT ?')
      .all(owner, Math.max(1, Math.min(200, limit))).map(toSchedule)
  }

  toggle(scope: WakeScope, id: string, enabled: boolean): Schedule {
    const existing = this.require(scope, id)
    if (enabled && !this.options.authorized(scope)) throw new Error('Owner no longer authorized')
    const now = this.clock(), nextRunAt = enabled ? nextCronMatch(existing.cronExpr, now, existing.timezone) : existing.nextRunAt
    this.s.tx(() => {
      if (enabled && !existing.enabled) this.assertActiveBudget(scope.owner)
      this.s.q(`UPDATE hub_superagent_schedules SET enabled=?, next_run_at=?, updated_at=?,
        origin=CASE WHEN ?='owner' THEN origin ELSE 'untrusted' END WHERE id=? AND owner=? AND thread=? AND workspace=?`)
        .run(enabled ? 1 : 0, nextRunAt, now, scope.origin ?? 'untrusted', id, scope.owner, scope.thread, scope.workspace)
      if (enabled) this.s.q('UPDATE hub_superagent_schedules SET failures=0, last_error=NULL WHERE id=?').run(id)
    })
    this.refresh()
    return this.require(scope, id)
  }

  remove(scope: NotebookScope, id: string): boolean {
    this.check(scope)
    const ok = this.s.q('DELETE FROM hub_superagent_schedules WHERE id=? AND owner=? AND thread=? AND workspace=?').run(id, scope.owner, scope.thread, scope.workspace).changes === 1
    this.refresh()
    return ok
  }

  tick(now?: number): Promise<readonly Schedule[]> {
    if (this.activeTick !== undefined) return this.activeTick
    const run = async (): Promise<readonly Schedule[]> => {
      if (this.disposed || this.paused()) return []
      const current = now ?? this.clock()
      if (!Number.isFinite(current)) throw new Error('Invalid tick timestamp')
      const due = this.s.q<ScheduleRow, [number]>('SELECT * FROM hub_superagent_schedules WHERE enabled=1 AND next_run_at<=? ORDER BY next_run_at ASC, id ASC LIMIT 50').all(current)
      const fired: Schedule[] = []
      for (const row of due) {
        if (this.disposed || this.paused()) break
        const nextRunAt = nextCronMatch(row.cron_expr, Math.max(current, row.next_run_at), row.timezone)
        if (!this.options.authorized(row)) {
          this.s.q("UPDATE hub_superagent_schedules SET next_run_at=?, last_status='blocked', updated_at=? WHERE id=? AND enabled=1 AND next_run_at=?").run(nextRunAt, current, row.id, row.next_run_at)
          continue
        }
        if (this.s.q("UPDATE hub_superagent_schedules SET next_run_at=?, last_run_at=?, last_status='running', run_count=run_count+1, updated_at=? WHERE id=? AND enabled=1 AND next_run_at=?")
          .run(nextRunAt, current, current, row.id, row.next_run_at).changes !== 1) continue
        const snap: Schedule = { ...toSchedule(row), nextRunAt, lastRunAt: current, lastStatus: 'running', runCount: row.run_count + 1, updatedAt: current }
        try {
          await this.options.deliver(snap)
          if (this.disposed) return fired
          const t = this.clock()
          this.s.q("UPDATE hub_superagent_schedules SET last_status='delivered', failures=0, last_error=NULL, updated_at=? WHERE id=?").run(t, row.id)
          fired.push({ ...snap, lastStatus: 'delivered', failures: 0, lastError: null, updatedAt: t })
        } catch (error) {
          if (!this.disposed) {
            const t = this.clock(), { paused, ...outcome } = this.recordFailure(row.id, error, t)
            const failed: Schedule = { ...snap, ...outcome, lastStatus: 'failed', updatedAt: t }
            fired.push(failed)
            if (paused) { try { this.options.onAutoPaused?.(failed) } catch (e) { this.options.onError?.(e) } }
          }
          this.options.onError?.(error)
        }
      }
      return fired
    }
    this.activeTick = run().finally(() => { this.activeTick = undefined; this.refresh() })
    return this.activeTick
  }

  /** Only a check that could not be done counts towards the pause. Read the row again: it may have changed during the run. */
  private recordFailure(id: string, error: unknown, at: number): { paused: boolean; enabled: boolean; failures: number; lastError: string } {
    const counts = error instanceof CheckFailedError, lastError = (error instanceof Error ? error.message : String(error)).slice(0, 400)
    return this.s.tx(() => {
      const row = this.s.q<{ enabled: number; failures: number }, [string]>('SELECT enabled, failures FROM hub_superagent_schedules WHERE id=?').get(id)
      if (!row) return { paused: false, enabled: false, failures: 0, lastError }
      const failures = row.failures + (counts ? 1 : 0), paused = counts && row.enabled === 1 && failures >= MAX_FAILED_CHECKS
      const enabled = row.enabled === 1 && !paused
      this.s.q("UPDATE hub_superagent_schedules SET last_status='failed', last_error=?, failures=?, enabled=?, updated_at=? WHERE id=?").run(lastError, failures, enabled ? 1 : 0, at, id)
      return { paused, enabled, failures, lastError }
    })
  }

  start(): void { if (!this.disposed) { this.started = true; this.refresh() } }
  dispose(): void { this.disposed = true; this.started = false; this.timer.clear(); this.s.clear() }
  refresh(): void {
    this.timer.clear()
    if (this.disposed || !this.started || this.paused()) return
    const next = this.s.q<{ next_run_at: number }, []>('SELECT next_run_at FROM hub_superagent_schedules WHERE enabled=1 ORDER BY next_run_at ASC LIMIT 1').get()
    if (next) this.timer.arm(next.next_run_at - this.clock(), () => { void this.tick().catch(err => this.options.onError?.(err)) })
  }

  private require(scope: NotebookScope, id: string): Schedule { const s = this.get(scope, id); if (!s) throw new Error('Schedule not found in this scope'); return s }
  private check(scope: NotebookScope): void { if (this.disposed) throw new Error('Invalid or disposed schedule scope'); assertScopeFields(scope, 'Invalid or disposed schedule scope') }
}
