// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database } from 'bun:sqlite'
import { randomUUID } from 'node:crypto'

import type { NotebookScope } from './memory.js'

export interface Schedule extends NotebookScope {
  readonly id: string
  readonly name: string
  readonly cronExpr: string
  readonly timezone: string
  readonly reason: string
  readonly enabled: boolean
  readonly nextRunAt: number
  readonly lastRunAt: number | null
  readonly lastStatus: string | null
  readonly runCount: number
  readonly createdAt: number
  readonly updatedAt: number
}

export interface CreateScheduleInput {
  readonly name: string
  readonly cronExpr: string
  readonly timezone?: string
  readonly reason: string
  readonly enabled?: boolean
}

export interface ScheduleOptions {
  readonly clock?: () => number
  readonly paused?: () => boolean
  readonly authorized: (scope: NotebookScope) => boolean
  readonly deliver: (schedule: Schedule) => Promise<void>
  readonly onError?: (error: unknown) => void
}

interface ScheduleRow {
  id: string
  owner: string
  thread: string
  workspace: string
  name: string
  cron_expr: string
  timezone: string
  reason: string
  enabled: number
  next_run_at: number
  last_run_at: number | null
  last_status: string | null
  run_count: number
  created_at: number
  updated_at: number
}

export interface ParsedCron {
  readonly minutes: ReadonlySet<number>
  readonly hours: ReadonlySet<number>
  readonly daysOfMonth: ReadonlySet<number>
  readonly months: ReadonlySet<number>
  readonly daysOfWeek: ReadonlySet<number>
  readonly domWildcard: boolean
  readonly dowWildcard: boolean
}

export const MIN_CRON_INTERVAL_MS = 5 * 60_000
export const MAX_ACTIVE_SCHEDULES_PER_OWNER = 50

const MAX_NAME_LENGTH = 80
const MAX_REASON_BYTES = 2000
const MAX_CRON_LENGTH = 200
const MAX_TIMEZONE_LENGTH = 100
const MAX_SEARCH_SPAN_MS = 4 * 366 * 86_400_000
const MAX_SEARCH_ITERATIONS = 250_000
const MAX_TIMER_DELAY_MS = 2_147_483_647
const CONTROL_CHAR_PATTERN = /[\u0000-\u001f\u007f]/

const WEEKDAY_MAP: Readonly<Record<string, number>> = {
  Sun: 0,
  Mon: 1,
  Tue: 2,
  Wed: 3,
  Thu: 4,
  Fri: 5,
  Sat: 6,
}

const FORMATTER_CACHE = new Map<string, Intl.DateTimeFormat>()

function getFormatter(timeZone: string): Intl.DateTimeFormat {
  let formatter = FORMATTER_CACHE.get(timeZone)
  if (formatter === undefined) {
    formatter = new Intl.DateTimeFormat('en-US', {
      timeZone,
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      weekday: 'short',
      hourCycle: 'h23',
    })
    if (FORMATTER_CACHE.size < 128) FORMATTER_CACHE.set(timeZone, formatter)
  }
  return formatter
}

export function validateTimeZone(timeZone: string): string {
  const trimmed = timeZone.trim()
  if (trimmed === '' || trimmed.length > MAX_TIMEZONE_LENGTH || CONTROL_CHAR_PATTERN.test(trimmed)) {
    throw new Error('Invalid IANA timezone')
  }
  try {
    getFormatter(trimmed)
  } catch {
    throw new Error(`Invalid IANA timezone: ${trimmed}`)
  }
  return trimmed
}

function parseInteger(token: string, fieldName: string): number {
  if (!/^\d+$/.test(token)) throw new Error(`Invalid integer "${token}" in cron ${fieldName} field`)
  const value = Number.parseInt(token, 10)
  if (!Number.isSafeInteger(value)) throw new Error(`Invalid integer "${token}" in cron ${fieldName} field`)
  return value
}

function parseField(
  field: string,
  min: number,
  max: number,
  fieldName: string,
  normalize?: (value: number) => number,
): { readonly values: ReadonlySet<number>; readonly isWildcard: boolean } {
  if (field === '') throw new Error(`Empty cron ${fieldName} field`)
  const values = new Set<number>()
  const isWildcard = field === '*'
  const segments = field.split(',')
  for (const segment of segments) {
    if (segment === '') throw new Error(`Empty list entry in cron ${fieldName} field`)
    const slashParts = segment.split('/')
    if (slashParts.length > 2) throw new Error(`Invalid step syntax "${segment}" in cron ${fieldName} field`)
    const base = slashParts[0]
    if (base === undefined || base === '') throw new Error(`Missing range in cron ${fieldName} field`)
    const stepStr = slashParts[1]
    const step = stepStr === undefined ? 1 : parseInteger(stepStr, fieldName)
    if (step < 1 || step > max - min + 1) {
      throw new Error(`Invalid step "${stepStr}" in cron ${fieldName} field`)
    }

    let start: number
    let end: number
    if (base === '*') {
      start = min
      end = max
    } else if (base.includes('-')) {
      const rangeParts = base.split('-')
      if (rangeParts.length !== 2) throw new Error(`Invalid range "${base}" in cron ${fieldName} field`)
      const startToken = rangeParts[0]
      const endToken = rangeParts[1]
      if (startToken === undefined || endToken === undefined) {
        throw new Error(`Invalid range "${base}" in cron ${fieldName} field`)
      }
      start = parseInteger(startToken, fieldName)
      end = parseInteger(endToken, fieldName)
      if (start < min || end > max || start > end) {
        throw new Error(`Range "${base}" out of bounds (${min}..${max}) in cron ${fieldName} field`)
      }
    } else {
      if (stepStr !== undefined) {
        throw new Error(`Step requires "*" or range in cron ${fieldName} field (got "${segment}")`)
      }
      const single = parseInteger(base, fieldName)
      if (single < min || single > max) {
        throw new Error(`Value "${single}" out of bounds (${min}..${max}) in cron ${fieldName} field`)
      }
      start = single
      end = single
    }

    for (let current = start; current <= end; current += step) {
      values.add(normalize === undefined ? current : normalize(current))
    }
  }
  if (values.size === 0) throw new Error(`Cron ${fieldName} field matched no values`)
  return { values, isWildcard }
}

function canMatchConsecutiveDays(parsed: ParsedCron): boolean {
  if (parsed.domWildcard && parsed.dowWildcard) return true
  const checkDom = (): boolean => {
    const sorted = [...parsed.daysOfMonth].sort((a, b) => a - b)
    for (let i = 1; i < sorted.length; i += 1) {
      const prev = sorted[i - 1]
      const curr = sorted[i]
      if (prev !== undefined && curr !== undefined && curr - prev === 1) return true
    }
    // End of month (28/29/30/31) followed by day 1 of next month.
    if (parsed.daysOfMonth.has(1) && [28, 29, 30, 31].some(day => parsed.daysOfMonth.has(day))) return true
    return false
  }
  const checkDow = (): boolean => {
    for (let d = 0; d < 7; d += 1) {
      if (parsed.daysOfWeek.has(d) && parsed.daysOfWeek.has((d + 1) % 7)) return true
    }
    return false
  }
  if (!parsed.domWildcard && !parsed.dowWildcard) {
    // Standard Vixie OR semantics: if either matches on adjacent days, consecutive days can fire.
    return checkDom() || checkDow() || parsed.daysOfMonth.size > 0 && parsed.daysOfWeek.size > 0
  }
  return parsed.domWildcard ? checkDow() : checkDom()
}

function assertMinInterval(parsed: ParsedCron): void {
  const minutes = [...parsed.minutes].sort((a, b) => a - b)
  const hours = [...parsed.hours].sort((a, b) => a - b)
  if (minutes.length > 12) {
    throw new Error('Cron schedule interval must be at least 5 minutes')
  }
  const slots: number[] = []
  for (const hour of hours) {
    for (const minute of minutes) {
      slots.push(hour * 60 + minute)
    }
  }
  for (let i = 1; i < slots.length; i += 1) {
    const prev = slots[i - 1]
    const curr = slots[i]
    if (prev !== undefined && curr !== undefined && curr - prev < 5) {
      throw new Error('Cron schedule interval must be at least 5 minutes')
    }
  }
  const first = slots[0]
  const last = slots[slots.length - 1]
  if (first !== undefined && last !== undefined && slots.length >= 1) {
    const wrapMinutes = 1440 - last + first
    if (wrapMinutes < 5 && canMatchConsecutiveDays(parsed)) {
      throw new Error('Cron schedule interval must be at least 5 minutes')
    }
  }
}

export function parseCronExpression(expr: string): ParsedCron {
  const trimmed = expr.trim()
  if (trimmed === '' || trimmed.length > MAX_CRON_LENGTH || CONTROL_CHAR_PATTERN.test(trimmed)) {
    throw new Error('Invalid cron expression')
  }
  const parts = trimmed.split(/\s+/)
  if (parts.length !== 5) {
    throw new Error('Cron expression must have exactly 5 fields: min hour dom month dow')
  }
  const [minStr, hourStr, domStr, monthStr, dowStr] = parts
  if (
    minStr === undefined ||
    hourStr === undefined ||
    domStr === undefined ||
    monthStr === undefined ||
    dowStr === undefined
  ) {
    throw new Error('Cron expression must have exactly 5 fields: min hour dom month dow')
  }
  const minutes = parseField(minStr, 0, 59, 'minute')
  const hours = parseField(hourStr, 0, 23, 'hour')
  const dom = parseField(domStr, 1, 31, 'day-of-month')
  const months = parseField(monthStr, 1, 12, 'month')
  const dow = parseField(dowStr, 0, 7, 'day-of-week', value => (value === 7 ? 0 : value))

  const parsed: ParsedCron = {
    minutes: minutes.values,
    hours: hours.values,
    daysOfMonth: dom.values,
    months: months.values,
    daysOfWeek: dow.values,
    domWildcard: dom.isWildcard,
    dowWildcard: dow.isWildcard,
  }
  assertMinInterval(parsed)
  return parsed
}

interface ZonedParts {
  readonly year: number
  readonly month: number
  readonly day: number
  readonly hour: number
  readonly minute: number
  readonly weekday: number
}

function getZonedParts(ms: number, formatter: Intl.DateTimeFormat): ZonedParts {
  let year = 0
  let month = 0
  let day = 0
  let hour = 0
  let minute = 0
  let weekday = 0
  for (const part of formatter.formatToParts(new Date(ms))) {
    switch (part.type) {
      case 'year': year = Number.parseInt(part.value, 10); break
      case 'month': month = Number.parseInt(part.value, 10); break
      case 'day': day = Number.parseInt(part.value, 10); break
      case 'hour': {
        const parsed = Number.parseInt(part.value, 10)
        hour = parsed === 24 ? 0 : parsed
        break
      }
      case 'minute': minute = Number.parseInt(part.value, 10); break
      case 'weekday': weekday = WEEKDAY_MAP[part.value] ?? 0; break
      default: break
    }
  }
  return { year, month, day, hour, minute, weekday }
}

function matchesDay(parsed: ParsedCron, day: number, weekday: number): boolean {
  const domMatch = parsed.daysOfMonth.has(day)
  const dowMatch = parsed.daysOfWeek.has(weekday)
  if (!parsed.domWildcard && !parsed.dowWildcard) return domMatch || dowMatch
  return domMatch && dowMatch
}

/**
 * Deterministic, zero-dependency 5-field cron matcher supporting IANA timezones.
 * Returns the first epoch millisecond strictly greater than `afterMs` matching `expr`.
 */
export function nextCronMatch(expr: string, afterMs: number, timeZone = 'UTC'): number {
  if (!Number.isFinite(afterMs)) throw new Error('Invalid afterMs timestamp')
  const validTz = validateTimeZone(timeZone)
  const parsed = parseCronExpression(expr)
  const formatter = getFormatter(validTz)
  const sortedMinutes = [...parsed.minutes].sort((a, b) => a - b)

  let candidate = Math.floor(afterMs / 60_000) * 60_000 + 60_000
  const deadline = candidate + MAX_SEARCH_SPAN_MS

  for (let iterations = 0; iterations < MAX_SEARCH_ITERATIONS && candidate <= deadline; iterations += 1) {
    const parts = getZonedParts(candidate, formatter)

    if (!parsed.months.has(parts.month)) {
      if (parts.day < 27) {
        candidate += (27 - parts.day) * 86_400_000
      } else if (parts.hour < 21) {
        candidate += (21 - parts.hour) * 3_600_000
      } else if (parts.hour < 23) {
        candidate += 30 * 60_000
      } else if (parts.minute < 55) {
        candidate += (55 - parts.minute) * 60_000
      } else {
        candidate += 60_000
      }
      continue
    }

    if (!matchesDay(parsed, parts.day, parts.weekday)) {
      if (parts.hour < 21) {
        candidate += (21 - parts.hour) * 3_600_000
      } else if (parts.hour < 23) {
        candidate += 30 * 60_000
      } else if (parts.minute < 55) {
        candidate += (55 - parts.minute) * 60_000
      } else {
        candidate += 60_000
      }
      continue
    }

    if (!parsed.hours.has(parts.hour)) {
      if (parts.minute < 25) {
        candidate += (25 - parts.minute) * 60_000
      } else if (parts.minute < 55) {
        candidate += (55 - parts.minute) * 60_000
      } else {
        candidate += 60_000
      }
      continue
    }

    if (!parsed.minutes.has(parts.minute)) {
      const nextMinute = sortedMinutes.find(minute => minute > parts.minute)
      const deltaMinutes = nextMinute === undefined ? 60 - parts.minute : nextMinute - parts.minute
      candidate += Math.max(1, Math.min(deltaMinutes, 15)) * 60_000
      continue
    }

    return candidate
  }

  throw new Error('Cron expression has no valid occurrence within the next 4 years')
}

function toSchedule(row: ScheduleRow): Schedule {
  return {
    id: row.id,
    owner: row.owner,
    thread: row.thread,
    workspace: row.workspace,
    name: row.name,
    cronExpr: row.cron_expr,
    timezone: row.timezone,
    reason: row.reason,
    enabled: row.enabled === 1,
    nextRunAt: row.next_run_at,
    lastRunAt: row.last_run_at,
    lastStatus: row.last_status,
    runCount: row.run_count,
    createdAt: row.created_at,
    updatedAt: row.updated_at,
  }
}

/**
 * Durable recurring cron schedules scoped by (owner, thread, workspace).
 * Schedules are data-only triggers: they never grant execution authority and
 * advance `next_run_at` atomically before delivery so restarts never double-fire.
 */
export class SupervisorSchedules {
  private readonly clock: () => number
  private readonly paused: () => boolean
  private timer: ReturnType<typeof setTimeout> | undefined
  private started = false
  private disposed = false
  private activeTick: Promise<readonly Schedule[]> | undefined

  constructor(private readonly db: Database, private readonly options: ScheduleOptions) {
    this.clock = options.clock ?? Date.now
    this.paused = options.paused ?? (() => false)
    db.exec(`CREATE TABLE IF NOT EXISTS hub_superagent_schedules (
      id TEXT PRIMARY KEY,
      owner TEXT NOT NULL,
      thread TEXT NOT NULL,
      workspace TEXT NOT NULL,
      name TEXT NOT NULL,
      cron_expr TEXT NOT NULL,
      timezone TEXT NOT NULL,
      reason TEXT NOT NULL,
      enabled INTEGER NOT NULL CHECK(enabled IN (0, 1)),
      next_run_at INTEGER NOT NULL,
      last_run_at INTEGER,
      last_status TEXT,
      run_count INTEGER NOT NULL DEFAULT 0,
      created_at INTEGER NOT NULL,
      updated_at INTEGER NOT NULL
    );
    CREATE INDEX IF NOT EXISTS hub_superagent_schedules_due
      ON hub_superagent_schedules(enabled, next_run_at);
    CREATE INDEX IF NOT EXISTS hub_superagent_schedules_owner
      ON hub_superagent_schedules(owner, updated_at DESC);`)
  }

  create(scope: NotebookScope, input: CreateScheduleInput): Schedule {
    this.check(scope)
    if (!this.options.authorized(scope)) throw new Error('Owner no longer authorized')
    const name = input.name.trim()
    if (name.length < 1 || name.length > MAX_NAME_LENGTH || CONTROL_CHAR_PATTERN.test(name)) {
      throw new Error(`Schedule name must be 1..${MAX_NAME_LENGTH} printable characters`)
    }
    const reason = input.reason.trim()
    if (reason === '' || Buffer.byteLength(reason) > MAX_REASON_BYTES) {
      throw new Error(`Schedule reason must contain 1..${MAX_REASON_BYTES} bytes`)
    }
    const timezone = validateTimeZone(input.timezone ?? 'UTC')
    const cronExpr = input.cronExpr.trim()
    parseCronExpression(cronExpr)
    const now = this.clock()
    const nextRunAt = nextCronMatch(cronExpr, now, timezone)
    const enabled = input.enabled ?? true
    const id = `sched-${randomUUID()}`

    this.db.transaction(() => {
      if (enabled) {
        const activeCount = this.db.query<{ n: number }, [string]>(
          'SELECT COUNT(*) AS n FROM hub_superagent_schedules WHERE owner=? AND enabled=1',
        ).get(scope.owner)?.n ?? 0
        if (activeCount >= MAX_ACTIVE_SCHEDULES_PER_OWNER) {
          throw new Error(`Active schedule budget exceeded (max ${MAX_ACTIVE_SCHEDULES_PER_OWNER} per owner)`)
        }
      }
      this.db.query(`INSERT INTO hub_superagent_schedules
        (id, owner, thread, workspace, name, cron_expr, timezone, reason, enabled, next_run_at, last_run_at, last_status, run_count, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 0, ?, ?)`).run(
        id,
        scope.owner,
        scope.thread,
        scope.workspace,
        name,
        cronExpr,
        timezone,
        reason,
        enabled ? 1 : 0,
        nextRunAt,
        now,
        now,
      )
    }).immediate()

    this.refresh()
    return this.require(scope, id)
  }

  get(scope: NotebookScope, id: string): Schedule | undefined {
    this.check(scope)
    const row = this.db.query<ScheduleRow, [string, string, string, string]>(
      'SELECT * FROM hub_superagent_schedules WHERE id=? AND owner=? AND thread=? AND workspace=?',
    ).get(id, scope.owner, scope.thread, scope.workspace)
    return row === null ? undefined : toSchedule(row)
  }

  list(scope: NotebookScope): readonly Schedule[] {
    this.check(scope)
    return this.db.query<ScheduleRow, [string, string, string]>(
      'SELECT * FROM hub_superagent_schedules WHERE owner=? AND thread=? AND workspace=? ORDER BY next_run_at ASC, id ASC LIMIT 200',
    ).all(scope.owner, scope.thread, scope.workspace).map(toSchedule)
  }

  listForOwner(owner: string, limit = 100): readonly Schedule[] {
    if (this.disposed || owner.trim() === '' || owner.length > 200 || CONTROL_CHAR_PATTERN.test(owner)) {
      throw new Error('Invalid schedule owner')
    }
    if (!Number.isInteger(limit)) throw new Error('Schedule limit must be an integer')
    const bounded = Math.max(1, Math.min(200, limit))
    return this.db.query<ScheduleRow, [string, number]>(
      'SELECT * FROM hub_superagent_schedules WHERE owner=? ORDER BY enabled DESC, next_run_at ASC, id ASC LIMIT ?',
    ).all(owner, bounded).map(toSchedule)
  }

  toggle(scope: NotebookScope, id: string, enabled: boolean): Schedule {
    const existing = this.require(scope, id)
    if (enabled && !this.options.authorized(scope)) throw new Error('Owner no longer authorized')
    const now = this.clock()
    const nextRunAt = enabled ? nextCronMatch(existing.cronExpr, now, existing.timezone) : existing.nextRunAt

    this.db.transaction(() => {
      if (enabled && !existing.enabled) {
        const activeCount = this.db.query<{ n: number }, [string]>(
          'SELECT COUNT(*) AS n FROM hub_superagent_schedules WHERE owner=? AND enabled=1',
        ).get(scope.owner)?.n ?? 0
        if (activeCount >= MAX_ACTIVE_SCHEDULES_PER_OWNER) {
          throw new Error(`Active schedule budget exceeded (max ${MAX_ACTIVE_SCHEDULES_PER_OWNER} per owner)`)
        }
      }
      this.db.query(
        'UPDATE hub_superagent_schedules SET enabled=?, next_run_at=?, updated_at=? WHERE id=? AND owner=? AND thread=? AND workspace=?',
      ).run(enabled ? 1 : 0, nextRunAt, now, id, scope.owner, scope.thread, scope.workspace)
    }).immediate()

    this.refresh()
    return this.require(scope, id)
  }

  remove(scope: NotebookScope, id: string): boolean {
    this.check(scope)
    const removed = this.db.query(
      'DELETE FROM hub_superagent_schedules WHERE id=? AND owner=? AND thread=? AND workspace=?',
    ).run(id, scope.owner, scope.thread, scope.workspace).changes === 1
    this.refresh()
    return removed
  }

  tick(now?: number): Promise<readonly Schedule[]> {
    if (this.activeTick !== undefined) return this.activeTick
    const run = async (): Promise<readonly Schedule[]> => {
      if (this.disposed || this.paused()) return []
      const current = now ?? this.clock()
      if (!Number.isFinite(current)) throw new Error('Invalid tick timestamp')
      const due = this.db.query<ScheduleRow, [number]>(
        'SELECT * FROM hub_superagent_schedules WHERE enabled=1 AND next_run_at<=? ORDER BY next_run_at ASC, id ASC LIMIT 50',
      ).all(current)
      const fired: Schedule[] = []
      for (const row of due) {
        if (this.disposed || this.paused()) break
        const nextRunAt = nextCronMatch(row.cron_expr, Math.max(current, row.next_run_at), row.timezone)
        if (!this.options.authorized(row)) {
          this.db.query(
            "UPDATE hub_superagent_schedules SET next_run_at=?, last_status='blocked', updated_at=? WHERE id=? AND enabled=1 AND next_run_at=?",
          ).run(nextRunAt, current, row.id, row.next_run_at)
          continue
        }
        // Advance next_run_at atomically BEFORE delivery so crashes never double-fire on restart.
        const claimed = this.db.query(`UPDATE hub_superagent_schedules
          SET next_run_at=?, last_run_at=?, last_status='running', run_count=run_count+1, updated_at=?
          WHERE id=? AND enabled=1 AND next_run_at=?`).run(nextRunAt, current, current, row.id, row.next_run_at).changes === 1
        if (!claimed) continue

        const snapshot: Schedule = {
          ...toSchedule(row),
          nextRunAt,
          lastRunAt: current,
          lastStatus: 'running',
          runCount: row.run_count + 1,
          updatedAt: current,
        }
        try {
          await this.options.deliver(snapshot)
          if (this.disposed) return fired
          const finishedAt = this.clock()
          this.db.query(
            "UPDATE hub_superagent_schedules SET last_status='delivered', updated_at=? WHERE id=?",
          ).run(finishedAt, row.id)
          fired.push({ ...snapshot, lastStatus: 'delivered', updatedAt: finishedAt })
        } catch (error) {
          if (!this.disposed) {
            const failedAt = this.clock()
            this.db.query(
              "UPDATE hub_superagent_schedules SET last_status='failed', updated_at=? WHERE id=?",
            ).run(failedAt, row.id)
            fired.push({ ...snapshot, lastStatus: 'failed', updatedAt: failedAt })
          }
          this.options.onError?.(error)
        }
      }
      return fired
    }
    this.activeTick = run().finally(() => {
      this.activeTick = undefined
      this.refresh()
    })
    return this.activeTick
  }

  start(): void {
    if (this.disposed) return
    this.started = true
    this.refresh()
  }

  dispose(): void {
    this.disposed = true
    this.started = false
    clearTimeout(this.timer)
    this.timer = undefined
  }

  refresh(): void {
    clearTimeout(this.timer)
    this.timer = undefined
    if (this.disposed || !this.started || this.paused()) return
    const next = this.db.query<{ next_run_at: number }, []>(
      'SELECT next_run_at FROM hub_superagent_schedules WHERE enabled=1 ORDER BY next_run_at ASC LIMIT 1',
    ).get()
    if (next === null) return
    const delay = Math.max(1, Math.min(MAX_TIMER_DELAY_MS, next.next_run_at - this.clock()))
    this.timer = setTimeout(() => {
      void this.tick().catch(error => this.options.onError?.(error))
    }, delay)
    this.timer.unref?.()
  }

  private require(scope: NotebookScope, id: string): Schedule {
    const schedule = this.get(scope, id)
    if (schedule === undefined) throw new Error('Schedule not found in this scope')
    return schedule
  }

  private check(scope: NotebookScope): void {
    if (
      this.disposed ||
      [scope.owner, scope.thread, scope.workspace].some(
        value => value.trim() === '' || value.length > 200 || CONTROL_CHAR_PATTERN.test(value),
      )
    ) {
      throw new Error('Invalid or disposed schedule scope')
    }
  }
}
