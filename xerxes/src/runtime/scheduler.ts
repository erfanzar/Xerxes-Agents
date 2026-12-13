// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database } from 'bun:sqlite'
import { appendFile, mkdir, readFile, realpath } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { parseJsonlEventLog, truncateTornTail } from '../core/jsonlEventLog.js'
import { isRecord } from '../core/parse.js'
import { openTunedSqlite } from '../core/sqlite.js'
import type { DurableTaskDefinition } from '../tasks/durableTaskRuntime.js'

export type TriggerKind = 'interval' | 'cron' | 'webhook' | 'event'
export interface IntervalTrigger { readonly kind: 'interval'; readonly intervalSeconds: number }
export interface CronTrigger { readonly kind: 'cron'; readonly minute?: string; readonly hour?: string; readonly day?: string; readonly dayOfWeek?: string }
export interface WebhookTrigger { readonly kind: 'webhook'; readonly path: string }
export interface EventTrigger { readonly kind: 'event'; readonly topic: string }
export type TriggerSchedule = IntervalTrigger | CronTrigger | WebhookTrigger | EventTrigger
export interface ScheduledTrigger { readonly id: string; readonly owner: string; readonly enabled: boolean; readonly schedule: TriggerSchedule; readonly payload: DurableTaskDefinition; readonly lastFiredAt?: number; readonly migratedTo?: string }
export interface SchedulerState { readonly triggers: ReadonlyMap<string, ScheduledTrigger>; readonly deliveries: ReadonlySet<string> }
export interface SchedulerOptions { readonly directory: string; readonly now?: () => number }
export interface CreateTriggerOptions { readonly id: string; readonly owner: string; readonly schedule: TriggerSchedule; readonly payload: DurableTaskDefinition; readonly enabled?: boolean }
export interface FireResult { readonly fired: boolean; readonly taskId?: string; readonly reason?: string }

type SchedulerEvent =
  | { readonly type: 'trigger_created'; readonly trigger: ScheduledTrigger }
  | { readonly type: 'trigger_enabled' | 'trigger_disabled' | 'trigger_removed'; readonly id: string }
  | { readonly type: 'trigger_migrated'; readonly id: string; readonly destination: string }
  | { readonly type: 'delivery_recorded'; readonly triggerId: string; readonly deliveryId: string; readonly taskId: string; readonly timestamp: number }
  | { readonly type: 'trigger_fired'; readonly triggerId: string; readonly timestamp: number }

const schedulerWrites = new Map<string, Promise<void>>()

export class Scheduler {
  readonly logPath: string
  readonly now: () => number

  constructor(options: SchedulerOptions) {
    this.logPath = join(options.directory, 'scheduler.jsonl')
    this.now = options.now ?? (() => Date.now())
  }

  async load(): Promise<SchedulerState> { return project(await this.readEvents()) }

  createTrigger(o: CreateTriggerOptions): Promise<ScheduledTrigger> {
    return this.mutate(async s => {
      if (s.triggers.get(o.id)?.migratedTo) throw new Error('Trigger has been migrated')
      await this.append({ type: 'trigger_created', trigger: { id: o.id, owner: o.owner, enabled: o.enabled ?? true, schedule: o.schedule, payload: o.payload } })
      const t = (await this.load()).triggers.get(o.id)
      if (!t) throw new Error('trigger creation failed')
      return t
    })
  }

  disableTrigger(id: string): Promise<void> { return this.mutate(() => this.append({ type: 'trigger_disabled', id })) }
  enableTrigger(id: string): Promise<void> { return this.mutate(async s => { if (s.triggers.get(id)?.migratedTo) throw new Error('Trigger has been migrated'); await this.append({ type: 'trigger_enabled', id }) }) }
  removeTrigger(id: string): Promise<void> { return this.mutate(async s => { if (s.triggers.get(id)?.migratedTo) throw new Error('Migrated trigger is retained as a recovery record'); await this.append({ type: 'trigger_removed', id }) }) }

  migrateTrigger(id: string, destination: string, transfer: (trigger: ScheduledTrigger) => Promise<void>): Promise<void> {
    if (!destination) return Promise.reject(new Error('Migration destination is required'))
    return this.mutate(async s => {
      const t = s.triggers.get(id)
      if (!t) throw new Error('Unknown trigger')
      if (t.migratedTo && t.migratedTo !== destination) throw new Error('Trigger already migrated to another destination')
      if (!t.migratedTo) await this.append({ type: 'trigger_migrated', id, destination })
      await transfer(t)
    })
  }

  fire(triggerId: string, deliveryId: string, _eventPayload?: Record<string, unknown>): Promise<FireResult> {
    return this.mutate(async s => {
      const t = s.triggers.get(triggerId)
      if (!t) return { fired: false, reason: 'trigger not found' }
      if (!t.enabled) return { fired: false, reason: 'trigger disabled' }
      if (t.schedule.kind !== 'event' && t.schedule.kind !== 'webhook') return { fired: false, reason: 'trigger is not event or webhook' }
      if (s.deliveries.has(deliveryId)) return { fired: false, reason: 'delivery already processed' }
      const taskId = `${triggerId}:${deliveryId}`
      await this.append({ type: 'delivery_recorded', triggerId, deliveryId, taskId, timestamp: this.now() })
      return { fired: true, taskId }
    })
  }

  markFired(triggerId: string, at = this.now()): Promise<boolean> {
    return this.mutate(async s => { if (!s.triggers.has(triggerId)) return false; await this.append({ type: 'trigger_fired', triggerId, timestamp: at }); return true })
  }

  async evaluate(now = this.now()): Promise<readonly ScheduledTrigger[]> {
    const due: ScheduledTrigger[] = []
    for (const t of (await this.load()).triggers.values()) {
      if (!t.enabled) continue
      if (t.schedule.kind === 'interval') { if (t.lastFiredAt === undefined || now - t.lastFiredAt >= t.schedule.intervalSeconds * 1000) due.push(t) }
      else if (t.schedule.kind === 'cron') {
        const sameMin = t.lastFiredAt !== undefined && Math.floor(t.lastFiredAt / 60_000) === Math.floor(now / 60_000)
        if (!sameMin && cronMatches(t.schedule, now)) due.push(t)
      }
    }
    return due
  }

  private async mutate<T>(op: (state: SchedulerState) => Promise<T>): Promise<T> {
    const prev = schedulerWrites.get(this.logPath) ?? Promise.resolve()
    let release!: () => void
    const cur = new Promise<void>(r => { release = r })
    schedulerWrites.set(this.logPath, cur)
    await prev.catch(() => undefined)
    let lock: Database | undefined
    try {
      await mkdir(dirname(this.logPath), { recursive: true })
      lock = openTunedSqlite(join(await realpath(dirname(this.logPath)), 'scheduler.writer.sqlite'), { busyTimeoutMs: 0, wal: false, create: true })
      lock.exec('BEGIN IMMEDIATE')
      try { const res = await op(await this.load()); lock.exec('COMMIT'); return res }
      catch (e) { lock.exec('ROLLBACK'); throw e }
    } finally { lock?.close(); release(); if (schedulerWrites.get(this.logPath) === cur) schedulerWrites.delete(this.logPath) }
  }

  private async append(event: SchedulerEvent): Promise<void> {
    await mkdir(dirname(this.logPath), { recursive: true })
    await truncateTornTail(this.logPath)
    await appendFile(this.logPath, `${JSON.stringify({ timestamp: this.now(), ...event })}\n`, 'utf8')
  }

  private async readEvents(): Promise<readonly SchedulerEvent[]> {
    let text = ''
    try { text = await readFile(this.logPath, 'utf8') } catch (e) { if ((e as NodeJS.ErrnoException | undefined)?.code !== 'ENOENT') throw e }
    return parseJsonlEventLog(text, { label: 'scheduler event log', isValid: isSchedulerEvent }).events
  }
}

function project(events: readonly SchedulerEvent[]): SchedulerState {
  const triggers = new Map<string, ScheduledTrigger>(), deliveries = new Set<string>()
  for (const e of events) {
    if (e.type === 'trigger_created') { if (!triggers.get(e.trigger.id)?.migratedTo) triggers.set(e.trigger.id, { ...e.trigger }) }
    else if (e.type === 'trigger_enabled') { const t = triggers.get(e.id); if (t && !t.migratedTo) triggers.set(e.id, { ...t, enabled: true }) }
    else if (e.type === 'trigger_disabled') { const t = triggers.get(e.id); if (t) triggers.set(e.id, { ...t, enabled: false }) }
    else if (e.type === 'trigger_removed') { if (!triggers.get(e.id)?.migratedTo) triggers.delete(e.id) }
    else if (e.type === 'trigger_migrated') { const t = triggers.get(e.id); if (t) triggers.set(e.id, { ...t, enabled: false, migratedTo: e.destination }) }
    else if (e.type === 'delivery_recorded') { deliveries.add(e.deliveryId); const t = triggers.get(e.triggerId); if (t) triggers.set(e.triggerId, { ...t, lastFiredAt: e.timestamp }) }
    else if (e.type === 'trigger_fired') { const t = triggers.get(e.triggerId); if (t) triggers.set(e.triggerId, { ...t, lastFiredAt: e.timestamp }) }
  }
  return { triggers, deliveries }
}

function isSchedulerEvent(v: unknown): v is SchedulerEvent {
  if (!isRecord(v) || typeof v.type !== 'string') return false
  if (v.type === 'trigger_migrated') return typeof v.id === 'string' && typeof v.destination === 'string' && Boolean(v.destination)
  if (v.type === 'trigger_created') return isRecord(v.trigger) && typeof v.trigger.id === 'string'
  if (v.type === 'trigger_enabled' || v.type === 'trigger_disabled' || v.type === 'trigger_removed') return typeof v.id === 'string'
  if (v.type === 'delivery_recorded') return typeof v.triggerId === 'string' && typeof v.deliveryId === 'string' && typeof v.taskId === 'string'
  return v.type === 'trigger_fired' && typeof v.triggerId === 'string'
}

function cronMatches(s: CronTrigger, now: number): boolean {
  const d = new Date(now)
  return (s.minute === undefined || fieldMatches(d.getUTCMinutes(), s.minute)) && (s.hour === undefined || fieldMatches(d.getUTCHours(), s.hour))
    && (s.day === undefined || fieldMatches(d.getUTCDate(), s.day)) && (s.dayOfWeek === undefined || fieldMatches(d.getUTCDay(), s.dayOfWeek))
}
function fieldMatches(val: number, pat: string): boolean {
  if (pat === '*') return true
  if (pat.startsWith('*/')) { const step = Number(pat.slice(2)); return !Number.isNaN(step) && step > 0 && val % step === 0 }
  return pat.split(',').some(p => {
    if (!p.includes('-')) { const n = Number(p); return !Number.isNaN(n) && val === n }
    const [a, b] = p.split('-').map(Number)
    return a !== undefined && b !== undefined && !Number.isNaN(a) && !Number.isNaN(b) && val >= a && val <= b
  })
}
