// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { realpath } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { errorMessage } from '../core/parse.js'
import { Scheduler, type ScheduledTrigger } from '../runtime/scheduler.js'
import { CronJob, JobStore, nextFireAt } from './jobs.js'

function converted(trigger: ScheduledTrigger, id: string, projectRoot: string): CronJob {
  const t = trigger.schedule
  if (trigger.payload.dependencies.length) throw new Error('Dependent trigger tasks require explicit workflow migration')
  if (t.kind !== 'interval' && t.kind !== 'cron') throw new Error('Event/webhook source migration is not available')
  let schedule = ''
  if (t.kind === 'cron') {
    if (t.day && t.day !== '*' && t.dayOfWeek && t.dayOfWeek !== '*') throw new Error('Combined day constraints require explicit cadence conversion')
    schedule = `${t.minute ?? '*'} ${t.hour ?? '*'} ${t.day ?? '*'} * ${t.dayOfWeek ?? '*'}`
    nextFireAt(schedule)
  }
  return new CronJob({ id, projectRoot, prompt: trigger.payload.objective, schedule, paused: true, ...(t.kind === 'interval' ? { intervalSeconds: t.intervalSeconds } : {}), metadata: { migrated_trigger_id: trigger.id, migrated_owner: trigger.owner } })
}
export async function previewScheduleMigration(source: Scheduler, projectRoot: string): Promise<{ id: string; owner: string; objective: string; enabled: boolean; destination: string | null; supported: boolean; reason: string | null }[]> {
  return [...(await source.load()).triggers.values()].map(trigger => {
    let reason: string | null = null
    try { converted(trigger, 'preview', projectRoot) } catch (error) { reason = errorMessage(error) }
    return { id: trigger.id, owner: trigger.owner, objective: trigger.payload.objective, enabled: trigger.enabled, destination: trigger.migratedTo ?? null, supported: reason === null, reason }
  })
}
/** Migrate one selected time trigger. Imported jobs require explicit resume. */
export async function migrateScheduledTrigger(source: Scheduler, target: JobStore, triggerId: string, projectRoot: string): Promise<string> {
  const trigger = (await source.load()).triggers.get(triggerId)
  if (!trigger) throw new Error('Unknown trigger')
  const id = `legacy-${Bun.hash(`${join(await realpath(dirname(source.logPath)), 'scheduler.jsonl')}:${triggerId}`).toString(16)}`
  const project = await realpath(projectRoot)
  const destination = `${await realpath(target.path)}#${id}#${project}`
  converted(trigger, id, project)
  await source.migrateTrigger(triggerId, destination, async current => {
    const job = converted(current, id, project)
    const existing = target.get(id)
    if (existing) { if (existing.metadata.migration_destination !== destination) throw new Error('Migration destination conflicts with an existing job'); return }
    job.metadata.migration_destination = destination
    target.add(job)
  })
  return id
}
