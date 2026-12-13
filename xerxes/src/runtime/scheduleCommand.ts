// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord, optionalString } from '../core/parse.js'
import { requestDaemonControl } from '../daemon/controlClient.js'
import { daemonPaths, resolveProjectDirectory } from '../daemon/paths.js'
import type { JsonRpcPayload } from '../protocol/jsonRpc.js'
import { errResult, okResult, type CommandResult } from './commandOptions.js'

export type ScheduleCommandAction = 'create' | 'disable' | 'enable' | 'remove' | 'fire' | 'inspect' | 'cancel' | 'list'
export interface ScheduleCommandRequest { (method: string, params: JsonRpcPayload): Promise<JsonRpcPayload> }
export type ScheduleCommandResult = CommandResult

export interface ScheduleCommandOptions {
  readonly action: ScheduleCommandAction
  readonly id?: string
  readonly owner?: string
  readonly schedule?: string
  readonly objective?: string
  readonly deliveryId?: string
  readonly directory?: string
  readonly projectDirectory?: string
  readonly socketPath?: string
  readonly timezone?: string
  readonly paused?: boolean
  readonly signal?: AbortSignal
  readonly request?: ScheduleCommandRequest
}

const ID_METHODS: Readonly<Partial<Record<ScheduleCommandAction, string>>> = {
  disable: 'schedule.pause', enable: 'schedule.resume', remove: 'schedule.remove',
  fire: 'schedule.run', inspect: 'schedule.inspect', cancel: 'schedule.cancel',
}

export async function runScheduleCommand(options: ScheduleCommandOptions): Promise<ScheduleCommandResult> {
  if (options.directory !== undefined) return errResult('The legacy --directory store is no longer used; use --project-dir or --socket; inspect old records with /schedules legacy and migrate explicitly')
  if (options.owner !== undefined) return errResult('The legacy --owner is no longer used; daemon control derives ownership from the active project')
  if (options.deliveryId !== undefined) return errResult('The legacy --delivery-id is unsupported; use the returned schedule ID with schedule fire')
  try {
    const req = commandRequest(options)
    const socketPath = options.socketPath ?? daemonPaths(options.projectDirectory ?? process.cwd()).socketPath
    const send = options.request ?? ((method: string, params: JsonRpcPayload) => requestDaemonControl(socketPath, method, params, { ...(options.signal ? { signal: options.signal } : {}), timeoutMs: options.action === 'fire' ? 3_630_000 : 30_000 }))
    const res = await send(req.method, req.params)
    if (res.ok !== true) return errResult(optionalString(res.error) ?? 'Daemon returned a malformed schedule response')
    validateResponse(options.action, res)
    return okResult(readableResponse(options.action, res))
  } catch (error) {
    return errResult(error)
  }
}

function commandRequest(options: ScheduleCommandOptions): { method: string; params: JsonRpcPayload } {
  const withProject = (params: JsonRpcPayload) => ({ ...params, expected_project_directory: resolveProjectDirectory(options.projectDirectory ?? process.cwd()) })
  if (options.action === 'create') {
    if (options.id) throw new Error('New schedules receive an ID; use the returned ID for later actions')
    if (!options.schedule || !options.objective) throw new Error('create requires --schedule and --objective')
    const timing = parseSchedule(options.schedule)
    if (!timing.ok) throw new Error(timing.error)
    return {
      method: 'schedule.create',
      params: withProject({
        prompt: options.objective, paused: options.paused ?? false,
        ...(timing.intervalSeconds === undefined ? { schedule: timing.schedule } : { interval_seconds: timing.intervalSeconds }),
        ...(options.timezone === undefined ? {} : { timezone: options.timezone }),
      }),
    }
  }
  if (options.action === 'list') return { method: 'schedule.list', params: withProject({}) }
  const id = options.id?.trim()
  if (!id) throw new Error('schedule action requires --id')
  return { method: ID_METHODS[options.action]!, params: withProject({ schedule_id: id }) }
}

function validateResponse(action: ScheduleCommandAction, res: JsonRpcPayload): void {
  if (action === 'list' && !Array.isArray(res.jobs)) throw new Error('Daemon returned a malformed schedule list')
  const jobs = action === 'list' ? (res.jobs as unknown[]) : action === 'remove' ? [] : [res.job]
  if (jobs.some(j => !isRecord(j) || !optionalString(j.id) || typeof j.paused !== 'boolean')) throw new Error('Daemon returned a malformed schedule record')
  if (action === 'remove' && (res.removed !== true || !optionalString(res.schedule_id))) throw new Error('Daemon did not confirm schedule removal')
  if (action === 'cancel' && typeof res.requested !== 'boolean') throw new Error('Daemon did not confirm cancellation status')
}

function formatJobSummary(job: Record<string, unknown>, prefix?: string): string {
  const next = optionalString(job.next_run_at)
  const head = prefix ? `${prefix} ${String(job.id)}` : (optionalString(job.id) ?? '?')
  return `${head} · ${job.paused === true ? 'paused' : 'enabled'}${next ? ` · next ${next}` : ''}`
}

function readableResponse(action: ScheduleCommandAction, res: JsonRpcPayload): string {
  if (action === 'list') {
    const jobs = res.jobs as readonly unknown[]
    return jobs.length ? jobs.map(j => formatJobSummary(j as Record<string, unknown>)).join('\n') : 'No schedules.'
  }
  if (action === 'remove') return `Removed schedule ${String(res.schedule_id)}`
  const job = res.job as Record<string, unknown>
  if (action === 'inspect') return JSON.stringify(job, null, 2)
  if (action === 'cancel') return res.requested ? `Cancellation requested for ${String(job.id)}; inspect to confirm it has stopped.` : `No active local run for ${String(job.id)}.`
  if (action === 'fire') return `Completed schedule ${String(job.id)}${typeof res.output === 'string' ? `\n${res.output}` : ''}`
  return formatJobSummary(job, `${action === 'create' ? 'Created' : 'Updated'} schedule`)
}

function parseSchedule(schedule: string): { ok: true; schedule: string; intervalSeconds?: undefined } | { ok: true; schedule?: undefined; intervalSeconds: number } | { ok: false; error: string } {
  const value = schedule.trim()
  if (value.startsWith('interval:')) {
    const intervalSeconds = Number(value.slice(9))
    if (!Number.isSafeInteger(intervalSeconds) || intervalSeconds < 1 || intervalSeconds > 86_400) return { ok: false, error: 'interval requires an integer from 1 to 86400 seconds' }
    return { ok: true, intervalSeconds }
  }
  if (value.startsWith('webhook:') || value.startsWith('event:')) return { ok: false, error: 'event and webhook schedules are legacy-only; use daemon monitor or webhook configuration' }
  if (value.startsWith('cron:')) {
    const raw = value.slice(5)
    const standard = raw.split(/\s+/).filter(Boolean)
    if (standard.length === 5) return { ok: true, schedule: standard.join(' ') }
    const legacy = raw.split('/')
    if (legacy.length > 1 && legacy.length <= 4) {
      if (raw.includes('*/')) return { ok: false, error: 'legacy cron slash-step syntax is ambiguous; use standard five-field cron' }
      const fields = [legacy[0] ?? '*', legacy[1] ?? '*', legacy[2] ?? '*', legacy[3] ?? '*']
      const bounds: readonly (readonly [number, number])[] = [[0, 59], [0, 23], [1, 31], [0, 6]]
      if (fields[2] !== '*' && fields[3] !== '*') return { ok: false, error: 'legacy cron cannot combine day-of-month and day-of-week; use standard five-field cron' }
      for (let i = 0; i < 4; i++) if (!isValidCronField(fields[i]!, bounds[i]![0], bounds[i]![1])) return { ok: false, error: `invalid legacy cron field ${JSON.stringify(fields[i])}` }
      return { ok: true, schedule: `${fields[0]} ${fields[1]} ${fields[2]} * ${fields[3]}` }
    }
    return { ok: false, error: 'cron requires a standard five-field expression' }
  }
  const standard = value.split(/\s+/).filter(Boolean)
  return standard.length === 5 ? { ok: true, schedule: standard.join(' ') } : { ok: false, error: 'schedule must be interval:<seconds> or a standard five-field cron expression' }
}

export function isValidCronField(pattern: string, min: number, max: number): boolean {
  if (pattern === '*') return true
  if (pattern.startsWith('*/')) {
    const step = Number(pattern.slice(2))
    return Number.isInteger(step) && step > 0 && step <= max
  }
  const parts = pattern.split(',')
  return parts.length > 0 && parts.every(part => {
    if (!part.trim()) return false
    const bounds = part.includes('-') ? part.split('-') : [part]
    return bounds.length <= 2 && bounds.every(b => /^\d+$/.test(b.trim()) && Number(b) >= min && Number(b) <= max)
  })
}
