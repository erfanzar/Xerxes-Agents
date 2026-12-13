// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { appendFile, mkdir, readFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { isMissingFileError } from '../core/atomicFs.js'
import { parseJsonlEventLog, truncateTornTail } from '../core/jsonlEventLog.js'
import { isRecord } from '../core/parse.js'

export type DurableTaskStatus = 'cancelled' | 'completed' | 'failed' | 'pending' | 'running'
export type DurableAttemptStatus = 'cancelled' | 'completed' | 'failed' | 'running'
export interface DurableTaskDefinition { readonly creatorId: string; readonly dependencies: readonly string[]; readonly id: string; readonly objective: string; readonly parentId?: string }
export interface DurableTask extends DurableTaskDefinition { readonly error?: string; readonly result?: string; readonly status: DurableTaskStatus }
export interface DurableAttempt {
  readonly deliveryId?: string; readonly error?: string; readonly executorId: string; readonly id: string
  readonly leaseExpiresAt?: number; readonly leaseId?: string; readonly output?: string
  readonly retryable?: boolean; readonly status: DurableAttemptStatus; readonly taskId: string
}
export interface DurableResultDelivery { readonly acknowledged: boolean; readonly attemptId: string; readonly output: string }
export interface DurableCohort { readonly id: string; readonly taskIds: readonly string[] }
type DurableTaskEventPayload =
  | { readonly type: 'task_created'; readonly task: DurableTaskDefinition }
  | { readonly type: 'cohort_created'; readonly cohort: DurableCohort }
  | { readonly type: 'attempt_started'; readonly attempt: Omit<DurableAttempt, 'status'> }
  | { readonly type: 'attempt_completed'; readonly attemptId: string; readonly deliveryId: string; readonly output: string }
  | { readonly type: 'attempt_failed'; readonly attemptId: string; readonly error: string; readonly retryable: boolean }
  | { readonly type: 'result_acknowledged'; readonly deliveryId: string }
  | { readonly type: 'task_cancelled'; readonly error: string; readonly taskId: string }
export type DurableTaskEvent = { readonly eventId: string; readonly sequence: number } & DurableTaskEventPayload
export interface DurableTaskState {
  readonly attempts: ReadonlyMap<string, DurableAttempt>; readonly cohorts: ReadonlyMap<string, DurableCohort>
  readonly deliveries: ReadonlyMap<string, DurableResultDelivery>; readonly lastSequence: number; readonly tasks: ReadonlyMap<string, DurableTask>
}

const writes = new Map<string, Promise<void>>()
const isTerminal = (s: DurableTaskStatus) => s === 'cancelled' || s === 'completed' || s === 'failed'
const isValidEvent = (raw: unknown): raw is DurableTaskEvent =>
  isRecord(raw) && typeof raw.eventId === 'string' && Number.isSafeInteger(raw.sequence) && typeof raw.type === 'string'

export class DurableTaskRuntime {
  readonly eventLogPath: string
  readonly now: () => number
  constructor(options: { readonly directory: string; readonly now?: () => number }) {
    this.eventLogPath = join(options.directory, 'tasks.jsonl')
    this.now = options.now ?? (() => Date.now())
  }

  async load(): Promise<DurableTaskState> {
    let text = ''
    try { text = await readFile(this.eventLogPath, 'utf8') } catch (error) { if (!isMissingFileError(error)) throw error }
    return project(parseJsonlEventLog(text, { label: 'durable task event log', isValid: isValidEvent }).events)
  }

  createTask(task: DurableTaskDefinition): Promise<DurableTask> {
    return this.mutate(async state => {
      if (!task.id || !task.objective || !task.creatorId || task.dependencies.includes(task.id)) throw new Error('invalid task')
      if (state.tasks.has(task.id)) throw new Error(`duplicate task ${task.id}`)
      for (const dep of task.dependencies) if (!state.tasks.has(dep)) throw new Error(`unknown dependency ${dep}`)
      await this.append({ type: 'task_created', task }, state.lastSequence + 1)
      return { ...task, status: 'pending' }
    })
  }

  createCohort(cohort: DurableCohort): Promise<DurableCohort> {
    return this.mutate(async state => {
      if (!cohort.id || state.cohorts.has(cohort.id)) throw new Error(`invalid or duplicate cohort ${cohort.id}`)
      for (const tid of cohort.taskIds) if (!state.tasks.has(tid)) throw new Error(`unknown task ${tid}`)
      await this.append({ type: 'cohort_created', cohort }, state.lastSequence + 1)
      return cohort
    })
  }

  startAttempt(attempt: Omit<DurableAttempt, 'status'>): Promise<DurableAttempt> {
    return this.mutate(async state => {
      if (!attempt.id || !attempt.executorId) throw new Error('invalid attempt')
      if (state.attempts.has(attempt.id)) throw new Error(`duplicate attempt ${attempt.id}`)
      const task = state.tasks.get(attempt.taskId)
      if (!task) throw new Error(`unknown task ${attempt.taskId}`)
      if (isTerminal(task.status)) throw new Error(`task ${task.id} is terminal`)
      for (const dep of task.dependencies) if (state.tasks.get(dep)?.status !== 'completed') throw new Error(`task ${task.id} dependency ${dep} is incomplete`)
      for (const a of state.attempts.values()) {
        if (a.taskId === task.id && a.status === 'running' && a.leaseExpiresAt !== undefined && a.leaseExpiresAt > this.now()) {
          throw new Error(`active lease ${a.leaseId} for task ${task.id}`)
        }
      }
      await this.append({ type: 'attempt_started', attempt }, state.lastSequence + 1)
      return { ...attempt, status: 'running' }
    })
  }

  async completeAttempt(attemptId: string, result: { readonly deliveryId: string; readonly output: string }): Promise<void> {
    await this.mutate(async state => {
      const a = state.attempts.get(attemptId)
      if (!a) throw new Error(`unknown attempt ${attemptId}`)
      if (a.status !== 'running') throw new Error(`attempt ${attemptId} is terminal`)
      if (a.leaseExpiresAt !== undefined && a.leaseExpiresAt <= this.now()) throw new Error(`lease ${a.leaseId} expired`)
      await this.append({ type: 'attempt_completed', attemptId, deliveryId: result.deliveryId, output: result.output }, state.lastSequence + 1)
    })
  }

  async failAttempt(attemptId: string, result: { readonly error: string; readonly retryable: boolean }): Promise<void> {
    await this.mutate(async state => {
      const a = state.attempts.get(attemptId)
      if (!a) throw new Error(`unknown attempt ${attemptId}`)
      if (a.status !== 'running') throw new Error(`attempt ${attemptId} is terminal`)
      await this.append({ type: 'attempt_failed', attemptId, error: result.error, retryable: result.retryable }, state.lastSequence + 1)
    })
  }

  async acknowledgeResult(deliveryId: string): Promise<void> {
    await this.mutate(async state => {
      if (!deliveryId) throw new Error('missing delivery id')
      const delivery = state.deliveries.get(deliveryId)
      if (!delivery) throw new Error(`unknown delivery ${deliveryId}`)
      if (!delivery.acknowledged) await this.append({ type: 'result_acknowledged', deliveryId }, state.lastSequence + 1)
    })
  }

  async cancelTask(taskId: string, error: string): Promise<void> {
    await this.mutate(async state => {
      const task = state.tasks.get(taskId)
      if (!task) throw new Error(`unknown task ${taskId}`)
      if (isTerminal(task.status)) throw new Error(`task ${taskId} is terminal`)
      await this.append({ type: 'task_cancelled', taskId, error }, state.lastSequence + 1)
    })
  }

  private async mutate<T>(op: (state: DurableTaskState) => Promise<T>): Promise<T> {
    const prev = writes.get(this.eventLogPath) ?? Promise.resolve()
    let release!: () => void
    const current = new Promise<void>(r => { release = r })
    writes.set(this.eventLogPath, current)
    await prev.catch(() => undefined)
    try { return await op(await this.load()) } finally { release(); if (writes.get(this.eventLogPath) === current) writes.delete(this.eventLogPath) }
  }

  private async append(event: DurableTaskEventPayload, sequence: number): Promise<void> {
    await mkdir(dirname(this.eventLogPath), { recursive: true })
    await truncateTornTail(this.eventLogPath)
    await appendFile(this.eventLogPath, `${JSON.stringify({ ...event, eventId: crypto.randomUUID(), sequence })}\n`)
  }
}

function project(events: readonly DurableTaskEvent[]): DurableTaskState {
  const tasks = new Map<string, DurableTask>(), attempts = new Map<string, DurableAttempt>()
  const cohorts = new Map<string, DurableCohort>(), deliveries = new Map<string, DurableResultDelivery>()
  let expected = 1
  for (const ev of events) {
    if (ev.sequence !== expected++) throw new Error(`task event sequence gap: expected ${expected - 1}, received ${ev.sequence}`)
    switch (ev.type) {
      case 'task_created': tasks.set(ev.task.id, { ...ev.task, status: 'pending' }); break
      case 'cohort_created': cohorts.set(ev.cohort.id, ev.cohort); break
      case 'attempt_started': {
        const task = tasks.get(ev.attempt.taskId); if (!task) throw new Error(`unknown task ${ev.attempt.taskId}`)
        attempts.set(ev.attempt.id, { ...ev.attempt, status: 'running' }); tasks.set(task.id, { ...task, status: 'running' }); break
      }
      case 'attempt_completed': {
        const a = attempts.get(ev.attemptId); if (!a) throw new Error(`unknown attempt ${ev.attemptId}`)
        attempts.set(a.id, { ...a, deliveryId: ev.deliveryId, output: ev.output, status: 'completed' })
        deliveries.set(ev.deliveryId, { acknowledged: false, attemptId: a.id, output: ev.output })
        tasks.set(a.taskId, { ...tasks.get(a.taskId)!, result: ev.output, status: 'completed' }); break
      }
      case 'attempt_failed': {
        const a = attempts.get(ev.attemptId); if (!a) throw new Error(`unknown attempt ${ev.attemptId}`)
        attempts.set(a.id, { ...a, error: ev.error, retryable: ev.retryable, status: 'failed' })
        tasks.set(a.taskId, { ...tasks.get(a.taskId)!, error: ev.error, status: ev.retryable ? 'pending' : 'failed' }); break
      }
      case 'result_acknowledged': {
        const d = deliveries.get(ev.deliveryId); if (!d) throw new Error(`unknown delivery ${ev.deliveryId}`)
        deliveries.set(ev.deliveryId, { ...d, acknowledged: true }); break
      }
      case 'task_cancelled': {
        const task = tasks.get(ev.taskId); if (!task) throw new Error(`unknown task ${ev.taskId}`)
        tasks.set(task.id, { ...task, error: ev.error, status: 'cancelled' })
        for (const a of attempts.values()) if (a.taskId === task.id && a.status === 'running') attempts.set(a.id, { ...a, error: ev.error, status: 'cancelled' })
        break
      }
    }
  }
  return { attempts, cohorts, deliveries, lastSequence: events.at(-1)?.sequence ?? 0, tasks }
}
