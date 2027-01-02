// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database } from 'bun:sqlite'

import type { WatchEvent } from '../watch.js'
import { turnFailed } from './jobs.js'
import { assertScopeFields, StmtCache } from './storeUtils.js'
import type { StoredOrigin, WakeScope } from './wakes.js'

/** A task that never ends stops being expected after this long. */
export const TASK_REPORT_TTL_MS = 7 * 86_400_000

/** Autopilot can notice the same ending a little later, so a sent report is remembered this long. */
const REPORTED_MS = 10 * 60_000

const WAITING: ReadonlySet<string> = new Set(['question_request', 'approval_request', 'permission_request'])
const FOLLOWED: ReadonlySet<string> = new Set(['turn_begin', 'turn_end', 'status_update', ...WAITING])

/** `stopped` means a person cancelled the turn, so there is nothing to tell them. `unconfirmed` means it is over, but not how. */
export type TaskNews = 'ended' | 'failed' | 'blocked' | 'unconfirmed' | 'stopped' | 'waiting'
export interface OwedReport { readonly workspace: string; readonly taskId: string; readonly createdAt: number; readonly turnCount: number | null }
interface ReportRow { owner: string; thread: string; workspace: string; origin: StoredOrigin; created_at: number; turn_count: number | null }
interface Progress { goal?: string; ended?: 'ended' | 'failed' | 'unconfirmed'; readonly asked: Set<string> }

/** Tasks Superagent started and still owes the owner a report on. Each one is used up by its first report. */
export class SupervisorTaskReports {
  private readonly s: StmtCache
  private readonly progress = new Map<string, Progress>()
  private readonly reportedAt = new Map<string, number>()

  constructor(db: Database, private readonly clock: () => number = Date.now) {
    this.s = new StmtCache(db)
    db.exec(`CREATE TABLE IF NOT EXISTS hub_superagent_task_reports (
      workspace TEXT NOT NULL, task_id TEXT NOT NULL, owner TEXT NOT NULL, thread TEXT NOT NULL,
      origin TEXT NOT NULL DEFAULT 'untrusted', created_at INTEGER NOT NULL, turn_count INTEGER, PRIMARY KEY(workspace, task_id));`)
  }

  /**
   * `scope.origin` is that of the request which started the task, so its report can never do more than that request could.
   * Returns an undo for a start that was then refused. It puts back the report an earlier start still expects.
   */
  expect(scope: WakeScope, taskId: string): () => void {
    assertScopeFields(scope, 'Invalid task report scope')
    if (!taskId.trim() || taskId.length > 200) throw new Error('Invalid task id')
    const now = this.clock(), previous = this.row(scope.workspace, taskId)
    this.s.tx(() => {
      this.s.q('DELETE FROM hub_superagent_task_reports WHERE created_at<=?').run(now - TASK_REPORT_TTL_MS)
      // A second request for the same task never raises the rights the first one left.
      this.s.q(`INSERT INTO hub_superagent_task_reports (workspace,task_id,owner,thread,origin,created_at) VALUES (?,?,?,?,?,?)
        ON CONFLICT(workspace,task_id) DO UPDATE SET owner=excluded.owner, thread=excluded.thread, created_at=excluded.created_at, turn_count=NULL,
        origin=CASE WHEN excluded.origin='owner' THEN origin ELSE 'untrusted' END`)
        .run(scope.workspace, taskId, scope.owner, scope.thread, scope.origin ?? 'untrusted', now)
    })
    return () => {
      if (previous === undefined) this.s.q('DELETE FROM hub_superagent_task_reports WHERE workspace=? AND task_id=?').run(scope.workspace, taskId)
      else this.s.q('UPDATE hub_superagent_task_reports SET owner=?, thread=?, origin=?, created_at=?, turn_count=? WHERE workspace=? AND task_id=?')
        .run(previous.owner, previous.thread, previous.origin, previous.created_at, previous.turn_count, scope.workspace, taskId)
    }
  }

  /** How many turns the task had just before this one was sent. A different count later shows that it ran. */
  sentFrom(workspace: string, taskId: string, turnCount: number): void {
    this.s.q('UPDATE hub_superagent_task_reports SET turn_count=? WHERE workspace=? AND task_id=?').run(turnCount, workspace, taskId)
  }

  owed(): readonly OwedReport[] {
    return this.s.q<OwedReport, [number]>('SELECT workspace, task_id AS taskId, created_at AS createdAt, turn_count AS turnCount FROM hub_superagent_task_reports WHERE created_at>?')
      .all(this.clock() - TASK_REPORT_TTL_MS)
  }

  pending(workspace: string, taskId: string): WakeScope | undefined {
    const row = this.row(workspace, taskId)
    return row === undefined ? undefined : { owner: row.owner, thread: row.thread, workspace: row.workspace, origin: row.origin }
  }

  /** What an event means for a task that owes a report, or undefined while there is nothing to say. */
  follow(event: WatchEvent): TaskNews | undefined {
    const taskId = event.session_id
    if (!taskId || !FOLLOWED.has(event.type)) return undefined
    const key = JSON.stringify([event.workspace_id, taskId])
    // The report already sent was about an earlier turn.
    if (event.type === 'turn_begin') this.reportedAt.delete(key)
    if (this.row(event.workspace_id, taskId) === undefined) { this.progress.delete(key); return undefined }
    const p = event.payload
    // The goal's phase is sent again after every turn_begin.
    const state: Progress = (event.type === 'turn_begin' ? undefined : this.progress.get(key)) ?? { asked: new Set() }
    this.progress.set(key, state)
    if (event.type === 'turn_begin') return undefined
    if (WAITING.has(event.type)) {
      const id = p.request_id ?? p.id
      if (typeof id === 'string') { if (state.asked.has(id)) return undefined; state.asked.add(id) }
      return 'waiting'
    }
    if (event.type === 'status_update') {
      if (!('goal_phase' in p)) return undefined
      if (typeof p.goal_phase === 'string') state.goal = p.goal_phase
      else delete state.goal
    } else if (p.cancelled === true) {
      // An unstarted turn was turned away, for example because another one is already running in this task.
      return p.unstarted === true ? undefined : 'stopped'
    } else state.ended = p.unconfirmed === true ? 'unconfirmed' : turnFailed(p) ? 'failed' : 'ended'
    // A goal ends a turn after every round, and its phase can arrive before or after the turn's end.
    if (state.ended === undefined || state.goal === 'active' || state.goal === 'paused') return undefined
    return state.goal === 'blocked' ? 'blocked' : state.ended
  }

  /** Uses up the expected report. `enqueue` runs in the same transaction, so a report is neither lost nor sent twice. */
  settle(workspace: string, taskId: string, enqueue?: (scope: WakeScope) => void): boolean {
    const key = JSON.stringify([workspace, taskId])
    let trusted = false
    const settled = this.s.tx(() => {
      const scope = this.pending(workspace, taskId)
      if (scope === undefined) return false
      trusted = scope.origin === 'owner'
      this.s.q('DELETE FROM hub_superagent_task_reports WHERE workspace=? AND task_id=?').run(workspace, taskId)
      enqueue?.(scope)
      return true
    })
    this.progress.delete(key)
    if (settled && trusted && enqueue !== undefined) {
      const now = this.clock()
      for (const [k, at] of this.reportedAt) if (now - at >= REPORTED_MS) this.reportedAt.delete(k)
      this.reportedAt.set(key, now)
    }
    return settled
  }

  /** True when a report with the owner's own rights covers this task's ending, now or moments ago. */
  covers(workspace: string, taskId: string): boolean {
    const at = this.reportedAt.get(JSON.stringify([workspace, taskId]))
    return (at !== undefined && this.clock() - at < REPORTED_MS) || this.pending(workspace, taskId)?.origin === 'owner'
  }

  /** True while any task still owes a report, so its progress has to be followed. */
  outstanding(): boolean {
    return this.s.q<unknown, [number]>('SELECT 1 FROM hub_superagent_task_reports WHERE created_at>? LIMIT 1').get(this.clock() - TASK_REPORT_TTL_MS) !== null
  }

  private row(workspace: string, taskId: string): ReportRow | undefined {
    return this.s.q<ReportRow, [string, string, number]>('SELECT owner,thread,workspace,origin,created_at,turn_count FROM hub_superagent_task_reports WHERE workspace=? AND task_id=? AND created_at>?')
      .get(workspace, taskId, this.clock() - TASK_REPORT_TTL_MS) ?? undefined
  }

  dispose(): void { this.progress.clear(); this.reportedAt.clear(); this.s.clear() }
}

const NEWS_TEXT = { ended: 'finished', failed: 'stopped with an error or a limit', blocked: 'has a blocked goal', unconfirmed: 'is not running, and how it ended could not be confirmed (its computer may have restarted)' } as const

export const taskTroubleReason = (taskId: string, details: readonly string[]): string =>
  `task_trouble: the task ${JSON.stringify(taskId)} you started is still running but may be stuck: ${details.join('; ').slice(0, 600)}. Check it with task_digest. If it is stuck, steer it with one concrete instruction or stop it, and tell the owner why. If it is fine, reply [SILENT_NOOP]. You will still be told when it ends.`

export const taskReportReason = (taskId: string, news: keyof typeof NEWS_TEXT): string =>
  `task_report: the task ${JSON.stringify(taskId)} you started ${NEWS_TEXT[news]}. Read its result with task_digest, check it against what the owner asked for, then tell them the outcome in a short message. If it did not finish, say why and what you suggest.`
