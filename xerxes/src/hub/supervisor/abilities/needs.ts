// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database } from 'bun:sqlite'

import { redactCredentials } from '../../../security/promptScanner.js'
import type { ActionRecord } from '../actions.js'
import { flatClip } from '../audit.js'
import type { InboxItem } from './dotAgents.js'
import type { Job } from './jobs.js'
import { autoPaused, type Schedule } from './schedules.js'
import { StmtCache } from './storeUtils.js'

export type NeedKind = 'question' | 'approval' | 'card' | 'expired' | 'failed' | 'blocked' | 'job' | 'schedule' | 'report'

/** One thing that needs the owner. `id` names a single occurrence, so hiding it never hides the next one. */
export interface Need {
  readonly id: string; readonly kind: NeedKind; readonly title: string; readonly detail?: string; readonly since: number
  readonly workspaceId?: string; readonly taskId?: string; readonly cardId?: string; readonly jobId?: string
  readonly scheduleId?: string; readonly inboxId?: string
  /** The task's own request, when it waits for an answer. */
  readonly requestId?: string
  /** The Satrap whose own chat shows this card. */
  readonly dotId?: string
  /** The option the asker itself marked as recommended. Never guessed. */
  readonly recommended?: string
  readonly canAskAgain?: true
  /** When an old item stops asking by itself. */
  readonly dropsAt?: number
}
export interface NeedTask {
  readonly id: string; readonly workspaceId: string; readonly title: string; readonly since: number; readonly turnCount: number
  /** The last turn that ended. A retry lowers the turn count again, so the count alone can name two different failures. */
  readonly turnId?: string
  readonly state: 'waiting' | 'failed' | 'blocked'
  readonly requests: readonly { readonly id: string; readonly kind: 'approval' | 'question'; readonly title: string; readonly recommended?: string }[]
}

/** An old failure or expired card stops asking by itself after this long. */
export const NEED_FRESH_MS = 3 * 86_400_000
export const MIN_SNOOZE_MINUTES = 5
export const MAX_SNOOZE_MINUTES = 7 * 24 * 60
const MAX_NEEDS = 50
const MAX_HIDDEN = 1000
/** These still wait for an answer, so they can be put off but not dismissed. */
const WAITING: ReadonlySet<NeedKind> = new Set<NeedKind>(['question', 'approval', 'card'])
const RECOMMENDED = /\s*\(\s*recommended\s*\)\s*/i

export const canDismiss = (need: Pick<Need, 'kind'>): boolean => !WAITING.has(need.kind)
export const recommendedLabel = (options: readonly string[]): string | undefined => {
  const marked = options.find(o => RECOMMENDED.test(o))
  return marked === undefined ? undefined : flatClip(marked.replace(RECOMMENDED, ' ').trim(), 200)
}
const line = (text: string, max = 200): string => flatClip(redactCredentials(text), max)

export function taskNeeds(task: NeedTask, now: number): Need[] {
  const key = `task:${task.workspaceId}:${task.id}`, title = line(task.title), turn = task.turnId ?? task.turnCount
  const base = { workspaceId: task.workspaceId, taskId: task.id, since: task.since }
  if (task.state !== 'waiting') {
    if (now - task.since >= NEED_FRESH_MS) return []
    return [{ ...base, id: `${key}:${task.state}:${turn}`, kind: task.state, title, dropsAt: task.since + NEED_FRESH_MS, detail: task.state === 'failed' ? 'Task stopped with an error or a limit' : 'Goal is blocked' }]
  }
  // A linked computer may say that a task waits without saying for what.
  if (task.requests.length === 0) return [{ ...base, id: `${key}:waiting:${turn}`, kind: 'question', title, detail: 'Waiting for you' }]
  return task.requests.map(r => ({
    ...base, id: `${key}:${r.id}`, requestId: r.id, kind: r.kind, title: line(r.title) || title, detail: title,
    ...(r.recommended === undefined ? {} : { recommended: line(r.recommended) }),
  }))
}

export function cardNeed(a: ActionRecord, canAskAgain: boolean): Need {
  const expired = a.state === 'expired'
  return {
    // The same id before and after it expires, so a snooze longer than the card's life still holds.
    id: `card:${a.id}`, kind: expired ? 'expired' : 'card', title: line(a.summary), detail: line(a.targets.join(', ')),
    since: a.createdAt, workspaceId: a.workspaceId, cardId: a.id, ...(a.sessionId === undefined ? {} : { taskId: a.sessionId }),
    ...(a.threadId.startsWith('dot:') ? { dotId: a.threadId.slice(4) } : {}),
    ...(expired && canAskAgain ? { canAskAgain: true as const } : {}), ...(expired ? { dropsAt: a.expiresAt + NEED_FRESH_MS } : {}),
  }
}

export const jobNeeds = (jobs: readonly Job[]): Need[] => jobs.filter(j => j.status === 'escalated').map(j => ({
  id: `job:${j.id}:${j.attempt}:${j.evidence.length}`, kind: 'job', title: line(j.objective), detail: 'Job needs a decision', since: j.updatedAt, workspaceId: j.workspace, jobId: j.id,
}))

export const scheduleNeeds = (schedules: readonly Schedule[]): Need[] => schedules.filter(autoPaused).map(s => ({
  id: `schedule:${s.id}:${s.lastRunAt ?? 0}`, kind: 'schedule', title: line(s.name), detail: 'Paused after repeated failures', since: s.lastRunAt ?? s.updatedAt, workspaceId: s.workspace, scheduleId: s.id,
}))

export const inboxNeeds = (items: readonly InboxItem[]): Need[] => items.filter(i => !i.read && (i.kind === 'alert' || i.kind === 'decision')).map(i => ({
  id: `inbox:${i.id}`, kind: 'report', title: line(i.title), detail: i.kind === 'decision' ? 'Needs a decision' : 'Alert', since: i.createdAt, inboxId: i.id,
}))

/** What still waits comes first, longest wait on top. The rest follows, newest on top. */
export const orderNeeds = (needs: readonly Need[]): Need[] => [...needs].sort((a, b) => {
  const aw = WAITING.has(a.kind), bw = WAITING.has(b.kind)
  return aw !== bw ? (aw ? -1 : 1) : aw ? a.since - b.since : b.since - a.since
}).slice(0, MAX_NEEDS)

export const needToWire = (n: Need): Record<string, unknown> => ({
  id: n.id, kind: n.kind, title: n.title, since: new Date(n.since).toISOString(), can_dismiss: canDismiss(n),
  ...(n.detail === undefined ? {} : { detail: n.detail }), ...(n.workspaceId === undefined ? {} : { workspace_id: n.workspaceId }),
  ...(n.taskId === undefined ? {} : { task_id: n.taskId }), ...(n.cardId === undefined ? {} : { card_id: n.cardId }),
  ...(n.jobId === undefined ? {} : { job_id: n.jobId }), ...(n.scheduleId === undefined ? {} : { schedule_id: n.scheduleId }),
  ...(n.inboxId === undefined ? {} : { inbox_id: n.inboxId }), ...(n.dotId === undefined ? {} : { dot_id: n.dotId }),
  ...(n.requestId === undefined ? {} : { request_id: n.requestId }), ...(n.recommended === undefined ? {} : { recommended: n.recommended }),
  ...(n.canAskAgain === undefined ? {} : { can_ask_again: true }),
})

/** Snoozed and dismissed items, kept in the runtime so that every device hides the same ones. */
export class HiddenNeeds {
  private readonly s: StmtCache
  constructor(db: Database, private readonly clock: () => number) {
    this.s = new StmtCache(db)
    db.exec(`CREATE TABLE IF NOT EXISTS hub_superagent_hidden_needs (
      owner TEXT NOT NULL, id TEXT NOT NULL, until INTEGER, hidden_at INTEGER NOT NULL, PRIMARY KEY(owner, id));`)
  }

  /** Without `until` the item is dismissed for good. */
  hide(owner: string, id: string, until?: number): void {
    this.s.tx(() => {
      this.s.q('INSERT INTO hub_superagent_hidden_needs (owner,id,until,hidden_at) VALUES (?,?,?,?) ON CONFLICT(owner,id) DO UPDATE SET until=excluded.until, hidden_at=excluded.hidden_at')
        .run(owner, id, until ?? null, this.clock())
      this.s.q('DELETE FROM hub_superagent_hidden_needs WHERE owner=? AND id NOT IN (SELECT id FROM hub_superagent_hidden_needs WHERE owner=? ORDER BY hidden_at DESC LIMIT ?)').run(owner, owner, MAX_HIDDEN)
    })
  }

  /** `hidden` holds what the owner snoozed or dismissed and would otherwise still be listed. */
  split(owner: string, needs: readonly Need[]): { readonly needs: Need[]; readonly hidden: Need[] } {
    const ids = new Set(this.s.q<{ id: string }, [string, number]>('SELECT id FROM hub_superagent_hidden_needs WHERE owner=? AND (until IS NULL OR until>?)').all(owner, this.clock()).map(r => r.id))
    return { needs: needs.filter(n => !ids.has(n.id)), hidden: needs.filter(n => ids.has(n.id)) }
  }

  /** When the next snooze ends. */
  nextReturn(owner: string): number | undefined {
    return this.s.q<{ at: number | null }, [string, number]>('SELECT MIN(until) AS at FROM hub_superagent_hidden_needs WHERE owner=? AND until>?').get(owner, this.clock())?.at ?? undefined
  }

  dispose(): void { this.s.clear() }
}
