// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database } from 'bun:sqlite'
import { randomUUID } from 'node:crypto'
import type { UserPrincipal } from '../threads.js'
import type { NotebookScope } from './memory.js'
import { assertScopeFields, ScheduledTimer, StmtCache } from './storeUtils.js'

// Host metadata only. Never read an origin from tool arguments, reasons or event data.
export type StoredOrigin = 'owner' | 'untrusted'
export interface WakeScope extends NotebookScope { readonly origin?: StoredOrigin }
export type WakeSource =
  | { readonly origin: StoredOrigin | 'retry'; readonly workspaceId: string }
  | { readonly origin: 'task' | 'world' | 'satrap' }

export interface OriginChecks {
  readonly isRemoteOwner?: (principal: UserPrincipal) => boolean
  readonly remoteSinceAuto?: (workspace: string, owner: string) => number | undefined
}

/**
 * Only a verified private owner message, or a first delivery descended from one, can seed more trusted work,
 * and a wake cannot switch workspaces. The caller checks that the requester is the live Hub owner.
 */
export function requestOrigin(
  turn: { readonly trigger?: unknown; readonly othersInContext?: boolean | undefined; readonly privateOwnerMessage?: boolean | undefined; readonly wake?: WakeSource | undefined },
  target: { readonly threadId: string; readonly workspaceId: string; readonly requester: UserPrincipal }, checks: OriginChecks,
): StoredOrigin {
  if (turn.othersInContext !== false || !target.threadId.startsWith('private-')) return 'untrusted'
  // Only a message names its device. A wake's requester is whoever spoke last, so its stored origin decides.
  const trusted = turn.trigger === undefined ? turn.privateOwnerMessage === true && checks.isRemoteOwner?.(target.requester) !== true
    // A wake may have read something from another device, so it must not turn that into trusted later work.
    : turn.wake?.origin === 'owner' && turn.wake.workspaceId === target.workspaceId && checks.remoteSinceAuto?.(target.workspaceId, target.requester.id) === undefined
  return trusted ? 'owner' : 'untrusted'
}

export function ensureWakeOrigin(db: Database, table: 'wakes' | 'subscriptions' | 'schedules' | 'jobs'): void {
  const name = `hub_superagent_${table}`
  if (!db.query<{ name: string }, []>(`PRAGMA table_info(${name})`).all().some(c => c.name === 'origin')) {
    db.exec(`ALTER TABLE ${name} ADD COLUMN origin TEXT NOT NULL DEFAULT 'untrusted'`)
  }
}

export type WakeKind = 'task_idle' | 'goal_blocked' | 'question_waiting' | 'tests_failing' | 'disk_threshold'
export interface Wake extends WakeScope { readonly id: string; readonly at: number; readonly reason: string; readonly state: string; readonly retry?: boolean }
interface WakeRow { origin: StoredOrigin; id: string; owner: string; thread: string; workspace: string; at: number; reason: string; state: string }
interface Subscription extends WakeScope { readonly id: string; readonly kind: WakeKind; readonly threshold: number | null }
interface WakeOptions {
  readonly clock: () => number; readonly paused: () => boolean; readonly authorized: (scope: NotebookScope) => boolean
  readonly deliver: (wake: Wake) => Promise<void>; readonly onError?: (error: unknown) => void
  readonly claimTtlMs?: number; readonly replayWindowMs?: number
}

/** A delivery failed for a reason that can pass, such as a model that cannot be reached. The wake is tried again later. */
export class WakeDelayedError extends Error {
  constructor(message: string, readonly notBefore = 0) { super(message) }
}
/** How long to wait after each failed delivery. After the last one the wake is given up. */
const RETRY_DELAYS_MS = [60_000, 10 * 60_000, 60 * 60_000] as const

export const DEFAULT_CLAIM_TTL_MS = 15 * 60_000
export const DEFAULT_REPLAY_WINDOW_MS = 10 * 60_000
const KINDS: ReadonlySet<string> = new Set(['task_idle', 'goal_blocked', 'question_waiting', 'tests_failing', 'disk_threshold'])

/** Durable timers and event receipts. Wakes are data-only observations, never C/D mandates. */
export class SupervisorWakes {
  private readonly s: StmtCache
  private readonly timer = new ScheduledTimer()
  private disposed = false
  private active: Promise<void> | undefined

  constructor(db: Database, private readonly options: WakeOptions) {
    this.s = new StmtCache(db)
    db.exec(`CREATE TABLE IF NOT EXISTS hub_superagent_wakes (id TEXT PRIMARY KEY, owner TEXT NOT NULL, thread TEXT NOT NULL, workspace TEXT NOT NULL, at INTEGER NOT NULL, reason TEXT NOT NULL, state TEXT NOT NULL);
      CREATE INDEX IF NOT EXISTS hub_superagent_wakes_due ON hub_superagent_wakes(state, at);
      CREATE TABLE IF NOT EXISTS hub_superagent_subscriptions (id TEXT PRIMARY KEY, owner TEXT NOT NULL, thread TEXT NOT NULL, workspace TEXT NOT NULL, kind TEXT NOT NULL, threshold REAL, UNIQUE(owner,thread,workspace,kind));
      CREATE TABLE IF NOT EXISTS hub_superagent_event_receipts (subscription TEXT NOT NULL, event TEXT NOT NULL, PRIMARY KEY(subscription,event));
      CREATE TABLE IF NOT EXISTS hub_superagent_disk_state (subscription TEXT PRIMARY KEY, above INTEGER NOT NULL CHECK(above IN (0,1)));
      CREATE TABLE IF NOT EXISTS hub_superagent_checkins (owner TEXT NOT NULL, thread TEXT NOT NULL, workspace TEXT NOT NULL, digest TEXT NOT NULL, PRIMARY KEY(owner,thread,workspace));
      CREATE TABLE IF NOT EXISTS hub_superagent_wake_claims (id TEXT PRIMARY KEY, claimed_at INTEGER NOT NULL, attempts INTEGER NOT NULL);`)
    ensureWakeOrigin(db, 'wakes')
    ensureWakeOrigin(db, 'subscriptions')
    this.refresh()
  }

  schedule(scope: WakeScope, input: { at?: number; after?: number; reason: string }): Wake {
    this.check(scope)
    if ((input.at === undefined) === (input.after === undefined)) throw new Error('Specify exactly one of at or after (milliseconds)')
    const now = this.options.clock(), at = input.at ?? now + (input.after ?? 0)
    if (!Number.isSafeInteger(at) || at < now || at > now + 30 * 86400_000 || (input.after !== undefined && input.after < 0)) throw new Error('Wake deadline must be within the next 30 days')
    if (!input.reason.trim() || Buffer.byteLength(input.reason) > 2000) throw new Error('Wake reason must contain 1..2000 bytes')
    if (!this.options.authorized(scope)) throw new Error('Owner no longer authorized')
    const row: Wake = { ...scope, id: `wake-${randomUUID()}`, at, reason: input.reason, state: 'pending' }
    this.s.tx(() => {
      if ((this.s.q<{ n: number }, [string]>("SELECT COUNT(*) AS n FROM hub_superagent_wakes WHERE owner=? AND state='pending'").get(scope.owner)?.n ?? 0) >= 100) throw new Error('Pending wake budget exceeded')
      this.s.q('INSERT INTO hub_superagent_wakes (id,owner,thread,workspace,at,reason,state,origin) VALUES (?,?,?,?,?,?,?,?)').run(row.id, row.owner, row.thread, row.workspace, row.at, row.reason, row.state, row.origin ?? 'untrusted')
    })
    this.refresh()
    return row
  }

  list(scope: NotebookScope): readonly Wake[] {
    this.check(scope)
    return this.s.q<WakeRow, [string, string, string]>('SELECT * FROM hub_superagent_wakes WHERE owner=? AND thread=? AND workspace=? ORDER BY at DESC LIMIT 200').all(scope.owner, scope.thread, scope.workspace)
  }

  cancel(scope: NotebookScope, id: string): boolean {
    this.check(scope)
    const ok = this.s.q("UPDATE hub_superagent_wakes SET state='cancelled' WHERE id=? AND owner=? AND thread=? AND workspace=? AND state='pending'").run(id, scope.owner, scope.thread, scope.workspace).changes === 1
    this.refresh(); return ok
  }

  subscribe(scope: WakeScope, input: { kind: WakeKind; threshold?: number }): Subscription {
    this.check(scope)
    if (!this.options.authorized(scope) || !KINDS.has(input.kind)) throw new Error('Subscription not authorized or invalid')
    if (input.kind === 'disk_threshold' && (typeof input.threshold !== 'number' || !Number.isFinite(input.threshold) || input.threshold < 1 || input.threshold > 100)) throw new Error('Disk threshold must be a percentage from 1 to 100')
    if (input.kind !== 'disk_threshold' && input.threshold !== undefined) throw new Error('Only disk subscriptions have a threshold')
    const row: Subscription = { ...scope, id: `sub-${randomUUID()}`, kind: input.kind, threshold: input.threshold ?? null }
    // Updating a threshold must never promote an existing subscription.
    this.s.q(`INSERT INTO hub_superagent_subscriptions (id,owner,thread,workspace,kind,threshold,origin) VALUES (?,?,?,?,?,?,?)
      ON CONFLICT(owner,thread,workspace,kind) DO UPDATE SET threshold=excluded.threshold,
      origin=CASE WHEN excluded.origin='owner' THEN origin ELSE 'untrusted' END`)
      .run(row.id, row.owner, row.thread, row.workspace, row.kind, row.threshold, row.origin ?? 'untrusted')
    return this.s.q<Subscription, [string, string, string, string]>('SELECT * FROM hub_superagent_subscriptions WHERE owner=? AND thread=? AND workspace=? AND kind=?').get(scope.owner, scope.thread, scope.workspace, input.kind) ?? row
  }

  unsubscribe(scope: NotebookScope, kind: WakeKind): boolean {
    this.check(scope)
    return this.s.q('DELETE FROM hub_superagent_subscriptions WHERE owner=? AND thread=? AND workspace=? AND kind=?').run(scope.owner, scope.thread, scope.workspace, kind).changes === 1
  }

  async observe(event: { id: string; workspace: string; kind: WakeKind; digest: string; value?: number; at?: number; clear?: boolean }): Promise<void> {
    if (this.disposed || this.options.paused()) return
    if (event.id.length < 1 || event.id.length > 200 || event.digest.length > 1000 || !KINDS.has(event.kind)) throw new Error('Invalid subscription event')
    const subs = this.s.q<Subscription, [string, string]>('SELECT * FROM hub_superagent_subscriptions WHERE workspace=? AND kind=?').all(event.workspace, event.kind)
    if (event.at !== undefined && Number.isFinite(event.at) && event.at < this.options.clock() - (this.options.replayWindowMs ?? DEFAULT_REPLAY_WINDOW_MS)) return
    if (event.clear === true) {
      for (const sub of subs) this.s.q('DELETE FROM hub_superagent_event_receipts WHERE subscription=? AND substr(event,1,?)=?').run(sub.id, event.id.length, event.id)
      return
    }
    for (const sub of subs) {
      if (!this.options.authorized(sub)) continue
      if (sub.kind === 'disk_threshold' && (event.value === undefined || !Number.isFinite(event.value) || event.value < 0 || event.value > 100)) continue
      this.s.tx(() => {
        if (this.s.q('SELECT 1 FROM hub_superagent_event_receipts WHERE subscription=? AND event=?').get(sub.id, event.id)) return
        if (sub.kind === 'disk_threshold') {
          const prev = this.s.q<{ above: number }, [string]>('SELECT above FROM hub_superagent_disk_state WHERE subscription=?').get(sub.id)
          if (event.value === undefined || event.value < (sub.threshold ?? 100)) { if (prev?.above === 1) this.s.q('UPDATE hub_superagent_disk_state SET above=0 WHERE subscription=?').run(sub.id); return }
          if (prev?.above === 1) return
        }
        if ((this.s.q<{ n: number }, []>('SELECT COUNT(*) AS n FROM hub_superagent_event_receipts').get()?.n ?? 0) >= 100000) throw new Error('Event receipt budget exhausted; owner maintenance required')
        let reason = `${event.kind}: `
        for (const ch of event.digest) { if (Buffer.byteLength(reason + ch) > 2000) break; reason += ch }
        if (!this.s.q("SELECT 1 FROM hub_superagent_wakes WHERE owner=? AND thread=? AND workspace=? AND reason=? AND origin=? AND state='pending'").get(sub.owner, sub.thread, sub.workspace, reason, sub.origin ?? 'untrusted')) this.schedule(sub, { after: 0, reason })
        if (sub.kind === 'disk_threshold') this.s.q('INSERT INTO hub_superagent_disk_state VALUES (?,1) ON CONFLICT(subscription) DO UPDATE SET above=1').run(sub.id)
        this.s.q('INSERT INTO hub_superagent_event_receipts VALUES (?,?)').run(sub.id, event.id)
      })
    }
  }

  changed(scope: NotebookScope, digest: string, commit = true): boolean {
    this.check(scope)
    if (digest.length > 1000) throw new Error('Check-in digest exceeds limit')
    const prev = this.s.q<{ digest: string }, [string, string, string]>('SELECT digest FROM hub_superagent_checkins WHERE owner=? AND thread=? AND workspace=?').get(scope.owner, scope.thread, scope.workspace)
    if (prev?.digest === digest) return false
    if (!commit) return true
    this.s.q('INSERT INTO hub_superagent_checkins VALUES (?,?,?,?) ON CONFLICT(owner,thread,workspace) DO UPDATE SET digest=excluded.digest').run(scope.owner, scope.thread, scope.workspace, digest)
    return true
  }

  drain(): Promise<void> {
    if (this.active !== undefined) return this.active
    const run = async (): Promise<void> => {
      if (this.disposed || this.options.paused()) return
      this.recoverClaims()
      for (const row of this.s.q<WakeRow, [number]>("SELECT * FROM hub_superagent_wakes WHERE state='pending' AND at<=? ORDER BY at,id LIMIT 100").all(this.options.clock())) {
        if (this.disposed || this.options.paused()) break
        if (!this.options.authorized(row)) { this.s.q("UPDATE hub_superagent_wakes SET state='blocked' WHERE id=? AND state='pending'").run(row.id); continue }
        if (this.s.q("UPDATE hub_superagent_wakes SET state='claimed' WHERE id=? AND state='pending'").run(row.id).changes !== 1) continue
        this.s.q('INSERT INTO hub_superagent_wake_claims VALUES (?,?,1) ON CONFLICT(id) DO UPDATE SET claimed_at=excluded.claimed_at, attempts=attempts+1').run(row.id, this.options.clock())
        const attempts = this.s.q<{ attempts: number }, [string]>('SELECT attempts FROM hub_superagent_wake_claims WHERE id=?').get(row.id)?.attempts ?? 1
        try {
          await this.options.deliver({ ...row, state: 'claimed', ...(attempts > 1 ? { retry: true } : {}) })
          if (this.disposed) return
          this.s.q("UPDATE hub_superagent_wakes SET state='delivered' WHERE id=?").run(row.id)
        } catch (error) {
          const delay = error instanceof WakeDelayedError ? RETRY_DELAYS_MS[attempts - 1] : undefined
          if (this.disposed) { /* The claim stays, so the next start recovers it. */ }
          else if (error instanceof WakeDelayedError && delay !== undefined) this.s.q("UPDATE hub_superagent_wakes SET state='pending', at=? WHERE id=?").run(Math.max(this.options.clock() + delay, error.notBefore), row.id)
          else this.s.q("UPDATE hub_superagent_wakes SET state='failed' WHERE id=?").run(row.id)
          this.options.onError?.(error)
        }
      }
    }
    this.active = run().finally(() => { this.active = undefined; this.refresh() })
    return this.active
  }

  refresh(): void {
    this.timer.clear()
    if (this.disposed || this.options.paused()) return
    const next = this.s.q<{ at: number }, []>("SELECT at FROM hub_superagent_wakes WHERE state='pending' ORDER BY at LIMIT 1").get()?.at
    // A delivery that Xerxes was closed during still holds its claim. It is recovered once the claim runs out.
    const claimed = this.s.q<{ at: number | null }, []>("SELECT MIN(COALESCE(c.claimed_at, w.at)) AS at FROM hub_superagent_wakes w LEFT JOIN hub_superagent_wake_claims c ON c.id = w.id WHERE w.state='claimed'").get()?.at ?? undefined
    const due = Math.min(next ?? Infinity, claimed === undefined ? Infinity : claimed + (this.options.claimTtlMs ?? DEFAULT_CLAIM_TTL_MS) + 1)
    if (due !== Infinity) this.timer.arm(due - this.options.clock(), () => { void this.drain().catch(err => this.options.onError?.(err)) })
  }

  recoverClaims(): number {
    const cutoff = this.options.clock() - (this.options.claimTtlMs ?? DEFAULT_CLAIM_TTL_MS)
    const stale = this.s.q<{ id: string; attempts: number | null }, [number, number]>(
      "SELECT w.id, c.attempts FROM hub_superagent_wakes w LEFT JOIN hub_superagent_wake_claims c ON c.id = w.id WHERE w.state='claimed' AND ((c.claimed_at IS NULL AND w.at < ?) OR c.claimed_at < ?)",
    ).all(cutoff, cutoff)
    for (const row of stale) this.s.q("UPDATE hub_superagent_wakes SET state=? WHERE id=? AND state='claimed'").run(row.attempts !== null && row.attempts < 2 ? 'pending' : 'expired', row.id)
    return stale.length
  }

  dispose(): void { this.disposed = true; this.timer.clear(); this.s.clear() }
  private check(scope: NotebookScope): void { if (this.disposed) throw new Error('Invalid or disposed wake scope'); assertScopeFields(scope, 'Invalid or disposed wake scope', false) }
}
