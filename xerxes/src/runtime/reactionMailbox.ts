// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database } from 'bun:sqlite'
import { chmodSync, mkdirSync } from 'node:fs'
import { dirname } from 'node:path'
import { processIsAlive } from '../core/processLiveness.js'
import { createStatementCache, openTunedSqlite, type StatementCache } from '../core/sqlite.js'

export interface ReactionUsage { readonly inputTokens: number; readonly outputTokens: number; readonly complete: boolean }
export interface ReactionPolicyEdit { readonly revision: string; readonly maxReactions: number; readonly maxDurationMs: number; readonly maxTotalTokens: number | null }
export interface ReactionPolicy { readonly owner: string; readonly runId: string; readonly expiresAt: number; readonly maxReactions: number; readonly maxTotalTokens?: number; readonly maxDurationMs: number }
export interface ReactionHealth {
  readonly state: 'waiting' | 'queued' | 'running' | 'cancelling' | 'awaiting-cleanup' | 'cancelled' | 'expired' | 'exhausted'
  readonly attempts: number; readonly maxReactions: number; readonly pendingEvents: number; readonly expiresAt: number
  readonly activeClaimId: string | null; readonly lastOutcome: string | null; readonly lastError: string | null
  readonly tokenBudget?: { maximum: number; blocked: boolean }; readonly usage: ReactionUsage; readonly policy?: ReactionPolicyEdit
}
export interface ReactionClaim {
  readonly id: string; readonly owner: string; readonly runId: string; readonly fromSequence: number; readonly throughSequence: number
  readonly tokenBudget?: { maximum: number; priorTokens: number; priorComplete: boolean }; readonly deadline: number
}
export type ReactionOutcome = 'completed' | 'failed' | 'cancelled' | 'interrupted'

interface PolicyRow { owner: string; run_id: string; expires: number; max_reactions: number; duration: number; max_total_tokens: number | null; offered: number; consumed: number; attempts: number; cancelled: number }
interface ClaimRow { id: string; owner: string; run_id: string; first: number; last: number; deadline: number; outcome: 'claimed' | ReactionOutcome; error: string | null; executor_pid: number | null; input_tokens: number | null; output_tokens: number | null }
type UsageRow = { input_tokens: number | null; output_tokens: number | null; usage_complete: number | null }

const OUTCOMES = new Set<string>(['completed', 'failed', 'cancelled', 'interrupted'])
const intIn = (v: unknown, min: number, max = Number.MAX_SAFE_INTEGER): v is number => typeof v === 'number' && Number.isSafeInteger(v) && v >= min && v <= max
const validUsage = (u: ReactionUsage): boolean => intIn(u.inputTokens, 0) && intIn(u.outputTokens, 0) && typeof u.complete === 'boolean'
const revisionOf = (row: PolicyRow): string => Bun.hash(JSON.stringify(row)).toString(16)
const ACTIVE_SUB = `EXISTS (SELECT 1 FROM reaction_claims c WHERE c.owner=p.owner AND c.run_id=p.run_id AND c.outcome='claimed')`

export class ReactionMailbox {
  private readonly cancellations = new Set<(owner: string, runId?: string) => void>()
  private readonly db: Database
  private readonly stmts: StatementCache

  constructor(path: string, private readonly now: () => number = Date.now, private readonly executor: { pid?: number; isAlive?: (pid: number) => boolean } = {}) {
    if (executor.pid !== undefined && !intIn(executor.pid, 1)) throw new Error('Invalid executor PID')
    if (path !== ':memory:') mkdirSync(dirname(path), { recursive: true, mode: 0o700 })
    this.db = openTunedSqlite(path, { create: true })
    if (path !== ':memory:') chmodSync(path, 0o600)
    this.stmts = createStatementCache(this.db)
    this.db.exec(`CREATE TABLE IF NOT EXISTS reaction_policies (owner TEXT NOT NULL, run_id TEXT NOT NULL, expires INTEGER NOT NULL, max_reactions INTEGER NOT NULL, duration INTEGER NOT NULL, offered INTEGER NOT NULL DEFAULT 0, consumed INTEGER NOT NULL DEFAULT 0, attempts INTEGER NOT NULL DEFAULT 0, cancelled INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(owner,run_id)); CREATE TABLE IF NOT EXISTS reaction_claims (id TEXT PRIMARY KEY, owner TEXT NOT NULL, run_id TEXT NOT NULL, first INTEGER NOT NULL, last INTEGER NOT NULL, deadline INTEGER NOT NULL, outcome TEXT NOT NULL, error TEXT); CREATE UNIQUE INDEX IF NOT EXISTS reaction_owner_claim ON reaction_claims(owner) WHERE outcome='claimed';`)
    const ensureCols = (table: string, names: readonly string[]): void => {
      const cols = new Set(this.db.query<{ name: string }, []>(`PRAGMA table_info(${table})`).all().map(c => c.name))
      for (const n of names) if (!cols.has(n)) this.db.exec(`ALTER TABLE ${table} ADD COLUMN ${n} INTEGER`)
    }
    this.db.transaction(() => { ensureCols('reaction_claims', ['executor_pid', 'input_tokens', 'output_tokens', 'usage_complete']); ensureCols('reaction_policies', ['max_total_tokens']) }).immediate()
    this.recoverExitedExecutors()
  }

  private recoverExitedExecutors(): void {
    const alive = this.executor.isAlive ?? processIsAlive
    this.db.transaction(() => {
      for (const c of this.stmts.prepare<ClaimRow, []>("SELECT * FROM reaction_claims WHERE outcome='claimed'").all()) {
        if (c.executor_pid === null || !intIn(c.executor_pid, 1) || alive(c.executor_pid)) continue
        this.stmts.prepare("UPDATE reaction_claims SET outcome='interrupted',usage_complete=0,error=? WHERE id=? AND outcome='claimed'")
          .run('Executor process exited; effects may be incomplete. Automatic reactions for this session were disabled.', c.id)
        this.stmts.prepare('UPDATE reaction_policies SET cancelled=1 WHERE owner=?').run(c.owner)
      }
    }).immediate()
  }

  configure(p: ReactionPolicy): void {
    const now = this.now()
    if (!p.owner.trim() || !p.runId.trim() || p.owner.length > 8192 || p.runId.length > 8192 || !intIn(p.expiresAt, now + 1, now + 86_400_000) || !intIn(p.maxReactions, 1, 100) || !intIn(p.maxDurationMs, 100, 86_400_000)) throw new Error('Invalid reaction policy')
    if (p.maxTotalTokens !== undefined && !intIn(p.maxTotalTokens, 1)) throw new Error('Invalid reaction token threshold')
    this.db.transaction(() => {
      if (this.activePolicyCount(p.owner) >= 16) throw new Error('Session reaction policy limit reached')
      this.stmts.prepare('INSERT INTO reaction_policies(owner,run_id,expires,max_reactions,duration,max_total_tokens) VALUES(?,?,?,?,?,?)').run(p.owner, p.runId, p.expiresAt, p.maxReactions, p.maxDurationMs, p.maxTotalTokens ?? null)
    }).immediate()
  }

  recoverableRuns(owner: string): string[] {
    return this.stmts.prepare<{ run_id: string }, [string, number]>("SELECT run_id FROM reaction_policies WHERE owner=? AND cancelled=0 AND expires>? AND attempts<max_reactions AND NOT EXISTS (SELECT 1 FROM reaction_claims WHERE owner=reaction_policies.owner AND outcome='claimed') ORDER BY expires,run_id").all(owner, this.now()).map(r => r.run_id)
  }

  updatePolicy(owner: string, runId: string, edit: ReactionPolicyEdit): void {
    if (typeof edit.revision !== 'string' || !edit.revision || !intIn(edit.maxReactions, 1, 100) || !intIn(edit.maxDurationMs, 100, 86_400_000) || (edit.maxTotalTokens !== null && !intIn(edit.maxTotalTokens, 1))) throw new Error('Invalid reaction policy edit')
    this.db.transaction(() => {
      const row = this.stmts.prepare<PolicyRow, [string, string]>('SELECT * FROM reaction_policies WHERE owner=? AND run_id=?').get(owner, runId)
      if (!row) throw new Error('Unknown reaction policy')
      if (revisionOf(row) !== edit.revision) throw new Error('Reaction policy changed; refresh before editing')
      if (row.cancelled || row.expires <= this.now()) throw new Error('Cancelled or expired reactions require a new watch')
      if (this.stmts.prepare("SELECT id FROM reaction_claims WHERE owner=? AND run_id=? AND outcome='claimed'").get(owner, runId)) throw new Error('Wait for the active reaction to settle before editing')
      if (edit.maxReactions < row.attempts) throw new Error('Attempt limit cannot be below attempts already used')
      if (row.attempts < edit.maxReactions && !this.tokenBlocked({ ...row, max_reactions: edit.maxReactions, max_total_tokens: edit.maxTotalTokens }, this.totalUsage(owner, runId)) && this.activePolicyCount(owner, runId) >= 16) throw new Error('Session reaction policy limit reached')
      this.stmts.prepare('UPDATE reaction_policies SET max_reactions=?,duration=?,max_total_tokens=? WHERE owner=? AND run_id=?').run(edit.maxReactions, edit.maxDurationMs, edit.maxTotalTokens, owner, runId)
    }).immediate()
  }

  offer(owner: string, runId: string, throughSequence: number): boolean {
    if (!intIn(throughSequence, 1, 1000)) throw new Error('Invalid reaction cursor')
    return this.stmts.prepare('UPDATE reaction_policies SET offered=MAX(offered,?) WHERE owner=? AND run_id=? AND cancelled=0 AND expires>? AND attempts<max_reactions').run(throughSequence, owner, runId, this.now()).changes > 0
  }

  claim(owner: string): ReactionClaim | undefined {
    return this.db.transaction(() => {
      if (this.stmts.prepare("SELECT id FROM reaction_claims WHERE owner=? AND outcome='claimed'").get(owner)) return undefined
      let policy: PolicyRow | undefined, usage: ReactionUsage | undefined
      for (const row of this.stmts.prepare<PolicyRow, [string, number]>('SELECT * FROM reaction_policies WHERE owner=? AND cancelled=0 AND expires>? AND attempts<max_reactions AND offered>consumed ORDER BY expires,run_id').all(owner, this.now())) {
        const u = this.totalUsage(owner, row.run_id)
        if (!this.tokenBlocked(row, u)) { policy = row; usage = u; break }
      }
      if (!policy || !usage) return undefined
      const claim: ReactionClaim = {
        id: crypto.randomUUID(), owner, runId: policy.run_id, fromSequence: policy.consumed + 1, throughSequence: policy.offered,
        deadline: Math.min(policy.expires, this.now() + policy.duration),
        ...(policy.max_total_tokens == null ? {} : { tokenBudget: { maximum: policy.max_total_tokens, priorTokens: usage.inputTokens + usage.outputTokens, priorComplete: usage.complete } }),
      }
      this.stmts.prepare("INSERT INTO reaction_claims(id,owner,run_id,first,last,deadline,outcome,executor_pid) VALUES(?,?,?,?,?,?,'claimed',?)").run(claim.id, owner, claim.runId, claim.fromSequence, claim.throughSequence, claim.deadline, this.executor.pid ?? process.pid)
      this.stmts.prepare('UPDATE reaction_policies SET consumed=?,attempts=attempts+1 WHERE owner=? AND run_id=?').run(claim.throughSequence, owner, claim.runId)
      return claim
    }).immediate()
  }

  isAuthorized(c: ReactionClaim): boolean {
    return Boolean(this.stmts.prepare<{ id: string }, [string, string, string, number]>("SELECT c.id FROM reaction_claims c JOIN reaction_policies p ON c.owner=p.owner AND c.run_id=p.run_id WHERE c.id=? AND c.owner=? AND c.run_id=? AND c.outcome='claimed' AND p.cancelled=0 AND c.deadline>?").get(c.id, c.owner, c.runId, this.now()))
  }

  cancel(owner: string, runId?: string): void {
    if (runId === undefined) this.stmts.prepare('UPDATE reaction_policies SET cancelled=1 WHERE owner=?').run(owner)
    else this.stmts.prepare('UPDATE reaction_policies SET cancelled=1 WHERE owner=? AND run_id=?').run(owner, runId)
    for (const fn of this.cancellations) fn(owner, runId)
  }

  subscribeCancellation(listener: (owner: string, runId?: string) => void): () => void { this.cancellations.add(listener); return () => { this.cancellations.delete(listener) } }

  settle(claim: ReactionClaim, outcome: ReactionOutcome, error?: string, usage?: ReactionUsage): void {
    if (usage && !validUsage(usage)) throw new Error('Invalid reaction usage')
    if (!OUTCOMES.has(outcome)) throw new Error('Invalid reaction outcome')
    this.db.transaction(() => {
      const row = this.stmts.prepare<ClaimRow, [string, string, string]>('SELECT * FROM reaction_claims WHERE id=? AND owner=? AND run_id=?').get(claim.id, claim.owner, claim.runId)
      if (!row) throw new Error('Unknown reaction claim')
      if (row.outcome !== 'claimed' && row.outcome !== outcome) throw new Error('Reaction already settled differently')
      if (row.outcome !== 'claimed') return
      if (usage && (usage.inputTokens < (row.input_tokens ?? 0) || usage.outputTokens < (row.output_tokens ?? 0))) throw new Error('Reaction usage cannot decrease')
      this.stmts.prepare("UPDATE reaction_claims SET outcome=?,error=?,input_tokens=?,output_tokens=?,usage_complete=? WHERE id=? AND owner=? AND outcome='claimed'")
        .run(outcome, error?.slice(0, 8192) ?? null, usage?.inputTokens ?? row.input_tokens, usage?.outputTokens ?? row.output_tokens, usage ? Number(usage.complete) : 0, claim.id, claim.owner)
    }).immediate()
  }

  checkpointUsage(c: ReactionClaim, u: ReactionUsage): void {
    if (!validUsage(u)) throw new Error('Invalid reaction usage')
    if (!this.stmts.prepare("UPDATE reaction_claims SET input_tokens=?,output_tokens=?,usage_complete=0 WHERE id=? AND owner=? AND run_id=? AND first=? AND last=? AND deadline=? AND outcome='claimed' AND COALESCE(input_tokens,0)<=? AND COALESCE(output_tokens,0)<=?").run(u.inputTokens, u.outputTokens, c.id, c.owner, c.runId, c.fromSequence, c.throughSequence, c.deadline, u.inputTokens, u.outputTokens).changes) {
      throw new Error('Reaction checkpoint is stale, decreasing, or not owned by this claim')
    }
  }

  inspect(owner: string, runId: string): ReactionHealth | undefined {
    return this.db.transaction(() => {
      const p = this.stmts.prepare<PolicyRow, [string, string]>('SELECT * FROM reaction_policies WHERE owner=? AND run_id=?').get(owner, runId)
      if (!p) return undefined
      const active = this.stmts.prepare<ClaimRow, [string, string]>("SELECT * FROM reaction_claims WHERE owner=? AND run_id=? AND outcome='claimed'").get(owner, runId)
      const latest = this.stmts.prepare<ClaimRow, [string, string]>('SELECT * FROM reaction_claims WHERE owner=? AND run_id=? ORDER BY rowid DESC LIMIT 1').get(owner, runId)
      const usage = this.totalUsage(owner, runId), blocked = this.tokenBlocked(p, usage), now = this.now()
      const state: ReactionHealth['state'] = active ? (p.cancelled ? 'cancelling' : active.deadline <= now ? 'awaiting-cleanup' : 'running')
        : p.cancelled ? 'cancelled' : p.expires <= now ? 'expired' : p.attempts >= p.max_reactions || blocked ? 'exhausted' : p.offered > p.consumed ? 'queued' : 'waiting'
      return {
        state, attempts: p.attempts, maxReactions: p.max_reactions,
        policy: { revision: revisionOf(p), maxReactions: p.max_reactions, maxDurationMs: p.duration, maxTotalTokens: p.max_total_tokens ?? null },
        pendingEvents: p.offered - p.consumed, expiresAt: p.expires, usage,
        ...(p.max_total_tokens == null ? {} : { tokenBudget: { maximum: p.max_total_tokens, blocked } }),
        activeClaimId: active?.id ?? null, lastOutcome: latest?.outcome ?? null, lastError: latest?.error ?? null,
      }
    })()
  }

  unresolved(owner: string): ReactionClaim[] {
    return this.stmts.prepare<ClaimRow, [string]>("SELECT * FROM reaction_claims WHERE owner=? AND outcome='claimed'").all(owner)
      .map(r => ({ id: r.id, owner: r.owner, runId: r.run_id, fromSequence: r.first, throughSequence: r.last, deadline: r.deadline }))
  }

  close(): void { this.cancellations.clear(); this.stmts.clear(); this.db.close() }

  private activePolicyCount(owner: string, excludeRunId?: string): number {
    const rows = excludeRunId === undefined
      ? this.stmts.prepare<PolicyRow & { active: number }, [string, number]>(`SELECT p.*, ${ACTIVE_SUB} AS active FROM reaction_policies p WHERE p.owner=? AND ((p.cancelled=0 AND p.expires>? AND p.attempts<p.max_reactions) OR ${ACTIVE_SUB})`).all(owner, this.now())
      : this.stmts.prepare<PolicyRow & { active: number }, [string, string, number]>(`SELECT p.*, ${ACTIVE_SUB} AS active FROM reaction_policies p WHERE p.owner=? AND p.run_id<>? AND ((p.cancelled=0 AND p.expires>? AND p.attempts<p.max_reactions) OR ${ACTIVE_SUB})`).all(owner, excludeRunId, this.now())
    return rows.filter(r => r.active || !this.tokenBlocked(r, this.totalUsage(owner, r.run_id))).length
  }

  private totalUsage(owner: string, runId: string): ReactionUsage {
    let inputTokens = 0, outputTokens = 0, complete = true
    for (const r of this.stmts.prepare<UsageRow, [string, string]>('SELECT input_tokens,output_tokens,usage_complete FROM reaction_claims WHERE owner=? AND run_id=?').all(owner, runId)) {
      complete &&= r.usage_complete === 1
      inputTokens += r.input_tokens ?? 0; outputTokens += r.output_tokens ?? 0
      if (!Number.isSafeInteger(inputTokens + outputTokens)) complete = false
      inputTokens = Math.min(Number.MAX_SAFE_INTEGER, inputTokens); outputTokens = Math.min(Number.MAX_SAFE_INTEGER, outputTokens)
    }
    return { inputTokens, outputTokens, complete }
  }

  private tokenBlocked = (p: PolicyRow, u: ReactionUsage): boolean => p.max_total_tokens != null && (!u.complete || u.inputTokens + u.outputTokens >= p.max_total_tokens)
}
