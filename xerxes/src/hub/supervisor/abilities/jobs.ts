// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database } from 'bun:sqlite'
import { randomUUID } from 'node:crypto'

import { turnOutcomeReason } from '../../../types/turnOutcome.js'
import type { NotebookScope } from './memory.js'
import { assertScopeFields, CONTROL_CHAR_RE, parseJsonArray, parseStringArray, requireBoundedBytes, StmtCache } from './storeUtils.js'
import { ensureWakeOrigin, type StoredOrigin, type WakeScope } from './wakes.js'

export type JobStatus = 'open' | 'running' | 'verifying' | 'done' | 'escalated' | 'cancelled'
export type JobVerdict = 'done' | 'retry' | 'escalate'
export type JobTaskRole = 'worker' | 'verifier'

export const JOB_RUNTIMES = ['xerxes', 'claude-code', 'codex', 'antigravity', 'swarm'] as const
export type JobRuntime = typeof JOB_RUNTIMES[number]
export const JOB_STRATEGY_LADDER = ['as_planned', 'stronger_model', 'split_smaller', 'fresh_task', 'ask_owner'] as const
export type JobStrategy = typeof JOB_STRATEGY_LADDER[number]

export interface JobEvidence { readonly attempt: number; readonly verdict: JobVerdict; readonly summary: string; readonly at: number }
export interface JobArtifact { readonly label: string; readonly summary: string; readonly path?: string; readonly at: number }
export interface JobArtifactInput { readonly label: string; readonly summary: string; readonly path?: string }
export interface CreateJobInput {
  readonly objective: string; readonly criteria: readonly string[]; readonly maxAttempts?: number
  readonly dependsOn?: readonly string[]; readonly runtime?: JobRuntime; readonly model?: string
}
export interface JudgeJobOptions { readonly artifacts?: readonly JobArtifactInput[] }
export interface UpstreamJobArtifacts { readonly jobId: string; readonly workspace: string; readonly objective: string; readonly artifacts: readonly JobArtifact[] }
export interface Job extends WakeScope {
  readonly id: string; readonly objective: string; readonly criteria: readonly string[]; readonly status: JobStatus
  readonly attempt: number; readonly maxAttempts: number; readonly strategy: JobStrategy
  readonly taskId: string | null; readonly verifierTaskId: string | null; readonly evidence: readonly JobEvidence[]
  readonly dependsOn: readonly string[]; readonly artifacts: readonly JobArtifact[]
  readonly runtime: JobRuntime | null; readonly model: string | null; readonly createdAt: number; readonly updatedAt: number
}
export interface JobReview { readonly job: Job; readonly reason: string }

interface JobRow {
  origin: StoredOrigin
  id: string; owner: string; thread: string; workspace: string; objective: string; criteria: string; status: string
  attempt: number; max_attempts: number; strategy: string; task_id: string | null; verifier_task_id: string | null
  evidence: string; reviewed_marker: string | null; created_at: number; updated_at: number
  depends_on?: string; artifacts?: string; runtime?: string | null; model?: string | null; reviews: number
}

const ACTIVE: ReadonlySet<string> = new Set(['open', 'running', 'verifying'])
const STATUSES: ReadonlySet<string> = new Set(['open', 'running', 'verifying', 'done', 'escalated', 'cancelled'])
const RUNTIMES: ReadonlySet<string> = new Set(JOB_RUNTIMES)
const MAX_ARTIFACTS = 16
/** A review can steer its task into another turn, which is reviewed again. After this many in one attempt the owner decides. */
export const MAX_JOB_REVIEWS = 6

export type JobTaskNews = 'ended' | 'failed' | 'blocked'
interface JobTaskProgress { running: boolean; goal?: string; ended?: 'ended' | 'failed' }

function toJob(r: JobRow): Job {
  const artifacts: JobArtifact[] = parseJsonArray(r.artifacts).flatMap(item => {
    if (typeof item !== 'object' || item === null) return []
    const a = item as Record<string, unknown>
    if (typeof a.label !== 'string' || typeof a.summary !== 'string' || typeof a.at !== 'number') return []
    const path = typeof a.path === 'string' && a.path.trim() !== '' ? a.path : undefined
    return [{ label: a.label, summary: a.summary, ...(path ? { path } : {}), at: a.at }]
  })
  const evidence: JobEvidence[] = parseJsonArray(r.evidence).flatMap(item => {
    if (typeof item !== 'object' || item === null) return []
    const e = item as Record<string, unknown>
    if (typeof e.attempt !== 'number' || typeof e.summary !== 'string' || typeof e.at !== 'number' || !['done', 'retry', 'escalate'].includes(String(e.verdict))) return []
    return [{ attempt: e.attempt, verdict: e.verdict as JobVerdict, summary: e.summary, at: e.at }]
  })
  return {
    id: r.id, origin: r.origin, owner: r.owner, thread: r.thread, workspace: r.workspace, objective: r.objective,
    criteria: parseStringArray(r.criteria), status: STATUSES.has(r.status) ? r.status as JobStatus : 'open',
    attempt: r.attempt, maxAttempts: r.max_attempts,
    strategy: (JOB_STRATEGY_LADDER as readonly string[]).includes(r.strategy) ? r.strategy as JobStrategy : 'as_planned',
    taskId: r.task_id, verifierTaskId: r.verifier_task_id, evidence, dependsOn: parseStringArray(r.depends_on), artifacts,
    runtime: typeof r.runtime === 'string' && RUNTIMES.has(r.runtime) ? r.runtime as JobRuntime : null,
    model: typeof r.model === 'string' && r.model.trim() !== '' ? r.model : null,
    createdAt: r.created_at, updatedAt: r.updated_at,
  }
}

function normalizeArtifact(input: JobArtifactInput, at: number): JobArtifact {
  const label = requireBoundedBytes(input.label, 120, 'Artifact label')
  if (CONTROL_CHAR_RE.test(label)) throw new Error('Artifact label contains invalid control characters')
  const summary = requireBoundedBytes(input.summary, 2000, 'Artifact summary')
  let path: string | undefined
  if (input.path !== undefined) {
    path = requireBoundedBytes(input.path, 500, 'Artifact path')
    if (CONTROL_CHAR_RE.test(path)) throw new Error('Artifact path contains invalid control characters')
  }
  return { label, summary, ...(path === undefined ? {} : { path }), at }
}

function normalizeDependsOn(dependsOn: readonly string[] | undefined): readonly string[] {
  if (!dependsOn) return []
  if (dependsOn.length > 8) throw new Error('A job can depend on at most 8 prerequisite jobs')
  const seen = new Set<string>(), out: string[] = []
  for (const raw of dependsOn) {
    if (typeof raw !== 'string') throw new Error('Invalid dependency job id')
    const t = raw.trim()
    if (!t || t.length > 200 || CONTROL_CHAR_RE.test(t)) throw new Error('Invalid dependency job id')
    if (!seen.has(t)) { seen.add(t); out.push(t) }
  }
  return out
}

export class SupervisorJobs {
  private readonly s: StmtCache
  private readonly progress = new Map<string, JobTaskProgress>()
  constructor(db: Database, private readonly clock: () => number = Date.now) {
    this.s = new StmtCache(db)
    db.exec(`CREATE TABLE IF NOT EXISTS hub_superagent_jobs (
      id TEXT PRIMARY KEY, owner TEXT NOT NULL, thread TEXT NOT NULL, workspace TEXT NOT NULL,
      objective TEXT NOT NULL, criteria TEXT NOT NULL, status TEXT NOT NULL, attempt INTEGER NOT NULL, max_attempts INTEGER NOT NULL,
      strategy TEXT NOT NULL, task_id TEXT, verifier_task_id TEXT, evidence TEXT NOT NULL, reviewed_marker TEXT,
      created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL, depends_on TEXT NOT NULL DEFAULT '[]',
      artifacts TEXT NOT NULL DEFAULT '[]', runtime TEXT, model TEXT, reviews INTEGER NOT NULL DEFAULT 0);
      CREATE INDEX IF NOT EXISTS hub_superagent_jobs_owner ON hub_superagent_jobs(owner, updated_at);
      CREATE INDEX IF NOT EXISTS hub_superagent_jobs_task ON hub_superagent_jobs(workspace, task_id);
      CREATE INDEX IF NOT EXISTS hub_superagent_jobs_verifier ON hub_superagent_jobs(workspace, verifier_task_id);`)
    ensureWakeOrigin(db, 'jobs')
    const cols = new Set(db.query<{ name: string }, []>('PRAGMA table_info(hub_superagent_jobs)').all().map(c => c.name))
    for (const [col, def] of [['depends_on', "TEXT NOT NULL DEFAULT '[]'"], ['artifacts', "TEXT NOT NULL DEFAULT '[]'"], ['runtime', 'TEXT'], ['model', 'TEXT'], ['reviews', 'INTEGER NOT NULL DEFAULT 0']] as const) {
      if (!cols.has(col)) db.exec(`ALTER TABLE hub_superagent_jobs ADD COLUMN ${col} ${def}`)
    }
  }

  create(scope: WakeScope, input: CreateJobInput): Job {
    assertScopeFields(scope, 'Invalid job scope')
    const objective = requireBoundedBytes(input.objective, 4000, 'Job objective')
    if (input.criteria.length < 1 || input.criteria.length > 16) throw new Error('A job needs 1..16 acceptance criteria')
    const criteria = input.criteria.map(c => requireBoundedBytes(c, 1000, 'Each criterion'))
    const maxAttempts = input.maxAttempts ?? 3
    if (!Number.isInteger(maxAttempts) || maxAttempts < 1 || maxAttempts > 5) throw new Error('max_attempts must be 1..5')
    const dependsOn = normalizeDependsOn(input.dependsOn)
    if (input.runtime !== undefined && !RUNTIMES.has(input.runtime)) throw new Error('Invalid job runtime')
    let model: string | null = null
    if (input.model !== undefined) { model = requireBoundedBytes(input.model, 120, 'Job model'); if (CONTROL_CHAR_RE.test(model)) throw new Error('Job model contains invalid control characters') }
    const now = this.clock(), id = `job-${randomUUID()}`
    this.s.tx(() => {
      const open = this.s.q<{ n: number }, [string]>("SELECT COUNT(*) AS n FROM hub_superagent_jobs WHERE owner=? AND status IN ('open','running','verifying')").get(scope.owner)?.n ?? 0
      if (open >= 50) throw new Error('Open job budget exceeded; finish or cancel a job first')
      this.assertValidDeps(scope.owner, id, dependsOn)
      this.s.q(`INSERT INTO hub_superagent_jobs (id,owner,thread,workspace,objective,criteria,status,attempt,max_attempts,strategy,
        task_id,verifier_task_id,evidence,reviewed_marker,created_at,updated_at,depends_on,artifacts,runtime,model,origin)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)`).run(
        id, scope.owner, scope.thread, scope.workspace, objective, JSON.stringify(criteria), 'open', 1, maxAttempts,
        'as_planned', null, null, '[]', null, now, now, JSON.stringify(dependsOn), '[]', input.runtime ?? null, model, scope.origin ?? 'untrusted')
    })
    return this.require(scope, id)
  }

  get(scope: NotebookScope, id: string): Job | undefined {
    assertScopeFields(scope, 'Invalid job scope')
    const row = this.s.q<JobRow, [string, string, string]>('SELECT * FROM hub_superagent_jobs WHERE id=? AND owner=? AND workspace=?').get(id, scope.owner, scope.workspace)
    return row ? toJob(row) : undefined
  }
  getForOwner(owner: string, id: string): Job | undefined {
    this.checkOwner(owner)
    if (!id.trim() || id.length > 200) return undefined
    const row = this.s.q<JobRow, [string, string]>('SELECT * FROM hub_superagent_jobs WHERE id=? AND owner=?').get(id, owner)
    return row ? toJob(row) : undefined
  }
  list(scope: NotebookScope, includeClosed = true): readonly Job[] {
    assertScopeFields(scope, 'Invalid job scope')
    return this.s.q<JobRow, [string, string]>('SELECT * FROM hub_superagent_jobs WHERE owner=? AND workspace=? ORDER BY updated_at DESC LIMIT 100')
      .all(scope.owner, scope.workspace).map(toJob).filter(j => includeClosed || ACTIVE.has(j.status))
  }
  listForOwner(owner: string, limit = 100): readonly Job[] {
    this.checkOwner(owner)
    return this.s.q<JobRow, [string, number]>('SELECT * FROM hub_superagent_jobs WHERE owner=? ORDER BY updated_at DESC LIMIT ?').all(owner, Math.max(1, Math.min(200, limit))).map(toJob)
  }

  setDependencies(scope: NotebookScope, id: string, dependsOn: readonly string[]): Job {
    this.requireActive(scope, id, s => `Job is ${s}; cannot update dependencies`)
    const norm = normalizeDependsOn(dependsOn)
    this.s.tx(() => {
      this.assertValidDeps(scope.owner, id, norm)
      this.s.q('UPDATE hub_superagent_jobs SET depends_on=?, updated_at=? WHERE id=? AND owner=? AND workspace=?').run(JSON.stringify(norm), this.clock(), id, scope.owner, scope.workspace)
    })
    return this.require(scope, id)
  }

  blockedBy(owner: string, job: Pick<Job, 'dependsOn'>): readonly string[] {
    this.checkOwner(owner)
    return job.dependsOn.filter(depId => this.s.q<{ status: string }, [string, string]>('SELECT status FROM hub_superagent_jobs WHERE id=? AND owner=?').get(depId, owner)?.status !== 'done')
  }
  dependenciesMet(owner: string, job: Pick<Job, 'dependsOn'>): boolean { return this.blockedBy(owner, job).length === 0 }

  findUnblockedDependents(owner: string, completedJobId: string): readonly Job[] {
    this.checkOwner(owner)
    if (!completedJobId.trim() || completedJobId.length > 200) return []
    if (this.s.q<{ status: string }, [string, string]>('SELECT status FROM hub_superagent_jobs WHERE id=? AND owner=?').get(completedJobId, owner)?.status !== 'done') return []
    return this.s.q<JobRow, [string]>("SELECT * FROM hub_superagent_jobs WHERE owner=? AND status='open' ORDER BY created_at ASC, id ASC")
      .all(owner).map(toJob).filter(c => c.dependsOn.includes(completedJobId) && this.dependenciesMet(owner, c))
  }

  upstreamArtifacts(owner: string, job: Pick<Job, 'dependsOn'>): readonly UpstreamJobArtifacts[] {
    this.checkOwner(owner)
    return job.dependsOn.flatMap(depId => {
      const up = this.getForOwner(owner, depId)
      return up && up.artifacts.length > 0 ? [{ jobId: up.id, workspace: up.workspace, objective: up.objective, artifacts: up.artifacts }] : []
    })
  }

  attachArtifact(scope: WakeScope, id: string, artifact: JobArtifactInput): Job {
    const job = this.requireActive(scope, id, s => `Job is ${s}; cannot attach artifacts`)
    const now = this.clock(), norm = normalizeArtifact(artifact, now)
    if (job.artifacts.length >= MAX_ARTIFACTS) throw new Error(`Job artifact budget exceeded (max ${MAX_ARTIFACTS} artifacts)`)
    this.s.q("UPDATE hub_superagent_jobs SET artifacts=?, updated_at=?, origin=CASE WHEN ?='owner' THEN origin ELSE 'untrusted' END WHERE id=? AND owner=? AND workspace=?").run(JSON.stringify([...job.artifacts, norm]), now, scope.origin ?? 'untrusted', id, scope.owner, scope.workspace)
    return this.require(scope, id)
  }

  attachTask(scope: WakeScope, id: string, taskId: string, role: JobTaskRole): Job {
    this.requireActive(scope, id, s => `Job is ${s}; it takes no more tasks`)
    if (!taskId.trim() || taskId.length > 200) throw new Error('Invalid task id')
    // An untrusted turn can see an owner's job in another thread. Never let it
    // attach a new trigger to that job while retaining the owner's origin.
    const assignment = role === 'verifier' ? "verifier_task_id=?, status='verifying'" : "task_id=?, status='running'"
    this.s.q(`UPDATE hub_superagent_jobs SET ${assignment}, reviewed_marker=NULL, updated_at=?,
      origin=CASE WHEN ?='owner' THEN origin ELSE 'untrusted' END WHERE id=?`).run(taskId, this.clock(), scope.origin ?? 'untrusted', id)
    return this.require(scope, id)
  }

  judge(scope: WakeScope, id: string, verdict: JobVerdict, summary: string, options?: JudgeJobOptions): Job {
    const job = this.requireActive(scope, id, s => `Job is already ${s}`)
    const now = this.clock(), text = requireBoundedBytes(summary, 2000, 'Verdict evidence')
    const incoming = (options?.artifacts ?? []).map(a => normalizeArtifact(a, now))
    if (job.artifacts.length + incoming.length > MAX_ARTIFACTS) throw new Error(`Job artifact budget exceeded (max ${MAX_ARTIFACTS} artifacts)`)
    const artifacts = incoming.length ? [...job.artifacts, ...incoming] : job.artifacts
    const evidence = [...job.evidence, { attempt: job.attempt, verdict, summary: text, at: now }].slice(-20)
    let status: JobStatus = job.status, attempt = job.attempt, strategy: JobStrategy = job.strategy
    if (verdict === 'done') status = 'done'
    else if (verdict === 'escalate') status = 'escalated'
    else {
      const next = JOB_STRATEGY_LADDER[JOB_STRATEGY_LADDER.indexOf(job.strategy) + 1]
      if (job.attempt >= job.maxAttempts || !next || next === 'ask_owner') { status = 'escalated'; strategy = 'ask_owner' }
      else { status = 'open'; attempt = job.attempt + 1; strategy = next }
    }
    this.s.q(`UPDATE hub_superagent_jobs SET status=?, attempt=?, strategy=?, evidence=?, artifacts=?,
      task_id=CASE WHEN ?='open' THEN NULL ELSE task_id END, verifier_task_id=CASE WHEN ?='open' THEN NULL ELSE verifier_task_id END,
      reviews=CASE WHEN ?='open' THEN 0 ELSE reviews END, updated_at=?, origin=CASE WHEN ?='owner' THEN origin ELSE 'untrusted' END WHERE id=?`)
      .run(status, attempt, strategy, JSON.stringify(evidence), JSON.stringify(artifacts), status, status, status, now, scope.origin ?? 'untrusted', id)
    return this.require(scope, id)
  }

  cancel(scope: NotebookScope, id: string): Job {
    const job = this.require(scope, id)
    if (!ACTIVE.has(job.status)) return job
    this.s.q("UPDATE hub_superagent_jobs SET status='cancelled', updated_at=? WHERE id=?").run(this.clock(), id)
    return this.require(scope, id)
  }

  /** What an event means for a task that works on a job, or undefined while there is nothing to review. A new turn allows a new review. */
  follow(event: { readonly workspace_id: string; readonly session_id?: string; readonly type: string; readonly payload: Readonly<Record<string, unknown>> }): JobTaskNews | undefined {
    const { workspace_id: ws, session_id: taskId, payload: p, type } = event
    if (!taskId || (type !== 'turn_begin' && type !== 'turn_end' && !(type === 'status_update' && 'goal_phase' in p))) return undefined
    const key = JSON.stringify([ws, taskId])
    if (this.s.q<unknown, [string, string, string]>("SELECT 1 FROM hub_superagent_jobs WHERE workspace=? AND (task_id=? OR verifier_task_id=?) AND status IN ('running','verifying') LIMIT 1").get(ws, taskId, taskId) === null) {
      this.progress.delete(key)
      return undefined
    }
    if (type === 'turn_begin') {
      this.progress.set(key, { running: true })
      const mark = `:${taskId}`
      this.s.q(`UPDATE hub_superagent_jobs SET reviewed_marker=NULL WHERE workspace=? AND (task_id=? OR verifier_task_id=?)
        AND status IN ('running','verifying') AND substr(reviewed_marker, -length(?))=?`).run(ws, taskId, taskId, mark, mark)
      return undefined
    }
    const state: JobTaskProgress = this.progress.get(key) ?? { running: false }
    this.progress.set(key, state)
    if (type === 'status_update') {
      if (typeof p.goal_phase === 'string') state.goal = p.goal_phase
      else delete state.goal
    } else {
      // Turned away, for example because another turn is already running in this task.
      if (p.cancelled === true && p.unstarted === true) return undefined
      state.running = false; state.ended = turnFailed(p) ? 'failed' : 'ended'
    }
    if (state.running) return undefined
    if (state.goal === 'blocked') return 'blocked'
    // A goal ends a turn after every round, and its phase can arrive before or after the turn's end.
    return state.goal === 'active' || state.goal === 'paused' ? undefined : state.ended
  }

  /** `handOver` gets a job whose reviews did not settle it. It is escalated, so this happens once. */
  observe(event: { workspace: string; taskId: string; kind: JobTaskNews }, enqueue?: (review: JobReview) => void, handOver?: (job: Job) => void): readonly JobReview[] {
    if (!event.taskId || !event.workspace) return []
    const rows = this.s.q<JobRow, [string, string, string]>("SELECT * FROM hub_superagent_jobs WHERE workspace=? AND (task_id=? OR verifier_task_id=?) AND status IN ('running','verifying')")
      .all(event.workspace, event.taskId, event.taskId)
    const what = event.kind === 'ended' ? 'finished its turn' : event.kind === 'failed' ? 'stopped with an error or a limit' : 'has a blocked goal'
    const reviews: JobReview[] = []
    for (const row of rows) {
      const role: JobTaskRole = row.verifier_task_id === event.taskId ? 'verifier' : 'worker', marker = `${row.attempt}:${role}:${event.taskId}`
      if (row.reviewed_marker === marker) continue
      if (row.reviews >= MAX_JOB_REVIEWS) {
        const now = this.clock(), summary = `Reviewed ${row.reviews} times in this attempt without a verdict.`
        const evidence = [...toJob(row).evidence, { attempt: row.attempt, verdict: 'escalate', summary, at: now }].slice(-20)
        this.s.tx(() => {
          this.s.q("UPDATE hub_superagent_jobs SET status='escalated', evidence=?, updated_at=? WHERE id=?").run(JSON.stringify(evidence), now, row.id)
          handOver?.(toJob({ ...row, status: 'escalated', evidence: JSON.stringify(evidence), updated_at: now }))
        })
        continue
      }
      const job = toJob({ ...row, reviewed_marker: marker })
      const review: JobReview = {
        job,
        reason: `job_review: job ${job.id} attempt ${job.attempt}/${job.maxAttempts}: its ${role} task ${JSON.stringify(event.taskId)} ${what}. Read the task result, check every acceptance criterion with job_list, then record job_judge (done, retry or escalate) with the evidence you checked.`,
      }
      if (this.s.tx(() => {
        const ok = this.s.q('UPDATE hub_superagent_jobs SET reviewed_marker=?, reviews=reviews+1 WHERE id=? AND (reviewed_marker IS NULL OR reviewed_marker<>?)').run(marker, row.id, marker).changes === 1
        if (ok) enqueue?.(review)
        return ok
      })) reviews.push(review)
    }
    return reviews
  }

  private assertValidDeps(owner: string, jobId: string, deps: readonly string[]): void {
    if (deps.length === 0) return
    for (const depId of deps) {
      if (depId === jobId) throw new Error('Circular job dependency detected')
      if (!this.s.q<{ id: string }, [string, string]>('SELECT id FROM hub_superagent_jobs WHERE id=? AND owner=?').get(depId, owner)) {
        throw new Error(`Dependency job ${JSON.stringify(depId)} not found for this owner`)
      }
    }
    const visited = new Set<string>(), queue = [...deps]
    while (queue.length > 0) {
      const cur = queue.shift()!
      if (cur === jobId) throw new Error('Circular job dependency detected')
      if (visited.has(cur)) continue
      visited.add(cur)
      const row = this.s.q<{ depends_on: string }, [string, string]>('SELECT depends_on FROM hub_superagent_jobs WHERE id=? AND owner=?').get(cur, owner)
      for (const next of parseStringArray(row?.depends_on)) {
        if (next === jobId) throw new Error('Circular job dependency detected')
        if (!visited.has(next)) queue.push(next)
      }
    }
  }

  private require(scope: NotebookScope, id: string): Job { const j = this.get(scope, id); if (!j) throw new Error('Job not found in this workspace'); return j }
  private requireActive(scope: NotebookScope, id: string, err: (status: JobStatus) => string): Job {
    const j = this.require(scope, id); if (!ACTIVE.has(j.status)) throw new Error(err(j.status)); return j
  }
  private checkOwner(owner: string): void { if (!owner.trim() || owner.length > 200 || CONTROL_CHAR_RE.test(owner)) throw new Error('Invalid job owner') }
}

export interface VerifierCheck { readonly criterion: string; readonly pass: boolean; readonly evidence: string }
export type VerifierReport =
  | { readonly verdict: 'pass' | 'fail'; readonly checks: readonly VerifierCheck[] }
  | { readonly verdict: 'unreadable'; readonly checks: readonly [] }

export function parseVerifierReport(text: string): VerifierReport {
  const unreadable: VerifierReport = { verdict: 'unreadable', checks: [] }
  const last = [...text.matchAll(/```json\s*\n([\s\S]*?)```/g)].at(-1)?.[1]
  if (!last || last.length > 64 * 1024) return unreadable
  let value: unknown
  try { value = JSON.parse(last) } catch { return unreadable }
  if (typeof value !== 'object' || value === null) return unreadable
  const r = value as Record<string, unknown>
  if ((r.verdict !== 'pass' && r.verdict !== 'fail') || !Array.isArray(r.checks) || r.checks.length === 0 || r.checks.length > 32) return unreadable
  const checks: VerifierCheck[] = []
  for (const item of r.checks) {
    if (typeof item !== 'object' || item === null) return unreadable
    const c = item as Record<string, unknown>
    if (typeof c.criterion !== 'string' || typeof c.pass !== 'boolean' || typeof c.evidence !== 'string') return unreadable
    checks.push({ criterion: c.criterion.slice(0, 1000), pass: c.pass, evidence: c.evidence.slice(0, 2000) })
  }
  return { verdict: r.verdict === 'pass' && checks.every(c => c.pass) ? 'pass' : 'fail', checks }
}

export const verifierPrompt = (job: Pick<Job, 'objective' | 'criteria'>): string => [
  'Verify, without changing anything, whether this objective was achieved.',
  `Objective: ${job.objective}`, 'Acceptance criteria:', ...job.criteria.map((c, i) => `${i + 1}. ${c}`),
  'Check each criterion against the workspace itself (files, git state, test output you can read). Quote concrete evidence.',
  'End your reply with exactly one ```json block: {"verdict":"pass"|"fail","checks":[{"criterion":"...","pass":true|false,"evidence":"..."}]}.',
].join('\n')

export const VERIFIER_PRESET = 'reviewer'

const FINE_REASONS: ReadonlySet<string> = new Set(['completed', 'objective_verified', 'aborted'])
/** How Claude Code, Codex and other ACP agents say that they stopped early. */
const ACP_EARLY_STOPS: ReadonlySet<unknown> = new Set(['refusal', 'max_tokens', 'max_turn_requests'])

/** The built-in runtime names a failure only in `stop_reason`; external agents use `failed` and `error`. */
export function turnFailed(payload: Readonly<Record<string, unknown>>): boolean {
  const reason = turnOutcomeReason(payload.stop_reason)
  return payload.error !== undefined || payload.failed === true || (payload.unstarted === true && payload.cancelled !== true)
    || (reason !== undefined && !FINE_REASONS.has(reason)) || ACP_EARLY_STOPS.has(payload.stop_reason)
}
