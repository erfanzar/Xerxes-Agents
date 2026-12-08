// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database } from 'bun:sqlite'
import { randomUUID } from 'node:crypto'

import type { NotebookScope } from './memory.js'

/**
 * The superagent's job ledger: one row per owner request it promised to see
 * through. A job sits above tasks. It records the objective, the acceptance
 * criteria, every attempt and the evidence each verdict cited, so "did it get
 * done?" has one durable owner instead of living in a model's memory.
 *
 * Jobs are data. A job never authorizes an action: starting, steering or
 * stopping a task still goes through the confirm-gated task tools. When an
 * attached task ends or blocks, `observe` returns a data-only review request
 * that the caller turns into a wake; the woken turn judges with `judge`.
 */

export type JobStatus = 'open' | 'running' | 'verifying' | 'done' | 'escalated' | 'cancelled'
export type JobVerdict = 'done' | 'retry' | 'escalate'
export type JobTaskRole = 'worker' | 'verifier'

export const JOB_RUNTIMES = ['xerxes', 'claude-code', 'codex', 'antigravity', 'swarm'] as const
export type JobRuntime = typeof JOB_RUNTIMES[number]

/** What the next attempt changes, in order. The last rung is always "ask the owner". */
export const JOB_STRATEGY_LADDER = ['as_planned', 'stronger_model', 'split_smaller', 'fresh_task', 'ask_owner'] as const
export type JobStrategy = typeof JOB_STRATEGY_LADDER[number]

export interface JobEvidence {
  readonly attempt: number
  readonly verdict: JobVerdict
  readonly summary: string
  readonly at: number
}

export interface JobArtifact {
  readonly label: string
  readonly summary: string
  readonly path?: string
  readonly at: number
}

export interface JobArtifactInput {
  readonly label: string
  readonly summary: string
  readonly path?: string
}

export interface CreateJobInput {
  readonly objective: string
  readonly criteria: readonly string[]
  readonly maxAttempts?: number
  readonly dependsOn?: readonly string[]
  readonly runtime?: JobRuntime
  readonly model?: string
}

export interface JudgeJobOptions {
  readonly artifacts?: readonly JobArtifactInput[]
}

export interface UpstreamJobArtifacts {
  readonly jobId: string
  readonly workspace: string
  readonly objective: string
  readonly artifacts: readonly JobArtifact[]
}

export interface Job extends NotebookScope {
  readonly id: string
  readonly objective: string
  readonly criteria: readonly string[]
  readonly status: JobStatus
  readonly attempt: number
  readonly maxAttempts: number
  readonly strategy: JobStrategy
  readonly taskId: string | null
  readonly verifierTaskId: string | null
  readonly evidence: readonly JobEvidence[]
  readonly dependsOn: readonly string[]
  readonly artifacts: readonly JobArtifact[]
  readonly runtime: JobRuntime | null
  readonly model: string | null
  readonly createdAt: number
  readonly updatedAt: number
}

interface JobRow {
  id: string; owner: string; thread: string; workspace: string; objective: string; criteria: string; status: string
  attempt: number; max_attempts: number; strategy: string; task_id: string | null; verifier_task_id: string | null
  evidence: string; reviewed_marker: string | null; created_at: number; updated_at: number
  depends_on?: string; artifacts?: string; runtime?: string | null; model?: string | null
}

/** A data-only request to judge a job, produced from a typed task event. */
export interface JobReview {
  readonly job: Job
  readonly reason: string
}

const ACTIVE: ReadonlySet<string> = new Set(['open', 'running', 'verifying'])
const STATUSES: ReadonlySet<string> = new Set(['open', 'running', 'verifying', 'done', 'escalated', 'cancelled'])
const RUNTIMES: ReadonlySet<string> = new Set(JOB_RUNTIMES)
const CONTROL_CHAR_PATTERN = /[\u0000-\u001f\u007f]/
const MAX_OPEN_JOBS = 50
const MAX_EVIDENCE = 20
const MAX_DEPENDS_ON = 8
const MAX_ARTIFACTS = 16

function parseList(text: string | undefined): unknown[] {
  if (text === undefined) return []
  try {
    const value: unknown = JSON.parse(text)
    return Array.isArray(value) ? value : []
  } catch { return [] }
}

function parseArtifacts(text: string | undefined): readonly JobArtifact[] {
  return parseList(text).flatMap(item => {
    if (typeof item !== 'object' || item === null) return []
    const a = item as Record<string, unknown>
    if (typeof a.label !== 'string' || typeof a.summary !== 'string' || typeof a.at !== 'number') return []
    const path = typeof a.path === 'string' && a.path.trim() !== '' ? a.path : undefined
    return [{
      label: a.label,
      summary: a.summary,
      ...(path === undefined ? {} : { path }),
      at: a.at,
    }]
  })
}

function toJob(row: JobRow): Job {
  const strategy = (JOB_STRATEGY_LADDER as readonly string[]).includes(row.strategy) ? row.strategy as JobStrategy : 'as_planned'
  const runtime = typeof row.runtime === 'string' && RUNTIMES.has(row.runtime) ? row.runtime as JobRuntime : null
  const model = typeof row.model === 'string' && row.model.trim() !== '' ? row.model : null
  return {
    id: row.id, owner: row.owner, thread: row.thread, workspace: row.workspace,
    objective: row.objective,
    criteria: parseList(row.criteria).filter((item): item is string => typeof item === 'string'),
    status: STATUSES.has(row.status) ? row.status as JobStatus : 'open',
    attempt: row.attempt, maxAttempts: row.max_attempts, strategy,
    taskId: row.task_id, verifierTaskId: row.verifier_task_id,
    evidence: parseList(row.evidence).flatMap(item => {
      if (typeof item !== 'object' || item === null) return []
      const e = item as Record<string, unknown>
      if (typeof e.attempt !== 'number' || typeof e.summary !== 'string' || typeof e.at !== 'number') return []
      if (e.verdict !== 'done' && e.verdict !== 'retry' && e.verdict !== 'escalate') return []
      return [{ attempt: e.attempt, verdict: e.verdict, summary: e.summary, at: e.at }]
    }),
    dependsOn: parseList(row.depends_on).filter((item): item is string => typeof item === 'string'),
    artifacts: parseArtifacts(row.artifacts),
    runtime,
    model,
    createdAt: row.created_at, updatedAt: row.updated_at,
  }
}

function bounded(text: string, max: number, what: string): string {
  const trimmed = text.trim()
  if (trimmed === '' || Buffer.byteLength(trimmed) > max) throw new Error(`${what} must contain 1..${max} bytes`)
  return trimmed
}

function normalizeArtifact(input: JobArtifactInput, at: number): JobArtifact {
  const label = bounded(input.label, 120, 'Artifact label')
  if (CONTROL_CHAR_PATTERN.test(label)) throw new Error('Artifact label contains invalid control characters')
  const summary = bounded(input.summary, 2000, 'Artifact summary')
  let path: string | undefined
  if (input.path !== undefined) {
    path = bounded(input.path, 500, 'Artifact path')
    if (CONTROL_CHAR_PATTERN.test(path)) throw new Error('Artifact path contains invalid control characters')
  }
  return {
    label,
    summary,
    ...(path === undefined ? {} : { path }),
    at,
  }
}

function validateRuntime(runtime: JobRuntime | undefined): JobRuntime | null {
  if (runtime === undefined) return null
  if (!RUNTIMES.has(runtime)) throw new Error('Invalid job runtime')
  return runtime
}

function validateModel(model: string | undefined): string | null {
  if (model === undefined) return null
  const trimmed = bounded(model, 120, 'Job model')
  if (CONTROL_CHAR_PATTERN.test(trimmed)) throw new Error('Job model contains invalid control characters')
  return trimmed
}

function normalizeDependsOn(dependsOn: readonly string[] | undefined): readonly string[] {
  if (dependsOn === undefined) return []
  if (dependsOn.length > MAX_DEPENDS_ON) throw new Error(`A job can depend on at most ${MAX_DEPENDS_ON} prerequisite jobs`)
  const seen = new Set<string>()
  const result: string[] = []
  for (const raw of dependsOn) {
    if (typeof raw !== 'string') throw new Error('Invalid dependency job id')
    const trimmed = raw.trim()
    if (trimmed === '' || trimmed.length > 200 || CONTROL_CHAR_PATTERN.test(trimmed)) {
      throw new Error('Invalid dependency job id')
    }
    if (!seen.has(trimmed)) {
      seen.add(trimmed)
      result.push(trimmed)
    }
  }
  return result
}

export class SupervisorJobs {
  constructor(private readonly db: Database, private readonly clock: () => number = Date.now) {
    db.exec(`CREATE TABLE IF NOT EXISTS hub_superagent_jobs (
      id TEXT PRIMARY KEY, owner TEXT NOT NULL, thread TEXT NOT NULL, workspace TEXT NOT NULL,
      objective TEXT NOT NULL, criteria TEXT NOT NULL, status TEXT NOT NULL,
      attempt INTEGER NOT NULL, max_attempts INTEGER NOT NULL, strategy TEXT NOT NULL,
      task_id TEXT, verifier_task_id TEXT, evidence TEXT NOT NULL, reviewed_marker TEXT,
      created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL,
      depends_on TEXT NOT NULL DEFAULT '[]', artifacts TEXT NOT NULL DEFAULT '[]',
      runtime TEXT, model TEXT);
      CREATE INDEX IF NOT EXISTS hub_superagent_jobs_owner ON hub_superagent_jobs(owner, updated_at);
      CREATE INDEX IF NOT EXISTS hub_superagent_jobs_task ON hub_superagent_jobs(workspace, task_id);
      CREATE INDEX IF NOT EXISTS hub_superagent_jobs_verifier ON hub_superagent_jobs(workspace, verifier_task_id);`)
    this.migrateColumns()
  }

  private migrateColumns(): void {
    const columns = new Set(
      this.db.query<{ name: string }, []>('PRAGMA table_info(hub_superagent_jobs)').all().map(column => column.name),
    )
    if (!columns.has('depends_on')) {
      this.db.exec("ALTER TABLE hub_superagent_jobs ADD COLUMN depends_on TEXT NOT NULL DEFAULT '[]'")
    }
    if (!columns.has('artifacts')) {
      this.db.exec("ALTER TABLE hub_superagent_jobs ADD COLUMN artifacts TEXT NOT NULL DEFAULT '[]'")
    }
    if (!columns.has('runtime')) {
      this.db.exec('ALTER TABLE hub_superagent_jobs ADD COLUMN runtime TEXT')
    }
    if (!columns.has('model')) {
      this.db.exec('ALTER TABLE hub_superagent_jobs ADD COLUMN model TEXT')
    }
  }

  create(scope: NotebookScope, input: CreateJobInput): Job {
    this.check(scope)
    const objective = bounded(input.objective, 4000, 'Job objective')
    if (input.criteria.length < 1 || input.criteria.length > 16) throw new Error('A job needs 1..16 acceptance criteria')
    const criteria = input.criteria.map(item => bounded(item, 1000, 'Each criterion'))
    const maxAttempts = input.maxAttempts ?? 3
    if (!Number.isInteger(maxAttempts) || maxAttempts < 1 || maxAttempts > 5) throw new Error('max_attempts must be 1..5')
    const dependsOn = normalizeDependsOn(input.dependsOn)
    const runtime = validateRuntime(input.runtime)
    const model = validateModel(input.model)
    const now = this.clock()
    const id = `job-${randomUUID()}`
    this.db.transaction(() => {
      const open = this.db.query<{ n: number }, [string]>(
        "SELECT COUNT(*) AS n FROM hub_superagent_jobs WHERE owner=? AND status IN ('open','running','verifying')").get(scope.owner)?.n ?? 0
      if (open >= MAX_OPEN_JOBS) throw new Error('Open job budget exceeded; finish or cancel a job first')
      this.assertValidDependencies(scope.owner, id, dependsOn)
      this.db.query(`INSERT INTO hub_superagent_jobs
        (id, owner, thread, workspace, objective, criteria, status, attempt, max_attempts, strategy,
         task_id, verifier_task_id, evidence, reviewed_marker, created_at, updated_at,
         depends_on, artifacts, runtime, model)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)`).run(
        id, scope.owner, scope.thread, scope.workspace, objective, JSON.stringify(criteria), 'open',
        1, maxAttempts, 'as_planned', null, null, '[]', null, now, now,
        JSON.stringify(dependsOn), '[]', runtime, model)
    }).immediate()
    return this.require(scope, id)
  }

  get(scope: NotebookScope, id: string): Job | undefined {
    this.check(scope)
    const row = this.db.query<JobRow, [string, string, string]>('SELECT * FROM hub_superagent_jobs WHERE id=? AND owner=? AND workspace=?')
      .get(id, scope.owner, scope.workspace)
    return row === null ? undefined : toJob(row)
  }

  /** Cross-workspace read of a single job owned by `owner` (for DAG inspection and handoffs). */
  getForOwner(owner: string, id: string): Job | undefined {
    this.checkOwner(owner)
    if (id.trim() === '' || id.length > 200) return undefined
    const row = this.db.query<JobRow, [string, string]>('SELECT * FROM hub_superagent_jobs WHERE id=? AND owner=?')
      .get(id, owner)
    return row === null ? undefined : toJob(row)
  }

  list(scope: NotebookScope, includeClosed = true): readonly Job[] {
    this.check(scope)
    return this.db.query<JobRow, [string, string]>('SELECT * FROM hub_superagent_jobs WHERE owner=? AND workspace=? ORDER BY updated_at DESC LIMIT 100')
      .all(scope.owner, scope.workspace).map(toJob).filter(job => includeClosed || ACTIVE.has(job.status))
  }

  /** Every job of one owner across workspaces, newest first (the owner's Jobs view). */
  listForOwner(owner: string, limit = 100): readonly Job[] {
    this.checkOwner(owner)
    return this.db.query<JobRow, [string, number]>('SELECT * FROM hub_superagent_jobs WHERE owner=? ORDER BY updated_at DESC LIMIT ?')
      .all(owner, Math.max(1, Math.min(200, limit))).map(toJob)
  }

  /** Update DAG prerequisites for an active job, validating ownership and rejecting cycles. */
  setDependencies(scope: NotebookScope, id: string, dependsOn: readonly string[]): Job {
    const job = this.require(scope, id)
    if (!ACTIVE.has(job.status)) throw new Error(`Job is ${job.status}; cannot update dependencies`)
    const normalized = normalizeDependsOn(dependsOn)
    this.db.transaction(() => {
      this.assertValidDependencies(scope.owner, id, normalized)
      this.db.query('UPDATE hub_superagent_jobs SET depends_on=?, updated_at=? WHERE id=? AND owner=? AND workspace=?')
        .run(JSON.stringify(normalized), this.clock(), id, scope.owner, scope.workspace)
    }).immediate()
    return this.require(scope, id)
  }

  /** Returns prerequisite job IDs belonging to `owner` that have not yet reached `done`. */
  blockedBy(owner: string, job: Pick<Job, 'dependsOn'>): readonly string[] {
    this.checkOwner(owner)
    if (job.dependsOn.length === 0) return []
    const blocked: string[] = []
    for (const depId of job.dependsOn) {
      const dep = this.db.query<{ status: string }, [string, string]>(
        'SELECT status FROM hub_superagent_jobs WHERE id=? AND owner=?',
      ).get(depId, owner)
      if (dep === null || dep.status !== 'done') blocked.push(depId)
    }
    return blocked
  }

  /** True when every prerequisite job in `job.dependsOn` is `done` for `owner`. */
  dependenciesMet(owner: string, job: Pick<Job, 'dependsOn'>): boolean {
    return this.blockedBy(owner, job).length === 0
  }

  /**
   * Finds all open jobs of `owner` across any workspace that depend on `completedJobId`
   * and now have all prerequisites met (so the Hub can wake downstream jobs with handoffs).
   */
  findUnblockedDependents(owner: string, completedJobId: string): readonly Job[] {
    this.checkOwner(owner)
    if (completedJobId.trim() === '' || completedJobId.length > 200) return []
    const completed = this.db.query<{ status: string }, [string, string]>(
      'SELECT status FROM hub_superagent_jobs WHERE id=? AND owner=?',
    ).get(completedJobId, owner)
    if (completed === null || completed.status !== 'done') return []

    const candidates = this.db.query<JobRow, [string]>(
      "SELECT * FROM hub_superagent_jobs WHERE owner=? AND status='open' ORDER BY created_at ASC, id ASC",
    ).all(owner).map(toJob)

    return candidates.filter(candidate =>
      candidate.dependsOn.includes(completedJobId) && this.dependenciesMet(owner, candidate),
    )
  }

  /** Collects structured handoff artifacts from all upstream prerequisite jobs for `owner`. */
  upstreamArtifacts(owner: string, job: Pick<Job, 'dependsOn'>): readonly UpstreamJobArtifacts[] {
    this.checkOwner(owner)
    const result: UpstreamJobArtifacts[] = []
    for (const depId of job.dependsOn) {
      const upstream = this.getForOwner(owner, depId)
      if (upstream !== undefined && upstream.artifacts.length > 0) {
        result.push({
          jobId: upstream.id,
          workspace: upstream.workspace,
          objective: upstream.objective,
          artifacts: upstream.artifacts,
        })
      }
    }
    return result
  }

  /** Attach one structured handoff artifact to an active job (bounded to 16 total artifacts). */
  attachArtifact(scope: NotebookScope, id: string, artifact: JobArtifactInput): Job {
    const job = this.require(scope, id)
    if (!ACTIVE.has(job.status)) throw new Error(`Job is ${job.status}; cannot attach artifacts`)
    const now = this.clock()
    const normalized = normalizeArtifact(artifact, now)
    if (job.artifacts.length >= MAX_ARTIFACTS) {
      throw new Error(`Job artifact budget exceeded (max ${MAX_ARTIFACTS} artifacts)`)
    }
    const nextArtifacts = [...job.artifacts, normalized]
    this.db.query('UPDATE hub_superagent_jobs SET artifacts=?, updated_at=? WHERE id=? AND owner=? AND workspace=?')
      .run(JSON.stringify(nextArtifacts), now, id, scope.owner, scope.workspace)
    return this.require(scope, id)
  }

  /** Link the task working on (or verifying) the current attempt. Clears the review marker for it. */
  attachTask(scope: NotebookScope, id: string, taskId: string, role: JobTaskRole): Job {
    const job = this.require(scope, id)
    if (!ACTIVE.has(job.status)) throw new Error(`Job is ${job.status}; it takes no more tasks`)
    if (taskId.trim() === '' || taskId.length > 200) throw new Error('Invalid task id')
    const column = role === 'verifier' ? 'verifier_task_id' : 'task_id'
    const status: JobStatus = role === 'verifier' ? 'verifying' : 'running'
    this.db.query(`UPDATE hub_superagent_jobs SET ${column}=?, status=?, reviewed_marker=NULL, updated_at=? WHERE id=?`)
      .run(taskId, status, this.clock(), id)
    return this.require(scope, id)
  }

  /**
   * Record a verdict on the current attempt. `done` closes the job; `retry`
   * moves to the next strategy rung and attempt, or escalates once attempts or
   * the ladder run out; `escalate` hands the job to the owner. Bounded: a job
   * never runs more than its `maxAttempts`.
   */
  judge(scope: NotebookScope, id: string, verdict: JobVerdict, summary: string, options?: JudgeJobOptions): Job {
    const job = this.require(scope, id)
    if (!ACTIVE.has(job.status)) throw new Error(`Job is already ${job.status}`)
    const now = this.clock()
    const text = bounded(summary, 2000, 'Verdict evidence')
    const incomingArtifacts = (options?.artifacts ?? []).map(artifact => normalizeArtifact(artifact, now))
    if (job.artifacts.length + incomingArtifacts.length > MAX_ARTIFACTS) {
      throw new Error(`Job artifact budget exceeded (max ${MAX_ARTIFACTS} artifacts)`)
    }
    const artifacts = incomingArtifacts.length === 0 ? job.artifacts : [...job.artifacts, ...incomingArtifacts]
    const evidence = [...job.evidence, { attempt: job.attempt, verdict, summary: text, at: now }].slice(-MAX_EVIDENCE)
    let status: JobStatus = job.status
    let attempt = job.attempt
    let strategy: JobStrategy = job.strategy
    if (verdict === 'done') status = 'done'
    else if (verdict === 'escalate') status = 'escalated'
    else {
      const next = JOB_STRATEGY_LADDER[JOB_STRATEGY_LADDER.indexOf(job.strategy) + 1]
      if (job.attempt >= job.maxAttempts || next === undefined || next === 'ask_owner') {
        status = 'escalated'
        strategy = 'ask_owner'
      } else {
        status = 'open'
        attempt = job.attempt + 1
        strategy = next
      }
    }
    this.db.query(`UPDATE hub_superagent_jobs SET status=?, attempt=?, strategy=?, evidence=?, artifacts=?,
      task_id=CASE WHEN ?='open' THEN NULL ELSE task_id END, verifier_task_id=CASE WHEN ?='open' THEN NULL ELSE verifier_task_id END,
      updated_at=? WHERE id=?`).run(status, attempt, strategy, JSON.stringify(evidence), JSON.stringify(artifacts), status, status, now, id)
    return this.require(scope, id)
  }

  cancel(scope: NotebookScope, id: string): Job {
    const job = this.require(scope, id)
    if (!ACTIVE.has(job.status)) return job
    this.db.query("UPDATE hub_superagent_jobs SET status='cancelled', updated_at=? WHERE id=?").run(this.clock(), id)
    return this.require(scope, id)
  }

  /**
   * A typed task fact: the task ended its turn, failed, or its goal blocked.
   * Returns review requests for active jobs bound to that task, at most once
   * per (job, attempt, role): a burst of events or a resync never re-asks.
   * `enqueue` runs inside the claim's transaction: if it throws, the claim is
   * rolled back so the review is not lost, and the error propagates.
   */
  observe(event: { workspace: string; taskId: string; kind: 'ended' | 'failed' | 'blocked' }, enqueue?: (review: JobReview) => void): readonly JobReview[] {
    if (event.taskId === '' || event.workspace === '') return []
    const rows = this.db.query<JobRow, [string, string, string]>(
      "SELECT * FROM hub_superagent_jobs WHERE workspace=? AND (task_id=? OR verifier_task_id=?) AND status IN ('running','verifying')")
      .all(event.workspace, event.taskId, event.taskId)
    const reviews: JobReview[] = []
    for (const row of rows) {
      const role: JobTaskRole = row.verifier_task_id === event.taskId ? 'verifier' : 'worker'
      const marker = `${row.attempt}:${role}:${event.taskId}`
      if (row.reviewed_marker === marker) continue
      const job = toJob({ ...row, reviewed_marker: marker })
      const what = event.kind === 'ended' ? 'finished its turn' : event.kind === 'failed' ? 'stopped with an error' : 'has a blocked goal'
      const review: JobReview = {
        job,
        reason: `job_review: job ${job.id} attempt ${job.attempt}/${job.maxAttempts}: its ${role} task ${JSON.stringify(event.taskId)} ${what}. `
          + 'Read the task result, check every acceptance criterion with job_list, then record job_judge (done, retry or escalate) with the evidence you checked.',
      }
      const claimed = this.db.transaction(() => {
        const changed = this.db.query("UPDATE hub_superagent_jobs SET reviewed_marker=? WHERE id=? AND (reviewed_marker IS NULL OR reviewed_marker<>?)")
          .run(marker, row.id, marker).changes === 1
        if (changed) enqueue?.(review)
        return changed
      }).immediate()
      if (claimed) reviews.push(review)
    }
    return reviews
  }

  private assertValidDependencies(owner: string, jobId: string, dependsOn: readonly string[]): void {
    if (dependsOn.length === 0) return
    for (const depId of dependsOn) {
      if (depId === jobId) throw new Error('Circular job dependency detected')
      const exists = this.db.query<{ id: string }, [string, string]>(
        'SELECT id FROM hub_superagent_jobs WHERE id=? AND owner=?',
      ).get(depId, owner)
      if (exists === null) {
        throw new Error(`Dependency job ${JSON.stringify(depId)} not found for this owner`)
      }
    }
    // Walk transitive prerequisites to reject any cycle reaching `jobId`.
    const visited = new Set<string>()
    const queue: string[] = [...dependsOn]
    while (queue.length > 0) {
      const current = queue.shift()
      if (current === undefined) break
      if (current === jobId) throw new Error('Circular job dependency detected')
      if (visited.has(current)) continue
      visited.add(current)
      const row = this.db.query<{ depends_on: string }, [string, string]>(
        'SELECT depends_on FROM hub_superagent_jobs WHERE id=? AND owner=?',
      ).get(current, owner)
      if (row === null) continue
      const nextDeps = parseList(row.depends_on).filter((item): item is string => typeof item === 'string')
      for (const next of nextDeps) {
        if (next === jobId) throw new Error('Circular job dependency detected')
        if (!visited.has(next)) queue.push(next)
      }
    }
  }

  private require(scope: NotebookScope, id: string): Job {
    const job = this.get(scope, id)
    if (job === undefined) throw new Error('Job not found in this workspace')
    return job
  }

  private checkOwner(owner: string): void {
    if (owner.trim() === '' || owner.length > 200 || CONTROL_CHAR_PATTERN.test(owner)) throw new Error('Invalid job owner')
  }

  private check(scope: NotebookScope): void {
    if ([scope.owner, scope.thread, scope.workspace].some(value => value.trim() === '' || value.length > 200 || CONTROL_CHAR_PATTERN.test(value))) throw new Error('Invalid job scope')
  }
}

/**
 * The verifier preset ends its reply with one fenced `json` block:
 * `{"verdict":"pass"|"fail","checks":[{"criterion","pass","evidence"}]}`.
 * Anything else is `unreadable`, never a pass.
 */
export interface VerifierCheck { readonly criterion: string; readonly pass: boolean; readonly evidence: string }
export type VerifierReport =
  | { readonly verdict: 'pass' | 'fail'; readonly checks: readonly VerifierCheck[] }
  | { readonly verdict: 'unreadable'; readonly checks: readonly [] }

export function parseVerifierReport(text: string): VerifierReport {
  const unreadable: VerifierReport = { verdict: 'unreadable', checks: [] }
  const blocks = [...text.matchAll(/```json\s*\n([\s\S]*?)```/g)]
  const last = blocks.at(-1)?.[1]
  if (last === undefined || last.length > 64 * 1024) return unreadable
  let value: unknown
  try { value = JSON.parse(last) } catch { return unreadable }
  if (typeof value !== 'object' || value === null) return unreadable
  const report = value as Record<string, unknown>
  if (report.verdict !== 'pass' && report.verdict !== 'fail') return unreadable
  if (!Array.isArray(report.checks) || report.checks.length === 0 || report.checks.length > 32) return unreadable
  const checks: VerifierCheck[] = []
  for (const item of report.checks) {
    if (typeof item !== 'object' || item === null) return unreadable
    const c = item as Record<string, unknown>
    if (typeof c.criterion !== 'string' || typeof c.pass !== 'boolean' || typeof c.evidence !== 'string') return unreadable
    checks.push({ criterion: c.criterion.slice(0, 1000), pass: c.pass, evidence: c.evidence.slice(0, 2000) })
  }
  // A "pass" with any failing check is a contradiction: treat it as a fail.
  const verdict = report.verdict === 'pass' && checks.every(check => check.pass) ? 'pass' : 'fail'
  return { verdict, checks }
}

/** The task text that asks the read-only verifier preset to check a job. */
export function verifierPrompt(job: Pick<Job, 'objective' | 'criteria'>): string {
  return [
    'Verify, without changing anything, whether this objective was achieved.',
    `Objective: ${job.objective}`,
    'Acceptance criteria:',
    ...job.criteria.map((criterion, index) => `${index + 1}. ${criterion}`),
    'Check each criterion against the workspace itself (files, git state, test output you can read). Quote concrete evidence.',
    'End your reply with exactly one ```json block: {"verdict":"pass"|"fail","checks":[{"criterion":"...","pass":true|false,"evidence":"..."}]}.',
  ].join('\n')
}

/** The verifier runs as the bundled read-only `reviewer` preset: no shell, no writes, no delegation. */
export const VERIFIER_PRESET = 'reviewer'

/** Turns one typed journal event into a job fact; prose is never interpreted. */
export function jobTaskFact(event: { readonly workspace_id: string; readonly session_id?: string; readonly type: string; readonly payload: Readonly<Record<string, unknown>> }):
  { workspace: string; taskId: string; kind: 'ended' | 'failed' | 'blocked' } | undefined {
  const taskId = event.session_id
  if (taskId === undefined || taskId === '') return undefined
  if (event.type === 'turn_end') {
    const failed = event.payload.error !== undefined || event.payload.failed === true
    return { workspace: event.workspace_id, taskId, kind: failed ? 'failed' : 'ended' }
  }
  if (event.type === 'status_update' && event.payload.goal_phase === 'blocked') return { workspace: event.workspace_id, taskId, kind: 'blocked' }
  return undefined
}
