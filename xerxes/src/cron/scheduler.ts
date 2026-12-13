// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { errorMessage, positiveInteger } from '../core/parse.js'
import { ActivityChanges } from '../runtime/activityChanges.js'
import { DeliveryError } from './delivery.js'
import { CronJob, JobStore, nextFireAt } from './jobs.js'
import { scheduleTokenState } from './tokenUsage.js'

export interface JobClock { pause(): void; resume(): void }
export type JobRunner = (job: CronJob, signal: AbortSignal, clock: JobClock) => string | Promise<string>
export type JobCompletion = (job: CronJob, output: string) => void | Promise<void>
export class CronRunInterrupted extends Error {
  constructor(readonly interruption: 'operator' | 'shutdown', message: string) { super(message); this.name = 'CronRunInterrupted' }
}
export interface CronSchedulerOptions {
  readonly holdsLease?: () => boolean; readonly onComplete?: JobCompletion; readonly pollInterval?: number
  readonly maxConcurrentJobs?: number; readonly maxConcurrentJobsPerProject?: number; readonly jobTimeout?: number
  readonly maxOneShotRetries?: number; readonly oneShotRetryBaseMs?: number
}

/** Polling Bun scheduler with deterministic `tick` support for tests and daemon control. */
export class CronScheduler {
  readonly activityChanges = new ActivityChanges()
  private readonly holdsLease: (() => boolean) | undefined
  private readonly onComplete: JobCompletion | undefined
  private readonly pollInterval: number; private readonly jobTimeout: number
  private readonly maxOneShotRetries: number; private readonly oneShotRetryBaseMs: number
  private readonly maxConcurrentJobs: number; private readonly maxConcurrentJobsPerProject: number
  private interval: ReturnType<typeof setInterval> | undefined; private ticking = false
  private readonly activeProjects = new Map<string, string>()
  private readonly settling = new Set<Promise<unknown>>()
  private readonly active = new Map<string, AbortController>()

  constructor(private readonly store: JobStore, private readonly runJob: JobRunner, options: CronSchedulerOptions = {}) {
    this.holdsLease = options.holdsLease; this.onComplete = options.onComplete
    this.pollInterval = options.pollInterval ?? 30_000; this.jobTimeout = options.jobTimeout ?? 5 * 60_000
    this.maxOneShotRetries = options.maxOneShotRetries ?? 3; this.oneShotRetryBaseMs = options.oneShotRetryBaseMs ?? 60_000
    this.maxConcurrentJobs = positiveInteger(options.maxConcurrentJobs ?? 4, 'maxConcurrentJobs')
    this.maxConcurrentJobsPerProject = positiveInteger(options.maxConcurrentJobsPerProject ?? 4, 'maxConcurrentJobsPerProject')
  }
  start(): void {
    if (this.interval) return
    const run = () => { void this.tick().catch(e => console.error('CronScheduler tick failed', e)) }
    run(); this.interval = setInterval(run, this.pollInterval)
  }
  stop(): void {
    if (this.interval) clearInterval(this.interval)
    this.interval = undefined
    for (const c of this.active.values()) c.abort(new CronRunInterrupted('shutdown', 'scheduler stopped'))
  }
  get activeCount(): number { return this.active.size }
  state(jobId: string): 'idle' | 'running' | 'cancelling' { const c = this.active.get(jobId); return c ? (c.signal.aborted ? 'cancelling' : 'running') : 'idle' }
  cancel(jobId: string): boolean {
    const c = this.active.get(jobId)
    if (!c) return false
    c.abort(new CronRunInterrupted('operator', `job ${jobId} cancelled by operator`))
    return true
  }
  async waitForIdle(): Promise<void> { while (this.settling.size) await Promise.allSettled([...this.settling]) }
  async runNow<T>(job: CronJob, runner: (signal: AbortSignal, clock: JobClock) => Promise<T>): Promise<T> {
    if (!this.owns()) throw new Error('Cron scheduling belongs to another daemon; run this job on its owner')
    if (this.active.has(job.id)) throw new Error(`job ${job.id} is already running or cancelling`)
    if (!this.hasCapacity(job)) throw new Error('Cron concurrency limit reached; retry when a running job finishes')
    return this.runOwned(job, runner)
  }
  async tick(now = new Date()): Promise<string[]> {
    if (this.ticking || !this.owns()) return []
    const pending: Promise<string | undefined>[] = []
    this.ticking = true
    try {
      const current = new Date(now); current.setUTCMilliseconds(0)
      for (const job of this.store.listJobs()) {
        if (!this.active.has(job.id) && !job.paused && this.withinExpiry(job, now) && this.withinRunLimit(job) && this.withinTokenBudget(job) && this.isDue(job, current) && this.hasCapacity(job)) {
          pending.push(this.runDue(job, current))
        }
      }
    } finally { this.ticking = false }
    return (await Promise.all(pending)).filter((id): id is string => id !== undefined)
  }
  private patchMeta(jobId: string, patch: Record<string, unknown>, extra: Record<string, unknown> = {}): CronJob | undefined {
    const cur = this.store.get(jobId)
    return cur ? this.store.update(jobId, { ...extra, metadata: { ...cur.metadata, ...patch } }) : undefined
  }
  private pauseWith(job: CronJob, patch: Record<string, unknown>): false {
    this.store.update(job.id, { paused: true, metadata: { ...job.metadata, ...patch } }); return false
  }
  private withinExpiry(job: CronJob, now: Date): boolean {
    if (job.expiresAt === undefined) return true
    const ms = Date.parse(job.expiresAt)
    return (Number.isFinite(ms) && now.getTime() < ms) || this.pauseWith(job, { schedule_expired_at: job.expiresAt })
  }
  private withinRunLimit(job: CronJob): boolean {
    return job.maxRuns === undefined || job.runsStarted < job.maxRuns || this.pauseWith(job, { execution_limit_reached: true })
  }
  private withinTokenBudget(job: CronJob): boolean {
    if (job.maxTotalTokens === undefined) return true
    let reason: string | undefined
    try {
      const t = scheduleTokenState(job.metadata.total_token_usage, job.runsStarted)
      if (!t.complete) reason = 'Historical token usage is incomplete; remove the total budget or create a new follow-up'
      else if (t.used >= job.maxTotalTokens) reason = 'Total token admission budget exhausted; increase or remove it before resuming'
    } catch { reason = 'Cumulative token usage is invalid; repair the schedule accounting before resuming' }
    return !reason || this.pauseWith(job, { token_budget_blocker: reason })
  }
  private hasCapacity(job: CronJob): boolean {
    const p = job.projectRoot ?? ''
    return this.active.size < this.maxConcurrentJobs && [...this.activeProjects.values()].filter(v => v === p).length < this.maxConcurrentJobsPerProject
  }
  private owns(): boolean {
    if (!this.holdsLease) return true
    try { return this.holdsLease() } catch (e) { console.warn('CronScheduler lease check failed; skipping tick', e); return false }
  }
  private async runDue(job: CronJob, now: Date): Promise<string | undefined> {
    let phase: 'admission' | 'execution' | 'completion' = 'admission', runSignal: AbortSignal | undefined
    return this.runOwned(job, async (signal, clock) => {
      runSignal = signal
      const receipt = { state: 'running', occurrence: job.nextRunAt, started_at: now.toISOString() }
      if (!this.store.update(job.id, { metadata: { ...(this.store.get(job.id)?.metadata ?? job.metadata), execution_receipt: receipt } })) throw new Error('Schedule removed before execution')
      phase = 'execution'
      const output = await this.runJob(job, signal, clock)
      phase = 'completion'
      signal.throwIfAborted()
      if (!this.patchMeta(job.id, { execution_receipt: { ...receipt, state: 'completed' } })) throw new Error('Schedule removed during execution')
      if (this.onComplete) {
        try {
          await this.onComplete(job, output)
          if (this.store.get(job.id)?.metadata.delivery_state === 'failed') this.patchMeta(job.id, { delivery_state: 'delivered', delivery_error: null })
        } catch (error) {
          console.error(`CronScheduler onComplete failed for job ${job.id}`, error)
          this.patchMeta(job.id, { delivery_state: 'failed', delivery_error: errorMessage(error), delivery_failed_at: now.toISOString(), ...(error instanceof DeliveryError ? { delivery_archive: error.archivePath, delivery_id: error.deliveryId ?? null } : {}) }, { ...(job.oneshot ? { paused: true } : {}), lastRunAt: now.toISOString() })
          if (!job.oneshot) this.scheduleNext(job, now)
          return job.id
        }
      }
      signal.throwIfAborted()
      this.handleSuccess(job, now)
      return job.id
    }, now).catch(error => {
      console.error(`CronScheduler job ${job.id} failed`, error)
      const interruption = runSignal?.aborted && runSignal.reason instanceof CronRunInterrupted ? runSignal.reason : undefined
      if (phase === 'execution' && interruption) this.handleInterrupted(job, now, interruption)
      else if (phase === 'execution') this.handleFailure(job, now, error)
      else if (phase === 'completion') { try { this.requireReview(job.id, error) } catch (f) { console.error(`CronScheduler cannot persist recovery state for ${job.id}`, f) } }
      return undefined
    })
  }
  private requireReview(jobId: string, error: unknown): void {
    this.patchMeta(jobId, { execution_recovery_required: true, last_error: `Execution requires review before resume; work may already have completed. ${errorMessage(error)}` }, { paused: true })
  }
  private async runOwned<T>(job: CronJob, runner: (signal: AbortSignal, clock: JobClock) => Promise<T>, now = new Date()): Promise<T> {
    const cur = this.store.get(job.id)
    if (cur) {
      if (cur.metadata.followup_completion != null) throw new Error('Follow-up condition was reported met; explicitly resume before running again')
      if (!this.withinTokenBudget(cur)) throw new Error('Total token budget prevents execution; inspect the schedule for details')
      if (!this.withinExpiry(cur, now)) throw new Error('Schedule expired; edit or remove the expiry before running again')
      if (!this.withinRunLimit(cur)) throw new Error('Schedule execution limit reached; edit the limit before running again')
      if (!Number.isSafeInteger(cur.runsStarted + 1)) throw new Error('Schedule execution counter exhausted')
      if (!this.store.update(job.id, { runsStarted: cur.runsStarted + 1 })) throw new Error('Schedule removed before admission')
    } else if (job.maxRuns !== undefined || job.expiresAt !== undefined) throw new Error('Bounded schedules must be persisted before running')
    const controller = new AbortController()
    this.active.set(job.id, controller)
    controller.signal.addEventListener('abort', () => this.activityChanges.notify(), { once: true })
    this.activityChanges.notify()
    this.activeProjects.set(job.id, job.projectRoot ?? '')
    const deadline = this.deadline(job.id, controller, job.timeoutMs ?? this.jobTimeout)
    const result = Promise.resolve().then(() => { controller.signal.throwIfAborted(); return runner(controller.signal, deadline.clock) }).finally(() => {
      if (this.active.get(job.id) === controller) { this.active.delete(job.id); this.activityChanges.notify(); this.activeProjects.delete(job.id) }
      this.settling.delete(result)
    })
    this.settling.add(result)
    try { return await Promise.race([result, deadline.expired]) } finally { deadline.settle() }
  }
  private deadline(jobId: string, controller: AbortController, timeout: number): { readonly clock: JobClock; readonly expired: Promise<never>; readonly settle: () => void } {
    const enabled = Number.isFinite(timeout) && timeout > 0
    let remainingMs = timeout, startedAt: number | undefined, timer: ReturnType<typeof setTimeout> | undefined, settled = false
    let expire!: (error: Error) => void
    const expired = new Promise<never>((_r, reject) => { expire = reject })
    const disarm = () => { if (timer) clearTimeout(timer); timer = undefined; if (startedAt !== undefined) { remainingMs = Math.max(0, remainingMs - (performance.now() - startedAt)); startedAt = undefined } }
    const arm = () => {
      if (!enabled || settled || controller.signal.aborted || startedAt !== undefined) return
      startedAt = performance.now()
      // Keep referenced so Windows event loop never sleeps past a hung job timeout.
      timer = setTimeout(() => { timer = undefined; startedAt = undefined; remainingMs = 0; const e = new Error(`job ${jobId} timed out after ${timeout}ms`); controller.abort(e); expire(e) }, Math.max(0, Math.ceil(remainingMs)))
    }
    arm()
    return { clock: { pause: disarm, resume: arm }, expired, settle: () => { settled = true; disarm() } }
  }
  private stripReceipt(job: CronJob): Record<string, unknown> { const { execution_receipt: _r, ...rest } = this.store.get(job.id)?.metadata ?? job.metadata; return rest }
  private handleSuccess(job: CronJob, now: Date): void {
    if (this.store.get(job.id)?.metadata.followup_completion != null) { this.store.update(job.id, { paused: true, nextRunAt: null, lastRunAt: now.toISOString() }); return }
    if (job.oneshot) this.store.remove(job.id)
    else this.scheduleNext(job, now)
  }
  private handleFailure(job: CronJob, now: Date, error: unknown): void {
    const curMeta = this.stripReceipt(job), metadata: Record<string, unknown> = { ...curMeta, last_error: errorMessage(error), last_error_at: now.toISOString() }
    if (metadata.followup_completion != null) { this.store.update(job.id, { paused: true, nextRunAt: null, metadata }); return }
    if (!job.oneshot) { this.scheduleNext(job, now, false, metadata); return }
    const v = curMeta.retry_count, attempts = (typeof v === 'number' && Number.isFinite(v) && v > 0 ? Math.floor(v) : 0) + 1
    if (attempts > (job.maxRetries ?? this.maxOneShotRetries)) this.store.update(job.id, { paused: true, metadata: { ...metadata, retry_count: attempts } })
    else this.store.update(job.id, { nextRunAt: new Date(now.getTime() + this.oneShotRetryBaseMs * 2 ** (attempts - 1)).toISOString(), metadata: { ...metadata, retry_count: attempts } })
  }
  private handleInterrupted(job: CronJob, now: Date, interruption: CronRunInterrupted): void {
    if (interruption.interruption === 'shutdown') { if (job.oneshot) this.requireReview(job.id, interruption); else this.handleFailure(job, now, interruption); return }
    const metadata: Record<string, unknown> = { ...this.stripReceipt(job), last_cancelled_at: now.toISOString() }
    if (metadata.followup_completion != null) this.store.update(job.id, { paused: true, nextRunAt: null, metadata })
    else if (job.oneshot) this.store.update(job.id, { paused: true, metadata })
    else this.scheduleNext(job, now, false, metadata)
  }
  private isDue(job: CronJob, now: Date): boolean {
    if (job.metadata.execution_receipt != null) { this.requireReview(job.id, 'An unfinished execution receipt was recovered.'); return false }
    if ((!job.oneshot && !job.schedule && job.intervalSeconds === undefined) || !job.nextRunAt) { this.scheduleNext(job, now, true); return false }
    const next = new Date(job.nextRunAt)
    if (job.missedRunPolicy === 'skip' && now.getTime() - next.getTime() > job.misfireGraceSeconds * 1000) {
      const metadata = { ...job.metadata, last_missed_run: { occurrence: next.toISOString(), observed_at: now.toISOString(), policy: 'skip' } }
      if (job.oneshot) this.store.update(job.id, { paused: true, metadata })
      else this.scheduleNext(job, now, true, metadata)
      return false
    }
    return !Number.isNaN(next.valueOf()) && next <= now
  }
  private scheduleNext(job: CronJob, now: Date, justSeen = false, metadata?: Record<string, unknown>): void {
    if (job.oneshot) { if (justSeen) this.store.update(job.id, { nextRunAt: now.toISOString() }); else this.store.remove(job.id); return }
    if (!job.schedule && job.intervalSeconds === undefined) { this.store.update(job.id, { nextRunAt: null, paused: true, ...(metadata ? { metadata } : {}) }); return }
    try {
      const { execution_receipt: _r, execution_recovery_required: _rec, ...remaining } = metadata ?? this.store.get(job.id)?.metadata ?? job.metadata
      const next = job.intervalSeconds === undefined ? nextFireAt(job.schedule, now, job.timezone) : new Date(now.getTime() + job.intervalSeconds * 1000)
      this.store.update(job.id, { nextRunAt: next.toISOString(), ...(!justSeen ? { lastRunAt: now.toISOString() } : {}), metadata: remaining })
    } catch (error) { console.warn(`CronScheduler invalid schedule for job ${job.id}`, error) }
  }
}
