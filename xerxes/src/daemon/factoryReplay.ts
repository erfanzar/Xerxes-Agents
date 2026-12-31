// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { parseFactoryBrief, type FactoryBrief, type FactoryRun } from '../client/factory.js'
import { replayRegressions, validReplayDetections, type FactoryComparison, type FactoryReplayResult } from '../client/factoryReplay.js'
import { withAgentReplayWorktree } from '../runtime/subagentWorktrees.js'
import { unavailableFactoryCheck } from './factoryChecks.js'

interface ReplayOptions {
  cwd: string
  run: FactoryRun
  signal: AbortSignal
  eligible: () => boolean
  authorizedAt: number
}

type ReplayCase = { readonly kind: 'success' | 'negative'; readonly description: string }
interface OfflineInput {
  readonly root: string
  readonly signal: AbortSignal
  readonly variant: 'baseline' | 'candidate'
  readonly version: string
  readonly request: string
  readonly brief: FactoryBrief
  readonly cases: readonly ReplayCase[]
}
type OfflineRunner = (input: OfflineInput, checkPolicy: () => void) => Promise<readonly number[]>
type Reason = NonNullable<FactoryReplayResult['reason']>
const PAIR_BUDGET_MS = 30_000
// One owner action permits one pair, not a queue of retries. Evict once the
// timestamp itself is unusable. The daemon supplies this time, never the wire.
const consumed = new Map<string, number>()

const text = (v: unknown, max: number): v is string => typeof v === 'string' && !!v.trim() && v.length <= max && !v.includes('\0')

function freezeInputs(run: FactoryRun) {
  const { request, workspaceId, id, sessionId, base, snapshotTree, cases, workflow } = run
  const version = workflow?.version, brief = parseFactoryBrief(run.brief)
  if (run.replayUnavailable !== undefined || !brief || !text(request, 16_000) || !text(version, 128)
    || !text(id, 128) || !text(sessionId, 256) || !text(workspaceId, 128) || !text(base, 64)
    || !Array.isArray(cases) || !cases.length || cases.length > 128) throw new Error('The job is missing frozen replay inputs')
  const examples: ReplayCase[] = []
  for (const item of cases) {
    if (!item || (item.kind !== 'success' && item.kind !== 'negative') || !text(item.description, 4000)) throw new Error('Invalid replay case')
    examples.push(Object.freeze({ kind: item.kind, description: item.description }))
  }
  // Explicit projection, not a spread of the job: no final diff, review, conversation, logs or route.
  for (const check of brief.checks) Object.freeze(check)
  Object.freeze(brief.checks)
  return {
    start: { id: workspaceId, taskId: `factory:${sessionId}:${id}`, base, ...(snapshotTree === undefined ? {} : { snapshotTree }) },
    task: { request, version, brief: Object.freeze(brief), cases: Object.freeze(examples) },
  }
}

/** Only the daemon chooses this port. Nothing in the job or RPC can supply code or a model route. */
export function runFactoryReplay(options: ReplayOptions): Promise<FactoryComparison> {
  return runOfflineFactoryPair(options, async ({ variant, root, brief }, checkPolicy) => {
    const detected: number[] = []
    // Only the proposed workflow adds a probe before the owner approves the brief.
    if (variant === 'candidate') {
      for (const [i, check] of brief.checks.entries()) {
        checkPolicy()
        if (await unavailableFactoryCheck(root, { ...brief, checks: [check] })) detected.push(i)
      }
    }
    // Replay the mandatory post-approval isolation gate on both frozen plans.
    // Its findings are too late for this metric. Neither variant proceeds to writes.
    checkPolicy()
    await unavailableFactoryCheck(root, brief)
    return detected
  })
}

/** Trusted in-process scripts only. One invocation per checkout, no retries or saved commands. */
export async function runOfflineFactoryPair(options: ReplayOptions, runner: OfflineRunner): Promise<FactoryComparison> {
  const { cwd, run, signal, eligible, authorizedAt } = options
  const { start, task } = freezeInputs(run)
  const now = Date.now(), age = now - authorizedAt
  const key = JSON.stringify([cwd, run.sessionId, run.id])
  for (const [job, at] of consumed) if (now - at >= PAIR_BUDGET_MS) consumed.delete(job)
  if (!Number.isSafeInteger(authorizedAt) || authorizedAt <= (consumed.get(key) ?? 0)
    || age < 0 || age >= PAIR_BUDGET_MS || eligible() !== true) {
    throw new Error('Replay requires fresh authorization for the current job')
  }
  consumed.set(key, authorizedAt)
  const timeout = AbortSignal.timeout(PAIR_BUDGET_MS - age)
  const combined = AbortSignal.any([signal, timeout])
  const checkCount = task.brief.checks.length
  let stopped: Reason | undefined
  const reason = (): Reason | undefined => {
    if (signal.aborted) return 'cancelled'
    if (timeout.aborted || Date.now() - authorizedAt >= PAIR_BUDGET_MS || Date.now() < authorizedAt) return 'budget'
    if (stopped) return stopped
    try { if (eligible() === true) return } catch { /* A failed policy lookup revokes this pair. */ }
    return stopped = 'policy'
  }
  const checkPolicy = () => { if (reason()) throw new Error('Replay authorization expired') }
  const evaluate = async (variant: OfflineInput['variant']): Promise<FactoryReplayResult> => {
    const started = performance.now()
    const elapsed = () => Math.round(performance.now() - started)
    const incomplete = (why: Reason): FactoryReplayResult => ({
      status: why === 'cancelled' ? 'cancelled' : 'incomplete', reason: why, elapsedMs: elapsed(), tokens: null, costUsd: null, detected: [],
    })
    const blocked = reason()
    if (blocked) return incomplete(blocked)
    try {
      const detections = await withAgentReplayWorktree(cwd, start, combined, async root => {
        checkPolicy()
        // Race even an unresponsive injected port. Late output cannot become evidence.
        const cancelled = Promise.withResolvers<never>()
        const cancel = () => cancelled.reject(new Error('Replay interrupted'))
        combined.addEventListener('abort', cancel, { once: true })
        try {
          const output = await Promise.race([runner({ ...task, root, variant, signal: combined }, checkPolicy), cancelled.promise])
          if (validReplayDetections(output, checkCount)) return [...output]
        } catch { /* Never return script errors, raw output or paths in receipts. */ }
        finally { combined.removeEventListener('abort', cancel) }
      })
      const late = reason()
      if (late || !detections) return incomplete(late ?? 'error')
      return { status: 'complete', elapsedMs: elapsed(), tokens: null, costUsd: null, detected: detections }
    } catch {
      const why = reason()
      if (why) return incomplete(why)
      throw new Error('Cannot reproduce the original owned workspace. Check the task binding and frozen Git snapshot.')
    }
  }
  const baseline = await evaluate('baseline'), candidate = await evaluate('candidate')
  return {
    version: task.version, authorizedAt, metric: 'unavailable-checks-before-approval', variable: 'runner-preflight',
    checkCount, caseCount: task.cases.length, baseline, candidate, regressions: replayRegressions(baseline, candidate),
  }
}
