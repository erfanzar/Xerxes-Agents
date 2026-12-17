// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Report statistics. All randomness is seeded, so the same records give the same report.
 * - pass@1 per arm: mean over tasks of (successes / seeds), with a percentile bootstrap CI that
 *   resamples TASKS (the unit that varies between benchmarks).
 * - pass^k: probability that k independent runs of the same task all succeed, C(c,k)/C(n,k)
 *   averaged over tasks (tau-bench style). Needs at least k seeds per task.
 * - McNemar exact test between two arms over paired (task, seed) outcomes.
 */

import { totalTokens } from './types.js'
import type { RunRecord } from './runner.js'

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export function binomial(n: number, k: number): number {
  if (k < 0 || k > n) return 0
  let result = 1
  for (let i = 1; i <= k; i += 1) result = (result * (n - k + i)) / i
  return result
}

/** Probability that k draws without replacement from n runs (c successes) all succeed. */
export const passHatK = (n: number, c: number, k: number): number => binomial(c, k) / binomial(n, k)

export interface Interval { readonly low: number; readonly high: number }

export function bootstrapMeanCi(values: readonly number[], options: { readonly iterations?: number; readonly seed?: number; readonly level?: number } = {}): Interval {
  if (values.length === 0) return { low: Number.NaN, high: Number.NaN }
  const iterations = options.iterations ?? 2000
  const random = mulberry32(options.seed ?? 1)
  const alpha = (1 - (options.level ?? 0.95)) / 2
  const means: number[] = []
  for (let i = 0; i < iterations; i += 1) {
    let sum = 0
    for (let j = 0; j < values.length; j += 1) sum += values[Math.floor(random() * values.length)]!
    means.push(sum / values.length)
  }
  means.sort((a, b) => a - b)
  const at = (q: number): number => means[Math.min(means.length - 1, Math.max(0, Math.floor(q * means.length)))]!
  return { low: at(alpha), high: at(1 - alpha) }
}

export interface McNemarResult {
  readonly armA: string
  readonly armB: string
  readonly pairs: number
  /** A resolved, B did not. */
  readonly onlyA: number
  /** B resolved, A did not. */
  readonly onlyB: number
  /** Exact two-sided binomial p-value on the discordant pairs. */
  readonly pValue: number
}

export function mcnemarExact(onlyA: number, onlyB: number): number {
  const n = onlyA + onlyB
  if (n === 0) return 1
  const k = Math.min(onlyA, onlyB)
  let tail = 0
  for (let i = 0; i <= k; i += 1) tail += binomial(n, i)
  return Math.min(1, (2 * tail) / 2 ** n)
}

export interface ArmSummary {
  readonly arm: string
  readonly runs: number
  readonly skipped: number
  readonly tasks: number
  readonly resolved: number
  readonly passAt1: number
  readonly passAt1Ci: Interval
  /** Keyed by k (2..max seeds); only tasks with at least k seeds count. */
  readonly passHat: Readonly<Record<string, number>>
  readonly meanTokens: number
  readonly totalCostUsd: number
  readonly meanCostUsd: number
  readonly meanWallMs: number
  readonly meanToolCalls: number
  readonly meanModelCalls: number
  readonly cappedRuns: number
  readonly erroredRuns: number
  /** Runs whose harness hit the per-run wall-clock cap (`--run-timeout-s`) and was killed. */
  readonly timedOutRuns: number
}

export interface TaskArmCell {
  readonly runs: number
  readonly resolved: number
  readonly meanTokens: number
  readonly meanModelCalls: number
  readonly timedOut: number
}

/** One task, every arm side by side. A missing arm key means that arm never ran the task (skipped). */
export interface TaskRow {
  readonly taskId: string
  readonly cells: Readonly<Record<string, TaskArmCell>>
}

export interface SweepReport {
  readonly arms: readonly ArmSummary[]
  readonly comparisons: readonly McNemarResult[]
  readonly tasks: readonly TaskRow[]
  readonly totalCostUsd: number
}

export function perTaskRows(records: readonly RunRecord[]): TaskRow[] {
  const taskIds = [...new Set(records.map(r => r.taskId))]
  const armIds = [...new Set(records.map(r => r.arm))]
  return taskIds.map(taskId => {
    const cells: Record<string, TaskArmCell> = {}
    for (const arm of armIds) {
      const ran = records.filter(r => r.taskId === taskId && r.arm === arm && !r.skipped)
      if (ran.length === 0) continue
      cells[arm] = {
        runs: ran.length,
        resolved: ran.filter(r => r.resolved).length,
        meanTokens: mean(ran.map(r => totalTokens(r.usage))),
        meanModelCalls: mean(ran.map(r => r.modelCalls)),
        timedOut: ran.filter(r => r.outcome === 'timeout').length,
      }
    }
    return { taskId, cells }
  })
}

const mean = (values: readonly number[]): number => values.length === 0 ? 0 : values.reduce((a, b) => a + b, 0) / values.length

export function summarize(records: readonly RunRecord[], options: { readonly bootstrapSeed?: number; readonly iterations?: number } = {}): SweepReport {
  const armIds = [...new Set(records.map(r => r.arm))]
  const arms = armIds.map((arm): ArmSummary => {
    const all = records.filter(r => r.arm === arm)
    const ran = all.filter(r => !r.skipped)
    const byTask = new Map<string, RunRecord[]>()
    for (const record of ran) byTask.set(record.taskId, [...(byTask.get(record.taskId) ?? []), record])
    const perTask = [...byTask.values()].map(rs => ({ n: rs.length, c: rs.filter(r => r.resolved).length }))
    const maxSeeds = Math.max(0, ...perTask.map(t => t.n))
    const passHat: Record<string, number> = {}
    for (let k = 2; k <= maxSeeds; k += 1) {
      const eligible = perTask.filter(t => t.n >= k)
      if (eligible.length > 0) passHat[String(k)] = mean(eligible.map(t => passHatK(t.n, t.c, k)))
    }
    const taskRates = perTask.map(t => t.c / t.n)
    return {
      arm, runs: ran.length, skipped: all.length - ran.length, tasks: byTask.size,
      resolved: ran.filter(r => r.resolved).length,
      passAt1: mean(taskRates),
      passAt1Ci: bootstrapMeanCi(taskRates, { seed: options.bootstrapSeed ?? 1, ...(options.iterations === undefined ? {} : { iterations: options.iterations }) }),
      passHat,
      meanTokens: mean(ran.map(r => totalTokens(r.usage))),
      totalCostUsd: ran.reduce((s, r) => s + r.costUsd, 0),
      meanCostUsd: mean(ran.map(r => r.costUsd)),
      meanWallMs: mean(ran.map(r => r.wallMs)),
      meanToolCalls: mean(ran.map(r => r.toolCalls)),
      meanModelCalls: mean(ran.map(r => r.modelCalls)),
      cappedRuns: ran.filter(r => r.capRejections > 0).length,
      erroredRuns: ran.filter(r => r.error !== undefined).length,
      timedOutRuns: ran.filter(r => r.outcome === 'timeout').length,
    }
  })
  const comparisons: McNemarResult[] = []
  for (let i = 0; i < armIds.length; i += 1) {
    for (let j = i + 1; j < armIds.length; j += 1) {
      const a = armIds[i]!, b = armIds[j]!
      const key = (r: RunRecord): string => `${r.taskId}\u0000${r.seed}`
      const bMap = new Map(records.filter(r => r.arm === b && !r.skipped).map(r => [key(r), r.resolved]))
      let pairs = 0, onlyA = 0, onlyB = 0
      for (const record of records.filter(r => r.arm === a && !r.skipped)) {
        const other = bMap.get(key(record))
        if (other === undefined) continue
        pairs += 1
        if (record.resolved && !other) onlyA += 1
        if (!record.resolved && other) onlyB += 1
      }
      comparisons.push({ armA: a, armB: b, pairs, onlyA, onlyB, pValue: mcnemarExact(onlyA, onlyB) })
    }
  }
  return { arms, comparisons, tasks: perTaskRows(records), totalCostUsd: arms.reduce((s, a) => s + a.totalCostUsd, 0) }
}

const pct = (v: number): string => Number.isNaN(v) ? 'n/a' : `${(v * 100).toFixed(1)}%`

export function renderReport(report: SweepReport): string {
  const lines = [
    '| arm | tasks | runs | resolved | pass@1 [95% CI] | pass^k | mean tokens | mean $ | total $ | mean wall s | tool calls | model calls | capped | timed out | errors | skipped |',
    '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|',
  ]
  for (const a of report.arms) {
    const hat = Object.entries(a.passHat).map(([k, v]) => `^${k}=${pct(v)}`).join(' ') || 'n/a'
    lines.push(`| ${a.arm} | ${a.tasks} | ${a.runs} | ${a.resolved} | ${pct(a.passAt1)} [${pct(a.passAt1Ci.low)}, ${pct(a.passAt1Ci.high)}] | ${hat} | ${Math.round(a.meanTokens)} | ${a.meanCostUsd.toFixed(4)} | ${a.totalCostUsd.toFixed(4)} | ${(a.meanWallMs / 1000).toFixed(1)} | ${a.meanToolCalls.toFixed(1)} | ${a.meanModelCalls.toFixed(1)} | ${a.cappedRuns} | ${a.timedOutRuns} | ${a.erroredRuns} | ${a.skipped} |`)
  }
  if (report.comparisons.length > 0) {
    lines.push('', '| A vs B | paired runs | only A | only B | McNemar exact p |', '|---|---|---|---|---|')
    for (const c of report.comparisons) lines.push(`| ${c.armA} vs ${c.armB} | ${c.pairs} | ${c.onlyA} | ${c.onlyB} | ${c.pValue.toFixed(4)} |`)
  }
  if (report.tasks.length > 0) {
    const armIds = report.arms.map(a => a.arm)
    lines.push('', 'Per task (resolved/runs, mean tokens, mean model calls; "-" = not run):', '',
      `| task | ${armIds.map(a => `${a} pass | ${a} tokens | ${a} calls`).join(' | ')} |`,
      `|---|${armIds.map(() => '---|---|---|').join('')}`)
    for (const row of report.tasks) {
      const cells = armIds.map(arm => {
        const c = row.cells[arm]
        if (c === undefined) return '- | - | -'
        const mark = c.timedOut > 0 && c.resolved === 0 ? 'TIMEOUT' : c.resolved === c.runs ? 'PASS' : c.resolved === 0 ? 'FAIL' : 'MIXED'
        return `${mark} ${c.resolved}/${c.runs} | ${Math.round(c.meanTokens)} | ${c.meanModelCalls.toFixed(1)}`
      })
      lines.push(`| ${row.taskId} | ${cells.join(' | ')} |`)
    }
  }
  lines.push('', `Total metered spend: $${report.totalCostUsd.toFixed(4)}`)
  return `${lines.join('\n')}\n`
}
