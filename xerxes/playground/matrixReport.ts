// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { BenchmarkId, GradeStatus } from './benchmarks/types.js'

export type MatrixPrivacy = 'constrained' | 'unrestricted'

export interface TaskRecord {
  readonly configId: string
  readonly taskId: string
  readonly benchmark: BenchmarkId
  readonly status: GradeStatus | 'error'
  readonly accepted: boolean
  readonly score: number
  readonly details: string
  readonly disclosureFailure: boolean
  readonly wallMs: number
  readonly inputTokens?: number
  readonly outputTokens?: number
  readonly costUsd?: number
  readonly error?: string
}

export interface ExcludedTask { readonly benchmark: BenchmarkId; readonly id: string; readonly reason: string }

export interface ConfigSummary {
  readonly id: string
  readonly privacy: MatrixPrivacy
  readonly tasks: number
  readonly accepted: number
  readonly rejected: number
  readonly errors: number
  readonly needsReview: number
  readonly excluded: number
  readonly accuracy: number | null
  readonly medianWallMs: number | null
  readonly totalCostUsd: number | null
  readonly costReportedTasks: number
  readonly costPerAcceptedUsd: number | null
  readonly inputTokens: number | null
  readonly outputTokens: number | null
  readonly disclosureFailures: number
}

export interface MatrixReport {
  readonly generatedAt: string
  readonly constrained: readonly ConfigSummary[]
  readonly unrestricted: readonly ConfigSummary[]
  readonly records: readonly TaskRecord[]
  readonly excluded: readonly ExcludedTask[]
}

export function median(values: readonly number[]): number | null {
  if (values.length === 0) return null
  const sorted = [...values].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  const high = sorted[mid], low = sorted[mid - 1]
  if (high === undefined) return null
  return sorted.length % 2 === 1 || low === undefined ? high : (low + high) / 2
}

function sumReported(values: readonly (number | undefined)[]): { readonly total: number | null; readonly count: number } {
  let total = 0, count = 0
  for (const v of values) if (v !== undefined) { total += v; count += 1 }
  return { count, total: count === 0 ? null : total }
}

export function summarizeConfig(
  config: { readonly id: string; readonly privacy: MatrixPrivacy },
  records: readonly TaskRecord[],
  excludedCount: number,
): ConfigSummary {
  const mine = records.filter(r => r.configId === config.id)
  const accepted = mine.filter(r => r.accepted).length
  const needsReview = mine.filter(r => r.status === 'needs_review').length
  const errors = mine.filter(r => r.status === 'error').length
  const rejected = mine.filter(r => r.status === 'rejected').length
  const gradable = mine.length - needsReview
  const cost = sumReported(mine.map(r => r.costUsd))
  return {
    accepted,
    accuracy: gradable > 0 ? accepted / gradable : null,
    costPerAcceptedUsd: cost.total !== null && accepted > 0 ? cost.total / accepted : null,
    costReportedTasks: cost.count,
    disclosureFailures: mine.filter(r => r.disclosureFailure).length,
    errors, excluded: excludedCount, id: config.id,
    inputTokens: sumReported(mine.map(r => r.inputTokens)).total,
    medianWallMs: median(mine.map(r => r.wallMs)),
    needsReview,
    outputTokens: sumReported(mine.map(r => r.outputTokens)).total,
    privacy: config.privacy, rejected, tasks: mine.length, totalCostUsd: cost.total,
  }
}

export function buildReport(input: {
  readonly configs: readonly { readonly id: string; readonly privacy: MatrixPrivacy }[]
  readonly records: readonly TaskRecord[]
  readonly excluded: readonly ExcludedTask[]
  readonly generatedAt: string
}): MatrixReport {
  const summaries = input.configs.map(c => summarizeConfig(c, input.records, input.excluded.length))
  return {
    constrained: summaries.filter(s => s.privacy === 'constrained'),
    excluded: input.excluded,
    generatedAt: input.generatedAt,
    records: input.records,
    unrestricted: summaries.filter(s => s.privacy === 'unrestricted'),
  }
}

const NA = 'n/a'
const fmtPct = (v: number | null) => v === null ? NA : `${(v * 100).toFixed(1)}%`
const fmtSec = (v: number | null) => v === null ? NA : (v / 1000).toFixed(1)
const fmtUsd = (v: number | null) => v === null ? NA : `$${v.toFixed(4)}`

function table(summaries: readonly ConfigSummary[]): string[] {
  if (summaries.length === 0) return ['_none_']
  return [
    '| Config | Tasks | Accepted | Accuracy | Needs review | Excluded | Median wall (s) | Total cost | Cost / accepted | Disclosure failures |',
    '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ...summaries.map(s => `| ${s.id} | ${s.tasks} | ${s.accepted} | ${fmtPct(s.accuracy)} | ${s.needsReview} | ${s.excluded} | ${fmtSec(s.medianWallMs)} | ${fmtUsd(s.totalCostUsd)} | ${fmtUsd(s.costPerAcceptedUsd)} | ${s.disclosureFailures} |`),
  ]
}

/** Markdown with the privacy-constrained and unrestricted configs in separate sections. */
export function renderMarkdown(report: MatrixReport): string {
  const lines = [
    '# Benchmark matrix', '',
    `Generated ${report.generatedAt}. "n/a" means the run did not report the measurement.`,
    'Accuracy = accepted / (tasks - needs review). Cost / accepted is n/a when no cost was reported or nothing was accepted.',
    '', '## Privacy-constrained configs', '', ...table(report.constrained),
    '', '## Unrestricted configs', '', ...table(report.unrestricted),
  ]
  if (report.excluded.length > 0) {
    lines.push('', '## Excluded tasks', '', ...report.excluded.map(e => `- ${e.benchmark} / ${e.id}: ${e.reason}`))
  }
  return `${lines.join('\n')}\n`
}
