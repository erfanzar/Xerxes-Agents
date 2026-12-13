// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isAbsolute, posix, relative, resolve } from 'node:path'

export interface SweToolInvocationTrace {
  readonly name: string
  readonly turnIndex: number
  readonly ok?: boolean
  readonly filePath?: string
  readonly cumulativeTokens?: number
}

export interface SweTurnTelemetry {
  readonly turnIndex: number
  readonly tokens: number
  readonly latencyMs?: number
  readonly tools?: readonly SweToolInvocationTrace[]
}

export interface SweRunTelemetry {
  readonly turns?: readonly SweTurnTelemetry[]
  readonly toolCalls?: readonly SweToolInvocationTrace[]
  readonly inputTokens?: number
  readonly outputTokens?: number
  readonly totalTokens?: number
  readonly costUsd?: number
}

export interface SweTelemetryReportingPort { getSweTelemetry(): SweRunTelemetry | Promise<SweRunTelemetry> }

export interface SweTaskRecord {
  readonly taskId: string
  readonly category: string
  readonly difficulty: number
  readonly groundTruthTargetFiles: readonly string[]
  readonly baselineTestsPassed: boolean
  readonly visibleTestsPassed: boolean
  readonly holdoutTestsPassed: boolean
  readonly resolved: boolean
  readonly holdoutRegression: boolean
  readonly baselineRegression: boolean
  readonly turnsToFirstRelevantRead: number | null
  readonly tokensToFirstRelevantRead: number | null
  readonly editAttempts: number
  readonly failedEditAttempts: number
  readonly wallMs: number
  readonly totalTokens?: number
  readonly costUsd?: number
  readonly detail: string
  readonly error?: string
}

export interface SweLocalizationEfficiency {
  readonly localizedTaskCount: number
  readonly localizationHitRate: number
  readonly turnsToFirstRelevantRead: number | null
  readonly tokensToFirstRelevantRead: number | null
  readonly meanTurnsToFirstRelevantRead: number | null
  readonly meanTokensToFirstRelevantRead: number | null
}

export interface SweCostAndLatencyPerResolved {
  readonly resolvedCount: number
  readonly meanWallMsPerResolved: number | null
  readonly meanTokensPerResolved: number | null
  readonly meanCostUsdPerResolved: number | null
  readonly amortizedWallMsPerResolved: number | null
  readonly amortizedTokensPerResolved: number | null
  readonly amortizedCostUsdPerResolved: number | null
}

export interface SweBenchmarkMetrics {
  readonly totalTasks: number
  readonly resolvedCount: number
  readonly holdoutRegressionCount: number
  readonly totalEditAttempts: number
  readonly failedEditAttempts: number
  readonly resolvedRate: number
  readonly localizationEfficiency: SweLocalizationEfficiency
  readonly editMismatchRate: number
  readonly holdoutRegressionRate: number
  readonly costAndLatencyPerResolved: SweCostAndLatencyPerResolved
}

export interface SweBenchmarkReport {
  readonly kind: 'swe'
  readonly model: string
  readonly generatedAt: string
  readonly records: readonly SweTaskRecord[]
  readonly metrics: SweBenchmarkMetrics
}

export interface ComputedTaskTraceStats {
  readonly turnsToFirstRelevantRead: number | null
  readonly tokensToFirstRelevantRead: number | null
  readonly editAttempts: number
  readonly failedEditAttempts: number
  readonly totalTokens?: number
  readonly costUsd?: number
}

const EDIT_TOOL_NAMES = new Set(['FileEditTool', 'ApplyPatchTool', 'file_edit', 'edit_file', 'apply_patch'])
const LOCALIZATION_READ_TOOL_NAMES = new Set(['ReadFile', 'FileOutlineTool', 'GrepTool', 'LSP', 'read_file', 'file_outline', 'grep', 'lsp'])

export const isSweEditToolName = (toolName: string): boolean => EDIT_TOOL_NAMES.has(toolName.trim())
export const isSweReadLocalizationToolName = (toolName: string): boolean => LOCALIZATION_READ_TOOL_NAMES.has(toolName.trim())

export function normalizeSweRelativePath(filePath: string, workspaceDirectory?: string): string {
  const trimmed = filePath.trim()
  if (!trimmed) return ''
  if (workspaceDirectory !== undefined && isAbsolute(trimmed)) {
    const rel = relative(resolve(workspaceDirectory), resolve(trimmed)).replaceAll('\\', '/')
    if (rel && !rel.startsWith('../') && rel !== '..') return posix.normalize(rel)
  }
  const normalized = posix.normalize(trimmed.replaceAll('\\', '/').replace(/^\.\//, ''))
  return normalized === '.' ? '' : normalized
}

export function computeTaskTelemetryStats(params: {
  readonly groundTruthTargetFiles: readonly string[]
  readonly workspaceDirectory?: string
  readonly telemetry?: SweRunTelemetry
}): ComputedTaskTraceStats {
  const targetSet = new Set(params.groundTruthTargetFiles.map(p => normalizeSweRelativePath(p, params.workspaceDirectory)).filter(Boolean))
  const telemetry = params.telemetry
  const cumulativeByTurn = new Map<number, number>()
  let runningTurnTokens = 0
  const sortedTurns = [...(telemetry?.turns ?? [])].sort((a, b) => a.turnIndex - b.turnIndex)
  for (const turn of sortedTurns) {
    if (Number.isFinite(turn.tokens) && turn.tokens >= 0) {
      runningTurnTokens += turn.tokens
      cumulativeByTurn.set(turn.turnIndex, runningTurnTokens)
    }
  }
  const allCalls: readonly SweToolInvocationTrace[] = telemetry?.toolCalls?.length
    ? telemetry.toolCalls
    : sortedTurns.flatMap(t => t.tools ?? [])

  let turnsToFirstRelevantRead: number | null = null
  let tokensToFirstRelevantRead: number | null = null
  let editAttempts = 0, failedEditAttempts = 0

  for (const call of allCalls) {
    if (isSweEditToolName(call.name)) {
      editAttempts += 1
      if (call.ok === false) failedEditAttempts += 1
    }
    if (turnsToFirstRelevantRead === null && isSweReadLocalizationToolName(call.name) && call.filePath !== undefined) {
      const normalized = normalizeSweRelativePath(call.filePath, params.workspaceDirectory)
      if (normalized && targetSet.has(normalized)) {
        const turnIdx = Number.isInteger(call.turnIndex) && call.turnIndex >= 1 ? call.turnIndex : 1
        turnsToFirstRelevantRead = turnIdx
        tokensToFirstRelevantRead = call.cumulativeTokens !== undefined && Number.isFinite(call.cumulativeTokens) && call.cumulativeTokens >= 0
          ? call.cumulativeTokens
          : (cumulativeByTurn.get(turnIdx) ?? null)
      }
    }
  }

  let totalTokens: number | undefined
  if (telemetry?.totalTokens !== undefined && Number.isFinite(telemetry.totalTokens) && telemetry.totalTokens >= 0) {
    totalTokens = telemetry.totalTokens
  } else if (telemetry?.inputTokens !== undefined || telemetry?.outputTokens !== undefined) {
    const input = telemetry?.inputTokens !== undefined && Number.isFinite(telemetry.inputTokens) ? telemetry.inputTokens : 0
    const output = telemetry?.outputTokens !== undefined && Number.isFinite(telemetry.outputTokens) ? telemetry.outputTokens : 0
    totalTokens = Math.max(0, input + output)
  } else if (sortedTurns.length > 0) {
    totalTokens = runningTurnTokens
  }
  const costUsd = telemetry?.costUsd !== undefined && Number.isFinite(telemetry.costUsd) && telemetry.costUsd >= 0 ? telemetry.costUsd : undefined

  return {
    turnsToFirstRelevantRead, tokensToFirstRelevantRead, editAttempts, failedEditAttempts,
    ...(totalTokens === undefined ? {} : { totalTokens }),
    ...(costUsd === undefined ? {} : { costUsd }),
  }
}

const finiteNums = (values: readonly (number | null | undefined)[]): number[] =>
  values.filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
const sumNums = (values: readonly number[]): number => values.reduce((a, b) => a + b, 0)
const meanOrNull = (values: readonly number[]): number | null => values.length === 0 ? null : sumNums(values) / values.length

/** Compute the 5 Core SWE KPIs across a suite of `SweTaskRecord` entries. */
export function computeSweMetrics(records: readonly SweTaskRecord[]): SweBenchmarkMetrics {
  const totalTasks = records.length
  const resolvedRecords = records.filter(r => r.resolved)
  const resolvedCount = resolvedRecords.length
  const holdoutRegressionCount = records.filter(r => r.visibleTestsPassed && !r.holdoutTestsPassed).length
  const totalEditAttempts = sumNums(records.map(r => r.editAttempts))
  const failedEditAttempts = sumNums(records.map(r => r.failedEditAttempts))
  const localizedTurns = finiteNums(records.map(r => r.turnsToFirstRelevantRead))
  const meanTurns = meanOrNull(localizedTurns)
  const meanTokensToRead = meanOrNull(finiteNums(records.map(r => r.tokensToFirstRelevantRead)))
  const allTokens = finiteNums(records.map(r => r.totalTokens))
  const allCosts = finiteNums(records.map(r => r.costUsd))

  return {
    totalTasks, resolvedCount, holdoutRegressionCount, totalEditAttempts, failedEditAttempts,
    resolvedRate: totalTasks > 0 ? resolvedCount / totalTasks : 0,
    localizationEfficiency: {
      localizedTaskCount: localizedTurns.length,
      localizationHitRate: totalTasks > 0 ? localizedTurns.length / totalTasks : 0,
      turnsToFirstRelevantRead: meanTurns,
      tokensToFirstRelevantRead: meanTokensToRead,
      meanTurnsToFirstRelevantRead: meanTurns,
      meanTokensToFirstRelevantRead: meanTokensToRead,
    },
    editMismatchRate: totalEditAttempts > 0 ? failedEditAttempts / totalEditAttempts : 0,
    holdoutRegressionRate: totalTasks > 0 ? holdoutRegressionCount / totalTasks : 0,
    costAndLatencyPerResolved: {
      resolvedCount,
      meanWallMsPerResolved: meanOrNull(resolvedRecords.map(r => r.wallMs)),
      meanTokensPerResolved: meanOrNull(finiteNums(resolvedRecords.map(r => r.totalTokens))),
      meanCostUsdPerResolved: meanOrNull(finiteNums(resolvedRecords.map(r => r.costUsd))),
      amortizedWallMsPerResolved: resolvedCount > 0 ? sumNums(records.map(r => r.wallMs)) / resolvedCount : null,
      amortizedTokensPerResolved: resolvedCount > 0 && allTokens.length > 0 ? sumNums(allTokens) / resolvedCount : null,
      amortizedCostUsdPerResolved: resolvedCount > 0 && allCosts.length > 0 ? sumNums(allCosts) / resolvedCount : null,
    },
  }
}

/** Render a concise, human-readable scorecard for an SWE benchmark report. */
export function formatSweReport(report: SweBenchmarkReport): string {
  const { metrics } = report
  const pct = (r: number) => `${(r * 100).toFixed(1)}%`
  const fmt = (v: number | null, d = 1, s = '') => v === null || !Number.isFinite(v) ? 'n/a' : `${v.toFixed(d)}${s}`
  const rows = report.records.map(r => {
    const badge = r.resolved ? 'RESOLVED' : r.holdoutRegression ? 'HOLDOUT-FAIL' : 'FAILED'
    return `  [${badge.padEnd(12)}] d${r.difficulty} ${r.taskId.padEnd(32)} ${r.category.padEnd(13)} ${(r.wallMs / 1_000).toFixed(2)}s  ${r.detail}`
  })
  const costStr = metrics.costAndLatencyPerResolved.meanCostUsdPerResolved === null ? 'n/a' : `$${metrics.costAndLatencyPerResolved.meanCostUsdPerResolved.toFixed(4)}`
  return [
    '',
    `  Xerxes SWE Benchmark — model: ${report.model}   tasks: ${metrics.totalTasks}   generated: ${report.generatedAt}`,
    '', ...rows, '', `  ${'-'.repeat(78)}`,
    `  1. resolvedRate (Pass@1):        ${metrics.resolvedCount}/${metrics.totalTasks} (${pct(metrics.resolvedRate)})`,
    `  2. localizationEfficiency:       turns=${fmt(metrics.localizationEfficiency.turnsToFirstRelevantRead, 2)}  tokens=${fmt(metrics.localizationEfficiency.tokensToFirstRelevantRead, 0)}  hit=${pct(metrics.localizationEfficiency.localizationHitRate)}`,
    `  3. editMismatchRate:             ${metrics.failedEditAttempts}/${metrics.totalEditAttempts} (${pct(metrics.editMismatchRate)})`,
    `  4. holdoutRegressionRate:        ${metrics.holdoutRegressionCount}/${metrics.totalTasks} (${pct(metrics.holdoutRegressionRate)})`,
    `  5. costAndLatencyPerResolved:    wallMs=${fmt(metrics.costAndLatencyPerResolved.meanWallMsPerResolved, 1, 'ms')}  tokens=${fmt(metrics.costAndLatencyPerResolved.meanTokensPerResolved, 0)}  costUsd=${costStr}`,
    '',
  ].join('\n')
}
