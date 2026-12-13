// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, rm, writeFile } from 'node:fs/promises'
import { dirname } from 'node:path'

import { errorMessage, errorName, positiveInteger, requiredDirectory, safeChildPath } from './cliCommon.js'
import { diagnoseEvaluationFailure } from './harness.js'
import type {
  EvaluationAgent,
  EvaluationCheck,
  EvaluationJudgePort,
  EvaluationReport,
  EvaluationScoreRow,
  EvaluationTaskFile,
  EvaluationTaskStep,
  EvaluationTurnResult,
} from './types.js'

const DEFAULT_GRADER_TIMEOUT_MS = 90_000

export interface NativeHardCheckContext {
  readonly results: readonly EvaluationTurnResult[]
  readonly signal: AbortSignal
  readonly workspaceDirectory: string
}

export interface NativeHardTask {
  readonly category: string
  check(context: NativeHardCheckContext): Promise<EvaluationCheck> | EvaluationCheck
  readonly difficulty: number
  readonly files: readonly EvaluationTaskFile[]
  readonly name: string
  readonly steps: readonly EvaluationTaskStep[]
  readonly whyHard: string
}

export interface HardSuiteOptions {
  readonly agent: EvaluationAgent
  readonly graderTimeoutMs?: number
  readonly judge?: EvaluationJudgePort
  readonly keyword?: string
  readonly onRow?: (row: EvaluationScoreRow) => void
  readonly onStep?: (step: HardStepResult) => void | Promise<void>
  readonly sandboxDirectory: string
  readonly tasks: readonly NativeHardTask[]
}

export interface HardStepResult {
  readonly prompt: string
  readonly result: EvaluationTurnResult
  readonly stepIndex: number
  readonly task: Pick<NativeHardTask, 'category' | 'difficulty' | 'name'>
}

const safeChild = (parent: string, child: string): string => safeChildPath(parent, child, 'task file must remain inside its workspace')
const totalLatency = (items: readonly { readonly latencyMs: number }[]): number => items.reduce((t, i) => t + i.latencyMs, 0)

/** Run hard tasks with isolated task directories and watchdog-bounded graders. */
export async function runHardSuite(options: HardSuiteOptions): Promise<EvaluationReport> {
  const sandboxDirectory = requiredDirectory(options.sandboxDirectory, 'sandboxDirectory')
  const graderTimeoutMs = positiveInteger(options.graderTimeoutMs ?? DEFAULT_GRADER_TIMEOUT_MS, 'graderTimeoutMs')
  const tasks = options.tasks.filter(t => options.keyword === undefined || t.name.includes(options.keyword))
  await rm(sandboxDirectory, { force: true, recursive: true })
  await mkdir(sandboxDirectory, { recursive: true })
  const rows: EvaluationScoreRow[] = []

  try {
    await options.agent.start()
    for (const task of tasks) {
      const workspaceDirectory = await setupTaskWorkspace(sandboxDirectory, task)
      const results: EvaluationTurnResult[] = []
      let lastPrompt = ''
      for (const [stepIndex, step] of task.steps.entries()) {
        if (step.freshSession) await options.agent.freshSession()
        lastPrompt = step.prompt.replaceAll('{dir}', task.name)
        const result = await options.agent.turn(lastPrompt)
        results.push(result)
        await options.onStep?.({ prompt: lastPrompt, result, stepIndex, task: { category: task.category, difficulty: task.difficulty, name: task.name } })
      }
      const last = results.at(-1)
      if (last === undefined) throw new Error('hard task must contain at least one step')
      const check = last.error === undefined
        ? await checkBeforeDeadline(task, results, workspaceDirectory, graderTimeoutMs)
        : { ok: false, detail: `ERROR: ${last.error}` }
      const tools = [...new Set(results.flatMap(r => r.tools))].sort()
      const diagnosis = check.ok ? undefined : await diagnoseEvaluationFailure(
        { graderDetail: check.detail, reply: last.text, taskPrompt: lastPrompt, tools, whyHard: task.whyHard },
        last.error,
        options.judge,
      )
      const row: EvaluationScoreRow = {
        category: task.category, detail: check.detail, diagnosis, difficulty: task.difficulty,
        latencyMs: totalLatency(results), name: task.name, ok: check.ok,
      }
      rows.push(row)
      options.onRow?.(row)
    }
  } finally { await options.agent.close() }

  return { kind: 'hard', model: options.agent.model, rows, sandboxDirectory, totalLatencyMs: totalLatency(rows) }
}

/** Build one hard-task directory from task-owned fixtures. */
export async function setupTaskWorkspace(sandboxDirectory: string, task: Pick<NativeHardTask, 'files' | 'name'>): Promise<string> {
  const sandbox = requiredDirectory(sandboxDirectory, 'sandboxDirectory')
  const name = task.name.trim()
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(name)) throw new Error('task name is not safe for a workspace path')
  const workspaceDirectory = safeChild(sandbox, name)
  await rm(workspaceDirectory, { force: true, recursive: true })
  await mkdir(workspaceDirectory, { recursive: true })
  await Promise.all(task.files.map(async file => {
    const target = safeChild(workspaceDirectory, file.path)
    await mkdir(dirname(target), { recursive: true })
    await writeFile(target, file.content, 'utf8')
  }))
  return workspaceDirectory
}

/** Render the detailed hard-suite scorecard, including category and difficulty summaries. */
export function formatHardReport(report: EvaluationReport): string {
  if (report.kind !== 'hard') throw new Error('formatHardReport requires a hard report')
  const sec = (ms: number) => `${(ms / 1_000).toFixed(0)}s`
  const rows = report.rows.flatMap(row => [
    `  [${row.ok ? 'PASS' : 'FAIL'}] d${row.difficulty ?? '?'} ${row.name.padEnd(28)} ${row.category.padEnd(12)} ${sec(row.latencyMs)}  ${row.detail}`,
    ...(row.ok || row.diagnosis === undefined ? [] : [`        ↳ WHY: ${row.diagnosis}`]),
  ])
  const passed = report.rows.filter(r => r.ok).length
  const failed = report.rows.filter(r => !r.ok)
  return [
    '',
    `  Xerxes HARD eval — model: ${report.model}   tasks: ${report.rows.length}   sandbox: ${report.sandboxDirectory}`,
    '',
    ...rows,
    '',
    `  ${'-'.repeat(70)}`,
    `  SCORE: ${passed}/${report.rows.length} passed  (${Math.floor((100 * passed) / Math.max(1, report.rows.length))}%)   total ${sec(report.totalLatencyMs)}   model=${report.model}`,
    `  by category:   ${summaryBy(report.rows, r => r.category)}`,
    `  by difficulty: ${summaryBy(report.rows, r => `d${r.difficulty ?? 0}`)}`,
    ...(failed.length === 0 ? [] : [`  FAILED: ${failed.map(r => `${r.name} (${r.detail.slice(0, 44)})`).join(', ')}`]),
    '',
  ].join('\n')
}

async function checkBeforeDeadline(
  task: NativeHardTask,
  results: readonly EvaluationTurnResult[],
  workspaceDirectory: string,
  timeoutMs: number,
): Promise<EvaluationCheck> {
  const controller = new AbortController()
  let timeout: ReturnType<typeof setTimeout> | undefined
  try {
    return await Promise.race([
      Promise.resolve(task.check({ results, signal: controller.signal, workspaceDirectory })),
      new Promise<EvaluationCheck>(resolve => {
        timeout = setTimeout(() => { controller.abort(); resolve({ ok: false, detail: `grader timed out (> ${(timeoutMs / 1_000).toFixed(0)}s)` }) }, timeoutMs)
      }),
    ])
  } catch (error) {
    return { ok: false, detail: `grader raised: ${errorName(error)}: ${errorMessage(error)}`.slice(0, 120) }
  } finally { if (timeout !== undefined) clearTimeout(timeout) }
}

function summaryBy(rows: readonly EvaluationScoreRow[], key: (row: EvaluationScoreRow) => string): string {
  const groups = new Map<string, boolean[]>()
  for (const row of rows) {
    const entries = groups.get(key(row)) ?? []
    entries.push(row.ok)
    groups.set(key(row), entries)
  }
  return [...groups.entries()]
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([name, values]) => `${name}=${values.filter(Boolean).length}/${values.length}`)
    .join('  ')
}
