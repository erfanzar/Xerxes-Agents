// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, rm, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'

import { errorName, requiredDirectory } from './cliCommon.js'
import type { WorkspaceModuleEvaluator } from './evaluator.js'
import type {
  EvaluationAgent,
  EvaluationCheck,
  EvaluationReport,
  EvaluationScoreRow,
  EvaluationTaskStep,
  EvaluationTurnResult,
} from './types.js'

export interface WarmupTask {
  readonly category: string
  check(results: readonly EvaluationTurnResult[], workspaceDirectory: string): Promise<EvaluationCheck> | EvaluationCheck
  readonly name: string
  readonly steps: readonly EvaluationTaskStep[]
}

export interface WarmupStepResult {
  readonly prompt: string
  readonly result: EvaluationTurnResult
  readonly stepIndex: number
  readonly task: Pick<WarmupTask, 'category' | 'name'>
}

export interface WarmupSuiteOptions {
  readonly agent: EvaluationAgent
  readonly keyword?: string
  readonly moduleEvaluator: WorkspaceModuleEvaluator
  readonly onRow?: (row: EvaluationScoreRow) => void
  readonly onStep?: (step: WarmupStepResult) => void | Promise<void>
  readonly sandboxDirectory: string
}

/** Build the controlled files used by the warm-up task battery. */
export async function buildWarmupWorkspace(workspaceDirectory: string): Promise<void> {
  const workspace = requiredDirectory(workspaceDirectory, 'workspaceDirectory')
  await rm(workspace, { force: true, recursive: true })
  await mkdir(resolve(workspace, 'notes'), { recursive: true })
  const fixtures: ReadonlyArray<readonly [string, string]> = [
    ['config.txt', 'APP_NAME=demo\nAPI_VERSION=4.2.0\nDEBUG=false\n'],
    ['greeting.ts', "export function greet(): string {\n  return 'hello'\n}\n"],
    ['calc.ts', 'export function add(a: number, b: number): number {\n  return a - b // BUG: should add\n}\n'],
    ['notes/a.txt', 'nothing interesting here\n'],
    ['notes/b.txt', 'the TREASURE is buried in this file\n'],
    ['notes/c.txt', 'just some other text\n'],
  ]
  await Promise.all(fixtures.map(([rel, content]) => writeFile(resolve(workspace, rel), content, 'utf8')))
}

/** Return the native TypeScript equivalent of the original warm-up battery. */
export function createWarmupTasks(moduleEvaluator: WorkspaceModuleEvaluator): readonly WarmupTask[] {
  const invoke = async (dir: string, modulePath: string, exportName: string, args: readonly unknown[]): Promise<unknown> => {
    try { return await moduleEvaluator.invoke({ args, exportName, modulePath, workspaceDirectory: dir }) }
    catch (error) { return `<${errorName(error)}>` }
  }
  const ans = (expected: string, len: number) => (results: readonly EvaluationTurnResult[]): EvaluationCheck => {
    const text = lastResult(results).text
    return { ok: text.includes(expected), detail: text.slice(0, len) }
  }
  return [
    { name: 'reasoning', category: 'reason', steps: [{ prompt: 'What is 17 times 23? Reply with only the number.', freshSession: true }], check: ans('391', 40) },
    { name: 'file_read', category: 'tools', steps: [{ prompt: 'Read the file config.txt in the current directory and reply with ONLY the value of API_VERSION.', freshSession: true }], check: ans('4.2.0', 40) },
    {
      name: 'file_edit', category: 'coding',
      steps: [{ prompt: "Edit greeting.ts so greet() returns 'goodbye' instead of 'hello', then confirm.", freshSession: true }],
      check: async (_r, dir) => { const out = await invoke(dir, 'greeting.ts', 'greet', []); return { ok: out === 'goodbye', detail: `greet() -> ${JSON.stringify(out)}` } },
    },
    {
      name: 'bug_fix', category: 'coding',
      steps: [{ prompt: 'There is a bug in calc.ts: add(a, b) subtracts instead of adds. Fix it so it adds.', freshSession: true }],
      check: async (_r, dir) => { const out = await invoke(dir, 'calc.ts', 'add', [2, 3]); return { ok: out === 5, detail: `add(2,3) -> ${JSON.stringify(out)}` } },
    },
    {
      name: 'tool_search', category: 'tools',
      steps: [{ prompt: 'In the notes/ directory, find which file contains the word TREASURE and reply with ONLY its filename.', freshSession: true }],
      check: results => {
        const r = lastResult(results)
        return { ok: r.text.includes('b.txt'), detail: `tools=${JSON.stringify(r.tools.slice(0, 4))} ans=${JSON.stringify(r.text.slice(0, 24))}` }
      },
    },
    { name: 'shell', category: 'tools', steps: [{ prompt: 'Run the shell command `echo eval-ok-7` and reply with ONLY the command output.', freshSession: true }], check: ans('eval-ok-7', 30) },
    {
      name: 'multiturn', category: 'context',
      steps: [
        { prompt: 'My favorite number is 7. Acknowledge in one word.', freshSession: true },
        { prompt: 'Multiply my favorite number by 6. Reply with only the number.', freshSession: false },
      ],
      check: ans('42', 30),
    },
    {
      name: 'memory_recall', category: 'memory',
      steps: [
        { prompt: 'Note for your memory: the deploy target is fly.io. Acknowledge in one word.', freshSession: true },
        { prompt: 'Check your memory/journal: what is the deploy target I noted earlier? Reply with only the value.', freshSession: true },
      ],
      check: results => {
        const r = lastResult(results)
        return { ok: r.text.toLowerCase().includes('fly.io'), detail: `fresh session -> ${JSON.stringify(r.text.slice(0, 24))}` }
      },
    },
  ]
}

/** Run and score warm-up tasks against a caller-owned native evaluation agent. */
export async function runWarmupSuite(options: WarmupSuiteOptions): Promise<EvaluationReport> {
  const sandboxDirectory = requiredDirectory(options.sandboxDirectory, 'sandboxDirectory')
  await buildWarmupWorkspace(sandboxDirectory)
  const tasks = createWarmupTasks(options.moduleEvaluator).filter(t => options.keyword === undefined || t.name.includes(options.keyword))
  const rows: EvaluationScoreRow[] = []
  try {
    await options.agent.start()
    for (const task of tasks) {
      const results: EvaluationTurnResult[] = []
      for (const [stepIndex, step] of task.steps.entries()) {
        if (step.freshSession) await options.agent.freshSession()
        const result = await options.agent.turn(step.prompt)
        results.push(result)
        await options.onStep?.({ prompt: step.prompt, result, stepIndex, task: { category: task.category, name: task.name } })
      }
      const last = lastResult(results)
      let check: EvaluationCheck
      if (last.error !== undefined) check = { ok: false, detail: `ERROR: ${last.error}` }
      else {
        try { check = await task.check(results, sandboxDirectory) }
        catch (error) { check = { detail: `grader raised: ${errorName(error)}`, ok: false } }
      }
      const row: EvaluationScoreRow = {
        category: task.category, detail: check.detail, diagnosis: undefined, difficulty: undefined,
        latencyMs: totalLatency(results), name: task.name, ok: check.ok,
      }
      rows.push(row)
      options.onRow?.(row)
    }
  } finally { await options.agent.close() }
  return { kind: 'warmup', model: options.agent.model, rows, sandboxDirectory, totalLatencyMs: totalLatency(rows) }
}

/** Render a scorecard matching the warm-up playground's concise terminal report. */
export function formatWarmupReport(report: EvaluationReport): string {
  if (report.kind !== 'warmup') throw new Error('formatWarmupReport requires a warmup report')
  const sec = (ms: number) => `${(ms / 1_000).toFixed(1)}s`
  const passed = report.rows.filter(r => r.ok).length
  const failed = report.rows.filter(r => !r.ok).map(r => r.name)
  return [
    '',
    `  Xerxes eval playground — model: ${report.model}   sandbox: ${report.sandboxDirectory}`,
    '',
    ...report.rows.map(r => `  [${r.ok ? 'PASS' : 'FAIL'}] ${r.name.padEnd(14)} ${r.category.padEnd(8)} ${sec(r.latencyMs)}  ${r.detail}`),
    '',
    `  ${'-'.repeat(60)}`,
    `  SCORE: ${passed}/${report.rows.length} passed   (${Math.floor((100 * passed) / Math.max(1, report.rows.length))}%)   total ${sec(report.totalLatencyMs)}   model=${report.model}`,
    ...(failed.length === 0 ? [] : [`  failed: ${failed.join(', ')}`]),
    '',
  ].join('\n')
}

function lastResult(results: readonly EvaluationTurnResult[]): EvaluationTurnResult {
  const result = results.at(-1)
  if (result === undefined) throw new Error('task must have at least one turn result')
  return result
}

const totalLatency = (items: readonly { readonly latencyMs: number }[]): number => items.reduce((t, i) => t + i.latencyMs, 0)
