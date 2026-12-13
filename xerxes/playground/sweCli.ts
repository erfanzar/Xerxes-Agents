// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { resolve } from 'node:path'

import {
  cliWriters,
  errorMessage,
  parseStandardSuiteCliOptions,
  type StandardSuiteCliDependencies,
  type StandardSuiteCliOptions,
} from './cliCommon.js'
import { formatSweReport } from './sweMetrics.js'
import { createNativeSweTasks, runSweBenchmark, type NativeSweTask, type SweTaskSolver } from './sweTasks.js'

export const SWE_EVAL_CLI_USAGE = [
  'Usage: bun playground/sweCli.ts --transport <module> [options]',
  '',
  'Options:',
  '  -v, --verbose             Print each completed task row as the benchmark runs.',
  '  -k, --keyword <text>      Run only SWE task IDs or categories containing <text>.',
  '  --json                    Print the structured JSON report instead of the text scorecard.',
  '  --transport <module>      Bun module exporting createEvaluationSessionPort(context).',
  "  --profile-dir <directory> Copy only this directory's profiles.json into the private run home.",
  '  --run-root <directory>    Parent directory for isolated per-task homes and workspaces.',
  '  -h, --help                Print this help.',
  '',
  'The SWE suite provisions each multi-file TypeScript bugfix into an isolated workspace',
  'with visible failing reproduction tests, withholds hidden holdout regression tests until',
  'post-turn grading, and computes all 5 Core SWE KPIs.',
].join('\n')

export interface SweCliOptions extends StandardSuiteCliOptions {
  readonly json: boolean
}

export interface SweCliDependencies extends StandardSuiteCliDependencies {
  readonly solver?: SweTaskSolver
  readonly tasks?: readonly NativeSweTask[]
}

export function parseSweCliOptions(args: readonly string[]): SweCliOptions {
  const { extraFlag: json, ...options } = parseStandardSuiteCliOptions(args, resolve(process.cwd(), '.xerxes', 'swe-evaluations'), '--json')
  return { ...options, json }
}

export async function runSweCli(args: readonly string[], dependencies: SweCliDependencies = {}): Promise<number> {
  const { write, writeError } = cliWriters(dependencies)
  let options: SweCliOptions
  try { options = parseSweCliOptions(args) } catch (error) {
    await writeError(`swe eval: ${errorMessage(error)}\n\n${SWE_EVAL_CLI_USAGE}\n`)
    return 2
  }
  if (options.help) { await write(`${SWE_EVAL_CLI_USAGE}\n`); return 0 }
  if (dependencies.solver === undefined && dependencies.createSessionPort === undefined && options.transportModule === undefined) {
    await writeError(`swe eval: --transport <module> is required\n\n${SWE_EVAL_CLI_USAGE}\n`)
    return 2
  }
  try {
    const report = await runSweBenchmark({
      runRoot: options.runRoot,
      tasks: dependencies.tasks ?? createNativeSweTasks(),
      ...(options.keyword === undefined ? {} : { keyword: options.keyword }),
      ...(options.profileSourceDirectory === undefined ? {} : { profileSourceDirectory: options.profileSourceDirectory }),
      ...(options.transportModule === undefined ? {} : { transportModule: options.transportModule }),
      ...(dependencies.createSessionPort === undefined ? {} : { createSessionPort: dependencies.createSessionPort }),
      ...(dependencies.solver === undefined ? {} : { solver: dependencies.solver }),
      ...(dependencies.createIsolation === undefined ? {} : { createIsolation: dependencies.createIsolation }),
      ...(options.verbose && !options.json ? {
        onTaskComplete: async record => {
          await write(`  · [${record.resolved ? 'PASS' : 'FAIL'}] ${record.taskId} (${record.wallMs}ms) — ${record.detail}\n`)
        },
      } : {}),
    })
    await write(options.json ? `${JSON.stringify(report, null, 2)}\n` : `${formatSweReport(report)}\n`)
    return report.metrics.resolvedCount === report.metrics.totalTasks ? 0 : 1
  } catch (error) {
    await writeError(`swe eval: ${errorMessage(error)}\n`)
    return 1
  }
}

export async function sweMain(args: readonly string[] = process.argv.slice(2)): Promise<number> {
  return runSweCli(args)
}

if (import.meta.main) process.exitCode = await sweMain()
