// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import {
  formatVerboseStep,
  parseStandardSuiteCliOptions,
  runStandardSuiteCli,
  type StandardSuiteCliDependencies,
  type StandardSuiteCliOptions,
} from './cliCommon.js'
import { formatHardReport, runHardSuite, type NativeHardTask } from './hard.js'
import { createNativeHardTasks } from './hardTasks.js'

export const HARD_EVAL_CLI_USAGE = [
  'Usage: bun playground/hardCli.ts --transport <module> [options]',
  '',
  'Options:',
  '  -v, --verbose             Print every prompt and normalized reply while the suite runs.',
  '  -k, --keyword <text>      Run only hard task names containing <text>.',
  '  --transport <module>      Bun module exporting createEvaluationSessionPort(context).',
  "  --profile-dir <directory> Copy only this directory's profiles.json into the private run home.",
  '  --run-root <directory>    Parent directory for isolated run homes and task workspaces.',
  '  -h, --help                Print this help.',
  '',
  'The transport module owns runtime/provider construction. The hard suite itself',
  'uses only TypeScript task fixtures, typed graders, and Bun behavioral probes.',
].join('\n')

export type HardCliOptions = StandardSuiteCliOptions

export interface HardCliDependencies extends StandardSuiteCliDependencies {
  readonly tasks?: readonly NativeHardTask[]
}

/** Parse hard-evaluation CLI flags without loading a runtime, profile, or provider. */
export function parseHardCliOptions(args: readonly string[]): HardCliOptions {
  const { extraFlag: _, ...options } = parseStandardSuiteCliOptions(args)
  return options
}

/** Run the full native hard battery and return a process-style exit code. */
export async function runHardCli(args: readonly string[], dependencies: HardCliDependencies = {}): Promise<number> {
  return runStandardSuiteCli({
    args,
    dependencies,
    label: 'hard eval',
    usage: HARD_EVAL_CLI_USAGE,
    parse: parseHardCliOptions,
    execute: async (options, agent, context, write) => {
      const report = await runHardSuite({
        agent,
        ...(options.keyword === undefined ? {} : { keyword: options.keyword }),
        ...(options.verbose ? { onStep: async s => { await write(formatVerboseStep(s.task.name, s.prompt, s.result, 70, 140)) } } : {}),
        sandboxDirectory: context.workspaceDirectory,
        tasks: dependencies.tasks ?? createNativeHardTasks(),
      })
      await write(formatHardReport(report))
      return report.rows.every(row => row.ok)
    },
  })
}

/** Standalone Bun hard-evaluation entry point. */
export async function hardMain(args: readonly string[] = process.argv.slice(2)): Promise<number> {
  return runHardCli(args)
}

if (import.meta.main) process.exitCode = await hardMain()
