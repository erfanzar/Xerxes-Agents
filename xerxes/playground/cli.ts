// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import {
  formatVerboseStep,
  parseStandardSuiteCliOptions,
  runStandardSuiteCli,
  type StandardSuiteCliDependencies,
  type StandardSuiteCliOptions,
} from './cliCommon.js'
import { BunWorkspaceModuleEvaluator } from './evaluator.js'
import { formatWarmupReport, runWarmupSuite } from './warmup.js'

export const WARMUP_EVAL_CLI_USAGE = [
  'Usage: bun playground/cli.ts --transport <module> [options]',
  '',
  'Options:',
  '  -v, --verbose             Print every prompt and normalized reply while the suite runs.',
  '  -k, --keyword <text>      Run only warm-up task names containing <text>.',
  '  --transport <module>      Bun module exporting createEvaluationSessionPort(context).',
  "  --profile-dir <directory> Copy only this directory's profiles.json into the private run home.",
  '  --run-root <directory>    Parent directory for isolated run homes and workspaces.',
  '  -h, --help                Print this help.',
  '',
  'The transport module owns runtime/provider construction. Its factory receives:',
  '  { homeDirectory, runDirectory, workspaceDirectory }',
  'and must return an EvaluationSessionPort. The CLI never starts Python, changes',
  'XERXES_HOME, or discovers provider credentials on its own.',
].join('\n')

export type WarmupCliOptions = StandardSuiteCliOptions
export type WarmupCliDependencies = StandardSuiteCliDependencies

/** Parse standalone warm-up CLI arguments without loading a runtime or provider. */
export function parseWarmupCliOptions(args: readonly string[]): WarmupCliOptions {
  const { extraFlag: _, ...options } = parseStandardSuiteCliOptions(args)
  return options
}

/** Run the normal eight-task native warm-up suite and return a process-style exit code. */
export async function runWarmupCli(args: readonly string[], dependencies: WarmupCliDependencies = {}): Promise<number> {
  return runStandardSuiteCli({
    args,
    dependencies,
    label: 'warmup eval',
    usage: WARMUP_EVAL_CLI_USAGE,
    parse: parseWarmupCliOptions,
    execute: async (options, agent, context, write) => {
      const report = await runWarmupSuite({
        agent,
        ...(options.keyword === undefined ? {} : { keyword: options.keyword }),
        moduleEvaluator: new BunWorkspaceModuleEvaluator(),
        ...(options.verbose ? { onStep: async s => { await write(formatVerboseStep(s.task.name, s.prompt, s.result, 60, 120)) } } : {}),
        sandboxDirectory: context.workspaceDirectory,
      })
      await write(formatWarmupReport(report))
      return report.rows.every(row => row.ok)
    },
  })
}

/** Standalone Bun entry point. */
export async function main(args: readonly string[] = process.argv.slice(2)): Promise<number> {
  return runWarmupCli(args)
}

if (import.meta.main) process.exitCode = await main()
