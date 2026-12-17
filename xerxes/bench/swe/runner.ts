// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Sweep runner. Every task x arm x seed gets its own run directory with a fresh workspace,
 * a private HOME, a prompt file outside the workspace and a dedicated proxy route, so runs share
 * nothing. Loop order is seed -> task -> arm, so a dollar-cap stop cuts every arm at the same place.
 * Processes, the proxy and the clock are injected ports; tests drive the whole runner offline.
 */

import { mkdir, rm, writeFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'

import type { AdapterRunContext, HarnessAdapter, ProviderApi } from './adapters.js'
import { gradePrivateTask, gradeVerifiedTask, verifiedWorkspaceCommands, writeTaskFiles, type ContainerOptions, type GradeResult } from './grader.js'
import { renderTaskPrompt, type BenchTask } from './manifest.js'
import type { MeteringProxyCore } from './proxy.js'
import { ZERO_USAGE, capText, errorMessage, type CommandRunner, type TokenUsage } from './types.js'

export interface ProxyPort {
  readonly core: MeteringProxyCore
  baseUrlFor(runId: string): string
}

export interface SweepOptions {
  readonly tasks: readonly BenchTask[]
  readonly arms: readonly HarnessAdapter[]
  readonly seeds: number
  readonly workRoot: string
  readonly proxy: ProxyPort
  readonly runCommand: CommandRunner
  readonly provider: ProviderApi
  readonly model: string
  readonly maxCallsPerRun: number
  readonly harnessTimeoutMs: number
  /** Model context window in tokens (`--context-window`). Passed to every arm's prepare(); undefined keeps each harness's default. */
  readonly contextWindow?: number
  readonly container?: ContainerOptions
  /** Delete each run's workspace after grading (default false: keep for inspection). */
  readonly cleanWorkspaces?: boolean
  /** Opt-in: have the proxy write each model call (redacted) to `<runDir>/calls/NNN.json`. Default false. */
  readonly logCalls?: boolean
  readonly now?: () => number
  readonly onRecord?: (record: RunRecord) => void | Promise<void>
}

export interface RunRecord {
  readonly runId: string
  readonly taskId: string
  readonly arm: string
  readonly seed: number
  readonly resolved: boolean
  /** True when the run never started because the sweep was stopped (cap) earlier. */
  readonly skipped: boolean
  readonly gradeDetail: string
  readonly outcome: string
  readonly exitCode: number | null
  readonly wallMs: number
  readonly testWallMs: number
  readonly toolCalls: number
  readonly toolErrors: number
  /** Metered by the proxy (source of truth). */
  readonly modelCalls: number
  readonly usage: TokenUsage
  readonly costUsd: number
  readonly capRejections: number
  readonly estimatedUsageCalls: number
  /** Raw per-run diagnostics on disk; absent when the harness never ran. */
  readonly artifacts?: RunArtifacts
  readonly error?: string
}

export interface RunArtifacts {
  /** `harness.jsonl` when stdout is JSON lines, otherwise `harness.stdout`; capped at ARTIFACT_MAX_BYTES. */
  readonly harnessStdout: string
  readonly harnessStderr: string
  /** Present only with `logCalls`: directory of redacted NNN.json proxy call logs. */
  readonly callsDir?: string
}

const runIdFor = (taskId: string, arm: string, seed: number): string =>
  `${taskId}.${arm}.s${seed}`.replace(/[^A-Za-z0-9._-]/g, '_').replace(/^[^A-Za-z0-9]+/, 'r')

/** Child env for git and tests: allow-listed, no GIT_* from the parent, hooks disabled per call. */
export function toolEnv(homeDir: string): Record<string, string> {
  return {
    PATH: process.env.PATH ?? '/usr/local/bin:/usr/bin:/bin',
    HOME: homeDir,
    TMPDIR: process.env.TMPDIR ?? '/tmp',
    LANG: process.env.LANG ?? 'C.UTF-8',
    CI: '1',
    NO_COLOR: '1',
  }
}

const GIT = ['git', '-c', 'core.hooksPath=/dev/null', '-c', 'user.name=xerxes-bench', '-c', 'user.email=bench@localhost', '-c', 'commit.gpgsign=false']

async function mustRun(runCommand: CommandRunner, argv: readonly string[], cwd: string, env: Record<string, string>, timeoutMs = 120_000): Promise<string> {
  const result = await runCommand({ argv, cwd, env, timeoutMs })
  if (result.exitCode !== 0) throw new Error(`${argv.slice(0, 3).join(' ')} failed (exit ${result.exitCode}): ${result.stderr.trim().slice(0, 300)}`)
  return result.stdout
}

function skippedRecord(runId: string, taskId: string, arm: string, seed: number, reason: string): RunRecord {
  return {
    runId, taskId, arm, seed, resolved: false, skipped: true, gradeDetail: 'not run', outcome: 'skipped', exitCode: null,
    wallMs: 0, testWallMs: 0, toolCalls: 0, toolErrors: 0, modelCalls: 0, usage: ZERO_USAGE, costUsd: 0, capRejections: 0, estimatedUsageCalls: 0,
    error: reason,
  }
}

async function runOne(options: SweepOptions, task: BenchTask, arm: HarnessAdapter, seed: number): Promise<RunRecord> {
  const now = options.now ?? Date.now
  const runId = runIdFor(task.id, arm.id, seed)
  const runDir = join(resolve(options.workRoot), runId)
  const workspaceDir = join(runDir, 'workspace')
  const homeDir = join(runDir, 'home')
  const promptFile = join(runDir, 'prompt.md')
  await rm(runDir, { recursive: true, force: true })
  await Promise.all([mkdir(workspaceDir, { recursive: true }), mkdir(homeDir, { recursive: true })])
  const env = toolEnv(homeDir)
  const started = now()
  let outcome = 'error'
  let exitCode: number | null = null
  let toolCalls = 0
  let toolErrors = 0
  let grade: GradeResult = { resolved: false, detail: 'not graded', failures: [], testWallMs: 0 }
  let error: string | undefined
  let artifacts: RunArtifacts | undefined
  const callsDir = options.logCalls === true ? join(runDir, 'calls') : undefined
  try {
    // 1. Materialize the repository the agent sees, committed as a clean baseline.
    if (task.kind === 'private') {
      await writeTaskFiles(workspaceDir, task.repoFiles)
      await mustRun(options.runCommand, [...GIT, 'init', '-q'], workspaceDir, env)
      await mustRun(options.runCommand, [...GIT, 'add', '-A'], workspaceDir, env)
      await mustRun(options.runCommand, [...GIT, 'commit', '-q', '-m', 'task baseline'], workspaceDir, env)
    } else {
      for (const argv of verifiedWorkspaceCommands(task, workspaceDir, `bench-${runId}`, options.container)) {
        await mustRun(options.runCommand, argv, runDir, env, 600_000)
      }
    }
    const promptText = renderTaskPrompt(task)
    await writeFile(promptFile, promptText, 'utf8')

    // 2. Run the harness through its own metered proxy route.
    options.proxy.core.registerRun(runId, { maxCalls: options.maxCallsPerRun }, ...(callsDir === undefined ? [] : [{ callLogDir: callsDir }]))
    const ctx: AdapterRunContext = {
      runId, workspaceDir, homeDir, promptFile, promptText,
      proxyBaseUrl: options.proxy.baseUrlFor(runId),
      provider: options.provider, model: options.model,
      maxCalls: options.maxCallsPerRun, timeoutMs: options.harnessTimeoutMs,
      ...(options.contextWindow === undefined ? {} : { contextWindow: options.contextWindow }),
    }
    const spec = await arm.prepare(ctx)
    const result = await options.runCommand(spec)
    await options.proxy.core.drain()
    const stdoutPath = join(runDir, /^\s*\{/.test(result.stdout) ? 'harness.jsonl' : 'harness.stdout')
    const stderrPath = join(runDir, 'harness.stderr')
    await Promise.all([writeFile(stdoutPath, capText(result.stdout), 'utf8'), writeFile(stderrPath, capText(result.stderr), 'utf8')])
    artifacts = { harnessStdout: stdoutPath, harnessStderr: stderrPath, ...(callsDir === undefined ? {} : { callsDir }) }
    exitCode = result.exitCode
    const trace = arm.parse(result)
    outcome = trace.outcome ?? (result.exitCode === 0 ? 'completed' : 'error')
    toolCalls = trace.toolCalls.length
    toolErrors = trace.toolCalls.filter(t => !t.ok).length

    // 3. Grade against tests the agent never controlled.
    if (task.kind === 'private') {
      grade = await gradePrivateTask({ task, workspaceDir, runCommand: options.runCommand, env })
    } else {
      await mustRun(options.runCommand, [...GIT, 'add', '-A'], workspaceDir, env)
      const modelPatch = await mustRun(options.runCommand, [...GIT, 'diff', '--cached', '--binary', 'HEAD'], workspaceDir, env)
      grade = await gradeVerifiedTask({ task, modelPatch, patchDir: join(runDir, 'patches'), runCommand: options.runCommand, env, ...(options.container === undefined ? {} : { container: options.container }) })
    }
  } catch (caught) {
    error = errorMessage(caught)
  }
  const ledger = options.proxy.core.ledger(runId)
  if (options.cleanWorkspaces === true) await rm(workspaceDir, { recursive: true, force: true })
  return {
    runId, taskId: task.id, arm: arm.id, seed,
    resolved: error === undefined && grade.resolved, skipped: false,
    gradeDetail: grade.detail, outcome, exitCode,
    wallMs: Math.round(now() - started), testWallMs: grade.testWallMs,
    toolCalls, toolErrors,
    modelCalls: ledger?.calls ?? 0, usage: ledger?.usage ?? ZERO_USAGE, costUsd: ledger?.costUsd ?? 0,
    capRejections: ledger?.rejected ?? 0, estimatedUsageCalls: ledger?.estimatedCalls ?? 0,
    ...(artifacts === undefined ? {} : { artifacts }),
    ...(error === undefined ? {} : { error }),
  }
}

export async function runSweep(options: SweepOptions): Promise<RunRecord[]> {
  if (!Number.isSafeInteger(options.seeds) || options.seeds < 1) throw new Error('seeds must be a positive integer')
  if (options.contextWindow !== undefined && (!Number.isSafeInteger(options.contextWindow) || options.contextWindow < 1)) {
    throw new Error('contextWindow must be a positive integer')
  }
  if (options.arms.length === 0) throw new Error('at least one arm is required')
  const records: RunRecord[] = []
  for (let seed = 1; seed <= options.seeds; seed += 1) {
    for (const task of options.tasks) {
      for (const arm of options.arms) {
        const stopped = options.proxy.core.stoppedReason()
        const record = stopped === undefined
          ? await runOne(options, task, arm, seed)
          : skippedRecord(runIdFor(task.id, arm.id, seed), task.id, arm.id, seed, `sweep stopped: ${stopped}`)
        records.push(record)
        await options.onRecord?.(record)
      }
    }
  }
  return records
}
