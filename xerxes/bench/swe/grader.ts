// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Hidden-test graders. Grading never trusts the agent's copy of the tests:
 * - private tasks: canonical visible tests are restored over the workspace FIRST, then the hidden
 *   tests are written, then the task's test command runs (same order as playground
 *   sweTasks.ts gradeSweTaskWorkspace).
 * - verified tasks: inside the official per-instance container, the model patch is applied, the
 *   test files are reset to `baseCommit`, the official test patch is applied, then the tests run.
 *   The container's own Python runs only inside the container; nothing here is Python.
 */

import { mkdir, writeFile } from 'node:fs/promises'
import { dirname, join, resolve } from 'node:path'

import type { PrivateTask, VerifiedTask } from './manifest.js'
import { safeRelativePath, type CommandResult, type CommandRunner, type TaskFile } from './types.js'

export interface GradeResult {
  readonly resolved: boolean
  readonly detail: string
  /** Test ids that failed (verified) or a short output tail (private). */
  readonly failures: readonly string[]
  readonly testWallMs: number
}

export async function writeTaskFiles(root: string, files: readonly TaskFile[]): Promise<void> {
  const base = resolve(root)
  for (const file of files) {
    const target = join(base, safeRelativePath(file.path, 'task file'))
    await mkdir(dirname(target), { recursive: true })
    await writeFile(target, file.content, 'utf8')
  }
}

const tail = (result: CommandResult): string[] =>
  `${result.stderr}\n${result.stdout}`.split('\n').map(l => l.trim()).filter(Boolean).slice(-5)

export async function gradePrivateTask(params: {
  readonly task: PrivateTask
  readonly workspaceDir: string
  readonly runCommand: CommandRunner
  readonly env: Readonly<Record<string, string>>
}): Promise<GradeResult> {
  const { task, workspaceDir } = params
  // 1. Restore canonical visible tests (undo any agent edits to them). 2. Inject hidden tests.
  await writeTaskFiles(workspaceDir, task.canonicalTests)
  await writeTaskFiles(workspaceDir, task.hiddenTests)
  const testPaths = [...task.canonicalTests, ...task.hiddenTests].map(f => `./${safeRelativePath(f.path, 'test file')}`)
  const result = await params.runCommand({
    argv: [...task.testCommand, ...testPaths],
    cwd: workspaceDir,
    env: params.env,
    timeoutMs: task.testTimeoutMs,
  })
  if (result.timedOut) return { resolved: false, detail: `tests timed out after ${task.testTimeoutMs}ms`, failures: [], testWallMs: result.wallMs }
  const resolved = result.exitCode === 0
  return {
    resolved,
    detail: resolved ? 'canonical + hidden tests passed' : `tests failed (exit ${result.exitCode})`,
    failures: resolved ? [] : tail(result),
    testWallMs: result.wallMs,
  }
}

// ---------------------------------------------------------------- partial score (private tasks)

export interface FileCounts { readonly passed: number; readonly failed: number }

export interface TestCounts {
  readonly passed: number
  readonly failed: number
  /** Unhandled errors between tests (e.g. a test file that fails to load). */
  readonly errors: number
  /** Per test file (path as bun prints it, without a leading `./`). */
  readonly byFile: Readonly<Record<string, FileCounts>>
}

/**
 * Parse `bun test` output (stdout + stderr). Totals come from the summary lines (` N pass`,
 * ` N fail`, ` N error(s)`) when present, otherwise from the `(pass)`/`(fail)` lines. Undefined when
 * the output holds no test result at all (crash before any test, killed before the summary).
 */
export function parseBunTestOutput(output: string): TestCounts | undefined {
  const byFile: Record<string, { passed: number; failed: number }> = {}
  let file: string | undefined
  let linePassed = 0, lineFailed = 0
  for (const raw of output.split('\n')) {
    // eslint-disable-next-line no-control-regex
    const line = raw.replace(/\x1b\[[0-9;]*m/g, '').trimEnd()
    const header = /^(\S.*\.(?:test|spec)\.[cm]?[jt]sx?):$/.exec(line)
    if (header !== null) {
      file = header[1]!.replace(/^\.\//, '')
      byFile[file] ??= { passed: 0, failed: 0 }
      continue
    }
    const status = /^\((pass|fail)\) /.exec(line)
    if (status === null) continue
    const counts = file === undefined ? undefined : byFile[file]
    if (status[1] === 'pass') { linePassed += 1; if (counts) counts.passed += 1 } else { lineFailed += 1; if (counts) counts.failed += 1 }
  }
  const summary = (label: RegExp): number | undefined => {
    const m = label.exec(output)
    return m === null ? undefined : Number(m[1])
  }
  const sumPass = summary(/^\s*(\d+) pass\s*$/m)
  const sumFail = summary(/^\s*(\d+) fail\s*$/m)
  const errors = summary(/^\s*(\d+) errors?\s*$/m) ?? 0
  if (sumPass === undefined && sumFail === undefined && linePassed + lineFailed === 0) return undefined
  return { passed: sumPass ?? linePassed, failed: sumFail ?? lineFailed, errors, byFile }
}

export interface ScoreResult {
  readonly passed: number
  /** Denominator: the gold solution's test count when known, never less than passed + failed. */
  readonly total: number
  readonly hiddenPassed: number
  readonly hiddenTotal: number
  readonly errors: number
  readonly exitCode: number
  readonly timedOut: boolean
  readonly parsed: boolean
  readonly testWallMs: number
}

export interface ExpectedTotals { readonly total: number; readonly hiddenTotal: number }

/**
 * Partial score: tests passed / total on a final workspace, with the same restore order and test
 * command as gradePrivateTask (canonical tests restored, hidden tests injected). Makes no model call.
 * Pass `expected` (from goldTestTotals) so a workspace that breaks a test file cannot shrink its denominator.
 */
export async function scorePrivateTask(params: {
  readonly task: PrivateTask
  readonly workspaceDir: string
  readonly runCommand: CommandRunner
  readonly env: Readonly<Record<string, string>>
  readonly expected?: ExpectedTotals
}): Promise<ScoreResult> {
  const { task, workspaceDir } = params
  await writeTaskFiles(workspaceDir, task.canonicalTests)
  await writeTaskFiles(workspaceDir, task.hiddenTests)
  const testPaths = [...task.canonicalTests, ...task.hiddenTests].map(f => `./${safeRelativePath(f.path, 'test file')}`)
  const result = await params.runCommand({ argv: [...task.testCommand, ...testPaths], cwd: workspaceDir, env: params.env, timeoutMs: task.testTimeoutMs })
  const counts = parseBunTestOutput(`${result.stdout}\n${result.stderr}`)
  const hiddenPaths = new Set(task.hiddenTests.map(f => safeRelativePath(f.path, 'test file')))
  let hiddenPassed = 0, hiddenSeen = 0
  for (const [path, c] of Object.entries(counts?.byFile ?? {})) {
    if (!hiddenPaths.has(path)) continue
    hiddenPassed += c.passed; hiddenSeen += c.passed + c.failed
  }
  const passed = counts?.passed ?? 0
  return {
    passed,
    total: Math.max(params.expected?.total ?? 0, passed + (counts?.failed ?? 0)),
    hiddenPassed,
    hiddenTotal: Math.max(params.expected?.hiddenTotal ?? 0, hiddenSeen),
    errors: counts?.errors ?? 0,
    exitCode: result.exitCode,
    timedOut: result.timedOut,
    parsed: counts !== undefined,
    testWallMs: result.wallMs,
  }
}

/** Run the gold solution (repo + reference files) in `scratchDir` and return its test counts; throws unless gold passes everything. */
export async function goldTestTotals(params: {
  readonly task: PrivateTask
  readonly scratchDir: string
  readonly runCommand: CommandRunner
  readonly env: Readonly<Record<string, string>>
}): Promise<ExpectedTotals> {
  const { task } = params
  if (task.referenceFiles === undefined || task.referenceFiles.length === 0) throw new Error(`task ${task.id} has no reference solution`)
  await writeTaskFiles(params.scratchDir, task.repoFiles)
  await writeTaskFiles(params.scratchDir, task.referenceFiles)
  const score = await scorePrivateTask({ task, workspaceDir: params.scratchDir, runCommand: params.runCommand, env: params.env })
  if (!score.parsed || score.exitCode !== 0 || score.passed !== score.total || score.total === 0) {
    throw new Error(`gold for ${task.id} does not pass cleanly (exit ${score.exitCode}, ${score.passed}/${score.total})`)
  }
  return { total: score.total, hiddenTotal: score.hiddenTotal }
}

/** POSIX single-quote for the script run by the container's own shell. */
export const shellQuote = (value: string): string =>
  /^[A-Za-z0-9_/.=:,@+-]+$/.test(value) ? value : `'${value.replaceAll("'", `'\\''`)}'`

export interface ContainerOptions {
  readonly docker?: string
  /** Containers run without network by default. */
  readonly network?: string
  readonly platform?: string
}

/** argv to grade a verified task: `<dir>` must contain model.patch and test.patch. */
export function verifiedGradeCommand(task: VerifiedTask, patchDir: string, options: ContainerOptions = {}): string[] {
  const script = [
    'set -u',
    'cd /testbed',
    'if [ -s /bench/model.patch ]; then git apply --whitespace=nowarn /bench/model.patch || { echo BENCH_MODEL_PATCH_FAILED; exit 3; }; fi',
    `git checkout ${shellQuote(task.baseCommit)} -- ${task.testFiles.map(shellQuote).join(' ')} 2>/dev/null || true`,
    'git apply --whitespace=nowarn /bench/test.patch || { echo BENCH_TEST_PATCH_FAILED; exit 4; }',
    task.testCommand.map(shellQuote).join(' '),
  ].join('\n')
  return [
    options.docker ?? 'docker', 'run', '--rm',
    '--network', options.network ?? 'none',
    ...(options.platform === undefined ? [] : ['--platform', options.platform]),
    '-v', `${resolve(patchDir)}:/bench:ro`,
    task.image, 'bash', '-c', script,
  ]
}

/** argv sequence that copies /testbed out of the instance image into a local workspace for the harness. */
export function verifiedWorkspaceCommands(task: VerifiedTask, workspaceDir: string, containerName: string, options: ContainerOptions = {}): string[][] {
  const docker = options.docker ?? 'docker'
  return [
    [docker, 'create', '--name', containerName, ...(options.platform === undefined ? [] : ['--platform', options.platform]), task.image],
    [docker, 'cp', `${containerName}:/testbed/.`, resolve(workspaceDir)],
    [docker, 'rm', '-f', containerName],
  ]
}

/**
 * Decide pass/fail per test id from pytest `-rA` summary lines (`PASSED <id>`) or Django
 * verbosity-2 lines (`<id> ... ok`). Heuristic by nature; see graderConfidence.
 */
export function parseTestStatuses(output: string, ids: readonly string[]): Map<string, boolean> {
  const lines = output.split('\n').map(l => l.trim())
  const statuses = new Map<string, boolean>()
  for (const id of ids) {
    const passed = lines.some(line =>
      line === `PASSED ${id}` || line.startsWith(`PASSED ${id} `)
      || (line.startsWith(`${id} `) && /\.\.\. ok$/.test(line)))
    statuses.set(id, passed)
  }
  return statuses
}

export async function gradeVerifiedTask(params: {
  readonly task: VerifiedTask
  readonly modelPatch: string
  readonly patchDir: string
  readonly runCommand: CommandRunner
  readonly env: Readonly<Record<string, string>>
  readonly container?: ContainerOptions
}): Promise<GradeResult> {
  const { task } = params
  await mkdir(params.patchDir, { recursive: true })
  await writeFile(join(params.patchDir, 'model.patch'), params.modelPatch, 'utf8')
  await writeFile(join(params.patchDir, 'test.patch'), task.testPatch, 'utf8')
  const result = await params.runCommand({
    argv: verifiedGradeCommand(task, params.patchDir, params.container),
    cwd: params.patchDir,
    env: params.env,
    timeoutMs: task.testTimeoutMs,
  })
  const output = `${result.stdout}\n${result.stderr}`
  if (result.timedOut) return { resolved: false, detail: `tests timed out after ${task.testTimeoutMs}ms`, failures: [], testWallMs: result.wallMs }
  if (output.includes('BENCH_MODEL_PATCH_FAILED')) return { resolved: false, detail: 'model patch did not apply', failures: [], testWallMs: result.wallMs }
  if (output.includes('BENCH_TEST_PATCH_FAILED')) return { resolved: false, detail: 'official test patch did not apply (grader problem, not a model failure)', failures: [], testWallMs: result.wallMs }
  const statuses = parseTestStatuses(output, [...task.failToPass, ...task.passToPass])
  const failures = [...statuses].filter(([, ok]) => !ok).map(([id]) => id)
  const resolved = failures.length === 0
  const f2pFailed = task.failToPass.filter(id => statuses.get(id) !== true).length
  return {
    resolved,
    detail: resolved
      ? `all ${task.failToPass.length} FAIL_TO_PASS and ${task.passToPass.length} PASS_TO_PASS passed${task.graderConfidence === 'heuristic' ? ' (heuristic grader)' : ''}`
      : `${f2pFailed} FAIL_TO_PASS and ${failures.length - f2pFailed} PASS_TO_PASS not passing`,
    failures,
    testWallMs: result.wallMs,
  }
}
