// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { scoreRuns } from '../bench/swe/cli.js'
import { goldTestTotals, parseBunTestOutput, scorePrivateTask, writeTaskFiles } from '../bench/swe/grader.js'
import { loadPrivateTaskDir, type PrivateTask } from '../bench/swe/manifest.js'
import type { RunRecord } from '../bench/swe/runner.js'
import { ZERO_USAGE, bunCommandRunner, type CommandRunner } from '../bench/swe/types.js'

async function withTemp<T>(fn: (dir: string) => Promise<T>): Promise<T> {
  const dir = await mkdtemp(join(tmpdir(), 'bench-score-test-'))
  try { return await fn(dir) } finally { await rm(dir, { recursive: true, force: true }) }
}

const BUN_OUTPUT = [
  'bun test v1.4.5 (a7733435c)',
  '',
  'test/baseline.test.ts:',
  '(pass) stores and returns values [0.10ms]',
  '',
  'test/repro.test.ts:',
  '(fail) get refreshes recency [0.20ms]',
  '',
  'test/__holdout__/lru.holdout.test.ts:',
  '\u001b[32m(pass)\u001b[0m holdout one',
  '(fail) holdout two',
  '',
  ' 2 pass',
  ' 2 fail',
  ' 1 error',
  ' 9 expect() calls',
  'Ran 4 tests across 3 files. [3.00ms]',
].join('\n')

test('parseBunTestOutput reads the summary, per-file counts, ANSI colour and errors', () => {
  const counts = parseBunTestOutput(BUN_OUTPUT)!
  expect(counts).toMatchObject({ passed: 2, failed: 2, errors: 1 })
  expect(counts.byFile).toEqual({
    'test/baseline.test.ts': { passed: 1, failed: 0 },
    'test/repro.test.ts': { passed: 0, failed: 1 },
    'test/__holdout__/lru.holdout.test.ts': { passed: 1, failed: 1 },
  })
  // No summary: fall back to the status lines.
  expect(parseBunTestOutput('test/a.test.ts:\n(pass) x\n(fail) y\n')).toMatchObject({ passed: 1, failed: 1, errors: 0 })
  // Crash before any test.
  expect(parseBunTestOutput('error: Cannot find module "./nope"\n')).toBeUndefined()
})

const fakeTask = (): PrivateTask => ({
  kind: 'private', id: 'fake', prompt: 'p',
  repoFiles: [{ path: 'src/a.ts', content: 'bug\n' }],
  canonicalTests: [{ path: 'test/repro.test.ts', content: 'canonical\n' }],
  hiddenTests: [{ path: 'test/__holdout__/lru.holdout.test.ts', content: 'hidden\n' }],
  testCommand: ['bun', 'test'], testTimeoutMs: 1_000,
  referenceFiles: [{ path: 'src/a.ts', content: 'gold\n' }],
})

test('scorePrivateTask restores tests, uses the grader argv, and keeps the gold denominator', async () => withTemp(async dir => {
  await mkdir(join(dir, 'test'), { recursive: true })
  await writeFile(join(dir, 'test', 'repro.test.ts'), 'weakened by agent\n')
  let argv: readonly string[] = []
  let canonicalAtRun = ''
  const runner: CommandRunner = async spec => {
    argv = spec.argv
    canonicalAtRun = await readFile(join(dir, 'test', 'repro.test.ts'), 'utf8')
    // The workspace broke one file, so only 1 test is reported at all.
    return { exitCode: 1, stdout: '', stderr: 'test/repro.test.ts:\n(pass) a\n\n 1 pass\n 0 fail\n 1 error\n', timedOut: false, wallMs: 2 }
  }
  const score = await scorePrivateTask({ task: fakeTask(), workspaceDir: dir, runCommand: runner, env: {}, expected: { total: 5, hiddenTotal: 2 } })
  expect(argv).toEqual(['bun', 'test', './test/repro.test.ts', './test/__holdout__/lru.holdout.test.ts'])
  expect(canonicalAtRun).toBe('canonical\n')
  expect(score).toMatchObject({ passed: 1, total: 5, hiddenPassed: 0, hiddenTotal: 2, errors: 1, exitCode: 1, parsed: true })
}))

test('goldTestTotals refuses a gold solution that does not pass cleanly', async () => withTemp(async dir => {
  const failing: CommandRunner = async () => ({ exitCode: 1, stdout: '', stderr: '(pass) a\n(fail) b\n 1 pass\n 1 fail\n', timedOut: false, wallMs: 1 })
  await expect(goldTestTotals({ task: fakeTask(), scratchDir: dir, runCommand: failing, env: {} })).rejects.toThrow('does not pass cleanly')
  const noRef: PrivateTask = { ...fakeTask(), referenceFiles: [] }
  await expect(goldTestTotals({ task: noRef, scratchDir: dir, runCommand: failing, env: {} })).rejects.toThrow('no reference solution')
}))

test('scoreRuns on a real Tier 1 task: gold is full marks, the buggy repo is not, workspaces stay untouched', async () => withTemp(async dir => {
  const task = await loadPrivateTaskDir(join(import.meta.dir, '../bench/swe/tasks/lru-get-recency'))
  const record = (runId: string): RunRecord => ({
    runId, taskId: task.id, arm: 'a', seed: 1, resolved: false, skipped: false, gradeDetail: '', outcome: 'completed', exitCode: 0,
    wallMs: 0, testWallMs: 0, toolCalls: 0, toolErrors: 0, modelCalls: 0, usage: ZERO_USAGE, costUsd: 0, capRejections: 0, estimatedUsageCalls: 0,
  })
  const runs = join(dir, 'runs')
  await writeTaskFiles(join(runs, 'buggy', 'workspace'), task.repoFiles)
  await writeTaskFiles(join(runs, 'fixed', 'workspace'), task.repoFiles)
  await writeTaskFiles(join(runs, 'fixed', 'workspace'), task.referenceFiles!)
  const skipped = { ...record('never'), skipped: true }
  const scores = await scoreRuns({ records: [record('buggy'), record('fixed'), skipped], tasks: [task], runsDir: runs, runCommand: bunCommandRunner, scratchRoot: dir })
  expect(scores.map(s => s.runId)).toEqual(['buggy', 'fixed'])
  const [buggy, fixed] = scores
  expect(fixed!.parsed).toBeTrue()
  expect(fixed!.passed).toBe(fixed!.total)
  expect(fixed!.score).toBe(1)
  expect(buggy!.total).toBe(fixed!.total)
  expect(buggy!.passed).toBeLessThan(buggy!.total)
  expect(buggy!.hiddenTotal).toBe(fixed!.hiddenTotal)
  // Scoring ran on copies: the hidden test was never written into the run's own workspace.
  expect(await Bun.file(join(runs, 'buggy', 'workspace', 'test', '__holdout__', 'lru.holdout.test.ts')).exists()).toBeFalse()
}), 60_000)
