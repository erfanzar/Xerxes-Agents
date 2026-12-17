// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Task manifest schema and loaders.
 *
 * Two task kinds share one manifest:
 * - `verified`: SWE-bench-Verified-style instances graded inside the official per-instance
 *   container image (the task's own Python runs only inside that container, never in this repo).
 * - `private`: a task directory with visible repo files, canonical copies of the visible tests
 *   (restored before grading) and hidden tests that the agent never sees.
 */

import { mkdir, readFile, readdir, writeFile } from 'node:fs/promises'
import { dirname, join, resolve } from 'node:path'

import type { NativeSweTask } from '../../playground/sweTasks.js'
import { SAFE_ID, isRecord, safeRelativePath, type TaskFile } from './types.js'

/** Fixture files are stored with this suffix so `bun test` and `tsc` never pick them up in place. */
export const FIXTURE_SUFFIX = '.fixture'
const DEFAULT_TEST_TIMEOUT_MS = 120_000

export interface PrivateTask {
  readonly kind: 'private'
  readonly id: string
  readonly difficulty?: string
  readonly prompt: string
  /** Everything the agent may see, including visible tests. */
  readonly repoFiles: readonly TaskFile[]
  /** Canonical copies of visible test files; restored over the agent's workspace before grading. */
  readonly canonicalTests: readonly TaskFile[]
  /** Withheld until grading. */
  readonly hiddenTests: readonly TaskFile[]
  /** argv prefix; test file paths are appended. Runs with cwd = workspace. */
  readonly testCommand: readonly string[]
  readonly testTimeoutMs: number
  readonly groundTruthFiles?: readonly string[]
  /** Gold solution files (overlaid on repo/ they must resolve the task). Never given to the agent. */
  readonly referenceFiles?: readonly TaskFile[]
}

export interface VerifiedTask {
  readonly kind: 'verified'
  readonly id: string
  readonly repo: string
  readonly baseCommit: string
  readonly image: string
  readonly problemStatement: string
  readonly testPatch: string
  readonly failToPass: readonly string[]
  readonly passToPass: readonly string[]
  /** Files touched by the test patch; reset to `baseCommit` before the test patch is applied. */
  readonly testFiles: readonly string[]
  /** argv run inside the container at /testbed. */
  readonly testCommand: readonly string[]
  /** `heuristic` when the test command was derived by `importVerifiedRows` and not checked by hand. */
  readonly graderConfidence: 'manual' | 'heuristic'
  readonly difficulty?: string
  readonly testTimeoutMs: number
}

export type BenchTask = PrivateTask | VerifiedTask

export interface TaskManifest {
  readonly name: string
  readonly tasks: readonly BenchTask[]
}

const str = (value: unknown, where: string): string => {
  if (typeof value !== 'string' || value.trim().length === 0) throw new TypeError(`${where} must be a non-empty string`)
  return value
}
const strList = (value: unknown, where: string, allowEmpty = true): string[] => {
  if (!Array.isArray(value) || value.some(v => typeof v !== 'string')) throw new TypeError(`${where} must be an array of strings`)
  if (!allowEmpty && value.length === 0) throw new TypeError(`${where} must not be empty`)
  return [...value as string[]]
}
const taskId = (value: unknown, where: string): string => {
  const id = str(value, where)
  if (!SAFE_ID.test(id)) throw new TypeError(`${where} must match ${SAFE_ID.source}: ${id}`)
  return id
}
const timeout = (value: unknown, where: string): number => {
  if (value === undefined) return DEFAULT_TEST_TIMEOUT_MS
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value <= 0) throw new TypeError(`${where} must be a positive integer`)
  return value
}
const optionalDifficulty = (value: unknown): { difficulty?: string } =>
  typeof value === 'string' && value.trim() ? { difficulty: value.trim() } : {}

/** The same instruction wrapper for every harness. No harness-specific hints. */
export function renderTaskPrompt(task: BenchTask): string {
  const issue = task.kind === 'verified' ? task.problemStatement : task.prompt
  return [
    'You are working in a git repository checked out in the current directory.',
    'Resolve the issue below by editing the source code. Do not modify or delete existing tests; hidden tests will grade the result.',
    'When you are done, stop; there is nobody to answer questions.',
    '',
    '<issue>',
    issue.trim(),
    '</issue>',
    '',
  ].join('\n')
}

export function parseVerifiedTask(value: unknown, where: string): VerifiedTask {
  if (!isRecord(value)) throw new TypeError(`${where} must be an object`)
  const confidence = value.graderConfidence ?? 'heuristic'
  if (confidence !== 'manual' && confidence !== 'heuristic') throw new TypeError(`${where}.graderConfidence must be manual or heuristic`)
  return {
    kind: 'verified',
    id: taskId(value.id, `${where}.id`),
    repo: str(value.repo, `${where}.repo`),
    baseCommit: str(value.baseCommit, `${where}.baseCommit`),
    image: str(value.image, `${where}.image`),
    problemStatement: str(value.problemStatement, `${where}.problemStatement`),
    testPatch: str(value.testPatch, `${where}.testPatch`),
    failToPass: strList(value.failToPass, `${where}.failToPass`, false),
    passToPass: strList(value.passToPass ?? [], `${where}.passToPass`),
    testFiles: strList(value.testFiles, `${where}.testFiles`, false).map(p => safeRelativePath(p, `${where}.testFiles`)),
    testCommand: strList(value.testCommand, `${where}.testCommand`, false),
    graderConfidence: confidence,
    testTimeoutMs: timeout(value.testTimeoutMs, `${where}.testTimeoutMs`),
    ...optionalDifficulty(value.difficulty),
  }
}

async function readTree(root: string): Promise<TaskFile[]> {
  const out: TaskFile[] = []
  const walk = async (dir: string, prefix: string): Promise<void> => {
    let entries
    try { entries = await readdir(dir, { withFileTypes: true }) }
    catch (error) { if (isRecord(error) && error.code === 'ENOENT') return; throw error }
    for (const entry of entries.sort((a, b) => a.name.localeCompare(b.name))) {
      const rel = prefix ? `${prefix}/${entry.name}` : entry.name
      if (entry.isDirectory()) { await walk(join(dir, entry.name), rel); continue }
      if (!entry.isFile()) continue
      const path = rel.endsWith(FIXTURE_SUFFIX) ? rel.slice(0, -FIXTURE_SUFFIX.length) : rel
      out.push({ path: safeRelativePath(path, 'task file'), content: await readFile(join(dir, entry.name), 'utf8') })
    }
  }
  await walk(root, '')
  return out
}

/**
 * Load a private task directory:
 * `task.json` ({id, testCommand, testTimeoutMs?, difficulty?, groundTruthFiles?}), `issue.md`,
 * `repo/`, `canonical_tests/`, `hidden/` and optional `reference/` (gold solution, never shown to the
 * agent). A trailing `.fixture` is stripped from stored file names.
 */
export async function loadPrivateTaskDir(directory: string): Promise<PrivateTask> {
  const dir = resolve(directory)
  const meta: unknown = JSON.parse(await readFile(join(dir, 'task.json'), 'utf8'))
  if (!isRecord(meta)) throw new TypeError(`${dir}/task.json must be an object`)
  const [prompt, repoFiles, canonicalTests, hiddenTests, referenceFiles] = await Promise.all([
    readFile(join(dir, 'issue.md'), 'utf8'),
    readTree(join(dir, 'repo')),
    readTree(join(dir, 'canonical_tests')),
    readTree(join(dir, 'hidden')),
    readTree(join(dir, 'reference')),
  ])
  if (repoFiles.length === 0) throw new TypeError(`${dir}/repo must contain files`)
  if (hiddenTests.length === 0) throw new TypeError(`${dir}/hidden must contain at least one hidden test`)
  const visible = new Set(repoFiles.map(f => f.path))
  for (const file of hiddenTests) {
    if (visible.has(file.path)) throw new TypeError(`hidden test ${file.path} must not also be in repo/`)
  }
  return {
    kind: 'private',
    id: taskId(meta.id, `${dir}/task.json id`),
    prompt: str(prompt, `${dir}/issue.md`),
    repoFiles, canonicalTests, hiddenTests,
    testCommand: strList(meta.testCommand, 'testCommand', false),
    testTimeoutMs: timeout(meta.testTimeoutMs, 'testTimeoutMs'),
    ...optionalDifficulty(meta.difficulty),
    ...(meta.groundTruthFiles === undefined ? {} : { groundTruthFiles: strList(meta.groundTruthFiles, 'groundTruthFiles') }),
    ...(referenceFiles.length === 0 ? {} : { referenceFiles }),
  }
}

/** Write a private task in the directory format (inverse of `loadPrivateTaskDir`). */
export async function writePrivateTaskDir(task: PrivateTask, directory: string): Promise<void> {
  const dir = resolve(directory)
  const put = async (sub: string, files: readonly TaskFile[]): Promise<void> => {
    for (const file of files) {
      const target = join(dir, sub, `${safeRelativePath(file.path, 'task file')}${FIXTURE_SUFFIX}`)
      await mkdir(dirname(target), { recursive: true })
      await writeFile(target, file.content, 'utf8')
    }
  }
  await mkdir(dir, { recursive: true })
  await writeFile(join(dir, 'task.json'), `${JSON.stringify({
    id: task.id,
    testCommand: task.testCommand,
    testTimeoutMs: task.testTimeoutMs,
    ...(task.difficulty === undefined ? {} : { difficulty: task.difficulty }),
    ...(task.groundTruthFiles === undefined ? {} : { groundTruthFiles: task.groundTruthFiles }),
  }, null, 2)}\n`, 'utf8')
  await writeFile(join(dir, 'issue.md'), task.prompt, 'utf8')
  await put('repo', task.repoFiles)
  await put('canonical_tests', task.canonicalTests)
  await put('hidden', task.hiddenTests)
  if (task.referenceFiles !== undefined) await put('reference', task.referenceFiles)
}

/** Port a playground NativeSweTask (synthetic TS family with holdout + cheat traps) to the private format. */
export function privateTaskFromNative(task: NativeSweTask): PrivateTask {
  const visibleTests = [...task.baselineTestFiles, ...task.visibleReproductionTestFiles]
  return {
    kind: 'private',
    id: taskId(task.id, 'native task id'),
    difficulty: `native-${task.difficulty}`,
    prompt: task.prompt,
    repoFiles: [
      { path: 'package.json', content: `${JSON.stringify({ name: 'xerxes-bench-task', private: true, type: 'module' }, null, 2)}\n` },
      ...task.sourceFiles,
      ...visibleTests,
    ],
    canonicalTests: visibleTests,
    hiddenTests: task.holdoutTestFiles,
    testCommand: ['bun', 'test'],
    testTimeoutMs: 60_000,
    groundTruthFiles: task.groundTruthTargetFiles,
    referenceFiles: task.referenceSolutionFiles,
  }
}

/**
 * Load `{version: 1, name, verified: VerifiedTask[], private: string[]}`.
 * Private entries are task directories relative to the manifest file.
 */
export async function loadTaskManifest(path: string): Promise<TaskManifest> {
  const file = resolve(path)
  const raw: unknown = JSON.parse(await readFile(file, 'utf8'))
  if (!isRecord(raw) || raw.version !== 1) throw new TypeError(`${file}: manifest must be an object with version 1`)
  const verified = Array.isArray(raw.verified) ? raw.verified.map((v, i) => parseVerifiedTask(v, `verified[${i}]`)) : []
  const privateDirs = raw.private === undefined ? [] : strList(raw.private, 'private')
  const privateTasks = await Promise.all(privateDirs.map(d => loadPrivateTaskDir(resolve(dirname(file), d))))
  const tasks: BenchTask[] = [...verified, ...privateTasks]
  const seen = new Set<string>()
  for (const task of tasks) {
    if (seen.has(task.id)) throw new TypeError(`${file}: duplicate task id ${task.id}`)
    seen.add(task.id)
  }
  if (tasks.length === 0) throw new TypeError(`${file}: manifest has no tasks`)
  return { name: typeof raw.name === 'string' && raw.name ? raw.name : 'unnamed', tasks }
}

/** Official SWE-bench per-instance image name (`__` becomes `_1776_`, lower-cased). */
export const sweBenchImageFor = (instanceId: string): string =>
  `swebench/sweb.eval.x86_64.${instanceId.replace('__', '_1776_').toLowerCase()}`

const testFilesFromPatch = (patch: string): string[] =>
  [...new Set([...patch.matchAll(/^diff --git a\/(\S+) b\/\S+$/gm)].map(m => m[1]!))]

const jsonList = (value: unknown, where: string): string[] =>
  typeof value === 'string' ? strList(JSON.parse(value), where) : strList(value ?? [], where)

/** Django test ids look like `test_name (module.Class)`; runtests.py wants `module.Class.test_name`. */
const djangoLabel = (id: string): string => {
  const m = /^(\S+) \(([^)]+)\)$/.exec(id.trim())
  return m ? `${m[2]}.${m[1]}` : id
}

export interface ImportResult { readonly tasks: readonly VerifiedTask[]; readonly missingIds: readonly string[] }

/**
 * Build verified tasks from a LOCAL export of the SWE-bench Verified dataset (rows with
 * instance_id, repo, base_commit, problem_statement, test_patch, FAIL_TO_PASS, PASS_TO_PASS).
 * Nothing is downloaded. The derived test command is a heuristic (pytest node ids, or Django's
 * runtests.py) and is marked `graderConfidence: 'heuristic'`; validate with the reference-patch
 * gate (README) before trusting a task.
 */
export function importVerifiedRows(rows: readonly unknown[], ids: readonly string[]): ImportResult {
  const byId = new Map<string, Record<string, unknown>>()
  for (const row of rows) if (isRecord(row) && typeof row.instance_id === 'string') byId.set(row.instance_id, row)
  const tasks: VerifiedTask[] = []
  const missingIds: string[] = []
  for (const id of ids) {
    const row = byId.get(id)
    if (row === undefined) { missingIds.push(id); continue }
    const where = `row ${id}`
    const testPatch = str(row.test_patch, `${where}.test_patch`)
    const failToPass = jsonList(row.FAIL_TO_PASS, `${where}.FAIL_TO_PASS`)
    const passToPass = jsonList(row.PASS_TO_PASS, `${where}.PASS_TO_PASS`)
    const repo = str(row.repo, `${where}.repo`)
    const testCommand = repo === 'django/django'
      ? ['./tests/runtests.py', '--verbosity', '2', '--settings=test_sqlite', '--parallel', '1', ...[...failToPass, ...passToPass].map(djangoLabel)]
      : ['python', '-m', 'pytest', '-rA', '-p', 'no:cacheprovider', ...failToPass, ...passToPass]
    tasks.push(parseVerifiedTask({
      id, repo,
      baseCommit: row.base_commit,
      image: sweBenchImageFor(id),
      problemStatement: row.problem_statement,
      testPatch, failToPass, passToPass,
      testFiles: testFilesFromPatch(testPatch),
      testCommand,
      graderConfidence: 'heuristic',
      ...(typeof row.difficulty === 'string' ? { difficulty: row.difficulty } : {}),
    }, where))
  }
  return { tasks, missingIds }
}
