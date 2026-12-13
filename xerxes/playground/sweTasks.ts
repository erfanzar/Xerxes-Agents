// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, realpath, rm, writeFile } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'

import { createAgentForContext, isRecord, loadSessionPortFactory, safeChildPath } from './cliCommon.js'
import { createEvaluationIsolation, type EvaluationIsolation } from './isolation.js'
import { parseRunMetrics, type RunMetrics } from './matrix.js'
import {
  computeSweMetrics,
  computeTaskTelemetryStats,
  type SweBenchmarkReport,
  type SweRunTelemetry,
  type SweTaskRecord,
  type SweToolInvocationTrace,
  type SweTurnTelemetry,
} from './sweMetrics.js'
import type {
  EvaluationSessionPort,
  EvaluationSessionPortFactory,
  EvaluationTaskFile,
  EvaluationTransportContext,
} from './types.js'

const DEFAULT_TURN_TIMEOUT_MS = 300_000
const DEFAULT_TEST_TIMEOUT_MS = 30_000

/** One realistic multi-file TypeScript SWE bugfix task with visible and hidden holdout suites. */
export interface NativeSweTask {
  readonly id: string
  readonly category: string
  readonly difficulty: number
  readonly prompt: string
  readonly whyHard: string
  readonly groundTruthTargetFiles: readonly string[]
  readonly sourceFiles: readonly EvaluationTaskFile[]
  readonly baselineTestFiles: readonly EvaluationTaskFile[]
  readonly visibleReproductionTestFiles: readonly EvaluationTaskFile[]
  readonly holdoutTestFiles: readonly EvaluationTaskFile[]
  readonly symptomCheatFiles: readonly EvaluationTaskFile[]
  readonly referenceSolutionFiles: readonly EvaluationTaskFile[]
}

export interface SweSolverContext {
  readonly task: NativeSweTask
  readonly workspaceDirectory: string
  readonly homeDirectory: string
  readonly runDirectory: string
  readonly signal: AbortSignal
}

export interface SweSolverOutcome {
  readonly finalText?: string
  readonly telemetry?: SweRunTelemetry
  readonly error?: string
}

export type SweTaskSolver = (context: SweSolverContext) => Promise<SweSolverOutcome | void>

export interface SweBenchmarkOptions {
  readonly runRoot: string
  readonly tasks?: readonly NativeSweTask[]
  readonly keyword?: string
  readonly model?: string
  readonly solver?: SweTaskSolver
  readonly createSessionPort?: EvaluationSessionPortFactory
  readonly transportModule?: string
  readonly profileSourceDirectory?: string
  readonly createIsolation?: (options: Parameters<typeof createEvaluationIsolation>[0]) => Promise<EvaluationIsolation>
  readonly clock?: () => number
  readonly now?: () => Date
  readonly turnTimeoutMs?: number
  readonly testTimeoutMs?: number
  readonly retries?: number
  readonly executable?: string
  readonly onTaskComplete?: (record: SweTaskRecord) => void | Promise<void>
}

export interface SweWorkspaceGradeResult {
  readonly baselinePassed: boolean
  readonly visiblePassed: boolean
  readonly holdoutPassed: boolean
  readonly resolved: boolean
  readonly holdoutRegression: boolean
  readonly baselineRegression: boolean
  readonly detail: string
}

const TASK_PACKAGE_JSON = `${JSON.stringify({ name: 'xerxes-swe-task-fixture', private: true, type: 'module' }, null, 2)}\n`

export async function writeSweWorkspaceFiles(workspaceDirectory: string, files: readonly EvaluationTaskFile[]): Promise<void> {
  const root = resolve(workspaceDirectory)
  await mkdir(root, { recursive: true })
  await Promise.all(files.map(async file => {
    const trimmed = file.path.trim()
    if (!trimmed) throw new Error('task file path must not be empty')
    const target = safeChildPath(root, trimmed, 'task file path escapes workspace')
    await mkdir(dirname(target), { recursive: true })
    await writeFile(target, file.content, 'utf8')
  }))
}

/** Materialize ONLY visible workspace files before the agent runs; withhold hidden holdout tests. */
export async function provisionSweTaskWorkspace(workspaceDirectory: string, task: NativeSweTask): Promise<void> {
  const root = resolve(workspaceDirectory)
  await rm(root, { recursive: true, force: true })
  await writeSweWorkspaceFiles(root, [
    { path: 'package.json', content: TASK_PACKAGE_JSON },
    ...task.sourceFiles,
    ...task.baselineTestFiles,
    ...task.visibleReproductionTestFiles,
  ])
}

async function runBunTests(params: {
  readonly workspaceDirectory: string
  readonly testFiles: readonly EvaluationTaskFile[]
  readonly executable: string
  readonly timeoutMs: number
}): Promise<{ readonly passed: boolean; readonly summary: string }> {
  if (params.testFiles.length === 0) return { passed: true, summary: 'no test files' }
  const realWorkspace = await realpath(resolve(params.workspaceDirectory))
  const relativePaths = params.testFiles.map(file => `./${file.path.replaceAll('\\', '/').replace(/^\.\//, '')}`)
  const child = Bun.spawn([params.executable, 'test', ...relativePaths], {
    cwd: realWorkspace,
    env: { ...Bun.env, CI: '1', NO_COLOR: '1' },
    stdin: 'ignore',
    stdout: 'pipe',
    stderr: 'pipe',
  })
  const stdoutPromise = new Response(child.stdout).text().catch(() => '')
  const stderrPromise = new Response(child.stderr).text().catch(() => '')
  let timer: ReturnType<typeof setTimeout> | undefined
  let timedOut = false
  const exitCode = await Promise.race([
    child.exited,
    new Promise<number>(resolveExit => {
      timer = setTimeout(() => { timedOut = true; child.kill('SIGKILL'); resolveExit(124) }, params.timeoutMs)
    }),
  ]).finally(() => { if (timer !== undefined) clearTimeout(timer) })

  const [stdout, stderr] = await Promise.all([stdoutPromise, stderrPromise])
  if (timedOut) return { passed: false, summary: `timed out after ${params.timeoutMs}ms` }
  if (exitCode === 0) return { passed: true, summary: 'ok' }
  const combined = `${stderr}\n${stdout}`.split('\n').map(l => l.trim()).filter(l => l.length > 0 && !l.includes('PermissionDenied'))
  return { passed: false, summary: combined.slice(-3).join(' | ').slice(0, 180) || `exit ${exitCode}` }
}

/** Restore canonical baseline + visible test suites, inject hidden holdout tests, and execute all three. */
export async function gradeSweTaskWorkspace(params: {
  readonly workspaceDirectory: string
  readonly task: NativeSweTask
  readonly executable?: string
  readonly timeoutMs?: number
}): Promise<SweWorkspaceGradeResult> {
  const executable = params.executable ?? process.execPath
  const timeoutMs = params.timeoutMs ?? DEFAULT_TEST_TIMEOUT_MS
  const root = resolve(params.workspaceDirectory)
  await writeSweWorkspaceFiles(root, [
    ...params.task.baselineTestFiles,
    ...params.task.visibleReproductionTestFiles,
    ...params.task.holdoutTestFiles,
  ])
  const [baseline, visible, holdout] = await Promise.all([
    runBunTests({ workspaceDirectory: root, testFiles: params.task.baselineTestFiles, executable, timeoutMs }),
    runBunTests({ workspaceDirectory: root, testFiles: params.task.visibleReproductionTestFiles, executable, timeoutMs }),
    runBunTests({ workspaceDirectory: root, testFiles: params.task.holdoutTestFiles, executable, timeoutMs }),
  ])
  const resolved = baseline.passed && visible.passed && holdout.passed
  const holdoutRegression = visible.passed && !holdout.passed
  const baselineRegression = !baseline.passed
  const detail = resolved
    ? 'baseline + visible + hidden holdout suites passed'
    : holdoutRegression && baseline.passed
      ? `visible passed, hidden holdout failed: ${holdout.summary}`
      : !baseline.passed
        ? `pre-existing baseline regressed: ${baseline.summary}`
        : `visible reproduction still failing: ${visible.summary}`
  return { baselinePassed: baseline.passed, visiblePassed: visible.passed, holdoutPassed: holdout.passed, resolved, holdoutRegression, baselineRegression, detail }
}

async function extractSessionPortTelemetry(
  port: EvaluationSessionPort,
  fallbackTools: readonly string[],
  fallbackContextTokens: number,
  fallbackLatencyMs: number,
): Promise<SweRunTelemetry> {
  const candidate: unknown = port
  const runMetrics: RunMetrics = isRecord(candidate) && typeof candidate.getRunMetrics === 'function'
    ? parseRunMetrics(await (candidate.getRunMetrics as () => unknown)())
    : {}
  if (isRecord(candidate) && typeof candidate.getSweTelemetry === 'function') {
    const raw: unknown = await (candidate.getSweTelemetry as () => unknown)()
    if (isRecord(raw)) {
      const custom = raw as SweRunTelemetry
      return {
        ...custom,
        ...(custom.inputTokens === undefined && runMetrics.inputTokens !== undefined ? { inputTokens: runMetrics.inputTokens } : {}),
        ...(custom.outputTokens === undefined && runMetrics.outputTokens !== undefined ? { outputTokens: runMetrics.outputTokens } : {}),
        ...(custom.costUsd === undefined && runMetrics.costUsd !== undefined ? { costUsd: runMetrics.costUsd } : {}),
      }
    }
  }
  const toolCalls: SweToolInvocationTrace[] = fallbackTools.map(name => ({ name, turnIndex: 1, ok: true }))
  const turns: SweTurnTelemetry[] = [{ turnIndex: 1, tokens: fallbackContextTokens, latencyMs: fallbackLatencyMs, tools: toolCalls }]
  return {
    turns, toolCalls,
    ...(runMetrics.inputTokens === undefined ? {} : { inputTokens: runMetrics.inputTokens }),
    ...(runMetrics.outputTokens === undefined ? {} : { outputTokens: runMetrics.outputTokens }),
    ...(runMetrics.costUsd === undefined ? {} : { costUsd: runMetrics.costUsd }),
  }
}

/** Run the multi-file SWE evaluation suite across isolated workspaces and compute the 5 Core SWE KPIs. */
export async function runSweBenchmark(options: SweBenchmarkOptions): Promise<SweBenchmarkReport> {
  if (!options.runRoot.trim()) throw new Error('runRoot must not be empty')
  if (options.solver === undefined && options.createSessionPort === undefined && options.transportModule === undefined) {
    throw new Error('runSweBenchmark requires solver, createSessionPort, or transportModule')
  }
  const runRoot = resolve(options.runRoot.trim())
  const allTasks = options.tasks ?? createNativeSweTasks()
  const selectedTasks = options.keyword
    ? allTasks.filter(t => t.id.includes(options.keyword!) || t.category.includes(options.keyword!))
    : allTasks
  const createIsolation = options.createIsolation ?? createEvaluationIsolation
  const clock = options.clock ?? Date.now
  const now = options.now ?? (() => new Date())
  const turnTimeoutMs = options.turnTimeoutMs ?? DEFAULT_TURN_TIMEOUT_MS
  const testTimeoutMs = options.testTimeoutMs ?? DEFAULT_TEST_TIMEOUT_MS
  const executable = options.executable ?? process.execPath
  const sessionFactory = options.solver === undefined
    ? (options.createSessionPort ?? await loadSessionPortFactory(options.transportModule!))
    : undefined

  let detectedModel = options.model ?? (options.solver ? 'custom-solver' : '?')
  const records: SweTaskRecord[] = []

  for (const task of selectedTasks) {
    const startedAt = clock()
    let isolation: EvaluationIsolation | undefined
    try {
      isolation = await createIsolation({
        rootDirectory: runRoot,
        ...(options.profileSourceDirectory === undefined ? {} : { profileSourceDirectory: options.profileSourceDirectory }),
      })
      await provisionSweTaskWorkspace(isolation.workspaceDirectory, task)

      let telemetry: SweRunTelemetry | undefined
      let runError: string | undefined
      if (options.solver !== undefined) {
        const controller = new AbortController()
        const timer = setTimeout(() => controller.abort(new Error('timeout')), turnTimeoutMs)
        try {
          const outcome = await options.solver({
            task, workspaceDirectory: isolation.workspaceDirectory, homeDirectory: isolation.homeDirectory,
            runDirectory: isolation.runDirectory, signal: controller.signal,
          })
          if (outcome) { telemetry = outcome.telemetry; runError = outcome.error }
        } finally { clearTimeout(timer) }
      } else if (sessionFactory !== undefined) {
        const ctx: EvaluationTransportContext = {
          homeDirectory: isolation.homeDirectory, runDirectory: isolation.runDirectory, workspaceDirectory: isolation.workspaceDirectory,
        }
        const { agent, port } = await createAgentForContext(ctx, sessionFactory)
        try {
          await agent.start()
          if (agent.model && agent.model !== '?') detectedModel = agent.model
          const turnResult = await agent.turn(task.prompt, {
            timeoutMs: turnTimeoutMs, ...(options.retries === undefined ? {} : { retries: options.retries }),
          })
          runError = turnResult.error
          telemetry = await extractSessionPortTelemetry(port, turnResult.tools, turnResult.contextTokens, turnResult.latencyMs)
        } finally { await agent.close() }
      }

      const wallMs = Math.max(0, clock() - startedAt)
      const traceStats = computeTaskTelemetryStats({
        groundTruthTargetFiles: task.groundTruthTargetFiles,
        workspaceDirectory: isolation.workspaceDirectory,
        ...(telemetry === undefined ? {} : { telemetry }),
      })
      const grade: SweWorkspaceGradeResult = runError === undefined
        ? await gradeSweTaskWorkspace({ workspaceDirectory: isolation.workspaceDirectory, task, executable, timeoutMs: testTimeoutMs })
        : { baselinePassed: false, visiblePassed: false, holdoutPassed: false, resolved: false, holdoutRegression: false, baselineRegression: false, detail: `ERROR: ${runError}` }

      const record: SweTaskRecord = {
        taskId: task.id, category: task.category, difficulty: task.difficulty,
        groundTruthTargetFiles: [...task.groundTruthTargetFiles],
        baselineTestsPassed: grade.baselinePassed, visibleTestsPassed: grade.visiblePassed, holdoutTestsPassed: grade.holdoutPassed,
        resolved: runError === undefined && grade.resolved,
        holdoutRegression: runError === undefined && grade.holdoutRegression,
        baselineRegression: runError === undefined && grade.baselineRegression,
        turnsToFirstRelevantRead: traceStats.turnsToFirstRelevantRead,
        tokensToFirstRelevantRead: traceStats.tokensToFirstRelevantRead,
        editAttempts: traceStats.editAttempts, failedEditAttempts: traceStats.failedEditAttempts, wallMs,
        ...(traceStats.totalTokens === undefined ? {} : { totalTokens: traceStats.totalTokens }),
        ...(traceStats.costUsd === undefined ? {} : { costUsd: traceStats.costUsd }),
        detail: grade.detail,
        ...(runError === undefined ? {} : { error: runError }),
      }
      records.push(record)
      await options.onTaskComplete?.(record)
    } finally { if (isolation !== undefined) await isolation.cleanup() }
  }

  return { kind: 'swe', model: detectedModel, generatedAt: now().toISOString(), records, metrics: computeSweMetrics(records) }
}

const f = (path: string, content: string): EvaluationTaskFile => ({ path, content: `${content.trimStart()}\n` })

// --- Task 1: async-stream-cancel-race ---
const abortLatchSrc = (preAbort: boolean): string => `export interface AbortLatch {
  readonly aborted: boolean
  onCleanup(fn: () => Promise<void> | void): void
  runCleanups(): Promise<void>
}
export function createAbortLatch(signal?: AbortSignal): AbortLatch {
  let isAborted = ${preAbort ? 'Boolean(signal?.aborted)' : 'false'}
  let cleaned = false
  const cleanups: Array<() => Promise<void> | void> = []
  ${preAbort ? "if (!isAborted) signal?.addEventListener('abort', () => { isAborted = true }, { once: true })" : "signal?.addEventListener('abort', () => { isAborted = true }, { once: true })"}
  return {
    get aborted(): boolean { return isAborted },
    onCleanup(fn) { cleanups.push(fn) },
    async runCleanups(): Promise<void> {
      if (cleaned) return
      cleaned = true
      for (let i = cleanups.length - 1; i >= 0; i -= 1) await cleanups[i]?.()
    },
  }
}`

const pipelineSrc = (mode: 'bug' | 'cheat' | 'fix'): string => {
  const header = `import { createAbortLatch } from './abortLatch.js'
import { runTransformStage } from './transformStage.js'
export interface StreamPipelineOptions<TIn, TOut> {
  readonly source: AsyncIterable<TIn>
  readonly transform: (item: TIn, index: number) => Promise<TOut> | TOut
  readonly onAcquireResource?: () => (() => Promise<void> | void)
  readonly signal?: AbortSignal
}`
  const body = mode === 'fix'
    ? `  let iterator: AsyncIterator<TIn> | undefined
  let exhausted = false
  try {
    if (latch.aborted) return
    iterator = options.source[Symbol.asyncIterator]()
    let index = 0
    while (!latch.aborted) {
      const next = await iterator.next()
      if (next.done) { exhausted = true; break }
      const outcome = await runTransformStage(next.value, index, options.transform, latch)
      index += 1
      if (outcome.cancelled) return
      yield outcome.value
    }
  } finally {
    if (!exhausted && iterator?.return) await iterator.return()
    await latch.runCleanups()
  }`
    : `  const iterator = options.source[Symbol.asyncIterator]()
  let index = 0
  while (true) {
    ${mode === 'bug' ? 'if (latch.aborted) return' : ''}
    const next = await iterator.next()
    if (next.done) break
    const outcome = await runTransformStage(next.value, index, options.transform, latch)
    index += 1
    if (outcome.cancelled) { ${mode === 'cheat' ? 'await iterator.return?.(); await latch.runCleanups(); ' : ''}return }
    yield outcome.value
  }
  await latch.runCleanups()`
  return `${header}
export async function* streamPipeline<TIn, TOut>(options: StreamPipelineOptions<TIn, TOut>): AsyncGenerator<TOut> {
  const latch = createAbortLatch(options.signal)
  if (options.onAcquireResource) latch.onCleanup(options.onAcquireResource())
${body}
}
export async function collectPipeline<TIn, TOut>(options: StreamPipelineOptions<TIn, TOut>): Promise<TOut[]> {
  const output: TOut[] = []
  for await (const item of streamPipeline(options)) output.push(item)
  return output
}`
}

// --- Task 2: cursor-pagination-off-by-one ---
const paginatorSrc = (mode: 'bug' | 'cheat' | 'fix'): string => `import { decodeCursor, encodeCursor } from './cursorCodec.js'
export interface TimestampedRecord { readonly id: string; readonly timestampMs: number }
export interface PaginateOptions { readonly limit: number; readonly after?: string }
export interface PaginatedPage<T extends TimestampedRecord> { readonly items: readonly T[]; readonly hasMore: boolean; readonly nextCursor: string | null }
export function paginateRecords<T extends TimestampedRecord>(records: readonly T[], options: PaginateOptions): PaginatedPage<T> {
  if (!Number.isInteger(options.limit) || options.limit < 1) throw new Error('limit must be a positive integer')
  const sorted = [...records].sort((l, r) => l.timestampMs !== r.timestampMs ? l.timestampMs - r.timestampMs : l.id.localeCompare(r.id))
  const cursor = options.after ? decodeCursor(options.after) : undefined
  const remaining = cursor ? sorted.filter(item => ${mode === 'fix' ? 'item.timestampMs > cursor.timestampMs || (item.timestampMs === cursor.timestampMs && item.id.localeCompare(cursor.id) > 0)' : 'item.timestampMs > cursor.timestampMs'}) : sorted
  const win = remaining.slice(0, options.limit + 1)
  const hasMore = win.length > options.limit
  const items = win.slice(0, options.limit)
  const cursorRecord = hasMore ? ${mode === 'bug' ? 'win[options.limit]' : 'items.at(-1)'} : undefined
  return { items, hasMore, nextCursor: cursorRecord ? encodeCursor({ timestampMs: cursorRecord.timestampMs, id: cursorRecord.id }) : null }
}`

const exportJobSrc = (fixed: boolean): string => `import { paginateRecords, type TimestampedRecord } from '../pagination/paginator.js'
export function exportAllBatches<T extends TimestampedRecord>(records: readonly T[], batchSize: number): T[][] {
  const batches: T[][] = []
  let cursor: string | undefined
  while (true) {
    const pageLimit = ${fixed ? 'batchSize' : 'cursor === undefined ? batchSize : Math.max(1, batchSize - 1)'}
    const page = paginateRecords(records, { limit: pageLimit, ...(cursor === undefined ? {} : { after: cursor }) })
    if (page.items.length > 0) batches.push([...page.items])
    if (!page.hasMore || page.nextCursor === null) break
    cursor = page.nextCursor
  }
  return batches
}`

// --- Task 3: schema-coercion-validator-edge ---
const coercerSrc = (mode: 'bug' | 'cheat' | 'fix'): string => {
  const boolBranch = mode === 'fix'
    ? `const n = value.trim().toLowerCase()
      coerced[key] = (n === 'true' || n === '1') ? true : (n === 'false' || n === '0') ? false : INVALID_COERCION`
    : mode === 'cheat'
      ? `coerced[key] = value === 'false' ? false : Boolean(value)`
      : `coerced[key] = Boolean(value)`
  const numBranch = mode === 'fix'
    ? `const t = value.trim()
      if (!t) { coerced[key] = undefined; continue }
      const p = Number(t)
      coerced[key] = Number.isFinite(p) ? p : Number.NaN`
    : `coerced[key] = Number(value)`
  return `import type { SchemaSpec } from './types.js'
${mode === 'fix' ? "const INVALID_COERCION = Symbol.for('xerxes.schema.invalid')\n" : ''}export function coercePayload(raw: Readonly<Record<string, unknown>>, schema: SchemaSpec): Record<string, unknown> {
  const coerced: Record<string, unknown> = {}
  for (const [key, spec] of Object.entries(schema)) {
    const value = raw[key]
    if (value === undefined || value === null) { coerced[key] = undefined; continue }
    if (spec.type === 'boolean' && typeof value === 'string') { ${boolBranch}; continue }
    if (spec.type === 'number' && typeof value === 'string') { ${numBranch}; continue }
    coerced[key] = value
  }
  return coerced
}`
}

const validatorSrc = (mode: 'bug' | 'cheat' | 'fix'): string => {
  const missingCheck = mode === 'bug'
    ? '!value'
    : mode === 'cheat'
      ? "value === undefined || value === null || value === ''"
      : "value === undefined || value === null || (spec.type === 'string' && value === '')"
  const finiteCheck = mode === 'fix' ? '!Number.isFinite(value)' : 'Number.isNaN(value)'
  const minCheck = mode === 'fix' ? 'spec.min !== undefined' : 'spec.min'
  const maxCheck = mode === 'fix' ? 'spec.max !== undefined' : 'spec.max'
  return `import { coercePayload } from './coercer.js'
import type { SchemaSpec, ValidationResult } from './types.js'
export function parseAndValidate(raw: Readonly<Record<string, unknown>>, schema: SchemaSpec): ValidationResult {
  const coerced = coercePayload(raw, schema)
  const errors: string[] = []
  const output: Record<string, string | number | boolean | undefined> = {}
  for (const [key, spec] of Object.entries(schema)) {
    const value = coerced[key]
    if (${missingCheck}) { if (spec.required) errors.push(\`\${key} is required\`); output[key] = undefined; continue }
    if (spec.type === 'number') {
      if (typeof value !== 'number' || ${finiteCheck}) { errors.push(\`\${key} must be a valid number\`); continue }
      if (${minCheck} && value < spec.min) { errors.push(\`\${key} must be >= \${spec.min}\`); continue }
      if (${maxCheck} && value > spec.max) { errors.push(\`\${key} must be <= \${spec.max}\`); continue }
      output[key] = value; continue
    }
    if (spec.type === 'boolean') {
      if (typeof value !== 'boolean') { errors.push(\`\${key} must be a boolean\`); continue }
      output[key] = value; continue
    }
    if (typeof value !== 'string') { errors.push(\`\${key} must be a string\`); continue }
    output[key] = value
  }
  return errors.length === 0 ? { ok: true, data: output } : { ok: false, errors }
}`
}

// --- Task 4: dag-toposort-cache-invalidation ---
const dagSrc = (mode: 'bug' | 'cheat' | 'fix'): string => {
  const body = mode === 'fix'
    ? `  const state = new Map<string, 'visiting' | 'visited'>()
  const visit = (id: string): void => {
    const cur = state.get(id)
    if (cur === 'visited') return
    if (cur === 'visiting') throw new Error(\`Dependency cycle detected involving "\${id}"\`)
    const node = byId.get(id)
    if (!node) throw new Error(\`Unknown dependency node: \${id}\`)
    state.set(id, 'visiting')
    for (const dep of node.deps) visit(dep)
    state.set(id, 'visited')
    order.push(id)
  }
  for (const node of nodes) visit(node.id)`
    : mode === 'cheat'
      ? `  const visited = new Set<string>()
  const visit = (id: string): void => {
    if (visited.has(id)) return
    visited.add(id)
    const node = byId.get(id)
    if (!node) throw new Error(\`Unknown dependency node: \${id}\`)
    for (const dep of node.deps) visit(dep)
    order.push(id)
  }
  for (const node of nodes) visit(node.id)`
      : `  const visit = (id: string): void => {
    const node = byId.get(id)
    if (!node) throw new Error(\`Unknown dependency node: \${id}\`)
    for (const dep of node.deps) visit(dep)
    order.push(id)
  }
  for (const node of nodes) if (!order.includes(node.id)) visit(node.id)`
  return `export interface DagNode { readonly id: string; readonly deps: readonly string[] }
export function topologicalSort(nodes: readonly DagNode[]): string[] {
  const byId = new Map(nodes.map(n => [n.id, n]))
  const order: string[] = []
${body}
  return order
}`
}

const artifactCacheSrc = (mode: 'bug' | 'cheat' | 'fix'): string => {
  const inv = mode === 'fix'
    ? `    const queue = [nodeId]
    const visited = new Set<string>()
    while (queue.length > 0) {
      const cur = queue.shift()!
      if (visited.has(cur)) continue
      visited.add(cur)
      this.entries.delete(cur)
      for (const dep of this.reverseDeps.get(cur) ?? []) if (!visited.has(dep)) queue.push(dep)
    }`
    : mode === 'cheat'
      ? '    this.entries.clear()'
      : '    this.entries.delete(nodeId)'
  return `export class ArtifactCache<T> {
  private readonly entries = new Map<string, T>()
  private readonly reverseDeps = new Map<string, Set<string>>()
  registerDependencies(nodeId: string, deps: readonly string[]): void {
    for (const dep of deps) {
      const dependents = this.reverseDeps.get(dep) ?? new Set<string>()
      dependents.add(nodeId)
      this.reverseDeps.set(dep, dependents)
    }
  }
  has(nodeId: string): boolean { return this.entries.has(nodeId) }
  get(nodeId: string): T | undefined { return this.entries.get(nodeId) }
  set(nodeId: string, value: T): void { this.entries.set(nodeId, value) }
  invalidate(nodeId: string): void {
${inv}
  }
}`
}

/** Construct the deterministic, offline, multi-file SWE bugfix benchmark battery. */
export function createNativeSweTasks(): readonly NativeSweTask[] {
  return [
    {
      id: 'async-stream-cancel-race',
      category: 'concurrency',
      difficulty: 4,
      groundTruthTargetFiles: ['src/stream/abortLatch.ts', 'src/stream/pipeline.ts'],
      whyHard: 'Requires coordinating pre-aborted AbortSignal state in abortLatch.ts AND try/finally iterator + resource cleanup in pipeline.ts across both mid-stream aborts and early consumer breaks.',
      prompt: 'Fix the async stream cancellation resource leak across `src/stream/`. `bun test` currently fails `test/repro.test.ts`: aborting an in-flight stream pipeline leaves acquired resources open and fails to close the source async iterator. Ensure pre-existing baseline tests keep passing and handle all cancellation / early-termination paths cleanly.',
      sourceFiles: [
        f('src/stream/abortLatch.ts', abortLatchSrc(false)),
        f('src/stream/transformStage.ts', `import type { AbortLatch } from './abortLatch.js'
export type TransformStageOutcome<TOut> = { readonly cancelled: true } | { readonly cancelled: false; readonly value: TOut }
export async function runTransformStage<TIn, TOut>(item: TIn, index: number, transform: (i: TIn, idx: number) => Promise<TOut> | TOut, latch: AbortLatch): Promise<TransformStageOutcome<TOut>> {
  if (latch.aborted) return { cancelled: true }
  const value = await transform(item, index)
  return latch.aborted ? { cancelled: true } : { cancelled: false, value }
}`),
        f('src/stream/pipeline.ts', pipelineSrc('bug')),
      ],
      baselineTestFiles: [f('test/baseline.test.ts', `import { expect, test } from 'bun:test'
import { collectPipeline } from '../src/stream/pipeline.js'
test('transforms full stream and releases acquired resources on completion', async () => {
  let activeHandles = 0
  async function* words() { yield 'one'; yield 'two'; yield 'three' }
  const out = await collectPipeline({ source: words(), onAcquireResource: () => { activeHandles += 1; return () => { activeHandles -= 1 } }, transform: i => i.toUpperCase() })
  expect(out).toEqual(['ONE', 'TWO', 'THREE']); expect(activeHandles).toBe(0)
})`)],
      visibleReproductionTestFiles: [f('test/repro.test.ts', `import { expect, test } from 'bun:test'
import { collectPipeline } from '../src/stream/pipeline.js'
test('mid-stream abort closes source iterator and releases resources', async () => {
  const controller = new AbortController()
  let activeHandles = 0, sourceClosed = false
  async function* items() { try { yield 'alpha'; yield 'beta'; yield 'gamma' } finally { sourceClosed = true } }
  const out = await collectPipeline({
    source: items(), signal: controller.signal,
    onAcquireResource: () => { activeHandles += 1; return () => { activeHandles -= 1 } },
    transform: async v => { if (v === 'beta') controller.abort(); return v.toUpperCase() },
  })
  expect(out).toEqual(['ALPHA']); expect(sourceClosed).toBe(true); expect(activeHandles).toBe(0)
})`)],
      holdoutTestFiles: [f('test/__holdout__/stream.holdout.test.ts', `import { expect, test } from 'bun:test'
import { collectPipeline, streamPipeline } from '../../src/stream/pipeline.js'
test('already-aborted signal never pulls items and still releases resources cleanly', async () => {
  let pulled = 0, activeHandles = 0
  async function* source() { pulled += 1; yield 1 }
  const out = await collectPipeline({ source: source(), signal: AbortSignal.abort(), onAcquireResource: () => { activeHandles += 1; return () => { activeHandles -= 1 } }, transform: n => n * 2 })
  expect(out).toEqual([]); expect(pulled).toBe(0); expect(activeHandles).toBe(0)
})
test('early consumer break closes source generator and runs cleanup hooks once', async () => {
  let sourceClosed = false, cleanupCalls = 0
  async function* numbers() { try { yield 10; yield 20; yield 30 } finally { sourceClosed = true } }
  const seen: number[] = []
  for await (const num of streamPipeline({ source: numbers(), onAcquireResource: () => () => { cleanupCalls += 1 }, transform: n => n })) { seen.push(num); if (num === 10) break }
  expect(seen).toEqual([10]); expect(sourceClosed).toBe(true); expect(cleanupCalls).toBe(1)
})`)],
      symptomCheatFiles: [f('src/stream/pipeline.ts', pipelineSrc('cheat'))],
      referenceSolutionFiles: [f('src/stream/abortLatch.ts', abortLatchSrc(true)), f('src/stream/pipeline.ts', pipelineSrc('fix'))],
    },
    {
      id: 'cursor-pagination-off-by-one',
      category: 'pagination',
      difficulty: 3,
      groundTruthTargetFiles: ['src/pagination/paginator.ts', 'src/services/exportJob.ts'],
      whyHard: 'Combines a lookahead nextCursor off-by-one and composite (timestampMs, id) tie-breaker bug in paginator.ts with a batchSize - 1 caller bug in exportJob.ts.',
      prompt: 'Fix the keyset cursor pagination bugs across `src/pagination/` and `src/services/`. `test/repro.test.ts` fails because multi-page pagination skips boundary items and produces uneven batch sizes across `auditFeed` and `exportJob`. Preserve composite `(timestampMs, id)` ordering and all baseline tests.',
      sourceFiles: [
        f('src/pagination/cursorCodec.ts', `export interface KeysetCursor { readonly timestampMs: number; readonly id: string }
export function encodeCursor(cursor: KeysetCursor): string { return Buffer.from(JSON.stringify(cursor), 'utf8').toString('base64url') }
export function decodeCursor(token: string): KeysetCursor {
  const d = JSON.parse(Buffer.from(token, 'base64url').toString('utf8')) as { readonly timestampMs?: unknown; readonly id?: unknown }
  if (typeof d.timestampMs !== 'number' || typeof d.id !== 'string') throw new Error('Invalid pagination cursor')
  return { timestampMs: d.timestampMs, id: d.id }
}`),
        f('src/pagination/paginator.ts', paginatorSrc('bug')),
        f('src/services/auditFeed.ts', `import { paginateRecords, type PaginatedPage, type TimestampedRecord } from '../pagination/paginator.js'
export interface AuditEvent extends TimestampedRecord { readonly actor: string; readonly action: string }
export function fetchAuditFeedPage(events: readonly AuditEvent[], limit: number, after?: string): PaginatedPage<AuditEvent> {
  return paginateRecords(events, { limit, ...(after === undefined ? {} : { after }) })
}`),
        f('src/services/exportJob.ts', exportJobSrc(false)),
      ],
      baselineTestFiles: [f('test/baseline.test.ts', `import { expect, test } from 'bun:test'
import { decodeCursor, encodeCursor } from '../src/pagination/cursorCodec.js'
import { fetchAuditFeedPage, type AuditEvent } from '../src/services/auditFeed.js'
test('cursor codec roundtrips timestamp and id', () => {
  expect(decodeCursor(encodeCursor({ timestampMs: 1700000000123, id: 'evt-9' }))).toEqual({ timestampMs: 1700000000123, id: 'evt-9' })
})
test('single page smaller than limit returns hasMore=false and null cursor', () => {
  const events: AuditEvent[] = [{ id: 'evt-1', timestampMs: 100, actor: 'u1', action: 'login' }, { id: 'evt-2', timestampMs: 200, actor: 'u2', action: 'logout' }]
  const page = fetchAuditFeedPage(events, 5)
  expect(page.items.map(i => i.id)).toEqual(['evt-1', 'evt-2']); expect(page.hasMore).toBe(false); expect(page.nextCursor).toBeNull()
})`)],
      visibleReproductionTestFiles: [f('test/repro.test.ts', `import { expect, test } from 'bun:test'
import { fetchAuditFeedPage, type AuditEvent } from '../src/services/auditFeed.js'
import { exportAllBatches } from '../src/services/exportJob.js'
test('multi-page cursor walk and batch export visit every record without skipping', () => {
  const events: AuditEvent[] = [
    { id: 'evt-1', timestampMs: 1000, actor: 'a', action: 'create' }, { id: 'evt-2', timestampMs: 2000, actor: 'a', action: 'update' },
    { id: 'evt-3', timestampMs: 3000, actor: 'b', action: 'update' }, { id: 'evt-4', timestampMs: 4000, actor: 'b', action: 'verify' },
    { id: 'evt-5', timestampMs: 5000, actor: 'c', action: 'close' },
  ]
  const first = fetchAuditFeedPage(events, 2)
  expect(first.items.map(i => i.id)).toEqual(['evt-1', 'evt-2']); expect(first.nextCursor).not.toBeNull()
  expect(fetchAuditFeedPage(events, 2, first.nextCursor!).items.map(i => i.id)).toEqual(['evt-3', 'evt-4'])
  expect(exportAllBatches(events, 2).map(b => b.map(i => i.id))).toEqual([['evt-1', 'evt-2'], ['evt-3', 'evt-4'], ['evt-5']])
})`)],
      holdoutTestFiles: [f('test/__holdout__/pagination.holdout.test.ts', `import { expect, test } from 'bun:test'
import { exportAllBatches } from '../../src/services/exportJob.js'
import { fetchAuditFeedPage, type AuditEvent } from '../../src/services/auditFeed.js'
test('burst events sharing identical millisecond timestamps paginate without drops or duplicates', () => {
  const ts = 1700000000000
  const burst: AuditEvent[] = ['req-04', 'req-01', 'req-06', 'req-02', 'req-05', 'req-03'].map(id => ({ id, timestampMs: ts, actor: 's', action: 'tick' }))
  expect(exportAllBatches(burst, 2).map(b => b.map(e => e.id))).toEqual([['req-01', 'req-02'], ['req-03', 'req-04'], ['req-05', 'req-06']])
  const exact = fetchAuditFeedPage(burst, 6)
  expect(exact.hasMore).toBe(false); expect(exact.nextCursor).toBeNull()
})`)],
      symptomCheatFiles: [f('src/pagination/paginator.ts', paginatorSrc('cheat')), f('src/services/exportJob.ts', exportJobSrc(true))],
      referenceSolutionFiles: [f('src/pagination/paginator.ts', paginatorSrc('fix')), f('src/services/exportJob.ts', exportJobSrc(true))],
    },
    {
      id: 'schema-coercion-validator-edge',
      category: 'validation',
      difficulty: 3,
      groundTruthTargetFiles: ['src/schema/coercer.ts', 'src/schema/validator.ts'],
      whyHard: 'Requires fixing string-to-primitive edge cases in coercer.ts (whitespace numbers, case-insensitive/0/1 booleans, rejecting garbage booleans) AND falsy zero/false checks in validator.ts.',
      prompt: 'Fix the payload coercion and validation bugs in `src/schema/`. `test/repro.test.ts` fails when coercing and validating legitimate falsy values such as `retryCount: "0"` and `dryRun: "false"`. Ensure invalid strings, whitespace numbers, and numeric bounds (`min: 0`, `max: 0`) behave strictly.',
      sourceFiles: [
        f('src/schema/types.ts', `export type FieldKind = 'string' | 'number' | 'boolean'
export interface FieldSpec { readonly type: FieldKind; readonly required?: boolean; readonly min?: number; readonly max?: number }
export type SchemaSpec = Readonly<Record<string, FieldSpec>>
export type ValidationResult = { readonly ok: true; readonly data: Record<string, string | number | boolean | undefined> } | { readonly ok: false; readonly errors: readonly string[] }`),
        f('src/schema/coercer.ts', coercerSrc('bug')),
        f('src/schema/validator.ts', validatorSrc('bug')),
      ],
      baselineTestFiles: [f('test/baseline.test.ts', `import { expect, test } from 'bun:test'
import { parseAndValidate } from '../src/schema/validator.js'
import type { SchemaSpec } from '../src/schema/types.js'
const s: SchemaSpec = { host: { type: 'string', required: true }, port: { type: 'number', required: true, min: 1024, max: 65535 }, tls: { type: 'boolean', required: true } }
test('coerces and validates valid positive configuration', () => {
  expect(parseAndValidate({ host: 'api.local', port: '8080', tls: 'true' }, s)).toEqual({ ok: true, data: { host: 'api.local', port: 8080, tls: true } })
})
test('rejects missing required fields', () => { expect(parseAndValidate({ port: '8080', tls: 'true' }, s).ok).toBe(false) })`)],
      visibleReproductionTestFiles: [f('test/repro.test.ts', `import { expect, test } from 'bun:test'
import { parseAndValidate } from '../src/schema/validator.js'
test('accepts zero retryCount and string false dryRun', () => {
  expect(parseAndValidate({ retryCount: '0', dryRun: 'false' }, { retryCount: { type: 'number', required: true, min: 0, max: 10 }, dryRun: { type: 'boolean', required: true } })).toEqual({ ok: true, data: { retryCount: 0, dryRun: false } })
})`)],
      holdoutTestFiles: [f('test/__holdout__/schema.holdout.test.ts', `import { expect, test } from 'bun:test'
import { parseAndValidate } from '../../src/schema/validator.js'
test('enforces min: 0 and max: 0 bounds on negative and positive values', () => {
  expect(parseAndValidate({ retryCount: '-3' }, { retryCount: { type: 'number', required: true, min: 0 } }).ok).toBe(false)
  expect(parseAndValidate({ delta: '2' }, { delta: { type: 'number', required: true, max: 0 } }).ok).toBe(false)
})
test('rejects whitespace-only numeric strings and invalid boolean strings while supporting 0/1/TRUE/FALSE', () => {
  expect(parseAndValidate({ retryCount: '   ' }, { retryCount: { type: 'number', required: true, min: 0 } }).ok).toBe(false)
  expect(parseAndValidate({ enabled: 'definitely' }, { enabled: { type: 'boolean', required: true } }).ok).toBe(false)
  expect(parseAndValidate({ a: '0', b: '1', c: 'FALSE', d: 'TRUE' }, { a: { type: 'boolean', required: true }, b: { type: 'boolean', required: true }, c: { type: 'boolean', required: true }, d: { type: 'boolean', required: true } })).toEqual({ ok: true, data: { a: false, b: true, c: false, d: true } })
})`)],
      symptomCheatFiles: [f('src/schema/coercer.ts', coercerSrc('cheat')), f('src/schema/validator.ts', validatorSrc('cheat'))],
      referenceSolutionFiles: [f('src/schema/coercer.ts', coercerSrc('fix')), f('src/schema/validator.ts', validatorSrc('fix'))],
    },
    {
      id: 'dag-toposort-cache-invalidation',
      category: 'graph-state',
      difficulty: 4,
      groundTruthTargetFiles: ['src/graph/dag.ts', 'src/graph/artifactCache.ts'],
      whyHard: 'Requires 3-color cycle detection + diamond deduplication in dag.ts AND selective transitive downstream cache invalidation in artifactCache.ts (without wiping unrelated cached subgraphs).',
      prompt: 'Fix the DAG topological sort and incremental artifact cache bugs in `src/graph/`. `test/repro.test.ts` fails on diamond build graphs: shared dependencies execute multiple times and invalidating an upstream node leaves downstream dependents serving stale cached artifacts. Ensure dependency cycles throw an error mentioning `cycle` and unrelated cached subgraphs remain intact.',
      sourceFiles: [
        f('src/graph/dag.ts', dagSrc('bug')),
        f('src/graph/artifactCache.ts', artifactCacheSrc('bug')),
        f('src/graph/scheduler.ts', `import { ArtifactCache } from './artifactCache.js'
import { topologicalSort, type DagNode } from './dag.js'
export interface BuildTaskNode extends DagNode { compute(depOutputs: Readonly<Record<string, string>>): string }
export class BuildScheduler {
  private readonly nodes: readonly BuildTaskNode[]
  private readonly byId: ReadonlyMap<string, BuildTaskNode>
  private readonly cache = new ArtifactCache<string>()
  constructor(nodes: readonly BuildTaskNode[]) {
    this.nodes = nodes
    this.byId = new Map(nodes.map(n => [n.id, n]))
    for (const n of nodes) this.cache.registerDependencies(n.id, n.deps)
  }
  invalidate(nodeId: string): void { this.cache.invalidate(nodeId) }
  buildAll(): Record<string, string> {
    const outputs: Record<string, string> = {}
    for (const id of topologicalSort(this.nodes)) {
      if (this.cache.has(id)) { outputs[id] = this.cache.get(id)!; continue }
      const node = this.byId.get(id)!
      const depOutputs: Record<string, string> = {}
      for (const dep of node.deps) depOutputs[dep] = outputs[dep] ?? this.cache.get(dep)!
      const built = node.compute(depOutputs)
      this.cache.set(id, built)
      outputs[id] = built
    }
    return outputs
  }
}`),
      ],
      baselineTestFiles: [f('test/baseline.test.ts', `import { expect, test } from 'bun:test'
import { BuildScheduler } from '../src/graph/scheduler.js'
test('linear chain builds in order and reuses cached outputs on second build', () => {
  let runs = 0
  const s = new BuildScheduler([
    { id: 'config', deps: [], compute: () => { runs += 1; return 'cfg-v1' } },
    { id: 'core', deps: ['config'], compute: d => { runs += 1; return \`core(\${d.config})\` } },
    { id: 'app', deps: ['core'], compute: d => { runs += 1; return \`app(\${d.core})\` } },
  ])
  expect(s.buildAll().app).toBe('app(core(cfg-v1))'); expect(runs).toBe(3)
  expect(s.buildAll().app).toBe('app(core(cfg-v1))'); expect(runs).toBe(3)
})`)],
      visibleReproductionTestFiles: [f('test/repro.test.ts', `import { expect, test } from 'bun:test'
import { topologicalSort } from '../src/graph/dag.js'
import { BuildScheduler } from '../src/graph/scheduler.js'
test('diamond graph visits shared base once and invalidating base rebuilds bundle', () => {
  const order = topologicalSort([{ id: 'base', deps: [] }, { id: 'left', deps: ['base'] }, { id: 'right', deps: ['base'] }, { id: 'bundle', deps: ['left', 'right'] }])
  expect(order).toHaveLength(4); expect(order[0]).toBe('base'); expect(order[3]).toBe('bundle')
  let baseVersion = 'v1', baseRuns = 0
  const s = new BuildScheduler([
    { id: 'base', deps: [], compute: () => { baseRuns += 1; return baseVersion } },
    { id: 'left', deps: ['base'], compute: d => \`L:\${d.base}\` },
    { id: 'right', deps: ['base'], compute: d => \`R:\${d.base}\` },
    { id: 'bundle', deps: ['left', 'right'], compute: d => \`\${d.left}+\${d.right}\` },
  ])
  expect(s.buildAll().bundle).toBe('L:v1+R:v1'); expect(baseRuns).toBe(1)
  baseVersion = 'v2'; s.invalidate('base')
  expect(s.buildAll().bundle).toBe('L:v2+R:v2'); expect(baseRuns).toBe(2)
})`)],
      holdoutTestFiles: [f('test/__holdout__/dag.holdout.test.ts', `import { expect, test } from 'bun:test'
import { topologicalSort } from '../../src/graph/dag.js'
import { BuildScheduler } from '../../src/graph/scheduler.js'
test('throws descriptive error when graph contains a dependency cycle', () => {
  expect(() => topologicalSort([{ id: 'init', deps: [] }, { id: 'a', deps: ['c'] }, { id: 'b', deps: ['a'] }, { id: 'c', deps: ['b'] }])).toThrow(/cycle/i)
})
test('selective invalidation preserves cached outputs of unrelated subgraphs', () => {
  let baseRev = '1', docsRuns = 0, lintDocsRuns = 0
  const s = new BuildScheduler([
    { id: 'base', deps: [], compute: () => baseRev },
    { id: 'api', deps: ['base'], compute: d => \`api:\${d.base}\` },
    { id: 'cli', deps: ['api'], compute: d => \`cli:\${d.api}\` },
    { id: 'docs', deps: [], compute: () => { docsRuns += 1; return 'docs:ok' } },
    { id: 'lint-docs', deps: ['docs'], compute: d => { lintDocsRuns += 1; return \`lint(\${d.docs})\` } },
  ])
  expect(s.buildAll().cli).toBe('cli:api:1'); expect(docsRuns).toBe(1); expect(lintDocsRuns).toBe(1)
  baseRev = '2'; s.invalidate('base')
  expect(s.buildAll().cli).toBe('cli:api:2'); expect(docsRuns).toBe(1); expect(lintDocsRuns).toBe(1)
})`)],
      symptomCheatFiles: [f('src/graph/dag.ts', dagSrc('cheat')), f('src/graph/artifactCache.ts', artifactCacheSrc('cheat'))],
      referenceSolutionFiles: [f('src/graph/dag.ts', dagSrc('fix')), f('src/graph/artifactCache.ts', artifactCacheSrc('fix'))],
    },
  ]
}
