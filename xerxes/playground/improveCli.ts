// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { chmod, lstat, mkdir, mkdtemp, readFile, realpath, rm, writeFile } from 'node:fs/promises'
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'

import {
  cliWriters,
  createAgentForContext,
  errorMessage,
  isRecord,
  loadSessionPortFactory,
  positiveInteger,
  requiredArgument,
  type StandardSuiteCliDependencies,
} from './cliCommon.js'
import type { NativeHardTask } from './hard.js'
import { createNativeHardTasks } from './hardTasks.js'
import {
  formatImprovementPlan, formatImprovementReport, planImprovement, runImprovement,
  type CandidateWorkspacePort, type HarnessCandidate, type HarnessEdit, type ImproveBudget,
} from './improve.js'
import { createEvaluationIsolation, type EvaluationIsolation } from './isolation.js'

export const IMPROVE_CLI_USAGE = [
  'Usage: bun run --cwd xerxes playground:improve -- --transport <module> --proposals <json> --max-candidates N --max-task-runs N [options]',
  '', 'Options:',
  '  --transport <module>   Bun module exporting createEvaluationSessionPort(context).',
  '  --proposals <json>     JSON array of HarnessCandidate objects or HarnessEdit objects.',
  '  --max-candidates N     Positive ceiling, excluding baseline, including conditional composition.',
  '  --max-task-runs N      Positive ceiling for all baseline, individual, and composed task runs.',
  '  --max-tokens N         Optional ceiling on reported contextTokens (not billing usage).',
  '  --max-wall-ms N        Optional wall-clock deadline in milliseconds.',
  '  -k, --keyword <text>   Select the same hard task names for every candidate.',
  '  --run-root <dir>       Parent directory for private evaluation runs.',
  '  --dry-run              Print the declared plan; never import a transport or create a runtime.',
  '  -h, --help             Show this help.',
  '', 'Edit format: { id, scope: "INV"|"DOM", target: "agent_yaml"|"skill"|"prompt_addendum",',
  '  description, apply: { path: "relative/harness/file", content: "full replacement" } }',
  'Harness paths resolve against the current directory. Only referenced files are copied.',
  'The explicit transport receives a separate candidate workspace and home; it must load',
  "that workspace's harness files and honor cancellation/close. No credentials are discovered.",
  'This command never applies recommendations to the source repository.',
].join('\n')

export interface ImproveCliOptions {
  readonly help: boolean
  readonly dryRun: boolean
  readonly transportModule: string | undefined
  readonly proposalsFile: string | undefined
  readonly maxCandidates: number | undefined
  readonly maxTaskRuns: number | undefined
  readonly maxTokens: number | undefined
  readonly maxWallMs: number | undefined
  readonly keyword: string | undefined
  readonly runRoot: string
}

export interface ImproveCliDependencies extends StandardSuiteCliDependencies {
  readonly cwd?: string
  readonly tasks?: readonly NativeHardTask[]
  readonly signal?: AbortSignal
}

export function parseImproveCliOptions(args: readonly string[], cwd = process.cwd()): ImproveCliOptions {
  let help = false, dryRun = false
  let transportModule: string | undefined, proposalsFile: string | undefined, keyword: string | undefined
  let maxCandidates: number | undefined, maxTaskRuns: number | undefined, maxTokens: number | undefined, maxWallMs: number | undefined
  let runRoot = resolve(cwd, '.xerxes', 'evaluations')
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]!
    if (arg === '--') continue
    if (arg === '--help' || arg === '-h') { help = true; continue }
    if (arg === '--dry-run') { dryRun = true; continue }
    const val = requiredArgument(args[++i], arg)
    switch (arg) {
      case '--transport': transportModule = resolve(cwd, val); break
      case '--proposals': proposalsFile = resolve(cwd, val); break
      case '--max-candidates': maxCandidates = positiveInteger(Number(val), arg); break
      case '--max-task-runs': maxTaskRuns = positiveInteger(Number(val), arg); break
      case '--max-tokens': maxTokens = positiveInteger(Number(val), arg); break
      case '--max-wall-ms': maxWallMs = positiveInteger(Number(val), arg); break
      case '--keyword': case '-k': keyword = val; break
      case '--run-root': runRoot = resolve(cwd, val); break
      default: throw new TypeError(`unknown argument: ${arg}`)
    }
  }
  return { help, dryRun, transportModule, proposalsFile, maxCandidates, maxTaskRuns, maxTokens, maxWallMs, keyword, runRoot }
}

/** Exported process-style CLI entry for offline tests and embedding, with no credential discovery. */
export async function runImproveCli(args: readonly string[], dependencies: ImproveCliDependencies = {}): Promise<number> {
  const { write, writeError } = cliWriters(dependencies)
  const cwd = resolve(dependencies.cwd ?? process.cwd())
  let options: ImproveCliOptions
  try { options = parseImproveCliOptions(args, cwd) } catch (error) {
    await writeError(`harness improve: ${errorMessage(error)}\n\n${IMPROVE_CLI_USAGE}\n`)
    return 2
  }
  if (options.help) { await write(`${IMPROVE_CLI_USAGE}\n`); return 0 }
  if (!options.dryRun && options.transportModule === undefined && dependencies.createSessionPort === undefined) {
    await writeError(`harness improve: --transport <module> is required for execution; supply an explicit transport or use --dry-run\n\n${IMPROVE_CLI_USAGE}\n`)
    return 2
  }
  if (options.proposalsFile === undefined || options.maxCandidates === undefined || options.maxTaskRuns === undefined) {
    await writeError(`harness improve: --proposals, --max-candidates and --max-task-runs are required; declare the budget before running\n\n${IMPROVE_CLI_USAGE}\n`)
    return 2
  }
  let isolation: EvaluationIsolation | undefined
  try {
    const proposals = parseProposals(JSON.parse(await readFile(options.proposalsFile, 'utf8')))
    const tasks = (dependencies.tasks ?? createNativeHardTasks()).filter(t => options.keyword === undefined || t.name.includes(options.keyword))
    const budget: ImproveBudget = {
      maxCandidates: options.maxCandidates, maxTaskRuns: options.maxTaskRuns,
      ...(options.maxTokens === undefined ? {} : { maxTokens: options.maxTokens }),
      ...(options.maxWallMs === undefined ? {} : { maxWallMs: options.maxWallMs }),
    }
    const plan = planImprovement({ baseline: { id: 'baseline', edits: [] }, proposals, tasks, budget })
    await write(`${formatImprovementPlan(plan)}\n`)
    if (options.dryRun) return 0
    const snapshot = await snapshotHarness(cwd, plan.candidates.flatMap(c => c.edits))
    isolation = await (dependencies.createIsolation ?? createEvaluationIsolation)({ rootDirectory: options.runRoot })
    await chmod(isolation.runDirectory, 0o700)
    const factory = dependencies.createSessionPort ?? await loadSessionPortFactory(options.transportModule!)
    const controller = new AbortController()
    const cancel = () => controller.abort()
    process.once('SIGINT', cancel)
    try {
      const result = await runImprovement(plan, {
        workspaces: copyWorkspaces(isolation.workspaceDirectory, snapshot),
        tasks,
        signal: dependencies.signal === undefined ? controller.signal : AbortSignal.any([controller.signal, dependencies.signal]),
        agentFor: async directory => {
          const homeDirectory = join(directory, '.improve-home')
          await mkdir(homeDirectory, { mode: 0o700 })
          return (await createAgentForContext({ homeDirectory, runDirectory: directory, workspaceDirectory: directory }, factory)).agent
        },
      })
      await write(`${formatImprovementReport(result)}\n`)
      return result.status === 'completed' ? 0 : result.status === 'cancelled' ? 130 : 1
    } finally { process.removeListener('SIGINT', cancel) }
  } catch (error) {
    await writeError(`harness improve: ${errorMessage(error)}\n`)
    return 1
  } finally { if (isolation !== undefined) await isolation.cleanup() }
}

export async function improveMain(args: readonly string[] = process.argv.slice(2)): Promise<number> {
  return runImproveCli(args)
}

function copyWorkspaces(root: string, snapshot: ReadonlyMap<string, string>): CandidateWorkspacePort {
  return {
    create: async (_id, edits) => {
      const directory = await mkdtemp(join(root, 'candidate-'))
      try {
        for (const [path, content] of snapshot) await writeCandidateFile(directory, path, content)
        for (const edit of edits) await writeCandidateFile(directory, edit.apply.path, edit.apply.content)
        return { directory, dispose: () => rm(directory, { recursive: true, force: true }) }
      } catch (error) {
        await rm(directory, { recursive: true, force: true })
        throw error
      }
    },
  }
}

async function snapshotHarness(sourceDirectory: string, edits: readonly HarnessEdit[]): Promise<ReadonlyMap<string, string>> {
  const root = await realpath(sourceDirectory)
  const snapshot = new Map<string, string>()
  for (const path of new Set(edits.map(e => e.apply.path))) {
    const source = childPath(root, path)
    let current = root, missing = false
    for (const part of relative(root, source).split(sep)) {
      current = join(current, part)
      try {
        if ((await lstat(current)).isSymbolicLink()) throw new Error(`harness file symlink is not allowed: ${path}`)
      } catch (error) {
        if (isRecord(error) && error.code === 'ENOENT') { missing = true; break }
        throw error
      }
    }
    if (missing) continue
    const canonical = await realpath(source)
    childPath(root, relative(root, canonical))
    snapshot.set(path, await readFile(canonical, 'utf8'))
  }
  return snapshot
}

async function writeCandidateFile(directory: string, path: string, content: string): Promise<void> {
  const destination = childPath(directory, path)
  await mkdir(dirname(destination), { recursive: true, mode: 0o700 })
  await writeFile(destination, content, { encoding: 'utf8', mode: 0o600 })
}

function childPath(root: string, path: string): string {
  const target = resolve(root, path)
  const child = relative(root, target)
  if (!child || child === '..' || child.startsWith(`..${sep}`) || isAbsolute(child) || isAbsolute(path)) {
    throw new Error(`harness path must remain inside its candidate directory: ${path}`)
  }
  return target
}

function parseProposals(value: unknown): HarnessCandidate[] | HarnessEdit[] {
  if (!Array.isArray(value)) throw new Error('--proposals JSON must be an array of HarnessCandidate or HarnessEdit objects')
  if (value.every(item => isRecord(item) && 'edits' in item)) {
    return value.map(item => {
      if (!isRecord(item) || typeof item.id !== 'string' || !Array.isArray(item.edits)) throw new Error('each candidate needs id and edits[]')
      return { id: item.id, edits: item.edits.map(parseEdit) }
    })
  }
  return value.map(parseEdit)
}

function parseEdit(value: unknown): HarnessEdit {
  if (!isRecord(value) || typeof value.id !== 'string' || typeof value.description !== 'string'
    || (value.scope !== 'INV' && value.scope !== 'DOM')
    || (value.target !== 'agent_yaml' && value.target !== 'skill' && value.target !== 'prompt_addendum')
    || !isRecord(value.apply) || typeof value.apply.path !== 'string' || typeof value.apply.content !== 'string') {
    throw new Error('each edit requires id, scope INV|DOM, target agent_yaml|skill|prompt_addendum, description, and apply: { path, content }')
  }
  return { id: value.id, scope: value.scope, target: value.target, description: value.description, apply: { path: value.apply.path, content: value.apply.content } }
}

if (import.meta.main) process.exitCode = await improveMain()
