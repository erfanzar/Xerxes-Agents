// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * xerxes-bench SWE CLI. Tiers (cheapest first):
 *   traps     Tier 0, $0: deterministic trap track against a scripted local model (default, CI).
 *   sweep     Tier 1 ($0, --upstream http://127.0.0.1:...) or Tier 2 (cheap API, --max-usd cap).
 *   estimate  Print the Tier 2 cost estimate only.
 *   smoke     Go/no-go gate: does an arm actually route its traffic through the proxy?
 *   report    Re-render a report from records.jsonl.
 *   import-verified  Build verified tasks from a LOCAL SWE-bench Verified JSON export.
 */

import { appendFile, cp, mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { parseArgs } from 'node:util'

import { adapterById, resolveArm, type ProviderApi } from './adapters.js'
import { createBaselineWorktree, removeBaselineWorktree } from './baseline.js'
import { sseText, startScriptedUpstream } from './fakeUpstream.js'
import { goldTestTotals, scorePrivateTask, type ExpectedTotals, type ScoreResult } from './grader.js'
import { importVerifiedRows, loadTaskManifest, type BenchTask, type PrivateTask } from './manifest.js'
import { DEFAULT_PRICING, estimateSweepCost, formatEstimate, parsePrice, priceLookup, type EstimateInput } from './pricing.js'
import { startMeteringProxy } from './proxy.js'
import { runSweep, toolEnv, type RunRecord } from './runner.js'
import { renderReport, summarize } from './stats.js'
import { PI_DIALECT, XERXES_DIALECT, renderTrapResults, runTrapTrack } from './traps.js'
import { bunCommandRunner, errorMessage } from './types.js'

export const DEFAULT_MAX_CALLS_PER_RUN = 40
export const DEFAULT_MAX_USD = 10

const USAGE = `usage: bun xerxes/bench/swe/cli.ts <command> [options]
  traps     [--arm xerxes|pi] [--work <dir>]
  estimate  --tasks N [--seeds 1] [--arms 3] --model M [--price in,out[,cr[,cw]]] [--max-usd 10] [--max-calls 40]
  baseline  create --dir <new dir> [--ref HEAD]   (detached git worktree + bun install --frozen-lockfile)
  baseline  remove --dir <dir>
  sweep     --manifest m.json --arms xerxes,xerxes-head=<dir>/xerxes/src/cli.ts[#oneshot|#headless],pi,hermes
            --provider openai|anthropic --model M --upstream URL
            [--seeds 1] [--limit 20] [--max-calls 40] [--max-usd 10] [--price ...] [--yes] [--work <dir>]
            [--run-timeout-s 1800]   (per-run wall-clock cap; the harness is SIGKILLed after it)
            [--log-calls]            (opt-in: redacted per-call request/response logs in runs/<id>/calls/)
            [--context-window N]     (model context window in tokens, passed to every arm; default: harness default)
            (upstream key: BENCH_UPSTREAM_API_KEY env; never a flag)
  smoke     --arm xerxes|pi|hermes [--work <dir>] [--context-window N]
  report    --records <records.jsonl>
  score     --manifest m.json --work <sweep work dir>   (offline partial score: tests passed / total per run,
            on a copy of each final workspace; no model calls; writes <work>/scores.jsonl)
  import-verified --dataset rows.json --ids ids.txt --out verified.json`

const num = (value: string | undefined, fallback: number, label: string): number => {
  if (value === undefined) return fallback
  const n = Number(value)
  if (!Number.isFinite(n) || n < 0) throw new Error(`${label} must be a non-negative number: ${value}`)
  return n
}

/** `--context-window`: undefined when omitted, otherwise a positive integer token count. */
export function parseContextWindow(value: string | undefined): number | undefined {
  if (value === undefined) return undefined
  const n = Number(value)
  if (!Number.isSafeInteger(n) || n < 1) throw new Error(`--context-window must be a positive integer token count: ${value}`)
  return n
}

const isLocal = (url: string): boolean => /^http:\/\/(127\.0\.0\.1|localhost|\[::1\])(:\d+)?(\/|$)/.test(url)

export interface RunScore extends ScoreResult {
  readonly runId: string
  readonly taskId: string
  readonly arm: string
  readonly seed: number
  readonly resolved: boolean
  /** passed / total, 0 when total is 0. */
  readonly score: number
}

/**
 * Offline partial score for every non-skipped private-task run in `records`. Gold totals are computed
 * once per task in a scratch dir and used as the denominator. Each workspace is copied to scratch first.
 */
export async function scoreRuns(params: {
  readonly records: readonly RunRecord[]
  readonly tasks: readonly BenchTask[]
  readonly runsDir: string
  readonly runCommand: typeof bunCommandRunner
  readonly scratchRoot?: string
}): Promise<RunScore[]> {
  const scratch = await mkdtemp(join(params.scratchRoot ?? tmpdir(), 'bench-score-'))
  try {
    const env = toolEnv(join(scratch, 'home'))
    await mkdir(join(scratch, 'home'), { recursive: true })
    const byId = new Map(params.tasks.filter((t): t is PrivateTask => t.kind === 'private').map(t => [t.id, t]))
    const gold = new Map<string, ExpectedTotals>()
    const out: RunScore[] = []
    for (const record of params.records) {
      if (record.skipped) continue
      const task = byId.get(record.taskId)
      if (task === undefined) throw new Error(`no private task ${record.taskId} in the manifest`)
      let expected = gold.get(task.id)
      if (expected === undefined) {
        expected = await goldTestTotals({ task, scratchDir: join(scratch, `gold-${task.id}`), runCommand: params.runCommand, env })
        gold.set(task.id, expected)
      }
      const copy = join(scratch, `run-${record.runId}`)
      await cp(join(params.runsDir, record.runId, 'workspace'), copy, { recursive: true })
      const result = await scorePrivateTask({ task, workspaceDir: copy, runCommand: params.runCommand, env, expected })
      await rm(copy, { recursive: true, force: true })
      out.push({ runId: record.runId, taskId: record.taskId, arm: record.arm, seed: record.seed, resolved: record.resolved, ...result, score: result.total === 0 ? 0 : result.passed / result.total })
    }
    return out
  } finally { await rm(scratch, { recursive: true, force: true }) }
}

export function estimateInputFor(params: { tasks: number; seeds: number; arms: number; maxCalls: number; model: string; price?: string; maxUsd: number }): EstimateInput {
  const price = params.price === undefined ? priceLookup(DEFAULT_PRICING)(params.model) : parsePrice(params.price)
  if (price === undefined) throw new Error(`no price for model "${params.model}"; pass --price in,out (USD per 1M tokens)`)
  return {
    tasks: params.tasks, seeds: params.seeds, arms: params.arms,
    maxCallsPerRun: params.maxCalls, expectedCallsPerRun: Math.min(params.maxCalls, 25),
    avgPromptTokensPerCall: 30_000, avgOutputTokensPerCall: 800, cacheHitRate: 0.5,
    price, maxUsd: params.maxUsd,
  }
}

async function main(argv: readonly string[]): Promise<number> {
  const [command, ...rest] = argv
  const { values, positionals } = parseArgs({
    args: rest,
    strict: true,
    options: {
      arm: { type: 'string' }, arms: { type: 'string' }, work: { type: 'string' }, manifest: { type: 'string' },
      provider: { type: 'string' }, model: { type: 'string' }, upstream: { type: 'string' }, seeds: { type: 'string' },
      limit: { type: 'string' }, tasks: { type: 'string' }, 'max-calls': { type: 'string' }, 'max-usd': { type: 'string' },
      price: { type: 'string' }, yes: { type: 'boolean' }, records: { type: 'string' }, dataset: { type: 'string' },
      ids: { type: 'string' }, out: { type: 'string' }, dir: { type: 'string' }, ref: { type: 'string' },
      'run-timeout-s': { type: 'string' }, 'log-calls': { type: 'boolean' }, 'context-window': { type: 'string' },
    },
    allowPositionals: true,
  })
  const work = resolve(values.work ?? '.bench-work')
  const maxCalls = num(values['max-calls'], DEFAULT_MAX_CALLS_PER_RUN, '--max-calls')
  const contextWindow = parseContextWindow(values['context-window'])

  if (command !== 'baseline' && positionals.length > 0) throw new Error(`unexpected argument: ${positionals[0]}`)

  switch (command) {
    case 'baseline': {
      const action = positionals[0]
      if (values.dir === undefined) throw new Error('baseline needs --dir <dir>')
      const repoRoot = resolve(import.meta.dir, '../../..')
      if (action === 'create') {
        const baseline = await createBaselineWorktree({ repoRoot, directory: values.dir, runCommand: bunCommandRunner, ...(values.ref === undefined ? {} : { ref: values.ref }) })
        process.stdout.write(`baseline ${baseline.ref} at ${baseline.directory}\narm spec: xerxes-base=${baseline.cliPath}\nremove with: bun xerxes/bench/swe/cli.ts baseline remove --dir ${baseline.directory}\n`)
        return 0
      }
      if (action === 'remove') {
        await removeBaselineWorktree({ repoRoot, directory: values.dir, runCommand: bunCommandRunner })
        process.stdout.write(`removed ${resolve(values.dir)}\n`)
        return 0
      }
      throw new Error('baseline action must be create or remove')
    }
    case 'traps': {
      const arm = values.arm ?? 'xerxes'
      const dialect = arm === 'pi' ? PI_DIALECT : XERXES_DIALECT
      const results = await runTrapTrack({ adapter: adapterById(arm), dialect, workRoot: join(work, 'traps') })
      process.stdout.write(renderTrapResults(results))
      return results.every(r => r.passed) ? 0 : 1
    }
    case 'estimate': {
      const input = estimateInputFor({
        tasks: num(values.tasks, 20, '--tasks'), seeds: num(values.seeds, 1, '--seeds'), arms: num(values.arms, 3, '--arms'),
        maxCalls, model: values.model ?? 'deepseek-chat', maxUsd: num(values['max-usd'], DEFAULT_MAX_USD, '--max-usd'),
        ...(values.price === undefined ? {} : { price: values.price }),
      })
      process.stdout.write(`${formatEstimate(input, estimateSweepCost(input))}\n`)
      return 0
    }
    case 'smoke': {
      // Go/no-go: the arm must send its model call to our local scripted upstream.
      const arm = adapterById(values.arm ?? 'xerxes')
      const upstream = startScriptedUpstream(() => sseText('SMOKE_OK'))
      try {
        const dir = join(work, `smoke-${arm.id}`)
        await mkdir(join(dir, 'workspace'), { recursive: true }); await mkdir(join(dir, 'home'), { recursive: true })
        await writeFile(join(dir, 'prompt.md'), 'Reply with SMOKE_OK.', 'utf8')
        const spec = await arm.prepare({
          runId: 'smoke', workspaceDir: join(dir, 'workspace'), homeDir: join(dir, 'home'), promptFile: join(dir, 'prompt.md'),
          promptText: 'Reply with SMOKE_OK.', proxyBaseUrl: upstream.url, provider: 'openai', model: 'gpt-4o', maxCalls: 2, timeoutMs: 120_000,
          ...(contextWindow === undefined ? {} : { contextWindow }),
        })
        const result = await bunCommandRunner(spec)
        const go = upstream.bodies.length > 0
        process.stdout.write(`${arm.id}: ${go ? 'GO' : 'NO-GO'} (requests seen by local upstream: ${upstream.bodies.length}, exit ${result.exitCode})\n`)
        if (!go) process.stdout.write(`stderr tail: ${result.stderr.trim().split('\n').slice(-5).join(' | ')}\n`)
        return go ? 0 : 1
      } finally { await upstream.stop() }
    }
    case 'report': {
      if (values.records === undefined) throw new Error('--records is required')
      const records = (await readFile(values.records, 'utf8')).split('\n').filter(Boolean).map(l => JSON.parse(l) as RunRecord)
      process.stdout.write(renderReport(summarize(records)))
      return 0
    }
    case 'score': {
      if (values.manifest === undefined || values.work === undefined) throw new Error('score needs --manifest and --work')
      const records = (await readFile(join(work, 'records.jsonl'), 'utf8')).split('\n').filter(Boolean).map(l => JSON.parse(l) as RunRecord)
      const manifest = await loadTaskManifest(values.manifest)
      const scores = await scoreRuns({ records, tasks: manifest.tasks, runsDir: join(work, 'runs'), runCommand: bunCommandRunner })
      await writeFile(join(work, 'scores.jsonl'), scores.map(s => `${JSON.stringify(s)}\n`).join(''), 'utf8')
      for (const s of scores) process.stdout.write(`${s.runId}: ${s.passed}/${s.total} (hidden ${s.hiddenPassed}/${s.hiddenTotal})${s.resolved ? ' RESOLVED' : ''}${s.parsed ? '' : ' [unparsed]'}\n`)
      process.stdout.write(`Scores: ${join(work, 'scores.jsonl')}\n`)
      return 0
    }
    case 'import-verified': {
      if (values.dataset === undefined || values.ids === undefined || values.out === undefined) throw new Error('--dataset, --ids and --out are required')
      const rows: unknown = JSON.parse(await readFile(values.dataset, 'utf8'))
      if (!Array.isArray(rows)) throw new Error('--dataset must be a JSON array of rows')
      const ids = (await readFile(values.ids, 'utf8')).split('\n').map(l => l.trim()).filter(l => l && !l.startsWith('#'))
      const { tasks, missingIds } = importVerifiedRows(rows, ids)
      await writeFile(values.out, `${JSON.stringify(tasks, null, 2)}\n`, 'utf8')
      process.stdout.write(`wrote ${tasks.length} verified tasks to ${values.out}${missingIds.length ? `; missing: ${missingIds.join(', ')}` : ''}\n`)
      return missingIds.length === 0 ? 0 : 1
    }
    case 'sweep': {
      if (values.manifest === undefined || values.model === undefined || values.upstream === undefined || values.arms === undefined) {
        throw new Error('sweep needs --manifest, --arms, --model and --upstream')
      }
      const provider = (values.provider ?? 'openai') as ProviderApi
      if (provider !== 'openai' && provider !== 'anthropic') throw new Error('--provider must be openai or anthropic')
      const manifest = await loadTaskManifest(values.manifest)
      const tasks = manifest.tasks.slice(0, num(values.limit, 20, '--limit'))
      const arms = await Promise.all(values.arms.split(',').map(a => resolveArm(a.trim())))
      if (new Set(arms.map(a => a.id)).size !== arms.length) throw new Error('arm ids must be unique (use id=<cli.ts> for a second xerxes build)')
      const seeds = num(values.seeds, 1, '--seeds')
      const local = isLocal(values.upstream)
      const maxUsd = local ? Number.POSITIVE_INFINITY : num(values['max-usd'], DEFAULT_MAX_USD, '--max-usd')
      const overridePrice = values.price === undefined ? undefined : parsePrice(values.price)
      if (!local) {
        const input = estimateInputFor({ tasks: tasks.length, seeds, arms: arms.length, maxCalls, model: values.model, maxUsd, ...(values.price === undefined ? {} : { price: values.price }) })
        process.stdout.write(`Tier 2 estimate:\n${formatEstimate(input, estimateSweepCost(input))}\n`)
        if (values.yes !== true) { process.stdout.write('Not spending without --yes.\n'); return 3 }
      } else process.stdout.write('Tier 1: local upstream, $0, no dollar cap.\n')
      for (const arm of arms) if (!arm.confirmed) process.stderr.write(`warning: arm ${arm.id} is UNCONFIRMED; run \`smoke --arm ${arm.id}\` first. ${arm.notes.join(' ')}\n`)
      const upstreamKey = process.env.BENCH_UPSTREAM_API_KEY
      const proxy = startMeteringProxy({
        upstream: values.upstream, prices: priceLookup(DEFAULT_PRICING, overridePrice ?? (local ? { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } : undefined)),
        maxUsd, defaultRunCaps: { maxCalls }, ...(upstreamKey === undefined ? {} : { upstreamApiKey: upstreamKey }),
      })
      const recordsPath = join(work, 'records.jsonl')
      await mkdir(work, { recursive: true })
      await writeFile(recordsPath, '', 'utf8')
      try {
        const records = await runSweep({
          tasks, arms, seeds, workRoot: join(work, 'runs'), proxy: { core: proxy, baseUrlFor: proxy.baseUrlFor },
          runCommand: bunCommandRunner, provider, model: values.model, maxCallsPerRun: maxCalls, harnessTimeoutMs: Math.max(1, num(values['run-timeout-s'], 1800, '--run-timeout-s')) * 1000,
          logCalls: values['log-calls'] === true,
          ...(contextWindow === undefined ? {} : { contextWindow }),
          onRecord: async record => {
            await appendFile(recordsPath, `${JSON.stringify(record)}\n`, 'utf8')
            process.stderr.write(`${record.runId}: ${record.skipped ? 'skipped' : record.resolved ? 'RESOLVED' : 'unresolved'} ($${record.costUsd.toFixed(4)}, ${record.modelCalls} calls)\n`)
          },
        })
        process.stdout.write(renderReport(summarize(records)))
        const stopped = proxy.stoppedReason()
        if (stopped !== undefined) process.stdout.write(`Sweep stopped early: ${stopped}\n`)
        process.stdout.write(`Records: ${recordsPath}\n`)
        return 0
      } finally { await proxy.stop() }
    }
    default:
      process.stderr.write(`${USAGE}\n`)
      return command === undefined || command === '--help' ? 0 : 2
  }
}

if (import.meta.main) {
  try { process.exitCode = await main(Bun.argv.slice(2)) }
  catch (error) { process.stderr.write(`bench: ${errorMessage(error)}\n`); process.exitCode = 2 }
}

export { main as benchMain }
