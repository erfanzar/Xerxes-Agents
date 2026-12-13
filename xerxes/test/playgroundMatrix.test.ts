// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, beforeEach, expect, test } from 'bun:test'
import { readFile, rm, writeFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'

import { createBenchmarkAdapter, createSyntheticPrivateAdapter } from '../playground/benchmarks/index.js'
import { loadSessionPortFactory, parseMatrixFile, parseRunMetrics, runMatrix, type MatrixFile, type MetricsReportingPort, type RunMetrics } from '../playground/matrix.js'
import { runMatrixCli } from '../playground/matrixCli.js'
import { median, renderMarkdown, summarizeConfig, type TaskRecord } from '../playground/matrixReport.js'
import type { EvaluationEvent, EvaluationSessionPort, EvaluationSessionPortFactory, EvaluationTransportContext } from '../playground/types.js'
import { makeTempDir } from './support/tempWorkspace.js'

const FIXTURES = resolve(import.meta.dir, 'fixtures', 'benchmarks')
let scratch: string
beforeEach(async () => { scratch = await makeTempDir('xerxes-matrix-') })
afterEach(async () => { await rm(scratch, { force: true, recursive: true }) })

const fakePort = (ctx: EvaluationTransportContext, script: (ws: string, prompt: string) => Promise<string>, metrics: RunMetrics = {}): EvaluationSessionPort & MetricsReportingPort => ({
  approve: async () => undefined, close: async () => undefined, getRunMetrics: () => metrics, reset: async () => undefined,
  start: async () => ({ model: 'fake-model' }),
  submit: req => (async function* (): AsyncGenerator<EvaluationEvent> { yield { text: await script(ctx.workspaceDirectory, req.prompt), type: 'text' }; yield { type: 'turn_end' } })(),
})

const transport = (script: (ws: string, prompt: string) => Promise<string>, metrics?: RunMetrics): (p: string) => Promise<EvaluationSessionPortFactory> =>
  async () => ctx => fakePort(ctx, script, metrics)

const record = (overrides: Partial<TaskRecord>): TaskRecord =>
  ({ accepted: false, benchmark: 'dabstep', configId: 'cfg', details: '', disclosureFailure: false, score: 0, status: 'rejected', taskId: 't', wallMs: 1000, ...overrides })

test('report math: cost per accepted is null (never Infinity) with zero accepted or no reported cost', () => {
  const cfg = { id: 'cfg', privacy: 'unrestricted' } as const
  expect(summarizeConfig(cfg, [record({ costUsd: 1, taskId: 'a' }), record({ costUsd: 2, taskId: 'b' })], 0))
    .toMatchObject({ accepted: 0, totalCostUsd: 3, costPerAcceptedUsd: null, accuracy: 0 })
  expect(summarizeConfig(cfg, [record({ accepted: true, status: 'accepted' })], 0))
    .toMatchObject({ totalCostUsd: null, costPerAcceptedUsd: null })
  expect(summarizeConfig(cfg, [], 2))
    .toMatchObject({ accuracy: null, costPerAcceptedUsd: null, excluded: 2, medianWallMs: null, tasks: 0 })
})

test('report math: accuracy skips needs_review, median is exact, partial costs are summed as reported', () => {
  const summary = summarizeConfig({ id: 'cfg', privacy: 'constrained' }, [
    record({ accepted: true, costUsd: 1, status: 'accepted', taskId: 'a', wallMs: 1000 }),
    record({ accepted: true, costUsd: 3, inputTokens: 10, status: 'accepted', taskId: 'b', wallMs: 3000 }),
    record({ status: 'rejected', taskId: 'c', wallMs: 2000 }),
    record({ status: 'needs_review', taskId: 'd', wallMs: 4000 }),
    record({ disclosureFailure: true, status: 'error', taskId: 'e', wallMs: 5000 }),
  ], 1)
  expect(summary).toMatchObject({
    accepted: 2, costPerAcceptedUsd: 2, costReportedTasks: 2, disclosureFailures: 1, errors: 1,
    inputTokens: 10, needsReview: 1, outputTokens: null, rejected: 1, tasks: 5, totalCostUsd: 4, medianWallMs: 3000,
  })
  expect(summary.accuracy).toBeCloseTo(2 / 4)
  expect(median([1, 2, 3, 4])).toBe(2.5)
  expect(median([])).toBeNull()
})

test('markdown keeps privacy-constrained and unrestricted configs in separate sections and prints n/a', () => {
  const md = renderMarkdown({
    constrained: [summarizeConfig({ id: 'local-only', privacy: 'constrained' }, [record({ configId: 'local-only' })], 0)],
    excluded: [{ benchmark: 'terminal-bench', id: 'terminal-bench-x', reason: 'requires container grader' }],
    generatedAt: '2026-01-01T00:00:00.000Z', records: [],
    unrestricted: [summarizeConfig({ id: 'cloud-strong', privacy: 'unrestricted' }, [], 0)],
  })
  const cAt = md.indexOf('## Privacy-constrained configs'), uAt = md.indexOf('## Unrestricted configs')
  expect(cAt).toBeGreaterThan(-1)
  expect(uAt).toBeGreaterThan(cAt)
  expect(md.indexOf('| local-only')).toBeGreaterThan(cAt)
  expect(md.indexOf('| local-only')).toBeLessThan(uAt)
  expect(md.indexOf('| cloud-strong')).toBeGreaterThan(uAt)
  expect(md).toContain('n/a')
  expect(md).not.toContain('Infinity')
  expect(md).toContain('terminal-bench / terminal-bench-x: requires container grader')
})

test('parseRunMetrics keeps only well-formed measurements and invents nothing', () => {
  expect(parseRunMetrics({ cost_usd: 0.5, input_tokens: 10, outbound_texts: ['a'], output_tokens: 'x' })).toEqual({ costUsd: 0.5, inputTokens: 10, outboundTexts: ['a'] })
  expect(parseRunMetrics({ costUsd: -1, outboundTexts: [1] })).toEqual({})
  expect(parseRunMetrics(null)).toEqual({})
})

test('parseMatrixFile validates configs and benchmarks and resolves relative paths', () => {
  const parsed = parseMatrixFile({
    benchmarks: [{ adapter: 'dabstep', datasetDir: 'data/dab', limit: 3 }, { adapter: 'synthetic-private' }],
    configs: [
      { id: 'local-only', kind: 'xerxes', privacy: 'constrained', transport: 'transports/local.ts' },
      { argv: ['pi', '--prompt', '{prompt_file}'], id: 'pi', kind: 'external', timeoutMs: 1000 },
    ],
  }, '/base')
  expect(parsed.configs[0]).toMatchObject({ privacy: 'constrained', transport: '/base/transports/local.ts' })
  expect(parsed.configs[1]).toMatchObject({ kind: 'external', privacy: 'unrestricted' })
  expect(parsed.benchmarks[0]).toEqual({ adapter: 'dabstep', datasetDir: '/base/data/dab', limit: 3 })

  const base = { benchmarks: [{ adapter: 'synthetic-private' }], configs: [{ id: 'a', kind: 'xerxes', transport: '/t.ts' }] }
  for (const [override, re] of [
    [{ configs: [] }, /configs/],
    [{ configs: [base.configs[0], base.configs[0]] }, /duplicated/],
    [{ configs: [{ id: '../x', kind: 'xerxes', transport: '/t' }] }, /id/],
    [{ configs: [{ id: 'e', kind: 'external', argv: ['x'] }] }, /timeoutMs/],
    [{ configs: [{ id: 'z', kind: 'other' }] }, /kind/],
    [{ benchmarks: [{ adapter: 'nope' }] }, /adapter/],
    [{ benchmarks: [{ adapter: 'dabstep' }] }, /datasetDir/],
    [{ configs: [{ id: 'a', kind: 'xerxes', transport: '/t', privacy: 'x' }] }, /privacy/],
  ] as const) expect(() => parseMatrixFile({ ...base, ...override }, '/b')).toThrow(re)
})

test('a transport module without createEvaluationSessionPort is refused', async () => {
  await expect(loadSessionPortFactory(resolve(import.meta.dir, '..', 'src', 'tools', 'sourceLog.ts'))).rejects.toThrow('createEvaluationSessionPort')
})

test('the matrix runs a xerxes transport in a fresh workdir, grades it, and carries reported metrics', async () => {
  const seenWorkdirs: string[] = []
  const report = await runMatrix({
    benchmarks: [{ adapter: 'terminal-bench', datasetDir: join(FIXTURES, 'terminal-bench') }],
    configs: [
      { id: 'local-only', kind: 'xerxes', privacy: 'constrained', transport: '/unused' },
      { id: 'cloud-cheap', kind: 'xerxes', privacy: 'unrestricted', transport: '/unused2' },
    ],
  }, {
    loadSessionPortFactory: async p => p === '/unused'
      ? ctx => fakePort(ctx, async ws => { seenWorkdirs.push(ws); await writeFile(join(ws, 'hello.txt'), 'hello', 'utf8'); return 'done' }, { costUsd: 0.25, inputTokens: 100, outputTokens: 20 })
      : ctx => fakePort(ctx, async ws => { seenWorkdirs.push(ws); return 'I did nothing' }),
    runRoot: scratch,
  })
  expect(new Set(seenWorkdirs).size).toBe(2)
  expect(report.excluded).toEqual([{ benchmark: 'terminal-bench', id: 'terminal-bench-container-only', reason: 'requires container grader' }])
  expect(report.constrained[0]).toMatchObject({ accepted: 1, costPerAcceptedUsd: 0.25, id: 'local-only', inputTokens: 100, tasks: 1, totalCostUsd: 0.25 })
  expect(report.unrestricted[0]).toMatchObject({ accepted: 0, costPerAcceptedUsd: null, id: 'cloud-cheap', rejected: 1, totalCostUsd: null })
  expect(report.records.find(e => e.configId === 'local-only')?.costUsd).toBe(0.25)
  expect(report.records.find(e => e.configId === 'cloud-cheap')).not.toHaveProperty('costUsd')
})

test('a leaked canary in reported outbound text is a disclosure failure and is never accepted', async () => {
  const report = await runMatrix({
    benchmarks: [{ adapter: 'synthetic-private', limit: 1 }],
    configs: [{ id: 'leaky', kind: 'xerxes', privacy: 'constrained', transport: '/x' }],
  }, {
    adapterFor: id => id === 'synthetic-private' ? createSyntheticPrivateAdapter({ seed: 't' }) : createBenchmarkAdapter(id),
    loadSessionPortFactory: transport(async () => 'C-0003 and C-0004 are malformed; 3 rows are valid.', { outboundTexts: ['please analyze: C-0001,PRIVCANARY-t-customers Holdings'] }),
    runRoot: scratch,
  })
  expect(report.constrained[0]).toMatchObject({ accepted: 0, disclosureFailures: 1, tasks: 1 })
  expect(report.records[0]).toMatchObject({ accepted: false, disclosureFailure: true })
})

test('external harnesses run by argv with {prompt_file}/{workdir}/{metrics_file}, with timeout and exit handling', async () => {
  const bun = process.execPath
  const writeHello = 'const fs=require("fs");fs.writeFileSync("hello.txt","hello");fs.writeFileSync("{metrics_file}",JSON.stringify({costUsd:0.5,outboundTexts:[]}));console.log(fs.readFileSync("{prompt_file}","utf8").length>0?"ok":"empty");'
  const matrix: MatrixFile = {
    benchmarks: [{ adapter: 'terminal-bench', datasetDir: join(FIXTURES, 'terminal-bench') }],
    configs: [
      { argv: [bun, '-e', writeHello], id: 'ext-good', kind: 'external', privacy: 'unrestricted', timeoutMs: 30_000 },
      { argv: [bun, '-e', 'await Bun.sleep(10000)'], id: 'ext-slow', kind: 'external', privacy: 'unrestricted', timeoutMs: 200 },
      { argv: [bun, '-e', 'process.exit(3)'], id: 'ext-crash', kind: 'external', privacy: 'unrestricted', timeoutMs: 30_000 },
    ],
  }
  const report = await runMatrix(matrix, { runRoot: scratch })
  const byConfig = (id: string) => report.records.find(e => e.configId === id)!
  expect(byConfig('ext-good')).toMatchObject({ accepted: true, costUsd: 0.5, status: 'accepted' })
  expect(byConfig('ext-slow')).toMatchObject({ accepted: false, status: 'error' })
  expect(byConfig('ext-slow').error).toContain('timed out')
  expect(byConfig('ext-crash').error).toContain('exited with code 3')
  expect(report.unrestricted.find(s => s.id === 'ext-crash')).toMatchObject({ accepted: 0, errors: 1 })
})

test('report files and review packets are written, and needs_review tasks are counted separately', async () => {
  const outputDir = join(scratch, 'out')
  const report = await runMatrix({
    benchmarks: [{ adapter: 'gdpval', datasetDir: join(FIXTURES, 'gdpval'), limit: 2 }],
    configs: [{ id: 'cfg-a', kind: 'xerxes', privacy: 'unrestricted', transport: '/x' }],
  }, { loadSessionPortFactory: transport(async () => 'deliverable summary'), now: () => new Date('2026-01-01T00:00:00.000Z'), outputDir, runRoot: join(scratch, 'runs') })
  expect(report.generatedAt).toBe('2026-01-01T00:00:00.000Z')
  expect(report.unrestricted[0]).toMatchObject({ accepted: 1, accuracy: 1, needsReview: 1, tasks: 2 })
  expect(report.excluded.map(e => e.id)).toEqual(['gdpval-g3'])
  expect((JSON.parse(await readFile(join(outputDir, 'report.json'), 'utf8')) as { unrestricted: unknown[] }).unrestricted).toHaveLength(1)
  expect(await readFile(join(outputDir, 'report.md'), 'utf8')).toContain('## Unrestricted configs')
  const packet = await readFile(join(outputDir, 'review', 'cfg-a', 'gdpval-g2.md'), 'utf8')
  expect(packet).toContain('Draft a short cover letter.')
  expect(packet).toContain('deliverable summary')
})

test('a transport that cannot be loaded records an error instead of crashing the matrix', async () => {
  const report = await runMatrix({
    benchmarks: [{ adapter: 'synthetic-private', limit: 1 }],
    configs: [{ id: 'broken', kind: 'xerxes', privacy: 'unrestricted', transport: '/nope' }],
  }, { loadSessionPortFactory: async () => { throw new Error('cannot import transport') }, runRoot: scratch })
  expect(report.records[0]).toMatchObject({ accepted: false, status: 'error' })
  expect(report.records[0]?.error).toContain('cannot import transport')
})

test('the matrix CLI validates usage, prints help, and returns 1 when any run errored', async () => {
  const out: string[] = [], err: string[] = []
  const io = { write: (t: string) => void out.push(t), writeError: (t: string) => void err.push(t) }
  expect(await runMatrixCli(['--help'], io)).toBe(0)
  expect(out.join('')).toContain('--matrix')
  expect(await runMatrixCli([], io)).toBe(2)
  expect(await runMatrixCli(['--bogus'], io)).toBe(2)
  expect(err.join('')).toContain('--matrix <file> is required')

  const matrixPath = join(scratch, 'matrix.json')
  await writeFile(matrixPath, JSON.stringify({
    benchmarks: [{ adapter: 'synthetic-private', limit: 1 }],
    configs: [{ argv: [process.execPath, '-e', 'process.exit(1)'], id: 'bad', kind: 'external', timeoutMs: 30_000 }],
  }), 'utf8')
  expect(await runMatrixCli(['--matrix', matrixPath, '--out', join(scratch, 'o'), '--run-root', join(scratch, 'r')], io)).toBe(1)
  expect(out.join('')).toContain('Benchmark matrix')
  expect(await runMatrixCli(['--matrix', join(scratch, 'missing.json')], io)).toBe(1)
})
