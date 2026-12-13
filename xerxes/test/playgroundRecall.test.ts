// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFile, stat, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { createRecallScenario, formatRecallPlan, formatRecallReport, gradeRecallAnswer, runRecallEvaluation, type RecallScenario } from '../playground/recall.js'
import { parseRecallCliOptions, runRecallCli } from '../playground/recallCli.js'
import type { EvaluationEvent, EvaluationSessionPort, EvaluationSubmitRequest } from '../playground/types.js'
import { withTempDir } from './support/tempWorkspace.js'

const tiny = { seed: 17, facts: 10, fillerTokens: 80 }
const startReq = (workspaceDirectory: string) => ({ homeDirectory: workspaceDirectory, workspaceDirectory, permissionMode: 'accept-all' as const })

function fakePort(scenario: RecallScenario, opts: { remembered: number; compactions?: boolean }) {
  const state = { starts: 0, resets: 0, closes: 0, prompts: [] as string[], count: 7 }
  const port: EvaluationSessionPort = {
    approve: async () => {}, close: async () => { state.closes += 1 },
    reset: async () => { state.resets += 1 }, start: async () => { state.starts += 1; return { model: 'recall-fake' } },
    ...(opts.compactions ? { getCompactionCount: () => state.count } : {}),
    submit: async function* (req: EvaluationSubmitRequest) {
      state.prompts.push(req.prompt)
      if (scenario.filler.some(f => f.prompt === req.prompt)) state.count += 1
      const i = scenario.facts.findIndex(f => f.question === req.prompt)
      const text = i < 0 ? 'ok' : i >= scenario.facts.length - opts.remembered ? scenario.facts[i]!.answer : 'unknown'
      yield { type: 'status', contextTokens: state.prompts.length % 2 ? 20_000 : 10 }
      yield { type: 'text', text }
      yield { type: 'turn_end' }
    },
  }
  return Object.assign(state, { port })
}

test('recall scenarios are seeded, unique and cover each fact kind before realistic filler and questions', () => {
  const s = createRecallScenario(tiny)
  expect(s).toEqual(createRecallScenario(tiny))
  expect(s).not.toEqual(createRecallScenario({ ...tiny, seed: 18 }))
  expect(s.facts).toHaveLength(10)
  expect(new Set(s.facts.map(f => f.id)).size).toBe(10)
  expect(new Set(s.facts.map(f => f.answer)).size).toBe(10)
  expect(new Set(s.facts.map(f => f.kind)).size).toBe(5)
  expect(s.estimatedFillerTokens).toBeGreaterThanOrEqual(tiny.fillerTokens)
  expect(s.filler.length).toBeGreaterThan(0)
  for (const f of s.facts) {
    expect(s.plantPrompt).toContain(f.answer)
    expect(f.question).not.toContain(f.answer)
    for (const fl of s.filler) { expect(fl.file.content).not.toContain(f.answer); expect(fl.prompt).not.toContain(f.answer) }
  }
  expect(s.filler[0]?.prompt).toContain('read')
  expect(s.filler[0]?.prompt).toContain(s.filler[0]!.file.content)
  expect(formatRecallPlan(s)).toContain('not a guaranteed compaction count')
})

test('recall grading normalizes case and whitespace but requires the entire exact answer', () => {
  const f = createRecallScenario(tiny).facts.find(x => x.kind === 'reason')!
  expect(gradeRecallAnswer(f, ` \n ${f.answer.toUpperCase().replaceAll(' ', '\t  ')}  `).ok).toBeTrue()
  expect(gradeRecallAnswer(f, `The answer is ${f.answer}`).ok).toBeFalse()
  expect(gradeRecallAnswer(f, f.answer.slice(0, -1)).ok).toBeFalse()
  expect(gradeRecallAnswer(f, `${f.answer}.`).ok).toBeFalse()
  expect(gradeRecallAnswer(f, '')).toMatchObject({ ok: false, expected: f.answer, actual: '' })
})

test('invalid or excessive sizes and non-integer seeds are refused before execution', () => {
  for (const facts of [0, -1, 1.5, 1_001]) expect(() => createRecallScenario({ ...tiny, facts })).toThrow('facts')
  for (const fillerTokens of [-1, 1.5, Infinity, 2_000_001]) expect(() => createRecallScenario({ ...tiny, fillerTokens })).toThrow('fillerTokens')
  expect(() => createRecallScenario({ ...tiny, seed: NaN })).toThrow('seed')
  expect(createRecallScenario({ ...tiny, fillerTokens: 0 }).filler).toHaveLength(0)
})

test('a remembering port scores 100%, sees only filler fixtures on disk, and uses one session', () => withTempDir(async root => {
  const scenario = createRecallScenario(tiny), fake = fakePort(scenario, { remembered: 10, compactions: true })
  let clock = 100
  const report = await runRecallEvaluation({ scenario, transport: fake.port, start: startReq(root), clock: () => (clock += 25) })
  expect(report).toMatchObject({ recallRate: 1, compactionsObserved: scenario.filler.length, wallTimeMs: 25 })
  expect(report.rows.every(r => r.ok)).toBeTrue()
  expect({ starts: fake.starts, resets: fake.resets, closes: fake.closes }).toEqual({ starts: 1, resets: 0, closes: 1 })
  expect(fake.prompts).toHaveLength(1 + scenario.filler.length + scenario.facts.length)
  for (const fl of scenario.filler) expect(await readFile(join(root, fl.file.path), 'utf8')).toBe(fl.file.content)
  expect(formatRecallReport(report)).toContain('RECALL: 10/10 (100.0%)')
  expect(formatRecallReport(report)).toContain('Compactions observed before recall: 1')
}, 'xerxes-recall-'))

test('forgetting early facts lowers recall and falling context-token telemetry never guesses compactions', () => withTempDir(async root => {
  const scenario = createRecallScenario(tiny), fake = fakePort(scenario, { remembered: 4 })
  const report = await runRecallEvaluation({ scenario, transport: fake.port, start: startReq(root) })
  expect(report.rows.map(r => r.ok)).toEqual([false, false, false, false, false, false, true, true, true, true])
  expect(report).toMatchObject({ recallRate: 0.4, compactionsObserved: 'unknown' })
  expect(formatRecallReport(report)).toContain('Compactions observed before recall: unknown')
}, 'xerxes-recall-forget-'))

test('several filler turns measure counter deltas and zero is distinct from unknown', () => withTempDir(async root => {
  for (const fillerTokens of [0, 20_000]) {
    const scenario = createRecallScenario({ ...tiny, fillerTokens }), fake = fakePort(scenario, { remembered: 10, compactions: true })
    const report = await runRecallEvaluation({ scenario, transport: fake.port, start: startReq(root) })
    expect(report.compactionsObserved).toBe(scenario.filler.length)
    if (fillerTokens > 0) expect(report.compactionsObserved).toBeGreaterThan(1)
  }
  const scenario = createRecallScenario({ ...tiny, fillerTokens: 0 }), fake = fakePort(scenario, { remembered: 10 })
  fake.port.getCompactionCount = async () => fake.prompts.length === 0 ? 3 : 2
  await expect(runRecallEvaluation({ scenario, transport: fake.port, start: startReq(root) })).rejects.toThrow('decreased')
  expect(fake.prompts).toHaveLength(1)
  expect(fake.closes).toBe(1)
}, 'xerxes-recall-count-'))

test('caller cancellation interrupts a blocked event stream, signals the port and prevents later turns', () => withTempDir(async root => {
  const ac = new AbortController()
  let submitted = 0, closed = 0, observedSignal: AbortSignal | undefined
  const port: EvaluationSessionPort = {
    approve: async () => {}, reset: async () => {}, start: async () => ({ model: 'blocked' }), close: async () => { closed += 1 },
    submit: req => {
      submitted += 1; observedSignal = req.signal
      return { [Symbol.asyncIterator]: () => ({ next: async () => new Promise<IteratorResult<EvaluationEvent>>(() => { queueMicrotask(() => ac.abort()) }) }) }
    },
  }
  await expect(runRecallEvaluation({ scenario: createRecallScenario(tiny), transport: port, start: startReq(root), signal: ac.signal })).rejects.toMatchObject({ name: 'AbortError' })
  expect({ submitted, closed, aborted: observedSignal?.aborted }).toEqual({ submitted: 1, closed: 1, aborted: true })
}, 'xerxes-recall-abort-'))

test('pre-aborted runs start no session and transport errors and timeouts remain visible with close', () => withTempDir(async root => {
  const scenario = createRecallScenario({ ...tiny, fillerTokens: 0 }), ac = new AbortController()
  ac.abort()
  const fake = fakePort(scenario, { remembered: 10 })
  await expect(runRecallEvaluation({ scenario, transport: fake.port, start: startReq(root), signal: ac.signal })).rejects.toMatchObject({ name: 'AbortError' })
  expect({ starts: fake.starts, closes: fake.closes }).toEqual({ starts: 0, closes: 1 })

  const errPort = fakePort(scenario, { remembered: 10 })
  errPort.port.submit = async function* () { yield { type: 'notification', severity: 'error', body: 'provider failed', title: undefined }; yield { type: 'turn_end' } }
  await expect(runRecallEvaluation({ scenario, transport: errPort.port, start: startReq(root) })).rejects.toThrow('provider failed')
  expect(errPort.closes).toBe(1)

  const timeoutPort = fakePort(scenario, { remembered: 10 })
  timeoutPort.port.submit = () => new Promise(() => {})
  await expect(runRecallEvaluation({ scenario, transport: timeoutPort.port, start: startReq(root), turnTimeoutMs: 10 })).rejects.toThrow('timed out')
  expect(timeoutPort.closes).toBe(1)
}, 'xerxes-recall-errors-'))

test('approval requests pass through the supplied port and incomplete streams are not scored as forgetting', () => withTempDir(async root => {
  const scenario = createRecallScenario({ seed: 42, facts: 1, fillerTokens: 0 }), approvals: string[] = []
  const fake = fakePort(scenario, { remembered: 1 }), submit = fake.port.submit
  fake.port.approve = async id => { approvals.push(id) }
  fake.port.submit = async function* (req) { yield { type: 'approval_request', id: 'read-fixture' }; yield* await submit(req) }
  expect((await runRecallEvaluation({ scenario, transport: fake.port, start: startReq(root) })).recallRate).toBe(1)
  expect(approvals).toEqual(['read-fixture', 'read-fixture'])

  const incomplete = fakePort(scenario, { remembered: 1 })
  incomplete.port.submit = async function* () { yield { type: 'text', text: 'partial' } }
  await expect(runRecallEvaluation({ scenario, transport: incomplete.port, start: startReq(root) })).rejects.toThrow('without a turn_end')
  expect(incomplete.closes).toBe(1)
}, 'xerxes-recall-stream-'))

test('dry-run never imports the named transport, constructs a port, or allocates isolation', () => withTempDir(async root => {
  const output: string[] = [], marker = join(root, 'imported.txt')
  await writeFile(join(root, 'transport.ts'), `await Bun.write(${JSON.stringify(marker)}, 'imported'); throw new Error('must never import')\n`)
  expect(await runRecallCli(['--dry-run', '--transport', 'transport.ts', '--facts', '5', '--filler-tokens', '64', '--seed', '7'], {
    cwd: root, write: t => { output.push(t) }, createIsolation: async () => { throw new Error('must not allocate') },
  })).toBe(0)
  expect(await Bun.file(marker).exists()).toBeFalse()
  expect(output.join('')).toContain('seed=7')
  expect(output.join('')).toContain('Facts: 5')
  expect(await runRecallCli(['--dry-run', '--filler-tokens', '0'], { cwd: root, write: () => {}, createSessionPort: () => { throw new Error('must not construct') } })).toBe(0)
}, 'xerxes-recall-dry-'))

test('CLI loads an explicit transport factory, reports scores and cleans up the private run', () => withTempDir(async root => {
  const output: string[] = [], marker = join(root, 'paths.json')
  await writeFile(join(root, 'transport.ts'), `export async function createEvaluationSessionPort(context) {
  await Bun.write(${JSON.stringify(marker)}, JSON.stringify(context)); let key = '';
  return { approve: async () => {}, close: async () => {}, reset: async () => {}, start: async () => ({ model: 'offline-module' }),
    submit: async function* ({ prompt }) { if (prompt.includes('RECALL planting')) key = prompt.match(/deploy key[^\\n]* is ([^\\n]+)\\./)[1]; yield { type: 'text', text: prompt.includes('RECALL question') ? key : 'ok' }; yield { type: 'turn_end' } } }
}\n`)
  expect(await runRecallCli(['--transport', 'transport.ts', '--facts', '1', '--filler-tokens', '0', '--run-root', 'runs'], { cwd: root, write: t => { output.push(t) }, writeError: t => { output.push(t) } })).toBe(0)
  expect(output.join('')).toContain('offline-module')
  expect(output.join('')).toContain('RECALL: 1/1 (100.0%)')
  const paths = JSON.parse(await readFile(marker, 'utf8')) as { workspaceDirectory: string }
  await expect(stat(paths.workspaceDirectory)).rejects.toMatchObject({ code: 'ENOENT' })
}, 'xerxes-recall-cli-'))

test('CLI requires transport for execution, rejects invalid options, and maps abort to exit 130', async () => {
  const output: string[] = [], writeError = (t: string) => { output.push(t) }
  expect(await runRecallCli([], { writeError })).toBe(2)
  expect(output.join('')).toContain('--transport <module> is required')
  expect(() => parseRecallCliOptions(['--facts', '1.5'])).toThrow('integer')
  expect(() => parseRecallCliOptions(['--filler-tokens', '-1'])).toThrow()
  expect(() => parseRecallCliOptions(['--seed', 'wat'])).toThrow('seed')
  expect(() => parseRecallCliOptions(['--other', '1'])).toThrow('unknown argument')
  const ac = new AbortController()
  ac.abort()
  expect(await runRecallCli(['--filler-tokens', '0'], { signal: ac.signal, createSessionPort: () => { throw new Error('must not construct') }, write: () => {}, writeError })).toBe(130)
})
