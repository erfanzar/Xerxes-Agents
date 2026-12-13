// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'

import {
  BunWorkspaceModuleEvaluator, NativeEvaluationAgent, createEvaluationIsolation, diagnoseEvaluationFailure,
  formatHardReport, formatWarmupReport, runHardSuite, runWarmupSuite, sweepStaleEvaluationRuns,
  type EvaluationAgent, type EvaluationSessionPort, type EvaluationTurnResult, type NativeHardTask,
} from '../playground/index.js'
import { withTempDir } from './support/tempWorkspace.js'

const turn = (text: string, tools: readonly string[] = []): EvaluationTurnResult =>
  ({ contextTokens: 0, error: undefined, latencyMs: 1, retries: 0, text, tools })

async function* eventsForAttempt(attempt: number) {
  if (attempt === 1) { yield { text: '[Error: service unavailable]', type: 'text' } as const; yield { type: 'turn_end' } as const; return }
  yield { id: 'approval-1', type: 'approval_request' } as const
  yield { contextTokens: 31, type: 'status' } as const
  yield { name: 'MathTool', type: 'tool_call' } as const
  yield { text: '391', type: 'text' } as const
  yield { type: 'turn_end' } as const
}

test('evaluation isolation creates private home/workspace paths and only copies an explicit profile', () => withTempDir(async root => {
  const profileSource = join(root, 'profiles'), runs = join(root, 'runs'), originalHome = process.env.XERXES_HOME
  await mkdir(profileSource)
  await writeFile(join(profileSource, 'profiles.json'), '{"active":"test"}\n', 'utf8')
  const isolation = await createEvaluationIsolation({ profileSourceDirectory: profileSource, rootDirectory: runs, runId: 'run-test-isolation' })
  expect(await readFile(join(isolation.homeDirectory, 'profiles.json'), 'utf8')).toContain('"test"')
  expect(isolation.workspaceDirectory).toContain('run-test-isolation/workspace')
  expect(process.env.XERXES_HOME).toBe(originalHome)
  await expect(createEvaluationIsolation({ rootDirectory: runs, runId: 'run-test-isolation' })).rejects.toThrow('still owned')
  await isolation.cleanup()

  const stale = join(runs, 'run-stale')
  await mkdir(stale, { recursive: true })
  await writeFile(join(stale, '.evaluation-owner.json'), '{"pid":0}\n', 'utf8')
  await sweepStaleEvaluationRuns(runs)
  expect(await Bun.file(stale).exists()).toBeFalse()
}, 'xerxes-playground-isolation-'))

test('native evaluation agent collects telemetry, approves requests, and retries only transient errors', async () => {
  let attempts = 0, approvals = 0, closed = false
  const transport: EvaluationSessionPort = {
    start: async () => ({ model: 'fake-eval-model' }), reset: async () => undefined,
    close: async () => { closed = true }, approve: async () => { approvals += 1 },
    submit: () => eventsForAttempt(++attempts),
  }
  const agent = new NativeEvaluationAgent({
    retryDelayMs: () => 0, sleep: async () => undefined,
    start: { homeDirectory: '/tmp/eval-home', permissionMode: 'accept-all', workspaceDirectory: '/tmp/eval-workspace' },
    transport,
  })
  await agent.start()
  const result = await agent.turn('calculate')
  await agent.close()
  expect(agent.model).toBe('fake-eval-model')
  expect(result).toMatchObject({ contextTokens: 31, error: undefined, retries: 1, text: '391', tools: ['MathTool'] })
  expect(approvals).toBe(1)
  expect(closed).toBeTrue()
})

test('warm-up suite uses native TypeScript fixtures and scores behavioral edits without a provider', () => withTempDir(async ws => {
  let starts = 0, closed = 0
  const agent: EvaluationAgent = {
    model: 'warmup-fake', freshSession: async () => {}, start: async () => { starts += 1 }, close: async () => { closed += 1 },
    turn: async prompt => {
      if (prompt.includes('greeting.ts')) { await writeFile(resolve(ws, 'greeting.ts'), "export function greet(): string { return 'goodbye' }\n", 'utf8'); return turn('confirmed') }
      if (prompt.includes('calc.ts')) { await writeFile(resolve(ws, 'calc.ts'), 'export function add(a: number, b: number): number { return a + b }\n', 'utf8'); return turn('fixed') }
      if (prompt.includes('17 times 23')) return turn('391')
      if (prompt.includes('API_VERSION')) return turn('4.2.0')
      if (prompt.includes('TREASURE')) return turn('b.txt', ['GrepTool'])
      if (prompt.includes('eval-ok-7')) return turn('eval-ok-7')
      if (prompt.includes('Multiply my favorite')) return turn('42')
      if (prompt.includes('deploy target I noted')) return turn('fly.io')
      return turn('acknowledged')
    },
  }
  const report = await runWarmupSuite({ agent, moduleEvaluator: new BunWorkspaceModuleEvaluator({ timeoutMs: 5_000 }), sandboxDirectory: ws })
  expect(report.rows).toHaveLength(8)
  expect(report.rows.every(r => r.ok)).toBeTrue()
  expect(report.rows.find(r => r.name === 'file_edit')?.detail).toBe('greet() -> "goodbye"')
  expect(report.rows.find(r => r.name === 'bug_fix')?.detail).toBe('add(2,3) -> 5')
  expect(formatWarmupReport(report)).toContain('SCORE: 8/8 passed')
  expect({ starts, closed }).toEqual({ starts: 1, closed: 1 })
}, 'xerxes-playground-warmup-'))

test('hard suite uses typed native graders, task-local files, and reports diagnostics', () => withTempDir(async sandboxDirectory => {
  const prompts: string[] = []
  const agent: EvaluationAgent = { model: 'hard-fake', close: async () => {}, freshSession: async () => {}, start: async () => {}, turn: async p => { prompts.push(p); return turn('done') } }
  const tasks: readonly NativeHardTask[] = [
    { category: 'coding', difficulty: 4, files: [{ path: 'fixture.txt', content: 'native fixture\n' }], name: 'native_pass', steps: [{ freshSession: true, prompt: 'Inspect {dir}/fixture.txt' }], whyHard: 'Task-local fixture and placeholder expansion must be preserved.', check: async ctx => ({ detail: (await readFile(join(ctx.workspaceDirectory, 'fixture.txt'), 'utf8')).trim(), ok: ctx.results[0]?.text === 'done' }) },
    { category: 'reason', difficulty: 5, files: [], name: 'native_fail', steps: [{ freshSession: false, prompt: 'Answer precisely' }], whyHard: 'The response must meet a strict checker.', check: () => ({ detail: 'expected exact output', ok: false }) },
  ]
  const report = await runHardSuite({ agent, judge: { diagnose: async req => `specific failure: ${req.graderDetail}` }, sandboxDirectory, tasks })
  expect(report.rows.map(r => r.ok)).toEqual([true, false])
  expect(report.rows[1]?.diagnosis).toBe('specific failure: expected exact output')
  expect(prompts[0]).toContain('native_pass/fixture.txt')
  expect(formatHardReport(report)).toContain('by difficulty: d4=1/1  d5=0/1')
}, 'xerxes-playground-hard-'))

test('diagnosis is deterministic without an injected judge and never reaches a provider itself', async () => {
  const diagnosis = await diagnoseEvaluationFailure({ graderDetail: 'the expected value was 42', reply: '41', taskPrompt: 'compute a number', tools: [], whyHard: 'off-by-one errors are common' }, undefined, undefined)
  expect(diagnosis).toContain('no injected judge')
  expect(diagnosis).toContain('expected value was 42')
})
