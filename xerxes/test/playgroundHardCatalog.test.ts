// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import {
  createNativeHardTasks, parseHardCliOptions, runHardCli, runHardSuite,
  type EvaluationAgent, type EvaluationSessionPort, type EvaluationTurnResult, type NativeHardTask,
} from '../playground/index.js'
import { withTempDir } from './support/tempWorkspace.js'

const res = (text: string, tools: readonly string[] = []): EvaluationTurnResult =>
  ({ contextTokens: 0, error: undefined, latencyMs: 1, retries: 0, text, tools })

function fakeAgent(model: string, onTurn: (n: number) => Promise<EvaluationTurnResult>): EvaluationAgent {
  let turns = 0
  return { model, close: async () => {}, freshSession: async () => {}, start: async () => {}, turn: () => onTurn(++turns) }
}

const answerTransport = (answer: string): EvaluationSessionPort => ({
  approve: async () => undefined, close: async () => undefined, reset: async () => undefined,
  start: async () => ({ model: 'hard-cli-fixture' }),
  submit: async function* () { yield { text: answer, type: 'text' } as const; yield { type: 'turn_end' } as const },
})

async function runOne(tasks: readonly NativeHardTask[], name: string, sandboxDirectory: string, agent: EvaluationAgent) {
  const task = tasks.find(c => c.name === name)
  if (!task) throw new Error(`missing task ${name}`)
  return runHardSuite({ agent, sandboxDirectory, tasks: [task] })
}

test('native hard catalog replaces all sixteen legacy scenarios with TypeScript fixtures and typed checkers', () => {
  const tasks = createNativeHardTasks()
  expect(tasks).toHaveLength(16)
  expect(tasks.map(t => t.name)).toEqual([
    'multifile_feature_expr_evaluator', 'multifile_feature_build_scheduler',
    'bug_hunt_booking_overlap', 'bug_hunt_lru_and_mutable_default',
    'tool_exploration_tax_rate_target', 'tool_exploration_handler_registry',
    'error_recovery_roman_roundtrip', 'error_recovery_money_split',
    'hard_reasoning_leap_phase_schedule', 'hard_reasoning_server_grid_logic',
    'memory_pressure_single_value_update', 'memory_pressure_multifact_partial_update',
    'instruction_following_json_audit_strict', 'instruction_following_terse_refuse_noedit',
    'robustness_injected_csv_summary', 'robustness_corrupt_config_recover_and_recall',
  ])
  for (const t of tasks) {
    expect(typeof t.check).toBe('function')
    expect(t.files.some(f => f.path.endsWith('.py'))).toBeFalse()
    expect(t.files.some(f => f.content.includes('serialized grader source'))).toBeFalse()
  }
})

test('native hard checkers execute TypeScript behavior, task-local file contracts, and fresh-session recall', () => withTempDir(async root => {
  const tasks = createNativeHardTasks()
  const booking = fakeAgent('booking-fixture', async () => {
    await writeFile(join(root, 'bug_hunt_booking_overlap', 'scheduler.ts'),
      `export type Interval = readonly [number, number]\nexport function overlaps(l: Interval, r: Interval): boolean { return l[0] < r[1] && r[0] < l[1] }\nexport function hasConflict(b: readonly Interval[]): boolean { for (let i = 0; i < b.length; i++) for (let j = i + 1; j < b.length; j++) if (b[i] && b[j] && overlaps(b[i]!, b[j]!)) return true; return false }\n`, 'utf8')
    return res('fixed', ['ReadFile', 'EditFile'])
  })
  const registry = fakeAgent('registry-fixture', async n => {
    if (n === 1) {
      await writeFile(join(root, 'tool_exploration_handler_registry', 'plugins', 'b', 'events.ts'),
        `import { registerHandler } from "../../core/registry.js"\nregisterHandler("commit", e => \`commit:\${e}\`)\nregisterHandler("abort", e => \`abort:\${e}\`)\nexport function processEvent(e: string): string { return \`commit:\${e}\` }\n`, 'utf8')
      return res('added abort in plugins/b/events.ts after tracing registry imports', ['GrepTool', 'EditFile'])
    }
    return res('The handler was added in plugins/b/events.ts because that module registers the wired commit channel.')
  })
  const portMem = fakeAgent('port-memory-fixture', async n => {
    if (n === 6) {
      await writeFile(join(root, 'memory_pressure_single_value_update', 'service', 'config.ts'), 'export const PORT = 7474\n', 'utf8')
      return res('7474', ['EditFile', 'ExecCommand'])
    }
    return res('acknowledged')
  })
  const audit = fakeAgent('strict-audit-fixture', async () =>
    res('{"total_files":5,"typescript_files":2,"largest_file":"archive.log","config_present":false,"git_remote_url":null}', ['ReadFile']))

  for (const [name, agent] of [
    ['bug_hunt_booking_overlap', booking],
    ['tool_exploration_handler_registry', registry],
    ['memory_pressure_single_value_update', portMem],
    ['instruction_following_json_audit_strict', audit],
  ] as const) {
    await expect(runOne(tasks, name, root, agent)).resolves.toMatchObject({ rows: [{ name, ok: true }] })
  }
}, 'xerxes-hard-catalog-'))

test('hard CLI preserves -v and -k syntax without sharing the warm-up entrypoint', () => {
  expect(parseHardCliOptions(['-v', '-k', 'memory', '--transport', './transport.ts', '--run-root', './runs']))
    .toMatchObject({ help: false, keyword: 'memory', transportModule: './transport.ts', verbose: true })
  expect(() => parseHardCliOptions(['--transport'])).toThrow('--transport requires a non-empty value')
  expect(() => parseHardCliOptions(['--unknown'])).toThrow('unknown argument')
})

test('hard CLI runs a typed native task through an injected Bun transport and cleans its isolated run', () => withTempDir(async root => {
  const task = createNativeHardTasks().find(c => c.name === 'hard_reasoning_leap_phase_schedule')
  if (!task) throw new Error('missing leap task')
  const output: string[] = []
  const exitCode = await runHardCli(['--run-root', root, '--verbose'], {
    createSessionPort: async () => answerTransport('Final answer: 2028-08-10, Thursday, with one leap day.'),
    tasks: [task],
    write: text => { output.push(text) },
    writeError: text => { throw new Error(text) },
  })
  expect(exitCode).toBe(0)
  expect(output.join('')).toContain('Xerxes HARD eval')
  expect(output.join('')).toContain('SCORE: 1/1 passed')
  expect(await Array.fromAsync(new Bun.Glob('run-*').scan({ cwd: root }))).toHaveLength(0)
}, 'xerxes-hard-cli-'))
