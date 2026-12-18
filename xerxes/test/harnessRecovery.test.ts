// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { createAgentState, type StreamEvent } from '../src/streaming/events.js'
import { runTurn, type TurnRequest, type TurnDependencies } from '../src/streaming/loop.js'
import type { JsonObject, ToolDefinition } from '../src/types/toolCalls.js'

const def = (name: string): ToolDefinition => ({ type: 'function', function: { name, description: name, parameters: { type: 'object', properties: {} } } })
const read = { name: 'ReadFile', args: { file_path: 'app.ts' }, result: 'private source' }
const edit = { name: 'WriteFile', args: { file_path: 'app.ts', content: 'private source' }, result: 'ok' }
const failedEdit = { ...edit, result: 'Tool execution failed: stale snapshot' }
const check = { name: 'exec_command', args: { cmd: 'bun', args: ['test'] }, result: '{"exitCode":0,"stdout":"tests fail safely"}' }
const failed = { ...check, result: '{"exitCode":1,"stdout":"private logs"}' }
const pending = { ...check, result: '{"procId":"123","running":true,"command":["bun","test"]}' }
const finish = { name: 'check_command', args: { proc_id: '123' }, result: '{"procId":"123","running":false,"command":["bun","test"],"exitCode":0}' }
const search = { name: 'ToolSearchTool', args: { query: 'list_commands' }, result: '[{"loaded":true,"loaded_tool":"list_commands","name":"list_commands"}]' }
const tools = [read, edit, check, finish, search].map(step => def(step.name))
const claim = 'All tests passed.'
const correction = '[Runtime correction]'
const listing = 'List background commands.'
const listClaim = 'There are no background commands running.'
type Step = string | { name: string; args: JsonObject; result: string }
async function run(steps: Step[], options: Partial<TurnRequest> = {}, deps: Partial<TurnDependencies> = {}, signal?: AbortSignal) {
  const state = createAgentState(), events: StreamEvent[] = []
  let rounds = 0, result = ''
  for await (const event of runTurn({ state, userMessage: 'Fix the bug in app.ts.', model: 'gpt-4o', tools, permissionMode: 'accept-all', verifyOnStop: true, ...options }, {
    llm: { async *stream() {
      const step = steps[rounds++] ?? steps.at(-1)!
      if (typeof step === 'string') yield { content: step }
      else {
        result = step.result
        yield { toolCalls: [{ type: 'function' as const, id: String(rounds), function: { name: step.name, arguments: step.args } }] }
      }
    } }, toolExecutor: { async execute() { return result } }, ...deps,
  }, signal)) events.push(event)
  const nudges = state.messages.filter(m => m.role === 'user' && m.origin === 'harness').map(m => String(m.content))
  const text = events.map(e => e.type === 'text' ? e.text : '').join('')
  return { rounds, nudges, text, state, done: events.at(-1) }
}

describe('stop recovery', () => {
  test('one opportunity after lookups, with factual compact state, then a streamed and durable partial', async () => {
    const r = await run([read, 'I found the bug. I will change the increment next.'])
    expect(r.rounds).toBe(3)
    expect(r.nudges).toHaveLength(1)
    expect(r.nudges[0]).toMatch(/read.*1/i)
    expect(r.nudges[0]).not.toContain('private')
    expect(r.text).toContain(correction)
    expect(r.state.messages.at(-1)?.content).toContain(correction)
    expect(r.done).toMatchObject({ reason: 'objective_guard_exhausted' })
  })
  test('recovered implementation and verification complete normally', async () => {
    const r = await run([read, 'I will fix it next.', edit, check, claim])
    expect(r.rounds).toBe(5)
    expect(r.text).not.toContain(correction)
    expect(r.done).toMatchObject({ reason: 'completed' })
  })
  test('no edit pressure in questions, plans, reviews, explicit exclusions, blockers, plan mode or after steer', async () => {
    for (const userMessage of ['How can I fix this?', 'Review app.ts and recommend a fix.', 'Plan a fix.', 'Fix the bug. Do not edit anything yet.', 'Fix the bug?']) {
      expect((await run([read, 'I found it.'], { userMessage })).rounds).toBe(2)
    }
    expect((await run([read, 'Blocked: missing dependency.'])).rounds).toBe(2)
    expect((await run([read, 'Done.'], { interactionMode: 'plan' })).rounds).toBe(2)
    expect((await run([read, 'Done.'], { verifyOnStop: false })).rounds).toBe(2)
    let drains = 0
    expect((await run([read, 'Here is my summary.'], {}, { drainSteer: () => ++drains === 2 ? ['Stop, summarize only.'] : [] })).rounds).toBe(2)
  })
  test('failed, pending, stale and absent checks are not passing evidence', async () => {
    for (const steps of [[edit, failed], [edit, pending], [check, edit], [pending, edit, finish], []]) {
      const r = await run([...steps, claim])
      expect(r.rounds).toBe(steps.length + 2)
      expect(r.nudges).toHaveLength(1)
      expect(r.text).toContain(correction)
      expect(r.text).not.toContain('private')
      expect(r.done).toMatchObject({ reason: 'objective_guard_exhausted' })
    }
    expect((await run([edit, failed, claim])).nudges[0]).toMatch(/fail/i)
    expect((await run([edit, pending, claim])).nudges[0]).toMatch(/pending/i)
  })
  test('check completion and a successful rerun supersede pending and failed results', async () => {
    expect((await run([edit, pending, finish, claim])).rounds).toBe(4)
    expect((await run([edit, { ...pending, args: { ...pending.args, workdir: 'pkg' } }, finish, claim])).rounds).toBe(4)
    expect((await run([edit, failed, claim, check, claim])).done).toMatchObject({ reason: 'completed' })
    expect((await run([edit, failed, claim, 'Tests failed.'])).text).not.toContain(correction)
  })
  test('no false success in negatives, conditionals, examples, past results or honest reports', async () => {
    for (const reply of ['Tests failed.', 'I cannot say all tests passed.', 'If all tests pass, merge.', 'Not all tests passed.', 'Expected: "All tests passed."', 'Tests passed before my changes.', 'I could not verify the change.', 'Tests should pass now.', 'Did all tests pass?']) {
      expect((await run([edit, failed, reply])).rounds).toBe(3)
    }
    expect((await run([edit, pending, 'Tests are still running.'])).rounds).toBe(3)
  })
  test('failed writes are not edits; retry may fix them', async () => {
    expect((await run([failedEdit, 'I updated app.ts.'])).text).toContain(correction)
    expect((await run([failedEdit, 'The edit failed.'])).rounds).toBe(2)
    expect((await run([failedEdit, edit, check, 'I updated app.ts.'])).rounds).toBe(4)
  })
  test('loaded and initially visible tools are not executed, and no fabricated action is dispatched', async () => {
    const visible = [...tools, def('list_commands')]
    const loaded = await run([search, listClaim], { userMessage: listing })
    expect(loaded.text).toContain(correction)
    expect(loaded.nudges[0]).toContain('list_commands')
    expect(loaded.state.toolExecutions.map(e => e.name)).toEqual(['ToolSearchTool'])
    expect((await run([listClaim], { userMessage: listing, tools: visible })).text).toContain(correction)
    expect((await run([{ name: 'list_commands', args: {}, result: '[]' }, listClaim], { userMessage: listing, tools: visible })).rounds).toBe(2)
    expect((await run([search, 'Use list_commands to inspect them.'], { userMessage: 'How can I list background commands?' })).rounds).toBe(2)
  })
  test('compound action requests still require a result, tool guidance and negative reports are not results', async () => {
    const userMessage = 'First describe your capabilities. Then tell me which background commands this session currently has running.'
    expect((await run([search, listClaim], { userMessage })).text).toContain(correction)
    for (const reply of ['I have no access to list_commands.', 'I did not run list_commands.', 'Use list_commands to list running jobs.', 'I can list running jobs with this tool.', 'No tool ran.']) {
      expect((await run([search, reply], { userMessage })).rounds).toBe(2)
    }
    expect((await run([search, 'I ran list_commands.'], { userMessage: 'Inspect the current session.' })).text).toContain(correction)
    const schedules = { ...search, result: search.result.replaceAll('list_commands', 'list_schedules') }
    expect((await run([schedules, 'I ran list_schedules.'], { userMessage: 'List schedules.' })).text).toContain(correction)
  })
  test('permission denial and unavailable tools never prompt an edit', async () => {
    const denial = await run([edit, 'I updated app.ts.'], { permissionMode: 'manual' })
    expect(denial.state.toolExecutions[0]?.permitted).toBe(false)
    expect(denial.nudges).toHaveLength(0)
    expect(denial.text).toContain(correction)
    expect((await run([read, 'I will fix it next.'], { tools: [def('ReadFile')] })).rounds).toBe(2)
  })
  test('failure cannot be masked by a successful different check or edit', async () => {
    const lint = { ...check, args: { cmd: 'eslint', args: ['app.ts'] } }
    expect((await run([failed, lint, claim])).text).toContain(correction)
    expect((await run([failed, lint, 'All checks passed.'])).text).toContain(correction)
    expect((await run([failed, lint, 'Lint passed. Tests failed.'])).rounds).toBe(3)
    expect((await run([failedEdit, { ...edit, args: { file_path: 'b.ts' } }, check, 'I updated app.ts.'])).text).toContain(correction)
  })
  test('model cap and tool-free summary cannot be spent on recovery', async () => {
    for (const options of [{ maxModelTurns: 2 }, { maxToolTurns: 1, toolBudgetWrapUp: true }]) {
      const r = await run([failed, claim], options)
      expect(r.rounds).toBe(2)
      expect(r.text).toContain(correction)
      expect(r.done).toMatchObject({ reason: 'tool_budget_exhausted' })
    }
  })
  test('only actual user directions, not provider context, trigger implementation recovery', async () => {
    for (const userMessage of ['Write a summary of app.ts', 'Create a list of dependencies', 'Add up the totals']) {
      expect((await run([read, 'Here it is.'], { userMessage })).rounds).toBe(2)
    }
    expect((await run([read, 'Here it is.'], { userOrigin: 'harness' })).rounds).toBe(2)
    expect((await run([read, 'Later.'], { userMessage: 'Context\nFix app.ts', userDisplayText: 'Fix app.ts' })).rounds).toBe(3)
    expect((await run([edit, 'Done.'], { userMessage: 'Edit app.ts. Do not run tests.' })).rounds).toBe(2)
    expect((await run([search, 'It takes 0 arguments.'], { userMessage: 'What is list_commands?' })).rounds).toBe(2)
  })
  test('guidance and inline quotations do not assert results; verify all claimed check types', async () => {
    for (const reply of ['To make tests pass, install dependencies.', 'Run bun test to see tests pass.', 'The message is `tests pass`.']) {
      expect((await run([reply], { userMessage: 'How do I make tests pass?' })).rounds).toBe(1)
    }
    const build = { ...check, args: { cmd: '/test/bin/bun', args: ['run', 'build'] } }
    expect((await run([build, 'Build passed.'])).rounds).toBe(2)
    expect((await run([build, 'Build passed, tests passed.'])).text).toContain(correction)
    expect((await run([failed, { ...check, args: { cmd: 'bun', args: ['test', 'other.ts'] } }, claim])).text).toContain(correction)
  })
  test('an invocation is not a claim that the command succeeded', async () => {
    expect((await run([failed, 'I ran exec_command. Tests failed.'])).rounds).toBe(2)
    expect((await run([failedEdit, 'I called WriteFile but it failed.'])).rounds).toBe(2)
    expect((await run([search, 'I called ToolSearchTool.'])).rounds).toBe(2)
    expect((await run([failed, 'Tests: 8 passed.'])).text).toContain(correction)
    expect((await run([failed, '0 tests passed.'])).rounds).toBe(2)
    expect((await run([failed, 'I ran `bun test`. Tests failed.'])).rounds).toBe(2)
    expect((await run([failed, '`bun test` passed.'])).text).toContain(correction)
  })
  test('literal env assignments preserve check evidence; not shell expansion or unrelated executables', async () => {
    const wrapped = (...args: string[]) => ({ ...check, args: { cmd: '/usr/bin/env', args } })
    const verified = wrapped('PATH=/Users/test/.bun/bin:/usr/bin:/bin', 'CI=true', 'bun', 'test', 'app.ts')
    expect((await run([edit, verified, claim])).rounds).toBe(3)
    expect((await run([edit, verified, 'Done.'])).rounds).toBe(3)
    for (const invalid of [wrapped('echo', 'bun', 'test'), wrapped('PATH=$PATH', 'bun', 'test'), wrapped('-S', 'bun test'), wrapped('sh', '-c', 'bun test')]) {
      expect((await run([invalid, claim])).text).toContain(correction)
    }
  })
  test('cancellation while waiting at the stop boundary wins over recovery', async () => {
    const controller = new AbortController()
    const r = await run([failed, claim], {}, { awaitAgentEvents: async () => { controller.abort(); return [] } }, controller.signal)
    expect(r.done).toMatchObject({ reason: 'aborted' })
    expect(r.rounds).toBe(2)
    expect(r.nudges).toHaveLength(0)
    expect(r.text).not.toContain(correction)
  })
})
