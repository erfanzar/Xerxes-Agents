// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import type { AgentDefinition } from '../src/agents/definitions.js'
import type { DaemonEvent, DaemonSession, TurnRunControls } from '../src/daemon/runtime.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import type { LlmClient } from '../src/llms/client.js'
import { registerInteractionModeTool } from '../src/runtime/interactionModeTool.js'
import { createAgentState } from '../src/streaming/events.js'
import { runTurn, type TurnDependencies } from '../src/streaming/loop.js'
import { MAX_FRUITLESS_SEARCH_ROUNDS, MAX_REPEATED_LOOKUP_ROUNDS } from '../src/streaming/noProgress.js'
import { settleToolSearch } from '../src/streaming/toolSearchResult.js'
import { registerClaudeWorkflowTools } from '../src/tools/claudeTools/workflow.js'
import type { JsonObject } from '../src/types/toolCalls.js'

type Call = readonly [name: string, args?: JsonObject]
const READ_ONLY = ['ReadFile', 'GrepTool', 'GlobTool', 'ListDir', 'check_command', 'agent_memory_status', 'agent_memory_list', 'agent_memory_search']
const WRITERS = ['exec_command', 'WriteFile', 'ApplyPatchTool', 'SkillTool', 'PdfWriter']

function registry(outputs: (name: string, args: JsonObject, nth: number) => string, deferred = false): ToolRegistry {
  // Under deferred loading the registry's core set, not each tool's `defer`, decides what is loaded; keep these fixtures loaded.
  const tools = new ToolRegistry({ deferredToolLoading: deferred, coreToolNames: ['ToolSearchTool', 'TodoWriteTool', ...READ_ONLY.filter(n => !n.startsWith('agent_memory')), ...WRITERS] })
  registerClaudeWorkflowTools(tools)
  let n = 0
  for (const name of [...READ_ONLY, ...WRITERS]) {
    tools.replace({ type: 'function', function: { name, description: `Runs ${name}.`, parameters: { type: 'object', properties: {} } } }, args => outputs(name, args as JsonObject, ++n), 'default',
      { readOnly: READ_ONLY.includes(name), concurrencySafe: false, defer: name.startsWith('agent_memory') })
  }
  return tools
}
const llmFrom = (next: (round: number) => readonly Call[] | undefined, seen: string[][] = []): LlmClient => {
  let round = 0, id = 0
  return { async *stream(request) {
    seen.push((request.tools ?? []).map(t => t.function.name))
    const calls = next(round++)
    if (!calls) { yield { content: 'Done.' }; return }
    yield { toolCalls: calls.map(([name, args = {}]) => ({ id: `c${++id}`, type: 'function' as const, function: { name, arguments: args } })) }
  } }
}

/** Runs a script that never stops by itself, up to 60 rounds. */
async function play(next: (round: number) => readonly Call[] | undefined, outputs: (name: string, args: JsonObject, nth: number) => string = (name, args) => `${name} ${JSON.stringify(args)}`, drainSteer?: TurnDependencies['drainSteer']) {
  const tools = registry(outputs), state = createAgentState(), seen: string[][] = [], blocked: Parameters<NonNullable<TurnDependencies['auditToolLoopBlock']>>[0][] = []
  let text = '', reason: string | undefined
  for await (const event of runTurn({ model: 'gpt-4o', state, tools: tools.definitions(), userMessage: 'work', permissionMode: 'accept-all' }, {
    llm: llmFrom(round => round < 60 ? next(round) : undefined, seen), toolExecutor: tools, ...(drainSteer ? { drainSteer } : {}),
    capabilities: (name, agent, args) => tools.capabilities(name, agent, args), auditToolLoopBlock: input => { blocked.push(input) },
  })) { if (event.type === 'text') text += event.text; if (event.type === 'turn_done') reason = event.reason }
  return { rounds: seen.length, reason, text, blocked, notes: state.messages.filter(m => m.role === 'user' && m.origin === 'harness').map(m => String(m.content)), results: state.messages.filter(m => m.role === 'tool').map(m => String(m.content)) }
}
const search = (query: string): Call => ['ToolSearchTool', { query }]

const lookup = (i: number): Call => [i % 2 ? 'GlobTool' : 'GrepTool', { pattern: `private-pattern-${i}` }]
const miss = (name: string) => name === 'GlobTool' ? '[]' : 'No matches found.\n[GrepTool] Skipped 1 file exceeding the 8388608-byte (8 MiB) per-file limit.'

test('varied misses count rounds, not calls, and give one compact cue without stopping research', async () => {
  const script = (n: number) => (i: number) => i < n ? [lookup(i), lookup(i + 100)] : undefined
  expect((await play(script(2), miss)).notes).toEqual([])
  const run = await play(script(20), miss)
  expect(run).toMatchObject({ rounds: 21, reason: 'completed', blocked: [] })
  expect(run.notes).toHaveLength(1)
  expect(run.notes[0]).toMatch(/working state:.*3.*no new/i)
  expect(run.notes[0]).not.toMatch(/private-pattern|8388608|make the change|run the command/i)
  expect(run.notes[0]!.length).toBeLessThan(320)
})

test('soft cues count distinct successful read paths, not pages or failed reads, without disclosing data', async () => {
  const reads: Call[] = ['private.ts', 'private.ts', 'second.ts', 'missing.ts'].map((file_path, offset) => ['ReadFile', { file_path, offset }])
  const run = await play(i => i < reads.length ? [reads[i]!] : i < reads.length + 3 ? [lookup(i)] : undefined, (name, args) => {
    if (args.file_path === 'missing.ts') throw new Error('not found')
    return name === 'ReadFile' ? 'secret-body' : miss(name)
  })
  expect(run.notes).toHaveLength(1)
  expect(run.notes[0]).toMatch(/2 distinct file paths read.*hypothesis/i)
  expect(run.notes[0]).not.toMatch(/\.ts|secret-body|private-pattern|not found|inspect a likely file/i)
})

test('failed reads, steering and writes leave no stale evidence in the next cue', async () => {
  for (const reset of ['failed', 'steer', 'write']) {
    let round = 0
    const run = await play(i => i === 0 ? [['ReadFile', { file_path: 'private.ts' }]] : i === 1 && reset === 'write' ? [['WriteFile']] : i < 5 ? [lookup(i)] : undefined, name => {
      if (name === 'ReadFile' && reset === 'failed') throw new Error('not found')
      return name === 'ReadFile' ? 'secret-body' : miss(name)
    }, () => round++ === 1 && reset === 'steer' ? ['change task'] : [])
    expect(run.notes).toHaveLength(1)
    expect(run.notes[0]).toMatch(/inspect a likely file/i)
    expect(run.notes[0]).not.toMatch(/paths? read|hypothesis/i)
  }
})

test('different queries returning the same hits are a soft stall only after the first useful result', async () => {
  const script = (n: number) => (i: number): Call[] | undefined => i < n ? [['GrepTool', { pattern: `symbol${i}` }]] : undefined
  const same = () => 'private.ts:2:export const a = 1'
  expect((await play(script(3), same)).notes).toEqual([])
  const run = await play(script(12), same)
  expect(run).toMatchObject({ rounds: 13, reason: 'completed', blocked: [] })
  expect(run.notes).toHaveLength(1)
  expect(run.notes[0]).not.toContain('private.ts')
})

test('an exact empty retry loop still stops but does not get a second reminder', async () => {
  const run = await play(() => [lookup(0)], () => 'No matches found.')
  expect(run).toMatchObject({ rounds: 1 + MAX_REPEATED_LOOKUP_ROUNDS, reason: 'tool_budget_exhausted' })
  expect(run.notes).toHaveLength(1)
})

test('fresh matches, pages, writes and waits break a run of empty lookups even in mixed rounds', async () => {
  for (const name of ['GrepTool', 'GlobTool', 'ReadFile', 'WriteFile', 'check_command']) {
    const run = await play(i => i >= 20 ? undefined : i % 3 !== 2 ? [lookup(i)] : [lookup(i), [name, { offset: i }]],
      (tool, args) => args.pattern ? miss(tool) : tool === 'GrepTool' ? `src.ts:${args.offset}:No matches found.` : tool === 'GlobTool' ? `["file${args.offset}"]` : 'same text')
    expect([name, run.notes, run.reason]).toEqual([name, [], 'completed'])
  }
})

test('a human steer resets missed searches, then fresh evidence permits a later independent cue', async () => {
  let round = 0
  const run = await play(i => i < 9 ? [lookup(i)] : undefined, (name, _args, n) => n === 6 ? '["new.ts"]' : miss(name), () => round++ === 2 ? ['try another topic'] : [])
  expect(run.notes).toHaveLength(2)
  round = 0
  expect((await play(i => i < 4 ? [lookup(i)] : undefined, miss, () => round++ === 2 ? ['try another topic'] : [])).notes).toEqual([])
})

test('phone orb loop: a SkillTool search beside an ever-growing grep pattern is nudged, then stopped', async () => {
  const pattern = "^export const CALL_AUDIO_RESTORING = 'restoring'"
  const run = await play(i => [search(i % 9 === 8 ? 'exec_command ApplyPatchTool WriteFile' : 'SkillTool'), ['GrepTool', { path: 'engine.ts', pattern: pattern.slice(0, 12 + i) }]])
  expect(run).toMatchObject({ rounds: MAX_FRUITLESS_SEARCH_ROUNDS, reason: 'tool_budget_exhausted', blocked: [{ pattern: 'no_progress_tool_loop', count: MAX_FRUITLESS_SEARCH_ROUNDS }] })
  expect(run.text).toContain('[Stopped: the model searched for tools in 8 steps')
  expect(run.results[0]).toContain('No new tools were loaded. Already in your tool list, call directly without searching: SkillTool.')
  expect(run.notes).toHaveLength(1)
  for (const name of ['exec_command', 'ApplyPatchTool', 'WriteFile', 'SkillTool']) expect(run.notes[0]).toContain(name)
})

test('mail loop: the same agent_memory searches over and over are stopped', async () => {
  const names = ['agent_memory_search', 'agent_memory_list', 'agent_memory_status', 'agent_memory_list']
  const run = await play(i => i % 2 ? [search(names[i % 4]!)] : [search(names[i % 4]!), search(names[(i + 1) % 4]!)])
  expect(run).toMatchObject({ rounds: MAX_REPEATED_LOOKUP_ROUNDS, reason: 'tool_budget_exhausted' })
  expect(run.text).toContain('searched for tools')
})

test('chat voice loop: a search before every five-line page is stopped', async () => {
  const run = await play(i => [search('SkillTool'), ['ReadFile', { file_path: 'App.tsx', offset: 748 + i * 5, limit: 5 }]])
  expect(run).toMatchObject({ rounds: MAX_FRUITLESS_SEARCH_ROUNDS, reason: 'tool_budget_exhausted' })
})

test('the same lookups with unchanged results are stopped', async () => {
  const run = await play(i => [i % 2 ? ['ReadFile', { file_path: 'a' }] : ['GrepTool', { pattern: 'b' }]])
  expect(run).toMatchObject({ rounds: 2 + MAX_REPEATED_LOOKUP_ROUNDS, reason: 'tool_budget_exhausted' })
  expect(run.text).toContain('repeated the same lookups')
})

test('legitimate repetition runs to the end', async () => {
  const cases: Record<string, (i: number) => readonly Call[] | undefined> = {
    'paging through a file': i => [['ReadFile', { file_path: 'App.tsx', offset: i * 5, limit: 5 }]],
    'polling a command that prints nothing new': () => [['check_command', { id: '1' }]],
    'rerunning tests after an edit': i => [i % 2 ? ['exec_command', { cmd: 'bun test' }] : ['ApplyPatchTool', { patch: String(i) }]],
    'rereading one file after each edit': i => [i % 2 ? ['ReadFile', { file_path: 'a' }] : ['WriteFile', { file_path: 'a' }]],
    'watching a log file between waits': i => [i % 2 ? ['ReadFile', { file_path: 'log' }] : ['exec_command', { cmd: 'sleep 5' }]],
    'a search now and then between real steps': i => [i % 4 ? ['exec_command', { cmd: String(i) }] : search('SkillTool')],
  }
  for (const [name, next] of Object.entries(cases)) {
    const run = await play(i => i < 40 ? next(i) : undefined, tool => tool === 'check_command' ? 'running' : 'same text')
    expect([name, run.rounds, run.reason]).toEqual([name, 41, 'completed'])
    expect([name, run.notes]).toEqual([name, []])
  }
})

test('rereading a file that keeps changing is not repetition', async () => {
  const run = await play(i => i < 20 ? [['ReadFile', { file_path: 'log' }]] : undefined, (_name, _args, nth) => `line ${nth}`)
  expect(run).toMatchObject({ rounds: 21, reason: 'completed', notes: [] })
})

const found = (...names: string[]) => JSON.stringify(names.map(name => ({ name, description: 'd', loaded: true, loaded_tool: name, parameters: {} })))

test('a search result separates loaded, already listed, withheld and unmatched tools', () => {
  const scope = { callable: new Set(['ReadFile', 'deploy', 'rollback']), mode: 'plan' }
  const context = { visible: ['ReadFile', 'deploy'], loadedEarlier: new Set(['deploy']), scope }
  expect(settleToolSearch(found('rollback'), context)).toEqual({ content: found('rollback'), loadedNew: true })
  const mixed = settleToolSearch(found('ReadFile', 'deploy', 'exec_command'), context)
  expect(mixed.loadedNew).toBe(false)
  expect(JSON.parse(mixed.content)).toEqual([
    { note: 'No new tools were loaded. Already in your tool list, call directly without searching: ReadFile, deploy. Not available in plan mode: exec_command. They return when ExitPlanModeTool is approved.' },
    { name: 'ReadFile', loaded: true, already_available: true },
    { name: 'deploy', loaded: true, already_available: true, loaded_tool: 'deploy' },
    { name: 'exec_command', loaded: false, unavailable: true },
  ])
  expect(settleToolSearch('[]', context).content).toContain('Nothing else matches. Your tools are: ReadFile, deploy.')
  expect(settleToolSearch('not json', context)).toEqual({ content: 'not json', loadedNew: true })
})

const agent = (name: string, allowedTools: string[] | null): AgentDefinition =>
  ({ name, description: '', systemPrompt: '', model: '', tools: [], allowedTools, excludeTools: [], source: 'test', maxDepth: 3, isolation: '' })

for (const deferred of [false, true]) for (const start of ['code', 'plan'] as const) {
  test(`leaving plan mode gives the tools back at once (deferred loading ${deferred ? 'on' : 'off'}, turn started in ${start} mode)`, async () => {
    const session: DaemonSession = {
      activeTurnId: 'live', agentId: 'default', cancelRequested: false, cwd: process.cwd(), extra: {}, id: `plan-${deferred}-${start}`,
      interactionMode: start, sessionKey: 'plan', lastActive: 0, messages: [], metadata: {}, model: 'gpt-4o', planMode: start === 'plan', status: 'working',
      thinkingContent: [], toolExecutions: [], totalInputTokens: 0, totalOutputTokens: 0, turnCount: 0, workspace: '/tmp/agents/default',
    }
    const tools = registry(name => name, deferred), seen: string[][] = []
    registerInteractionModeTool(tools, { setMode: ({ mode }) => {
      session.interactionMode = mode; session.planMode = mode === 'plan'
      return { mode, planMode: session.planMode, contextDeltaRecorded: true }
    } })
    const script: (readonly Call[])[] = [...(start === 'code' ? [[['EnterPlanModeTool']] as const] : []), [search('exec_command WriteFile')], [['ExitPlanModeTool']], [search('exec_command')], [['exec_command']]]
    const runner = new AgentTurnRunner({
      llm: llmFrom(i => script[i], seen), model: 'gpt-4o', permissionMode: 'accept-all', permissionBroker: { request: async () => 'approve' },
      tools: tools.definitions(), toolRegistry: tools, toolExecutor: tools, toolCapabilities: (n, a, args) => tools.capabilities(n, a, args),
      agentDefinitions: new Map([['default', agent('default', null)], ['planner', agent('planner', ['ReadFile', 'GrepTool', 'ToolSearchTool', 'ExitPlanModeTool'])]]),
    })
    const events: DaemonEvent[] = []
    for await (const event of runner.run(session, 'work', new AbortController().signal, {} satisfies TurnRunControls)) events.push(event)
    const results = session.messages.filter(m => m.role === 'tool').map(m => String(m.content)).slice(start === 'code' ? 1 : 0)
    const rounds = seen.slice(start === 'code' ? 1 : 0)
    expect(rounds[0]).toEqual(expect.arrayContaining(['ReadFile', 'ToolSearchTool'])); expect(rounds[1]).not.toContain('exec_command')
    expect(results[0]).toContain('Not available in plan mode: exec_command, WriteFile. They return when ExitPlanModeTool is approved.')
    for (const round of rounds.slice(2)) expect(round).toEqual(expect.arrayContaining(['exec_command', 'WriteFile', 'ApplyPatchTool', 'SkillTool']))
    expect(results[2]).toContain('Already in your tool list, call directly without searching: exec_command.')
    expect(results[3]).toBe('exec_command')
    // Nothing here was newly loaded, so nothing may be reported as added.
    expect(session.messages.some(m => Array.isArray(m.added_tool_names))).toBe(false)
  })
}

test('a turn that keeps remaking one document is told to finish, and goes on', async () => {
  const run = await play(i => i < 6 ? [['WriteFile', { file_path: 'a.md' }], ['PdfWriter', { path: 'check.pdf' }]] : undefined, () => '{"success":true}')
  expect(run).toMatchObject({ rounds: 7, reason: 'completed', blocked: [] })
  expect(run.notes.map(n => /"check\.pdf" (\d+) times/.exec(n)?.[1])).toEqual(['3', '5'])
})
