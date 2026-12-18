// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { spawn } from 'node:child_process'
import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import {
  DEFAULT_HEADLESS_MAX_ROUNDS, HeadlessEventSink, headlessOutcome, headlessPermissionMode, parseHeadlessArgs, resolveHeadlessPrompt, settleHeadlessError, toolResultOk,
} from '../src/cli/headlessRun.js'
import { isRecord } from '../src/core/parse.js'
import { withTempDir } from './support/tempWorkspace.js'

test('a cleanup error after the result record keeps the implied exit code and only logs', () => {
  const lines: string[] = [], logs: string[] = []
  const io = { writeLine: (l: string) => lines.push(l), logError: (l: string) => logs.push(l) }
  const sink = new HeadlessEventSink(io.writeLine)
  sink.event({ type: 'turn_done', model: 'm', reason: 'completed', apiCallsCount: 1, toolCallsCount: 0, usage: { inputTokens: 1, outputTokens: 1 } })
  expect(sink.finish().exitCode).toBe(0)
  expect(sink.finished).toBeTrue()
  // e.g. ws.dispose() throwing after runOneShot already wrote the result
  expect(settleHeadlessError(sink, 'dispose exploded', io)).toBeUndefined()
  expect(lines).toHaveLength(1)
  expect(JSON.parse(lines[0]!)).toMatchObject({ type: 'result', outcome: 'completed' })
  expect(logs.join('')).toContain('dispose exploded')
  // Before any result exists, the error becomes the single result record with exit 1.
  const early: string[] = []
  expect(settleHeadlessError(undefined, 'bad args', { writeLine: l => early.push(l), logError: () => {} })).toBe(1)
  expect(early.map(l => JSON.parse(l))).toEqual([expect.objectContaining({ type: 'result', outcome: 'error', error: 'bad args' })])
})

const CLI = join(import.meta.dir, '../src/cli.ts')

describe('parseHeadlessArgs', () => {
  test('defaults to a finite budget and deny approvals', () => {
    const o = parseHeadlessArgs(['--prompt', 'hi'])
    expect(o).toMatchObject({ prompt: 'hi', maxRounds: DEFAULT_HEADLESS_MAX_ROUNDS, approvals: 'deny', noSave: false })
    expect(DEFAULT_HEADLESS_MAX_ROUNDS).toBe(150)
  })
  test('parses every flag, = form, and text after --', () => {
    expect(parseHeadlessArgs(['--prompt-file=p.md', '--cwd', '/tmp', '--max-rounds', '7', '--approvals=accept-all', '--no-save']))
      .toMatchObject({ promptFile: 'p.md', cwd: '/tmp', maxRounds: 7, approvals: 'accept-all', noSave: true })
    expect(parseHeadlessArgs(['--', '--looks', 'like a flag']).prompt).toBe('--looks like a flag')
    expect(parseHeadlessArgs(['--max-rounds', 'unlimited']).maxRounds).toBe(Number.POSITIVE_INFINITY)
  })
  test('rejects bad input', () => {
    expect(() => parseHeadlessArgs(['--max-rounds', '0'])).toThrow('--max-rounds')
    expect(() => parseHeadlessArgs(['--max-rounds', '1.5'])).toThrow('--max-rounds')
    expect(() => parseHeadlessArgs(['--approvals', 'yes'])).toThrow('--approvals')
    expect(() => parseHeadlessArgs(['--prompt', 'a', '--prompt-file', 'f'])).toThrow('only one way')
    expect(() => parseHeadlessArgs(['--bogus'])).toThrow('Unknown headless option')
    expect(() => parseHeadlessArgs(['--cwd'])).toThrow('requires a value')
  })
})

test('prompt resolution never waits on a TTY and rejects empty prompts', async () => {
  const io = { readFile: async () => ' from file ', stdinIsTty: true, readStdin: async () => { throw new Error('must not read stdin') } }
  expect(await resolveHeadlessPrompt({ promptFile: 'x' }, io)).toBe('from file')
  await expect(resolveHeadlessPrompt({}, io)).rejects.toThrow('No prompt')
  expect(await resolveHeadlessPrompt({}, { ...io, stdinIsTty: false, readStdin: async () => 'piped' })).toBe('piped')
})

test('deny approvals never runs accept-all unless asked', () => {
  expect(headlessPermissionMode('accept-all', 'deny')).toBe('auto')
  expect(headlessPermissionMode('manual', 'deny')).toBe('manual')
  expect(headlessPermissionMode('manual', 'accept-all')).toBe('accept-all')
})

test('outcome mapping', () => {
  expect(headlessOutcome('completed', undefined)).toBe('completed')
  expect(headlessOutcome('objective_verified', undefined)).toBe('completed')
  expect(headlessOutcome('tool_budget_exhausted', undefined)).toBe('partial')
  expect(headlessOutcome('unconfigured_tools', undefined)).toBe('partial')
  expect(headlessOutcome('provider_failed', undefined)).toBe('error')
  expect(headlessOutcome('completed', 'boom')).toBe('error')
  expect(headlessOutcome(undefined, undefined)).toBe('error')
  expect(toolResultOk({ permitted: true, result: 'fine' })).toBeTrue()
  expect(toolResultOk({ permitted: true, result: 'Tool execution failed: x' })).toBeFalse()
  expect(toolResultOk({ permitted: false, result: 'Permission denied' })).toBeFalse()
})

test('sink emits ordered JSONL records and a final result', () => {
  const lines: string[] = []
  let t = 1000
  const sink = new HeadlessEventSink(l => lines.push(l), () => t)
  sink.start({ sessionId: 's', model: 'm', cwd: '/w', permissionMode: 'auto', approvals: 'deny', maxRounds: 150 })
  sink.event({ type: 'text', text: 'Look' }); sink.event({ type: 'text', text: 'ing.' })
  sink.event({ type: 'tool_start', call: { id: 'c1', type: 'function', function: { name: 'ReadFile', arguments: {} } } })
  sink.event({ type: 'tool_end', result: { name: 'ReadFile', toolCallId: 'c1', permitted: true, result: 'ok', durationMs: 12.4 } })
  sink.event({ type: 'tool_end', result: { name: 'exec_command', toolCallId: 'c2', permitted: false, result: 'Permission denied for exec_command by policy.\nmore', durationMs: 0 } })
  sink.event({ type: 'usage_update', model: 'm', usage: { inputTokens: 10, outputTokens: 5, cacheReadTokens: 2 }, cumulative: { inputTokens: 10, outputTokens: 5 } })
  sink.event({ type: 'text', text: 'Done.' })
  sink.event({ type: 'turn_done', model: 'm', reason: 'completed', apiCallsCount: 2, toolCallsCount: 2, usage: { inputTokens: 20, outputTokens: 8, cacheReadTokens: 2 } })
  t = 1500
  const fin = sink.finish()
  const recs = lines.map(l => JSON.parse(l) as Record<string, unknown>)
  expect(lines.every(l => l.endsWith('\n') && !l.slice(0, -1).includes('\n'))).toBeTrue()
  expect(recs.map(r => r.type)).toEqual(['session_start', 'assistant_text', 'tool_end', 'tool_end', 'usage', 'assistant_text', 'result'])
  expect(recs[0]).toMatchObject({ model: 'm', cwd: '/w', max_rounds: 150 })
  expect(recs[1]).toMatchObject({ text: 'Looking.' })
  expect(recs[2]).toMatchObject({ tool: 'ReadFile', ok: true, duration_ms: 12 })
  expect(recs[3]).toMatchObject({ tool: 'exec_command', ok: false, error: 'Permission denied for exec_command by policy.' })
  expect(recs[4]).toMatchObject({ input_tokens: 10, output_tokens: 5, cache_read_tokens: 2 })
  expect(recs[6]).toMatchObject({ outcome: 'completed', stop_reason: 'completed', rounds: 2, tool_calls: 2, tool_errors: 1, wall_ms: 500, usage: { total_tokens: 30 } })
  expect(fin.exitCode).toBe(0)
  expect(() => sink.finish()).toThrow()
})

const sse = (events: readonly Record<string, unknown>[]): Response =>
  new Response(`${events.map(e => `data: ${JSON.stringify(e)}\n\n`).join('')}data: [DONE]\n\n`, { headers: { 'Content-Type': 'text/event-stream' } })
const text = (content: string) => sse([{ choices: [{ delta: { content }, finish_reason: 'stop' }], usage: { prompt_tokens: 3, completion_tokens: 2 } }])
const toolCall = (id: string, name: string, args: unknown) =>
  sse([{ choices: [{ delta: { tool_calls: [{ index: 0, id, function: { name, arguments: JSON.stringify(args) } }] }, finish_reason: 'tool_calls' }], usage: { prompt_tokens: 3, completion_tokens: 2 } }])

async function runHeadlessCli(
  prefix: string, args: (project: string) => string[], fetchFn: (req: Request) => Response | Promise<Response>,
  setup?: (ctx: { readonly home: string; readonly project: string; readonly serverUrl: string }) => Promise<void>,
  profile?: 'full' | 'lean',
) {
  return withTempDir(async root => {
    const home = join(root, 'home'), project = join(root, 'project'), elsewhere = join(root, 'elsewhere')
    const server = Bun.serve({ hostname: '127.0.0.1', port: 0, fetch: fetchFn })
    try {
      await Promise.all([mkdir(join(home, 'daemon'), { recursive: true }), mkdir(project, { recursive: true }), mkdir(elsewhere, { recursive: true })])
      await writeFile(join(project, 'notes.txt'), 'HEADLESS_FILE_CONTENT\n', 'utf8')
      await writeFile(join(project, 'prompt.md'), 'read notes.txt', 'utf8')
      await writeFile(join(home, 'daemon', 'config.json'), JSON.stringify({
        runtime: { model: 'gpt-4o', provider: 'openai', base_url: `${server.url}v1`, api_key: 'test-key', permission_mode: 'accept-all' },
      }), 'utf8')
      await setup?.({ home, project, serverUrl: String(server.url) })
      // cwd is deliberately NOT the project: --cwd must select it.
      const res = await new Promise<{ stdout: string; stderr: string; exitCode: number }>((resolve, reject) => {
        const env = { ...process.env, XERXES_HOME: home, ...(profile ? { XERXES_PROMPT_PROFILE: profile } : {}) }
        const child = spawn(process.execPath, [CLI, 'headless', ...args(project)], { cwd: elsewhere, env, stdio: ['ignore', 'pipe', 'pipe'] })
        const out: Buffer[] = [], err: Buffer[] = []
        child.stdout.on('data', (c: Buffer) => out.push(c)); child.stderr.on('data', (c: Buffer) => err.push(c))
        child.on('error', reject)
        child.on('close', code => resolve({ exitCode: code ?? 1, stdout: Buffer.concat(out).toString('utf8'), stderr: Buffer.concat(err).toString('utf8') }))
      })
      return { ...res, project, records: res.stdout.split('\n').filter(Boolean).map(l => JSON.parse(l) as Record<string, unknown>) }
    } finally { server.stop(true) }
  }, prefix)
}

test('only Full headless deny warns the model before its first action', async () => {
  for (const [profile, approvals, warned] of [
    ['full', undefined, true], ['full', 'deny', true], ['full', 'accept-all', false], ['lean', 'deny', false],
  ] as const) {
    let system = ''
    const r = await runHeadlessCli('xerxes-headless-notice-', project => [
      '--cwd', project, '--no-save', ...(approvals ? ['--approvals', approvals] : []), '--prompt', 'hello',
    ], async req => {
      const body: unknown = await req.json()
      if (!isRecord(body) || !Array.isArray(body.messages)) throw new Error('Expected chat messages')
      system = body.messages.flatMap(m => isRecord(m) && m.role === 'system' && typeof m.content === 'string' ? [m.content] : []).join('\n')
      return text('Hello.')
    }, undefined, profile)
    expect(r.exitCode).toBe(0)
    expect(system.length).toBeGreaterThan(0)
    expect(system.split('Calls requiring approval will be denied').length - 1).toBe(warned ? 1 : 0)
  }
}, 60_000)

test('headless CLI streams JSONL for a tool round and completes', async () => {
  const bodies: string[] = []
  const r = await runHeadlessCli('xerxes-headless-ok-', project => ['--prompt-file', join(project, 'prompt.md'), '--cwd', project, '--no-save'], async req => {
    const body = await req.text(); bodies.push(body)
    return bodies.length === 1 ? toolCall('read-1', 'ReadFile', { file_path: 'notes.txt' }) : text('All done.')
  })
  expect(r.exitCode).toBe(0)
  const types = r.records.map(x => x.type)
  expect(types[0]).toBe('session_start')
  expect(types.at(-1)).toBe('result')
  expect(r.records[0]).toMatchObject({ model: 'gpt-4o', cwd: expect.stringContaining('project'), approvals: 'deny', permission_mode: 'auto', max_rounds: 150 })
  expect(r.records.find(x => x.type === 'tool_end')).toMatchObject({ tool: 'ReadFile', ok: true, duration_ms: expect.any(Number) })
  expect(r.records.filter(x => x.type === 'usage').length).toBe(2)
  expect(r.records.find(x => x.type === 'assistant_text')).toMatchObject({ text: 'All done.' })
  expect(r.records.at(-1)).toMatchObject({ outcome: 'completed', stop_reason: 'completed', rounds: 2, tool_calls: 1, tool_errors: 0, usage: { input_tokens: 6, output_tokens: 4, total_tokens: 10 } })
  expect(bodies[0]).toContain('read notes.txt')
  expect(bodies[1]).toContain('HEADLESS_FILE_CONTENT')
}, 60_000)

test('headless CLI stops at the round budget with a partial outcome', async () => {
  let calls = 0
  const toolCounts: number[] = []
  const r = await runHeadlessCli('xerxes-headless-budget-', project => ['--cwd', project, '--max-rounds', '2', '--no-save', '--', 'loop forever'], async req => {
    const body = await req.json() as { tools?: unknown[] }
    toolCounts.push(Array.isArray(body.tools) ? body.tools.length : 0)
    calls += 1
    // The tool-free grace round gets a plain summary; earlier rounds keep calling tools.
    return toolCounts.at(-1) === 0 ? text('Budget summary.') : toolCall(`read-${calls}`, 'ReadFile', { file_path: 'notes.txt', offset: calls })
  })
  expect(r.records.at(-1)).toMatchObject({ type: 'result', outcome: 'partial', stop_reason: 'tool_budget_exhausted', rounds: 3 })
  expect(r.exitCode).toBe(2)
  // Two budgeted tool rounds, then one tool-less grace round for a summary (fix-3's toolBudgetWrapUp).
  expect(calls).toBe(3)
  expect(toolCounts.at(-1)).toBe(0)
  expect(r.records.some(x => x.type === 'assistant_text' && x.text === 'Budget summary.')).toBeTrue()
}, 60_000)

test('headless CLI nudges once to verify after an unverified code edit', async () => {
  const bodies: string[] = []
  const r = await runHeadlessCli('xerxes-headless-verify-', project => ['--cwd', project, '--approvals', 'accept-all', '--no-save', '--prompt', 'add a file'], async req => {
    const body = await req.text(); bodies.push(body)
    return bodies.length === 1 ? toolCall('write-1', 'WriteFile', { file_path: 'src/app.ts', content: 'export const x = 1\n' }) : text('Done.')
  })
  expect(r.exitCode).toBe(0)
  expect(r.records.find(x => x.type === 'tool_end')).toMatchObject({ tool: 'WriteFile', ok: true })
  // Model call 1 writes, call 2 tries to stop and gets the nudge, call 3 answers it.
  expect(bodies).toHaveLength(3)
  expect(bodies[1]).not.toContain('[harness]')
  expect(bodies[2]).toContain('[harness]')
  expect(bodies[2]).toContain('src/app.ts')
  expect(r.records.at(-1)).toMatchObject({ type: 'result', outcome: 'completed', rounds: 3 })
}, 60_000)

test('headless CLI compacts mid-turn when a small context window fills, and still completes', async () => {
  const mainBodies: string[] = []
  let compactionCalls = 0
  const r = await runHeadlessCli('xerxes-headless-compact-', project => ['--cwd', project, '--no-save', '--prompt', 'COMPACT_ORIGINAL_REQUEST read the big files'], async req => {
    const raw = await req.text()
    const body = JSON.parse(raw) as { tools?: unknown[] }
    if (!Array.isArray(body.tools) || body.tools.length === 0) {
      compactionCalls += 1
      return text('Summary: the user asked COMPACT_ORIGINAL_REQUEST; big1.txt and big2.txt were read.')
    }
    mainBodies.push(raw)
    const n = mainBodies.length
    return n <= 3 ? toolCall(`read-${n}`, 'ReadFile', { file_path: `big${n}.txt` }) : text('Done after compaction.')
  }, async ({ home, project, serverUrl }) => {
    for (const n of [1, 2, 3]) await writeFile(join(project, `big${n}.txt`), `${`file ${n} line of filler text for the window\n`.repeat(700)}END_${n}\n`, 'utf8')
    // A private profile gives gpt-4o a small window, so the transcript crosses the auto-compact threshold.
    await writeFile(join(home, 'profiles.json'), JSON.stringify({ active: 't', profiles: { t: {
      name: 't', base_url: `${serverUrl}v1`, api_key: 'test-key', model: 'gpt-4o', provider: 'openai', sampling: {},
      model_overrides: { 'gpt-4o': { context_limit: 20_000 } },
    } } }), 'utf8')
  })
  expect(r.exitCode).toBe(0)
  expect(compactionCalls).toBeGreaterThanOrEqual(1)
  expect(r.records.some(x => x.type === 'compaction')).toBeTrue()
  expect(r.records.at(-1)).toMatchObject({ type: 'result', outcome: 'completed' })
  expect((r.records.at(-1)?.compactions as number) >= 1).toBeTrue()
  expect(r.records.find(x => x.type === 'assistant_text' && x.text === 'Done after compaction.')).toBeDefined()
}, 90_000)

test('headless CLI reports errors as a result record with exit 1', async () => {
  const r = await runHeadlessCli('xerxes-headless-err-', project => ['--cwd', project, '--no-save', '--prompt', 'hi'], () =>
    new Response(JSON.stringify({ error: { message: 'invalid api key' } }), { headers: { 'Content-Type': 'application/json' }, status: 401 }))
  expect(r.exitCode).toBe(1)
  expect(r.records.at(-1)).toMatchObject({ type: 'result', outcome: 'error', error: expect.stringContaining('401') })
  const bad = await runHeadlessCli('xerxes-headless-badcwd-', project => ['--cwd', join(project, 'missing'), '--prompt', 'hi'], () => text('x'))
  expect(bad.exitCode).toBe(1)
  expect(bad.records).toEqual([expect.objectContaining({ type: 'result', outcome: 'error', error: expect.stringContaining('--cwd is not a directory') })])
}, 60_000)
