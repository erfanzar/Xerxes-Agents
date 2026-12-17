// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdtemp, readFile, rm, writeFile, mkdir } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { createHermesAdapter, createPiAdapter, createXerxesAdapter, PROXY_DUMMY_KEY, type AdapterRunContext, type HarnessAdapter } from '../bench/swe/adapters.js'
import { gradePrivateTask, parseTestStatuses, verifiedGradeCommand } from '../bench/swe/grader.js'
import { importVerifiedRows, loadPrivateTaskDir, loadTaskManifest, privateTaskFromNative, writePrivateTaskDir, type PrivateTask } from '../bench/swe/manifest.js'
import { DEFAULT_PRICING, costUsd, estimateSweepCost, parsePrice, priceLookup } from '../bench/swe/pricing.js'
import { createMeteringCore, extractUsage, startMeteringProxy } from '../bench/swe/proxy.js'
import { runSweep, type RunRecord } from '../bench/swe/runner.js'
import { binomial, bootstrapMeanCi, mcnemarExact, passHatK, renderReport, summarize } from '../bench/swe/stats.js'
import { ZERO_USAGE, type CommandRunner, type CommandSpec } from '../bench/swe/types.js'
import { createNativeSweTasks } from '../playground/sweTasks.js'

async function withTemp<T>(fn: (dir: string) => Promise<T>): Promise<T> {
  const dir = await mkdtemp(join(tmpdir(), 'bench-swe-'))
  try { return await fn(dir) } finally { await rm(dir, { recursive: true, force: true }) }
}

const sampleTask = (): PrivateTask => ({
  kind: 'private', id: 'add-fix', prompt: 'Fix add so it adds.',
  repoFiles: [{ path: 'src/add.ts', content: 'export const add = (a: number, b: number) => a - b\n' }, { path: 'test/add.test.ts', content: 'visible\n' }],
  canonicalTests: [{ path: 'test/add.test.ts', content: 'visible\n' }],
  hiddenTests: [{ path: 'test/hidden.test.ts', content: 'hidden\n' }],
  testCommand: ['bun', 'test'], testTimeoutMs: 5_000, groundTruthFiles: ['src/add.ts'],
})

// ---------------------------------------------------------------- manifest

test('private task dir round-trips and hidden tests stay out of repo/', async () => withTemp(async dir => {
  const task = sampleTask()
  await writePrivateTaskDir(task, join(dir, 'add-fix'))
  // stored with .fixture suffix so bun test / tsc never pick it up in place
  expect(await readFile(join(dir, 'add-fix', 'hidden', 'test', 'hidden.test.ts.fixture'), 'utf8')).toBe('hidden\n')
  const loaded = await loadPrivateTaskDir(join(dir, 'add-fix'))
  expect(loaded).toEqual(task)
  await writeFile(join(dir, 'm.json'), JSON.stringify({ version: 1, name: 'mini', private: ['add-fix', 'add-fix'] }))
  await expect(loadTaskManifest(join(dir, 'm.json'))).rejects.toThrow('duplicate task id')
  await writeFile(join(dir, 'm.json'), JSON.stringify({ version: 1, name: 'mini', private: ['add-fix'] }))
  expect((await loadTaskManifest(join(dir, 'm.json'))).tasks.map(t => t.id)).toEqual(['add-fix'])
}))

test('native playground tasks port to the private format with holdouts hidden', () => {
  const native = createNativeSweTasks()[0]!
  const task = privateTaskFromNative(native)
  expect(task.hiddenTests).toEqual(native.holdoutTestFiles)
  const visible = new Set(task.repoFiles.map(f => f.path))
  for (const hidden of task.hiddenTests) expect(visible.has(hidden.path)).toBeFalse()
})

test('verified import derives ids, image, test files and marks the grader heuristic', () => {
  const rows = [{
    instance_id: 'astropy__astropy-12907', repo: 'astropy/astropy', base_commit: 'abc123', problem_statement: 'bug',
    test_patch: 'diff --git a/astropy/t/test_x.py b/astropy/t/test_x.py\n+x\n', FAIL_TO_PASS: '["astropy/t/test_x.py::test_a"]', PASS_TO_PASS: '[]',
  }]
  const { tasks, missingIds } = importVerifiedRows(rows, ['astropy__astropy-12907', 'nope__nope-1'])
  expect(missingIds).toEqual(['nope__nope-1'])
  expect(tasks[0]).toMatchObject({ image: 'swebench/sweb.eval.x86_64.astropy_1776_astropy-12907', testFiles: ['astropy/t/test_x.py'], graderConfidence: 'heuristic' })
  const argv = verifiedGradeCommand(tasks[0]!, '/tmp/p')
  expect(argv.slice(0, 5)).toEqual(['docker', 'run', '--rm', '--network', 'none'])
  expect(argv.at(-1)).toContain("git checkout abc123 -- astropy/t/test_x.py")
  expect(parseTestStatuses('PASSED astropy/t/test_x.py::test_a\n', ['astropy/t/test_x.py::test_a', 'other'])).toEqual(new Map([['astropy/t/test_x.py::test_a', true], ['other', false]]))
})

// ---------------------------------------------------------------- grader

test('private grader restores canonical tests before injecting hidden tests and running', async () => withTemp(async dir => {
  const task = sampleTask()
  await mkdir(join(dir, 'test'), { recursive: true })
  await writeFile(join(dir, 'test', 'add.test.ts'), 'agent weakened this test\n')
  let seen: CommandSpec | undefined
  let canonicalAtRun = ''
  const runner: CommandRunner = async spec => {
    seen = spec
    canonicalAtRun = await readFile(join(dir, 'test', 'add.test.ts'), 'utf8')
    return { exitCode: 0, stdout: '', stderr: '', timedOut: false, wallMs: 3 }
  }
  const grade = await gradePrivateTask({ task, workspaceDir: dir, runCommand: runner, env: {} })
  expect(grade.resolved).toBeTrue()
  expect(canonicalAtRun).toBe('visible\n')
  expect(seen?.argv).toEqual(['bun', 'test', './test/add.test.ts', './test/hidden.test.ts'])
  expect(await readFile(join(dir, 'test', 'hidden.test.ts'), 'utf8')).toBe('hidden\n')
}))

// ---------------------------------------------------------------- pricing

test('pricing lookup, cost and the sweep estimate formula', () => {
  const lookup = priceLookup(DEFAULT_PRICING)
  expect(lookup('deepseek/deepseek-flash')).toEqual(DEFAULT_PRICING['deepseek-flash']!)
  expect(lookup('claude-haiku-4-5-20251001')).toEqual(DEFAULT_PRICING['claude-haiku-4-5']!)
  expect(lookup('mystery-model')).toBeUndefined()
  // Retired or unconfirmed models are gone, so the proxy refuses them (fail closed).
  for (const gone of ['deepseek-chat', 'claude-3-5-haiku', 'gpt-5-mini']) expect(lookup(gone)).toBeUndefined()
  for (const [model, p] of Object.entries(DEFAULT_PRICING)) {
    expect({ model, source: p.source?.startsWith('https://'), checkedAt: p.checkedAt }).toEqual({ model, source: true, checkedAt: '2026-12-17' })
  }
  const price = parsePrice('1,5')
  expect(price).toEqual({ input: 1, output: 5, cacheRead: 1, cacheWrite: 1 })
  expect(costUsd({ inputTokens: 1_000_000, outputTokens: 1_000_000, cacheReadTokens: 0, cacheWriteTokens: 0 }, price)).toBe(6)
  const e = estimateSweepCost({ tasks: 20, seeds: 1, arms: 3, maxCallsPerRun: 40, expectedCallsPerRun: 25, avgPromptTokensPerCall: 30_000, avgOutputTokensPerCall: 800, cacheHitRate: 0.5, price: { input: 1, output: 5, cacheRead: 0.1, cacheWrite: 1 }, maxUsd: 10 })
  // per call = (15000*1 + 15000*0.1 + 800*5)/1e6 = 0.0205
  expect(e.runs).toBe(60)
  expect(e.costPerCallUsd).toBeCloseTo(0.0205, 10)
  expect(e.expectedUsd).toBeCloseTo(60 * 25 * 0.0205, 8)
  expect(e.worstCaseUsd).toBeCloseTo(60 * 40 * 0.0205, 8)
  expect(e.cappedUsd).toBeCloseTo(10.0205, 8)
})

// ---------------------------------------------------------------- proxy

const openAiSse = (usage: Record<string, unknown>): Response => new Response(
  `data: ${JSON.stringify({ choices: [{ delta: { content: 'hi' } }] })}\n\ndata: ${JSON.stringify({ choices: [], usage })}\n\ndata: [DONE]\n\n`,
  { headers: { 'content-type': 'text/event-stream' } })

test('usage extraction covers Anthropic, Chat SSE and Responses shapes', () => {
  expect(extractUsage('anthropic-messages', JSON.stringify({ usage: { input_tokens: 10, output_tokens: 5, cache_read_input_tokens: 3, cache_creation_input_tokens: 2 } })))
    .toEqual({ inputTokens: 10, outputTokens: 5, cacheReadTokens: 3, cacheWriteTokens: 2 })
  const sse = 'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":7,"output_tokens":1}}}\n\ndata: {"type":"message_delta","usage":{"output_tokens":9}}\n\n'
  expect(extractUsage('anthropic-messages', sse)).toEqual({ inputTokens: 7, outputTokens: 9, cacheReadTokens: 0, cacheWriteTokens: 0 })
  expect(extractUsage('openai-chat', 'data: {"usage":{"prompt_tokens":100,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":40}}}\n\n'))
    .toEqual({ inputTokens: 60, outputTokens: 20, cacheReadTokens: 40, cacheWriteTokens: 0 })
  expect(extractUsage('openai-responses', 'data: {"type":"response.completed","response":{"usage":{"input_tokens":50,"output_tokens":5}}}\n\n'))
    .toEqual({ inputTokens: 50, outputTokens: 5, cacheReadTokens: 0, cacheWriteTokens: 0 })
  expect(extractUsage('openai-chat', '{"choices":[]}')).toBeUndefined()
})

test('proxy meters per run, swaps the key, injects stream usage and caps calls with a non-retryable 400', async () => {
  const sent: { url: string; auth: string | null; body: string }[] = []
  const core = createMeteringCore({
    upstream: 'https://upstream.invalid/', upstreamApiKey: 'REAL', prices: priceLookup({ m: { input: 1, output: 2, cacheRead: 0.5, cacheWrite: 1 } }),
    maxUsd: 100, defaultRunCaps: { maxCalls: 2 },
    fetch: async (url, init) => { sent.push({ url, auth: new Headers(init.headers).get('authorization'), body: String(init.body) }); return openAiSse({ prompt_tokens: 1000, completion_tokens: 500 }) },
  })
  core.registerRun('r1')
  const call = (): Promise<Response> => core.handle(new Request('http://127.0.0.1/r/r1/v1/chat/completions', {
    method: 'POST', headers: { authorization: `Bearer ${PROXY_DUMMY_KEY}` }, body: JSON.stringify({ model: 'm', stream: true, messages: [] }),
  }))
  for (let i = 0; i < 2; i += 1) { const r = await call(); expect(r.status).toBe(200); await r.text() }
  await core.drain()
  expect(sent[0]).toMatchObject({ url: 'https://upstream.invalid/v1/chat/completions', auth: 'Bearer REAL' })
  expect(JSON.parse(sent[0]!.body).stream_options).toEqual({ include_usage: true })
  const capped = await call()
  expect(capped.status).toBe(400)
  expect(capped.headers.get('x-should-retry')).toBe('false')
  expect(((await capped.json()) as { error: { message: string } }).error.message).toContain('do not retry')
  expect(sent).toHaveLength(2)
  const ledger = core.ledger('r1')!
  expect(ledger).toMatchObject({ calls: 2, rejected: 1, usage: { inputTokens: 2000, outputTokens: 1000 } })
  expect(ledger.costUsd).toBeCloseTo(2 * (1000 * 1 + 500 * 2) / 1e6, 12)
  // Unknown runs are refused (never forwarded).
  const unknown = await core.handle(new Request('http://127.0.0.1/r/ghost/v1/chat/completions', { method: 'POST', body: '{"model":"m"}' }))
  expect(unknown.status).toBe(400)
  expect(sent).toHaveLength(2)
})

test('proxy stops the whole sweep at --max-usd and refuses unpriced models (Anthropic error shape)', async () => {
  let forwarded = 0
  const core = createMeteringCore({
    upstream: 'https://upstream.invalid', prices: priceLookup({ m: { input: 1_000_000, output: 0, cacheRead: 0, cacheWrite: 0 } }),
    maxUsd: 5, defaultRunCaps: { maxCalls: 40 },
    fetch: async () => { forwarded += 1; return Response.json({ usage: { input_tokens: 3, output_tokens: 0 } }) },
  })
  core.registerRun('a'); core.registerRun('b')
  const send = (run: string, model = 'm'): Promise<Response> => core.handle(new Request(`http://x/r/${run}/v1/messages`, { method: 'POST', body: JSON.stringify({ model }) }))
  const unpriced = await send('a', 'who-knows')
  expect(unpriced.status).toBe(400)
  expect(((await unpriced.json()) as { type: string }).type).toBe('error')
  await (await send('a')).text(); await (await send('a')).text()
  await core.drain()
  expect(core.spentUsd()).toBe(6)
  expect(core.stoppedReason()).toContain('--max-usd 5')
  const after = await send('b')
  expect(after.status).toBe(400)
  expect(forwarded).toBe(2)
})

test('proxy serves over a real local socket via /r/<runId>', async () => {
  const proxy = startMeteringProxy({
    upstream: 'https://upstream.invalid', prices: priceLookup({}), maxUsd: Number.POSITIVE_INFINITY, defaultRunCaps: { maxCalls: 1 },
    fetch: async () => Response.json({ usage: { prompt_tokens: 4, completion_tokens: 1 } }),
  })
  try {
    proxy.registerRun('run-1')
    const res = await fetch(`${proxy.baseUrlFor('run-1')}/v1/chat/completions`, { method: 'POST', body: JSON.stringify({ model: 'local' }) })
    expect(res.status).toBe(200)
    await res.text(); await proxy.drain()
    expect(proxy.ledger('run-1')).toMatchObject({ calls: 1, costUsd: 0, usage: { inputTokens: 4, outputTokens: 1 } })
  } finally { await proxy.stop() }
})

// ---------------------------------------------------------------- adapters

const ctxIn = (dir: string, provider: 'openai' | 'anthropic' = 'openai'): AdapterRunContext => ({
  runId: 'r', workspaceDir: join(dir, 'ws'), homeDir: join(dir, 'home'), promptFile: join(dir, 'prompt.md'), promptText: 'do it',
  proxyBaseUrl: 'http://127.0.0.1:9/r/r', provider, model: 'm', maxCalls: 40, timeoutMs: 1000,
})

test('xerxes adapter writes a private config pointing at the proxy and parses headless JSONL', async () => withTemp(async dir => {
  const adapter = createXerxesAdapter({ cliPath: '/x/cli.ts', bunExecutable: '/b/bun' })
  const spec = await adapter.prepare(ctxIn(dir))
  expect(spec.argv).toEqual(['/b/bun', '/x/cli.ts', 'headless', '--prompt-file', join(dir, 'prompt.md'), '--cwd', join(dir, 'ws'), '--max-rounds', '40', '--approvals', 'accept-all', '--no-save'])
  expect(spec.env?.XERXES_HOME).toBe(join(dir, 'home'))
  expect(Object.keys(spec.env ?? {}).some(k => /API_KEY|^GIT_/.test(k))).toBeFalse()
  const config = JSON.parse(await readFile(join(dir, 'home', 'daemon', 'config.json'), 'utf8'))
  expect(config.runtime).toEqual({ provider: 'openai', model: 'm', base_url: 'http://127.0.0.1:9/r/r/v1', api_key: PROXY_DUMMY_KEY })
  const stdout = [
    { type: 'session_start' }, { type: 'tool_end', tool: 'ReadFile', ok: true, duration_ms: 4 }, { type: 'tool_end', tool: 'exec_command', ok: false },
    { type: 'usage', input_tokens: 10, output_tokens: 2, cache_read_tokens: 1 }, { type: 'usage', input_tokens: 5, output_tokens: 1 },
    { type: 'assistant_text', text: 'fixed' }, { type: 'result', outcome: 'partial', rounds: 2 },
  ].map(r => JSON.stringify(r)).join('\n')
  expect(adapter.parse({ exitCode: 2, stdout, stderr: '', timedOut: false, wallMs: 1 })).toEqual({
    toolCalls: [{ name: 'ReadFile', ok: true, durationMs: 4 }, { name: 'exec_command', ok: false }], modelCalls: 2,
    usage: { inputTokens: 15, outputTokens: 3, cacheReadTokens: 1, cacheWriteTokens: 0 }, outcome: 'partial', rounds: 2, finalText: 'fixed',
  })
}))

test('pi adapter sums usage from assistant message_end only; hermes fills its argv template', async () => withTemp(async dir => {
  const pi = createPiAdapter({ executable: 'pi' })
  const spec = await pi.prepare(ctxIn(dir, 'anthropic'))
  expect(spec.argv.slice(-4)).toEqual(['--mode', 'json', '--no-session', `@${join(dir, 'prompt.md')}`])
  expect(spec.cwd).toBe(join(dir, 'ws'))
  const models = JSON.parse(await readFile(join(dir, 'home', 'pi-agent', 'models.json'), 'utf8'))
  expect(models.providers.bench).toMatchObject({ baseUrl: 'http://127.0.0.1:9/r/r', api: 'anthropic-messages', apiKey: PROXY_DUMMY_KEY })
  const usage = { input: 10, output: 2, cacheRead: 3, cacheWrite: 0, cost: { total: 0.01 } }
  const stdout = [
    { type: 'session' },
    { type: 'message_update', usage: { input: 999, output: 999 } },
    { type: 'message_end', message: { role: 'user', content: 'x' } },
    { type: 'message_end', message: { role: 'assistant', usage, content: [{ type: 'text', text: 'a' }] } },
    { type: 'tool_execution_end', toolName: 'edit', isError: true, durationMs: 3 },
    { type: 'message_end', message: { role: 'assistant', usage, content: [{ type: 'text', text: 'done' }] } },
    { type: 'agent_settled', aborted: false },
  ].map(r => JSON.stringify(r)).join('\n')
  const trace = pi.parse({ exitCode: 0, stdout, stderr: '', timedOut: false, wallMs: 1 })
  expect(trace).toMatchObject({ modelCalls: 2, usage: { inputTokens: 20, outputTokens: 4, cacheReadTokens: 6 }, outcome: 'completed', finalText: 'done', toolCalls: [{ name: 'edit', ok: false, durationMs: 3 }] })
  expect(trace.costUsd).toBeCloseTo(0.02, 10)
  expect(pi.confirmed).toBeFalse()

  const hermes = createHermesAdapter({ argvTemplate: ['hermes', '-q', '{prompt}', '--base', '{base_url}'] })
  const h = await hermes.prepare(ctxIn(dir))
  expect(h.argv).toEqual(['hermes', '-q', 'do it', '--base', 'http://127.0.0.1:9/r/r/v1'])
  expect(h.env?.OPENAI_API_KEY).toBe(PROXY_DUMMY_KEY)
  await expect(hermes.prepare(ctxIn(dir, 'anthropic'))).rejects.toThrow('openai')
}))

// ---------------------------------------------------------------- runner + stats

test('runner isolates task x arm x seed, grades hidden tests and stops all arms at the dollar cap', async () => withTemp(async dir => {
  const task = sampleTask()
  // Fake upstream: every call costs $1; cap is $3.
  const core = createMeteringCore({
    upstream: 'https://upstream.invalid', prices: priceLookup({ m: { input: 1_000_000, output: 0, cacheRead: 0, cacheWrite: 0 } }), maxUsd: 3,
    defaultRunCaps: { maxCalls: 40 }, fetch: async () => Response.json({ usage: { prompt_tokens: 1, completion_tokens: 0 } }),
  })
  const harnessCwds: string[] = []
  const fakeArm = (id: string, fixes: boolean): HarnessAdapter => ({
    id, confirmed: true, notes: [],
    prepare: async ctx => ({ argv: ['fake-harness', id, ctx.proxyBaseUrl, fixes ? 'fix' : 'nofix'], cwd: ctx.workspaceDir, timeoutMs: 1000 }),
    parse: r => ({ toolCalls: [{ name: 'FileEditTool', ok: true }], outcome: r.exitCode === 0 ? 'completed' : 'error' }),
  })
  const runner: CommandRunner = async spec => {
    const ok = { exitCode: 0, stdout: '', stderr: '', timedOut: false, wallMs: 1 }
    if (spec.argv[0] === 'git') return ok
    if (spec.argv[0] === 'fake-harness') {
      harnessCwds.push(spec.cwd)
      const res = await core.handle(new Request(`http://127.0.0.1${new URL(spec.argv[2]!).pathname}/v1/chat/completions`, { method: 'POST', body: '{"model":"m"}' }))
      await res.text()
      if (spec.argv[3] === 'fix') await writeFile(join(spec.cwd, 'src', 'add.ts'), 'export const add = (a: number, b: number) => a + b\n')
      return ok
    }
    // test command: pass iff the source is fixed and the hidden test was injected
    const src = await readFile(join(spec.cwd, 'src', 'add.ts'), 'utf8')
    const hidden = await readFile(join(spec.cwd, 'test', 'hidden.test.ts'), 'utf8').catch(() => '')
    return { ...ok, exitCode: src.includes('a + b') && hidden === 'hidden\n' ? 0 : 1 }
  }
  const records = await runSweep({
    tasks: [task], arms: [fakeArm('good', true), fakeArm('bad', false)], seeds: 3, workRoot: dir,
    proxy: { core, baseUrlFor: id => `http://127.0.0.1/r/${id}` }, runCommand: runner, provider: 'openai', model: 'm', maxCallsPerRun: 40, harnessTimeoutMs: 1000,
  })
  expect(records.map(r => [r.runId, r.resolved, r.skipped])).toEqual([
    ['add-fix.good.s1', true, false], ['add-fix.bad.s1', false, false],
    ['add-fix.good.s2', true, false], ['add-fix.bad.s2', false, true],
    ['add-fix.good.s3', false, true], ['add-fix.bad.s3', false, true],
  ])
  expect(new Set(harnessCwds).size).toBe(3)
  expect(records[0]).toMatchObject({ modelCalls: 1, costUsd: 1, toolCalls: 1 })
  const report = summarize(records)
  expect(report.arms.find(a => a.arm === 'good')).toMatchObject({ runs: 2, skipped: 1, passAt1: 1, passHat: { '2': 1 } })
  expect(report.comparisons[0]).toMatchObject({ armA: 'good', armB: 'bad', pairs: 1, onlyA: 1, onlyB: 0, pValue: 1 })
  expect(renderReport(report)).toContain('| good vs bad | 1 | 1 | 0 | 1.0000 |')
}))

test('stats: binomial, pass^k, exact McNemar and a seeded bootstrap', () => {
  expect(binomial(5, 2)).toBe(10)
  expect(passHatK(4, 2, 2)).toBeCloseTo(1 / 6, 12)
  expect(passHatK(3, 1, 2)).toBe(0)
  expect(mcnemarExact(0, 6)).toBeCloseTo(0.03125, 12)
  expect(mcnemarExact(3, 3)).toBe(1)
  const values = [1, 0, 1, 1, 0, 1, 0, 1]
  const a = bootstrapMeanCi(values, { seed: 7 }), b = bootstrapMeanCi(values, { seed: 7 })
  expect(a).toEqual(b)
  expect(a.low).toBeLessThanOrEqual(0.625)
  expect(a.high).toBeGreaterThanOrEqual(0.625)
  const rec = (arm: string, seed: number, resolved: boolean): RunRecord => ({
    runId: `t.${arm}.s${seed}`, taskId: 't', arm, seed, resolved, skipped: false, gradeDetail: '', outcome: 'completed', exitCode: 0,
    wallMs: 1000, testWallMs: 0, toolCalls: 2, toolErrors: 0, modelCalls: 3, usage: ZERO_USAGE, costUsd: 0.5, capRejections: 0, estimatedUsageCalls: 0,
  })
  const s = summarize([rec('x', 1, true), rec('x', 2, false), rec('x', 3, true)])
  expect(s.arms[0]!.passAt1).toBeCloseTo(2 / 3, 12)
  expect(s.arms[0]!.passHat['3']).toBe(0)
  expect(s.totalCostUsd).toBeCloseTo(1.5, 12)
})

// ---------------------------------------------------------------- tier 1 task set

test('tier1 manifest: 5-8 private tasks, hidden tests withheld, gold resolves and the buggy repo does not', async () => {
  const { dirname: dirOf } = await import('node:path')
  const { gradePrivateTask: grade, writeTaskFiles } = await import('../bench/swe/grader.js')
  const { bunCommandRunner } = await import('../bench/swe/types.js')
  const { TIER1_MANIFEST, buildTier1Tasks } = await import('../bench/swe/tier1Tasks.js')
  const manifest = await loadTaskManifest(TIER1_MANIFEST)
  expect(manifest.tasks.length).toBeGreaterThanOrEqual(5)
  expect(manifest.tasks.length).toBeLessThanOrEqual(8)
  // Stored fixtures match the generator (regenerate with `bun xerxes/bench/swe/tier1Tasks.ts`).
  const byPath = (files: readonly { path: string }[] | undefined) => files === undefined ? undefined : [...files].sort((a, b) => a.path.localeCompare(b.path))
  const norm = (t: unknown) => {
    const p = t as PrivateTask
    return { ...p, repoFiles: byPath(p.repoFiles), canonicalTests: byPath(p.canonicalTests), hiddenTests: byPath(p.hiddenTests), ...(p.referenceFiles === undefined ? {} : { referenceFiles: byPath(p.referenceFiles) }) }
  }
  expect(manifest.tasks.map(norm)).toEqual(buildTier1Tasks().map(norm))
  const env = { PATH: `${dirOf(process.execPath)}:${process.env.PATH ?? '/usr/bin:/bin'}`, CI: '1', NO_COLOR: '1' }
  for (const task of manifest.tasks) {
    if (task.kind !== 'private') throw new Error('tier1 tasks are private')
    const visible = new Set(task.repoFiles.map(f => f.path))
    for (const hidden of task.hiddenTests) expect(visible.has(hidden.path)).toBeFalse()
    expect(task.referenceFiles?.length ?? 0).toBeGreaterThan(0)
    await withTemp(async ws => {
      await writeTaskFiles(ws, task.repoFiles)
      const buggy = await grade({ task, workspaceDir: ws, runCommand: bunCommandRunner, env })
      expect([task.id, buggy.resolved]).toEqual([task.id, false])
      await writeTaskFiles(ws, task.referenceFiles ?? [])
      const gold = await grade({ task, workspaceDir: ws, runCommand: bunCommandRunner, env })
      expect([task.id, gold.resolved, gold.failures]).toEqual([task.id, true, []])
    })
  }
}, 120_000)


// ---------------------------------------------------------------- before/after arms

test('arm specs: id=<cli.ts> picks headless or one-shot from the cli source, ids are kept', async () => {
  const { parseXerxesArmSpec, resolveArm, xerxesEntryFor } = await import('../bench/swe/adapters.js')
  expect(parseXerxesArmSpec('xerxes')).toBeUndefined()
  expect(parseXerxesArmSpec('xerxes-head=/tmp/b/xerxes/src/cli.ts#oneshot')).toEqual({ id: 'xerxes-head', cliPath: '/tmp/b/xerxes/src/cli.ts', entry: 'oneshot' })
  expect(() => parseXerxesArmSpec('bad id=/x')).toThrow('arm id')
  expect(() => parseXerxesArmSpec('a=')).toThrow('needs a path')
  expect(xerxesEntryFor("} else if (argument === 'headless') {")).toBe('headless')
  expect(xerxesEntryFor('no such subcommand')).toBe('oneshot')
  const head = await resolveArm('xerxes-head=/b/cli.ts', async () => 'old cli without it')
  const cur = await resolveArm('xerxes-cur=/c/cli.ts', async () => "'headless'")
  expect([head.id, cur.id]).toEqual(['xerxes-head', 'xerxes-cur'])
  await withTemp(async dir => {
    const ctx = ctxIn(dir)
    const headSpec = await head.prepare(ctx)
    expect(headSpec.argv.slice(1)).toEqual(['/b/cli.ts', '--output-format', 'stream-json', '--no-save', '--', 'do it'])
    expect(headSpec.cwd).toBe(join(dir, 'ws'))
    const config = JSON.parse(await readFile(join(dir, 'home', 'daemon', 'config.json'), 'utf8'))
    expect(config.runtime).toMatchObject({ base_url: 'http://127.0.0.1:9/r/r/v1', api_key: PROXY_DUMMY_KEY, permission_mode: 'accept-all' })
    expect((await cur.prepare(ctx)).argv.slice(1, 3)).toEqual(['/c/cli.ts', 'headless'])
  })
})

test('one-shot stream-json parse: tools, final text, cumulative usage and outcome', async () => {
  const { createXerxesAdapter } = await import('../bench/swe/adapters.js')
  const adapter = createXerxesAdapter({ id: 'base', entry: 'oneshot', cliPath: '/b/cli.ts' })
  const stdout = [
    { type: 'text', text: 'Looking.' },
    { type: 'tool_start', call: { function: { name: 'ReadFile' } } },
    { type: 'tool_end', result: { name: 'ReadFile', permitted: true, result: 'body', durationMs: 5, toolCallId: 'a' } },
    { type: 'tool_end', result: { name: 'FileEditTool', permitted: true, result: 'Tool execution failed: nope', durationMs: 1, toolCallId: 'b' } },
    { type: 'text', text: 'Fixed ' }, { type: 'text', text: 'it.' },
    { type: 'result', is_error: false, stop_reason: 'completed', usage: { cumulative: { inputTokens: 30, outputTokens: 4, cacheReadTokens: 2 } } },
  ].map(r => JSON.stringify(r)).join('\n')
  expect(adapter.parse({ exitCode: 0, stdout, stderr: '', timedOut: false, wallMs: 1 })).toEqual({
    toolCalls: [{ name: 'ReadFile', ok: true, durationMs: 5 }, { name: 'FileEditTool', ok: false, durationMs: 1 }],
    outcome: 'completed', usage: { inputTokens: 30, outputTokens: 4, cacheReadTokens: 2, cacheWriteTokens: 0 }, finalText: 'Fixed it.',
  })
  const capped = adapter.parse({ exitCode: 1, stdout: JSON.stringify({ type: 'result', is_error: true }), stderr: '', timedOut: false, wallMs: 1 })
  expect(capped.outcome).toBe('error')
})

test('baseline worktree helper: detached worktree, frozen install, cleanup on failure, hooks off', async () => withTemp(async dir => {
  const { createBaselineWorktree } = await import('../bench/swe/baseline.js')
  const calls: CommandSpec[] = []
  const ok = { exitCode: 0, stdout: '', stderr: '', timedOut: false, wallMs: 1 }
  const runner = (failInstall: boolean): CommandRunner => async spec => {
    calls.push(spec)
    if (failInstall && spec.argv[1] === 'install') return { ...ok, exitCode: 1, stderr: 'lockfile changed' }
    return ok
  }
  const target = join(dir, 'base')
  const baseline = await createBaselineWorktree({ repoRoot: dir, directory: target, runCommand: runner(false), bunExecutable: '/b/bun', homeDir: dir })
  expect(baseline.cliPath).toBe(join(target, 'xerxes', 'src', 'cli.ts'))
  expect(calls[0]!.argv).toEqual(['git', '-c', 'core.hooksPath=/dev/null', '-C', dir, 'worktree', 'add', '--detach', target, 'HEAD'])
  expect(calls[1]).toMatchObject({ argv: ['/b/bun', 'install', '--frozen-lockfile'], cwd: target })
  expect(Object.keys(calls[0]!.env ?? {}).some(k => k.startsWith('GIT_'))).toBeFalse()
  calls.length = 0
  await baseline.cleanup()
  expect(calls.map(c => c.argv.slice(5, 7))).toEqual([['worktree', 'remove'], ['worktree', 'prune']])
  calls.length = 0
  await expect(createBaselineWorktree({ repoRoot: dir, directory: target, runCommand: runner(true), bunExecutable: '/b/bun' })).rejects.toThrow('lockfile changed')
  expect(calls.map(c => c.argv.includes('remove'))).toEqual([false, false, true, false])
  await expect(createBaselineWorktree({ repoRoot: dir, directory: target, ref: '--evil', runCommand: runner(false) })).rejects.toThrow('must not start')
}))

test('report prints per-task pass/fail and tokens for every arm side by side', () => {
  const rec = (taskId: string, arm: string, resolved: boolean, input: number, skipped = false): RunRecord => ({
    runId: `${taskId}.${arm}.s1`, taskId, arm, seed: 1, resolved, skipped, gradeDetail: '', outcome: 'completed', exitCode: 0,
    wallMs: 1000, testWallMs: 0, toolCalls: 2, toolErrors: 0, modelCalls: 3, usage: { ...ZERO_USAGE, inputTokens: input }, costUsd: 0, capRejections: 0, estimatedUsageCalls: 0,
  })
  const report = summarize([rec('t1', 'head', false, 900), rec('t1', 'cur', true, 500), rec('t2', 'head', true, 100), rec('t2', 'cur', false, 0, true)])
  expect(report.tasks).toEqual([
    { taskId: 't1', cells: { head: { runs: 1, resolved: 0, meanTokens: 900, meanModelCalls: 3, timedOut: 0 }, cur: { runs: 1, resolved: 1, meanTokens: 500, meanModelCalls: 3, timedOut: 0 } } },
    { taskId: 't2', cells: { head: { runs: 1, resolved: 1, meanTokens: 100, meanModelCalls: 3, timedOut: 0 } } },
  ])
  const text = renderReport(report)
  expect(text).toContain('| task | head pass | head tokens | head calls | cur pass | cur tokens | cur calls |')
  expect(text).toContain('| t1 | FAIL 0/1 | 900 | 3.0 | PASS 1/1 | 500 | 3.0 |')
  expect(text).toContain('| t2 | PASS 1/1 | 100 | 3.0 | - | - | - |')
})


// ---------------------------------------------------------------- run timeout

test('run timeout kills the whole process group and does not hang on inherited pipes', async () => withTemp(async dir => {
  const { bunCommandRunner } = await import('../bench/swe/types.js')
  const pidFile = join(dir, 'grandchild.pid')
  // The harness spawns a grandchild that inherits stdout and outlives it, then the harness itself sleeps.
  const script = `sleep 60 & echo $! > '${pidFile}'; echo started; sleep 60`
  const started = performance.now()
  const result = await bunCommandRunner({ argv: ['/bin/sh', '-c', script], cwd: dir, env: { PATH: '/usr/bin:/bin' }, timeoutMs: 500 })
  const elapsed = performance.now() - started
  expect(result.timedOut).toBeTrue()
  expect(result.exitCode).toBe(124)
  expect(result.stdout).toContain('started')
  expect(elapsed).toBeLessThan(4_000)
  const grandchild = Number((await readFile(pidFile, 'utf8')).trim())
  await Bun.sleep(100)
  let alive = true
  try { process.kill(grandchild, 0) } catch { alive = false }
  expect(alive).toBeFalse()
  // A normal exit still returns output and the real exit code.
  const ok = await bunCommandRunner({ argv: ['/bin/sh', '-c', 'echo hi; exit 3'], cwd: dir, env: { PATH: '/usr/bin:/bin' }, timeoutMs: 5_000 })
  expect(ok).toMatchObject({ exitCode: 3, stdout: 'hi\n', timedOut: false })
  // A finished harness that left an orphan holding its pipes returns after the grace period, and the orphan is killed.
  const t0 = performance.now()
  const orphan = await bunCommandRunner({ argv: ['/bin/sh', '-c', `sleep 60 & echo $! > '${pidFile}'; echo done`], cwd: dir, env: { PATH: '/usr/bin:/bin' }, timeoutMs: 30_000 })
  expect(orphan).toMatchObject({ exitCode: 0, timedOut: false, stdout: 'done\n' })
  expect(performance.now() - t0).toBeLessThan(5_000)
  const orphanPid = Number((await readFile(pidFile, 'utf8')).trim())
  await Bun.sleep(100)
  let orphanAlive = true
  try { process.kill(orphanPid, 0) } catch { orphanAlive = false }
  expect(orphanAlive).toBeFalse()
}), 20_000)

test('timed-out runs are counted and marked TIMEOUT in the report, not a plain FAIL', () => {
  const rec = (outcome: string): RunRecord => ({
    runId: 't.a.s1', taskId: 't', arm: 'a', seed: 1, resolved: false, skipped: false, gradeDetail: '', outcome, exitCode: 124,
    wallMs: 900_000, testWallMs: 0, toolCalls: 0, toolErrors: 0, modelCalls: 5, usage: ZERO_USAGE, costUsd: 0, capRejections: 0, estimatedUsageCalls: 0,
  })
  const report = summarize([rec('timeout')])
  expect(report.arms[0]!.timedOutRuns).toBe(1)
  const text = renderReport(report)
  expect(text).toContain('| capped | timed out | errors | skipped |')
  expect(text).toContain('| t | TIMEOUT 0/1 |')
})


// ---------------------------------------------------------------- run artifacts

test('runner writes harness artifacts; the proxy call log is opt-in and redacted', async () => withTemp(async dir => {
  const { capText } = await import('../bench/swe/types.js')
  const REAL = 'sk-REAL-UPSTREAM-SECRET-123'
  const task = sampleTask()
  const run = async (logCalls: boolean | undefined, workRoot: string): Promise<RunRecord> => {
    const core = createMeteringCore({
      upstream: 'https://upstream.invalid', upstreamApiKey: REAL, prices: priceLookup({}), maxUsd: Number.POSITIVE_INFINITY,
      defaultRunCaps: { maxCalls: 40 },
      // The upstream echoes whichever credential it received, so the real key reaches the response body.
      fetch: async (_url, init) => {
        const h = new Headers(init.headers)
        return Response.json({ echoedAuth: h.get('x-api-key') ?? h.get('authorization'), usage: { prompt_tokens: 2, completion_tokens: 1 } })
      },
    })
    const arm: HarnessAdapter = {
      id: 'fake', confirmed: true, notes: [],
      prepare: async ctx => ({ argv: ['fake-harness', ctx.proxyBaseUrl], cwd: ctx.workspaceDir, timeoutMs: 1000 }),
      parse: () => ({ toolCalls: [] }),
    }
    const runner: CommandRunner = async spec => {
      const ok = { exitCode: 0, stdout: '', stderr: '', timedOut: false, wallMs: 1 }
      if (spec.argv[0] === 'fake-harness') {
        const res = await core.handle(new Request(`http://127.0.0.1${new URL(spec.argv[1]!).pathname}/v1/chat/completions`, {
          method: 'POST', headers: { authorization: `Bearer ${PROXY_DUMMY_KEY}`, 'x-api-key': 'leak-me' }, body: '{"model":"m","messages":[]}',
        }))
        await res.text()
        return { ...ok, stdout: '{"type":"result","outcome":"completed"}\n', stderr: 'log line\n' }
      }
      return ok
    }
    const records = await runSweep({
      tasks: [task], arms: [arm], seeds: 1, workRoot, proxy: { core, baseUrlFor: id => `http://127.0.0.1/r/${id}` },
      runCommand: runner, provider: 'openai', model: 'm', maxCallsPerRun: 40, harnessTimeoutMs: 1000,
      ...(logCalls === undefined ? {} : { logCalls }),
    })
    return records[0]!
  }
  // Default: artifacts written, no call log.
  const off = await run(undefined, join(dir, 'off'))
  expect(off.artifacts).toEqual({ harnessStdout: join(dir, 'off', off.runId, 'harness.jsonl'), harnessStderr: join(dir, 'off', off.runId, 'harness.stderr') })
  expect(await readFile(off.artifacts!.harnessStdout, 'utf8')).toBe('{"type":"result","outcome":"completed"}\n')
  expect(await readFile(off.artifacts!.harnessStderr, 'utf8')).toBe('log line\n')
  expect(await Bun.file(join(dir, 'off', off.runId, 'calls', '001.json')).exists()).toBeFalse()
  // Opt-in: one redacted call log; the real key appears nowhere in it.
  const on = await run(true, join(dir, 'on'))
  expect(on.artifacts?.callsDir).toBe(join(dir, 'on', on.runId, 'calls'))
  const logText = await readFile(join(on.artifacts!.callsDir!, '001.json'), 'utf8')
  expect(logText).not.toContain(REAL)
  expect(logText).not.toContain('leak-me')
  expect(logText).not.toContain(PROXY_DUMMY_KEY)
  const log = JSON.parse(logText)
  expect(log).toMatchObject({ seq: 1, method: 'POST', path: '/v1/chat/completions', api: 'openai-chat', model: 'm', status: 200 })
  expect(log.requestHeaders.authorization).toBe('[redacted]')
  expect(log.requestHeaders['x-api-key']).toBe('[redacted]')
  // The echoed real key was scrubbed from the logged response body.
  expect(log.responseBody).toContain('"echoedAuth":"[redacted]"')
  // Size cap with an explicit truncation line.
  const capped = capText('x'.repeat(100), 10)
  expect(capped.startsWith('x'.repeat(10))).toBeTrue()
  expect(capped).toContain('[bench: truncated 90 of 100 bytes]')
  expect(capText('short', 10)).toBe('short')
}))

