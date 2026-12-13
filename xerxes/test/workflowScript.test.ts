// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { runWorkflowScript, structuredValue, workflowAgentRequest, type WorkflowAgentOutcome, type WorkflowAgentPort, type WorkflowAgentRequest } from '../src/tools/claudeTools/workflowScript.js'
import { withEnv } from './support/tempWorkspace.js'

interface FakePort extends WorkflowAgentPort { readonly requests: WorkflowAgentRequest[]; readonly corrections: string[]; closed: number; peak: number }
function fakePort(answer: (req: WorkflowAgentRequest, i: number) => Partial<WorkflowAgentOutcome> | Promise<Partial<WorkflowAgentOutcome>>, delayMs = 2): FakePort {
  let running = 0
  const port: FakePort = {
    requests: [], corrections: [], closed: 0, peak: 0, closeAll() { port.closed++ },
    async run(req, signal) {
      const i = port.requests.push(req) - 1; port.peak = Math.max(port.peak, ++running)
      try {
        await new Promise<void>((res, rej) => { const t = setTimeout(res, delayMs); signal.addEventListener('abort', () => { clearTimeout(t); rej(signal.reason) }, { once: true }) })
        return { id: `agent-${i}`, status: 'completed', output: '', tokens: 10, ...(await answer(req, i)) }
      } finally { running-- }
    },
    async correct(id, msg) { port.corrections.push(msg); return { id, status: 'completed', output: '{"verdict":"real","score":3}', tokens: 5 } },
  }
  return port
}

test('a script fans out by phase and gets every agent result back', async () => {
  const port = fakePort(r => ({ output: `read ${r.label}` }))
  const res = await runWorkflowScript({ name: 'Review', concurrency: 4, maxAgents: 100, port, args: { slices: ['a', 'b', 'c'] }, script: `phase('Read')\nconst reads = await parallel(args.slices.map(s => () => agent('read ' + s, { label: s, model: 'fast-model' })))\nphase('Sum')\nconst total = await agent('summarize ' + reads.join(', '), { label: 'sum' })\nlog('done with', reads.length)\nreturn { reads, total }` })
  expect(res).toMatchObject({ status: 'completed', result: { reads: ['read a', 'read b', 'read c'], total: 'read sum' }, phases: ['Read', 'Sum'], agents: { started: 4, completed: 4, failed: 0, cancelled: 0 }, tokens: 40 })
  expect(port.requests.map(r => r.phase)).toEqual(['Read', 'Read', 'Read', 'Sum']); expect(port.requests[0]?.model).toBe('fast-model'); expect(res.logs).toContain('done with 3')
})

test('hundreds of agents run through the concurrency gate without a total cap', async () => {
  const port = fakePort((_r, i) => ({ output: String(i) }), 1)
  const res = await runWorkflowScript({ name: 'Sweep', concurrency: 8, maxAgents: 10_000, port, script: `const out = await parallel(Array.from({ length: 300 }, (_, i) => () => agent('item ' + i))); return out.length` })
  expect(res).toMatchObject({ status: 'completed', result: 300, agents: { completed: 300 } }); expect(port.peak).toBeLessThanOrEqual(8)
}, 30_000)

test('a structured reply is parsed, and a malformed one gets one correction round', async () => {
  const schema = { type: 'object', properties: { verdict: { type: 'string' }, score: { type: 'integer' } }, required: ['verdict', 'score'] }
  const port = fakePort((_r, i) => ({ output: i === 0 ? 'Here you go:\n```json\n{"verdict":"real","score":2}\n```' : 'not json at all' }))
  const res = await runWorkflowScript({ name: 'Verify', concurrency: 2, maxAgents: 10, port, args: { schema }, script: `return await parallel([() => agent('first', { schema: args.schema }), () => agent('second', { schema: args.schema })])` })
  expect(res.result).toEqual([{ verdict: 'real', score: 2 }, { verdict: 'real', score: 3 }]); expect(port.corrections).toHaveLength(1); expect(port.corrections[0]).toContain('JSON Schema')
})

test('a failed agent rejects agent(), becomes null in parallel, and is reported', async () => {
  const port = fakePort((_r, i) => (i === 1 ? { status: 'failed', error: 'provider exploded' } : { output: 'ok' }))
  const res = await runWorkflowScript({ name: 'Mixed', concurrency: 4, maxAgents: 10, port, script: `const all = await parallel([() => agent('a'), () => agent('b', { label: 'bee' }), () => agent('c')])\nlet caught = ''\ntry { await agent('d', { label: 'dee' }) } catch (e) { caught = e.message }\nreturn { all, caught }` })
  expect(res).toMatchObject({ status: 'completed', result: { all: ['ok', null, 'ok'], caught: '' }, agents: { failed: 1 }, failures: [{ label: 'bee', error: 'provider exploded' }] })
})

test('a script error comes back as a failed run with the message', async () => {
  const res = await runWorkflowScript({ name: 'Broken', concurrency: 1, maxAgents: 1, port: fakePort(() => ({})), script: `const x = undefinedThing.value; return x` })
  expect(res.status).toBe('failed'); expect(res.error).toContain('undefinedThing')
})

test('stopping the turn cancels the run and every agent it started', async () => {
  const controller = new AbortController(), port = fakePort(() => ({ output: 'late' }), 10_000), started = Date.now()
  setTimeout(() => controller.abort(new Error('Turn cancelled')), 60)
  const res = await runWorkflowScript({ name: 'Long', concurrency: 4, maxAgents: 100, port, signal: controller.signal, script: `return await parallel(Array.from({ length: 10 }, (_, i) => () => agent('slow ' + i)))` })
  expect(Date.now() - started).toBeLessThan(5_000); expect(res).toMatchObject({ status: 'cancelled', error: 'Turn cancelled' }); expect(port.closed).toBe(1)
}, 15_000)

test('the runaway guard and the token budget stop further agents', async () => {
  const guarded = await runWorkflowScript({ name: 'Guarded', concurrency: 2, maxAgents: 2, port: fakePort(() => ({ output: 'x' })), script: `return await parallel([1, 2, 3].map(i => () => agent('n' + i)))` })
  expect(guarded.result).toEqual(['x', 'x', null]); expect(guarded.logs.some(l => l.includes('agent limit (2)'))).toBe(true)
  const budgeted = await runWorkflowScript({ name: 'Budgeted', concurrency: 1, maxAgents: 100, tokenBudget: 15, port: fakePort(() => ({ output: 'y' })), script: `const a = await agent('one'); const b = await agent('two'); let third = 'ran'; try { await agent('three') } catch (e) { third = e.message } return { a, b, third, total: budget.total, left: budget.remaining() }` })
  expect(budgeted.result).toMatchObject({ a: 'y', b: 'y', total: 15, left: 0 }); expect(String((budgeted.result as Record<string, unknown>).third)).toContain('token budget')
})

test('the script process holds no provider keys and console output lands in the logs', () =>
  withEnv({ XERXES_TEST_SECRET_KEY: 'sk-should-not-leak' }, async () => {
    const res = await runWorkflowScript({ name: 'Env', concurrency: 1, maxAgents: 1, port: fakePort(() => ({})), script: `console.log('hello', { n: 1 }); return process.env.XERXES_TEST_SECRET_KEY ?? 'absent'` })
    expect(res.result).toBe('absent'); expect(res.logs).toContain('hello {"n":1}')
  }))

test('agent options from the script are validated before anything spawns', () => {
  expect(() => workflowAgentRequest({ prompt: '' })).toThrow('non-empty prompt')
  expect(() => workflowAgentRequest({ prompt: 'x', isolation: 'container' })).toThrow('isolation')
  expect(() => workflowAgentRequest({ prompt: 'x', schema: [1] })).toThrow('schema')
  expect(workflowAgentRequest({ prompt: ' go ', title: 'T', provider_profile: 'openrouter', subagent_type: 'researcher' })).toEqual({ prompt: 'go', label: 'T', profile: 'openrouter', type: 'researcher' })
  expect(structuredValue('[1,2]', { type: 'array' })).toEqual({ ok: true, value: [1, 2] })
  expect(structuredValue('nope', { type: 'object' })).toEqual({ ok: false, error: 'the reply held no JSON value' })
})

test('a script handed over as a function is called rather than rejected', async () => {
  for (const script of [`async function () {\n  phase('One')\n  return await agent('x')\n}`, `async () => { return await agent('y') }`]) {
    const res = await runWorkflowScript({ name: 'Wrapped', concurrency: 1, maxAgents: 5, port: fakePort(r => ({ output: `ran ${r.prompt}` })), script })
    expect(res.status).toBe('completed'); expect(String(res.result)).toStartWith('ran ')
  }
})

test('a script that opens with a helper function runs as written, and a self-invoked one is not called twice', async () => {
  const summarizeScript = `function summarize(xs) {\n  return xs.join('|')\n}\nconst results = await parallel([() => agent('a'), () => agent('b')])\nreturn summarize(results)`
  const invokedScript = `(async () => { return await agent('c') })()`
  const runS = (name: string, concurrency: number, script: string) => runWorkflowScript({ name, concurrency, maxAgents: 5, port: fakePort(r => ({ output: `ran ${r.prompt}` })), script })
  for (const script of [summarizeScript, `function label(x) { return 'p-' + x }\nconst out = []\nfor (const x of ['a', 'b']) {\n  out.push(await agent(label(x)))\n}`, invokedScript]) {
    const res = await runS('Helpers', 2, script); expect({ status: res.status, error: res.error }).toEqual({ status: 'completed', error: undefined })
  }
  expect((await runS('Helpers', 2, summarizeScript)).result).toBe('ran a|ran b'); expect((await runS('Invoked', 1, invokedScript)).result).toBe('ran c')
})

test('a run totals its published-price cost and counts agents without a price', async () => {
  const port = fakePort((_r, i) => (i === 2 ? { output: 'x' } : { output: 'x', costUsd: 0.125 }))
  expect((await runWorkflowScript({ name: 'Priced', concurrency: 3, maxAgents: 10, port, script: `return await parallel([1, 2, 3].map(i => () => agent('n' + i)))` })).cost).toEqual({ usd: 0.25, unpriced: 1 })
})
