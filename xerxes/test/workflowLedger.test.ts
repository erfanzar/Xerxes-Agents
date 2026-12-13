// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { SpawnedAgentManager } from '../src/operators/subagents.js'
import { ClaudeAgentTools } from '../src/tools/claudeTools/agentOps.js'
import { runWorkflowScript, type WorkflowAgentPort } from '../src/tools/claudeTools/workflowScript.js'

const port = (): WorkflowAgentPort => ({
  async run(r) { return { id: r.prompt, status: r.prompt === 'fail' ? 'failed' : 'completed', output: r.prompt, tokens: 1 } },
  async correct() { throw new Error('Unexpected correction') },
  closeAll() {},
})
const DUP_SCRIPT = `return await parallel([() => agent('first', { label: 'same' }), () => agent('second', { label: 'same' })])`
const runW = (opts: Partial<Parameters<typeof runWorkflowScript>[0]> & { name: string; script: string }) => runWorkflowScript({ concurrency: 2, maxAgents: 10, port: port(), ...opts })

test('duplicate labels fail the ledger even when the expected count matches, without losing results', async () => {
  expect(await runW({ name: 'Duplicates', expectAgents: 2, script: DUP_SCRIPT })).toMatchObject({
    status: 'completed', result: ['first', 'second'],
    ledger: { expected: 2, started: 2, completed: 2, failed: 0, resumed: 0, duplicateLabels: ['same'], ok: false, problems: ['Duplicate agent labels: "same". Give every agent() call a unique label.'] },
  })
})

test('repeated titles are display text, not identities, so they never count as duplicates', async () => {
  expect(await runW({ name: 'Titles', concurrency: 3, expectAgents: 3, script: `return await parallel(['a', 'b', 'c'].map(p => () => agent(p, { title: 'Review slice' })))` }))
    .toMatchObject({ result: ['a', 'b', 'c'], ledger: { expected: 3, started: 3, completed: 3, failed: 0, duplicateLabels: [], ok: true, problems: [] } })
})

test('duplicate-label problems precede exact-count problems', async () => {
  const res = await runW({ name: 'Mismatch', expectAgents: 3, script: DUP_SCRIPT })
  expect(res.result).toEqual(['first', 'second']); expect(res.ledger.problems[0]).toStartWith('Duplicate agent labels:')
  expect([res.ledger.problems[1], res.ledger.ok]).toEqual(['Expected 3 agents, but started 2.', false])
})

test('unlabelled calls get distinct identities, and failures returned as null remain observable', async () => {
  expect(await runW({ name: 'Mixed', concurrency: 3, expectAgents: 3, script: `return await parallel([() => agent('first'), () => agent('fail'), () => agent('third')])` }))
    .toMatchObject({ result: ['first', null, 'third'], ledger: { started: 3, completed: 2, failed: 1, resumed: 0, duplicateLabels: [], ok: false } })
})

test('refused agent() calls are tracked even when the runaway guard prevents a start', async () => {
  const res = await runW({ name: 'Refused', maxAgents: 1, expectAgents: 2, script: DUP_SCRIPT })
  expect(res).toMatchObject({ result: ['first', null], ledger: { started: 1, completed: 1, failed: 1, duplicateLabels: ['same'], ok: false } })
  expect(res.ledger.problems[1]).toBe('Expected 2 agents, but started 1.')
})

test('long distinct labels and large result content are preserved, with a size warning rather than truncation', async () => {
  const res = await runW({ name: 'Preserve', expectAgents: 2, args: { prefix: 'x'.repeat(130), content: 'z'.repeat(200_100) }, script: `const outputs = await parallel([() => agent('first', { label: args.prefix + 'a' }), () => agent('second', { label: args.prefix + 'b' })]); return { outputs, content: args.content }` })
  expect(res.ledger.ok).toBe(true); expect(res.result).toEqual({ outputs: ['first', 'second'], content: 'z'.repeat(200_100) })
  expect(res.logs.some(l => l.includes('200000') && l.includes('preserved'))).toBe(true)
})

test('the tool returns the ledger and cached-on-resume results are counted separately without charging them again', async () => {
  let runs = 0; const tools = new ClaudeAgentTools({ manager: new SpawnedAgentManager({ runner: async r => { runs++; return { content: r.input } } }) }), ctx = { metadata: {}, sessionId: 'ledger-test' }
  const first = await tools.execute('Workflow', { expect_agents: 1, script: `return await agent('one', { label: 'one' })` }, ctx) as Record<string, unknown>
  const second = await tools.execute('Workflow', { resume: String(first.workflow_id) }, ctx) as Record<string, unknown>
  expect(runs).toBe(1); expect(second).toMatchObject({ result: 'one', tokens: 0, ledger: { expected: 1, started: 1, completed: 1, failed: 0, resumed: 1, ok: true } })
})

test('duplicates are reported without an expected count, and a count-only mismatch preserves the result', async () => {
  const dup = await runW({ name: 'No expectation', maxAgents: 2, script: DUP_SCRIPT })
  expect(dup.ledger).toMatchObject({ duplicateLabels: ['same'], ok: false }); expect(dup.ledger.expected).toBeUndefined()
  expect(await runW({ name: 'Count', concurrency: 1, maxAgents: 2, expectAgents: 2, script: `return await agent('only')` })).toMatchObject({ result: 'only', ledger: { problems: ['Expected 2 agents, but started 1.'] } })
})

test('cached outcomes do not consume the new run token or cost budget', async () => {
  const cachedPort: WorkflowAgentPort = { ...port(), async run(r) { return { id: 'cached', status: 'completed', output: r.prompt, tokens: 1000, costUsd: 2, cached: true } } }
  expect(await runW({ name: 'Cached', concurrency: 1, maxAgents: 2, expectAgents: 2, tokenBudget: 1, port: cachedPort, script: `const first = await agent('first'); return [first, await agent('second')]` }))
    .toMatchObject({ result: ['first', 'second'], tokens: 0, cost: { usd: 0, unpriced: 0 }, ledger: { resumed: 2, completed: 2, ok: true } })
})

test('invalid prompts remain ledger failures without ever starting an agent', async () => {
  expect(await runW({ name: 'Invalid', concurrency: 1, maxAgents: 1, expectAgents: 1, script: `return await parallel([() => agent('', { label: 'empty' })])` }))
    .toMatchObject({ result: [null], ledger: { started: 0, failed: 1, ok: false } })
})

test('cancellation exposes unfinished calls instead of a successful ledger', async () => {
  const ctrl = new AbortController()
  const waitingPort: WorkflowAgentPort = { ...port(), async run(_r, sig) { setTimeout(() => ctrl.abort(new Error('Stop test run')), 1); return new Promise((_res, rej) => sig.addEventListener('abort', () => rej(sig.reason), { once: true })) } }
  expect(await runW({ name: 'Cancelled', concurrency: 1, maxAgents: 1, expectAgents: 1, signal: ctrl.signal, port: waitingPort, script: `return await agent('slow')` }))
    .toMatchObject({ status: 'cancelled', ledger: { started: 1, completed: 0, failed: 1, ok: false } })
})

test('expect_agents is validated before a workflow starts', async () => {
  const tools = new ClaudeAgentTools({ manager: new SpawnedAgentManager({ runner: async () => ({ content: 'unused' }) }) })
  await expect(tools.execute('Workflow', { expect_agents: 0, script: `return 'unused'` }, { metadata: {} })).rejects.toThrow('positive integer')
  await expect(runW({ name: 'Bad count', concurrency: 1, maxAgents: 1, expectAgents: 1.5, script: `return null` })).rejects.toThrow('positive integer')
})
