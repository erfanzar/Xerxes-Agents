// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { ValidationError } from '../src/core/errors.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import type { LlmClient, LlmDelta } from '../src/llms/client.js'
import { AdvisorBudget, parseAdvisorConfig, type AdvisorConfig } from '../src/runtime/advisorBudget.js'
import type { OutboundGate, OutboundRequestSummary } from '../src/security/boundaryTypes.js'
import {
  ADVISOR_SYSTEM_PROMPT,
  buildCheckFailureAdvisorRequest,
  createAdvisorClientFromLlm,
  registerAdvisorTool,
  type AdvisorClient,
  type AdvisorConsultRecord,
} from '../src/tools/advisorTool.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { toolCall } from './support/mockProvider.js'

type ClientInput = Parameters<AdvisorClient['complete']>[0]
type ClientOutput = Awaited<ReturnType<AdvisorClient['complete']>>

const cfg = (ov: Partial<AdvisorConfig> = {}): AdvisorConfig => ({ profile: 'big', maxCalls: 5, maxUsd: 1, autoOnCheckFail: false, timeoutMs: 5000, maxInputChars: 40_000, ...ov })
const call = (inputs: JsonObject) => toolCall('AskAdvisor', inputs)
const context = { metadata: {}, sessionId: 's1' }

function fakeClient(respond: (i: ClientInput) => Promise<ClientOutput> | ClientOutput = () => ({ text: 'Check the lockfile.', inputTokens: 120, outputTokens: 40, costUsd: 0.0123, model: 'big-model' })) {
  const inputs: ClientInput[] = []
  return { inputs, complete: (input: ClientInput) => { inputs.push(input); return Promise.resolve(respond(input)) } }
}

function setup(opts: { readonly config?: AdvisorConfig; readonly client?: ReturnType<typeof fakeClient>; readonly gate?: OutboundGate; readonly consults?: AdvisorConsultRecord[] } = {}) {
  const config = opts.config ?? cfg(); const registry = new ToolRegistry(); const budget = new AdvisorBudget(config); const client = opts.client ?? fakeClient()
  const registered = registerAdvisorTool(registry, {
    config, client, trust: 'cloud', budgetFor: () => budget,
    ...(opts.gate === undefined ? {} : { gate: opts.gate }),
    ...(opts.consults === undefined ? {} : { onConsult: r => opts.consults?.push(r) }),
  })
  return { registry, budget, registered, client }
}

test('the tool is not registered without an advisor profile', () => {
  const { profile: _p, ...withoutProfile } = cfg()
  const { registry, registered } = setup({ config: withoutProfile })
  expect(registered).toBe(false); expect(registry.definitions()).toHaveLength(0)
})

test('the tool registers with a short description when a profile is set', () => {
  const { registry, registered } = setup()
  expect(registered).toBe(true)
  const [def] = registry.definitions()
  expect(def?.function.name).toBe('AskAdvisor'); expect(def?.function.description.length).toBeLessThanOrEqual(300)
})

test('happy path returns the answer and a footer with tokens, cost and calls left', async () => {
  const consults: AdvisorConsultRecord[] = []; const { registry, client, budget } = setup({ consults })
  const res = await registry.execute(call({ question: 'Why does the install hang?', context: 'bun install output', kind: 'review' }), context)
  expect(res.startsWith('Check the lockfile.')).toBe(true)
  expect(res.trimEnd().split('\n').at(-1)).toBe('[advisor big-model: 120/40 tokens, $0.0123, 4 calls left]')
  expect(client.inputs).toHaveLength(1); expect(client.inputs[0]?.system).toBe(ADVISOR_SYSTEM_PROMPT)
  for (const s of ['Request type: review', 'Why does the install hang?', 'bun install output']) expect(client.inputs[0]?.user).toContain(s)
  expect(budget.snapshot().calls).toBe(1); expect(consults).toHaveLength(1)
  expect(consults[0]).toMatchObject({ sessionId: 's1', model: 'big-model', inputTokens: 120, outputTokens: 40, costUsd: 0.0123 })
})

test('a gate denial returns a tool result and never calls the client', async () => {
  const seen: OutboundRequestSummary[] = []
  const { registry, client, budget } = setup({ gate: { check: req => { seen.push(req); return Promise.resolve({ allow: false, reason: 'private mode blocks cloud models' }) } } })
  expect(await registry.execute(call({ question: 'help' }), { ...context, agentId: 'default' })).toBe('Advisor not consulted: private mode blocks cloud models. Continue locally.')
  expect(client.inputs).toHaveLength(0); expect(budget.snapshot().calls).toBe(0); expect(seen).toHaveLength(1)
  expect(seen[0]).toMatchObject({ purpose: 'advisor', trust: 'cloud', sessionId: 's1', provider: 'big' })
})

test('the gate sees exactly the text the client receives, with its UTF-8 size', async () => {
  const seen: OutboundRequestSummary[] = []
  const { registry, client } = setup({ gate: { check: req => { seen.push(req); return Promise.resolve({ allow: true, decision: 'sent' }) } } })
  await registry.execute(call({ question: 'naïve café ☕', context: 'ctx' }), context)
  const sent = client.inputs[0]; expect(sent).toBeDefined()
  expect(seen[0]?.text).toBe(`${sent?.system}\n\n${sent?.user}`)
  expect(seen[0]?.bytes).toBe(Buffer.byteLength(seen[0]?.text ?? '', 'utf8'))
  expect(seen[0]?.bytes).toBeGreaterThan(seen[0]?.text.length ?? 0)
})

test('a throwing gate fails closed without calling the client', async () => {
  const { registry, client } = setup({ gate: { check: () => Promise.reject(new Error('disclosure log unwritable')) } })
  const res = await registry.execute(call({ question: 'help' }), context)
  expect(res).toContain('Advisor not consulted'); expect(res).toContain('Continue locally.'); expect(client.inputs).toHaveLength(0)
})

test('the call limit stops further consultation', async () => {
  const { registry, client } = setup({ config: cfg({ maxCalls: 2 }) })
  await registry.execute(call({ question: 'one' }), context)
  expect(await registry.execute(call({ question: 'two' }), context)).toContain('0 calls left')
  expect(await registry.execute(call({ question: 'three' }), context)).toMatch(/^Advisor not consulted: advisor call limit reached .*Continue locally\.$/)
  expect(client.inputs).toHaveLength(2)
})

test('the USD limit stops further consultation', async () => {
  const expensive = fakeClient(() => ({ text: 'answer', inputTokens: 1000, outputTokens: 500, costUsd: 0.06, model: 'big-model' }))
  const { registry, budget } = setup({ config: cfg({ maxUsd: 0.05 }), client: expensive })
  expect(await registry.execute(call({ question: 'one' }), context)).toContain('0 calls left')
  expect(await registry.execute(call({ question: 'two' }), context)).toMatch(/^Advisor not consulted: advisor spend limit reached .*Continue locally\.$/)
  expect(expensive.inputs).toHaveLength(1); expect(budget.snapshot().spentUsd).toBeCloseTo(0.06)
})

test('a timeout returns an error result and aborts the client', async () => {
  let clientSignal: AbortSignal | undefined
  const hanging = fakeClient(i => new Promise<ClientOutput>((_, rej) => { clientSignal = i.signal; i.signal.addEventListener('abort', () => rej(i.signal.reason), { once: true }) }))
  const { registry, budget } = setup({ config: cfg({ timeoutMs: 15 }), client: hanging })
  expect(await registry.execute(call({ question: 'slow' }), context)).toMatch(/^Advisor failed: .*did not answer within .*continue locally\.$/)
  expect(clientSignal?.aborted).toBe(true); expect(budget.snapshot()).toMatchObject({ calls: 1, failedCalls: 1 })
})

test('a client that ignores its signal still times out', async () => {
  const { registry } = setup({ config: cfg({ timeoutMs: 15 }), client: fakeClient(() => new Promise<ClientOutput>(() => undefined)) })
  expect(await registry.execute(call({ question: 'slow' }), context)).toContain('Advisor failed')
})

test('a provider error is an error result, not an exception', async () => {
  const { registry, budget } = setup({ client: fakeClient(() => { throw new Error('503 overloaded') }) })
  expect(await registry.execute(call({ question: 'help' }), context)).toBe('Advisor failed: 503 overloaded. No answer was received; continue locally.')
  expect(budget.snapshot().failedCalls).toBe(1)
})

test('turn cancellation propagates and is not charged', async () => {
  let clientSignal: AbortSignal | undefined
  const hanging = fakeClient(i => new Promise<ClientOutput>((_, rej) => { clientSignal = i.signal; i.signal.addEventListener('abort', () => rej(i.signal.reason), { once: true }) }))
  const { registry, budget } = setup({ client: hanging })
  const handler = registry.get('AskAdvisor'); expect(handler).toBeDefined()
  const ac = new AbortController(); const pending = handler?.({ question: 'help' }, context, ac.signal)
  setTimeout(() => ac.abort(new Error('user cancelled')), 5)
  await expect(pending).rejects.toThrow('user cancelled')
  expect(clientSignal?.aborted).toBe(true); expect(budget.snapshot().calls).toBe(0)
})

test('an already-cancelled turn never reaches the gate or the client', async () => {
  const { registry, client } = setup(); const ac = new AbortController(); ac.abort(new Error('stop'))
  await expect(registry.get('AskAdvisor')?.({ question: 'help' }, context, ac.signal)).rejects.toThrow('stop')
  expect(client.inputs).toHaveLength(0)
})

test('input is clipped so system plus user text stays within maxInputChars', async () => {
  const seen: OutboundRequestSummary[] = []
  const { registry, client } = setup({ config: cfg({ maxInputChars: 2000 }), gate: { check: req => { seen.push(req); return Promise.resolve({ allow: true, decision: 'sent' }) } } })
  const res = await registry.execute(call({ question: 'q'.repeat(3000), context: 'c'.repeat(30_000) }), context)
  const sent = client.inputs[0]
  expect((sent?.system.length ?? 0) + (sent?.user.length ?? 0)).toBeLessThanOrEqual(2000)
  expect(seen[0]?.text.length).toBeLessThanOrEqual(2002)
  expect(res).toContain('[input clipped to 2000 characters before sending]')
  expect(res.trimEnd().split('\n').at(-1)).toMatch(/^\[advisor /)
})

test('short input is sent unclipped', async () => {
  const { registry, client } = setup()
  expect(await registry.execute(call({ question: 'short', context: 'also short' }), context)).not.toContain('clipped')
  expect(client.inputs[0]?.user).toContain('also short')
})

test('an unknown price is reported as unknown and counts against calls only', async () => {
  const { registry, budget } = setup({ client: fakeClient(() => ({ text: 'answer', inputTokens: 10, outputTokens: 5, model: 'mystery' })) })
  expect((await registry.execute(call({ question: 'help' }), context)).trimEnd().split('\n').at(-1)).toBe('[advisor mystery: 10/5 tokens, $unknown, 4 calls left]')
  expect(budget.snapshot()).toMatchObject({ calls: 1, spentUsd: 0, unknownCostCalls: 1, costComplete: false })
  expect(budget.canCall()).toEqual({ ok: true })
})

test('invalid input is rejected', async () => {
  const { registry, client } = setup()
  for (const args of [{ question: '   ' }, { question: 'x'.repeat(8001) }, { question: 'ok', kind: 'chat' }]) {
    await expect(registry.get('AskAdvisor')?.(args, context)).rejects.toThrow(ValidationError)
  }
  expect(client.inputs).toHaveLength(0)
})

test('parseAdvisorConfig applies defaults, lets env win, and rejects bad values', () => {
  expect(parseAdvisorConfig({}, {})).toEqual({ maxCalls: 5, maxUsd: 1, autoOnCheckFail: false, timeoutMs: 120_000, maxInputChars: 40_000 })
  expect(parseAdvisorConfig({ advisor: { profile: 'file-profile', model: 'm', max_calls: 3, max_usd: 0.5, auto_on_check_fail: true } }, {})).toMatchObject({ profile: 'file-profile', model: 'm', maxCalls: 3, maxUsd: 0.5, autoOnCheckFail: true })
  expect(parseAdvisorConfig({ advisor: { profile: 'file-profile' } }, { XERXES_ADVISOR_PROFILE: 'env-profile' }).profile).toBe('env-profile')
  for (const [raw, field] of [
    [{ advisor: { max_calls: 0 } }, 'advisor.max_calls'], [{ advisor: { max_calls: 1.5 } }, 'advisor.max_calls'],
    [{ advisor: { max_usd: -1 } }, 'advisor.max_usd'], [{ advisor: { max_usd: '1' } }, 'advisor.max_usd'],
    [{ advisor: { auto_on_check_fail: 'yes' } }, 'advisor.auto_on_check_fail'], [{ advisor: 'big' }, 'advisor'], [{ advisor: { profile: 7 } }, 'advisor.profile'],
  ] as Array<[Record<string, unknown>, string]>) expect(() => parseAdvisorConfig(raw, {})).toThrow(field)
})

test('AdvisorBudget tracks both limits and failed calls', () => {
  const budget = new AdvisorBudget({ maxCalls: 3, maxUsd: 0.1 })
  expect(budget.canCall()).toEqual({ ok: true })
  budget.record({ inputTokens: 0, outputTokens: 0, failed: true })
  budget.record({ inputTokens: 100, outputTokens: 50, costUsd: 0.1 })
  expect(budget.snapshot()).toMatchObject({ calls: 2, failedCalls: 1, callsLeft: 0, spentUsd: 0.1 })
  expect(budget.canCall().ok).toBe(false)
  expect(() => budget.record({ inputTokens: -1, outputTokens: 0 })).toThrow(ValidationError)
})

test('buildCheckFailureAdvisorRequest carries the task and findings within the tool limits', () => {
  const req = buildCheckFailureAdvisorRequest('claimed file missing: report.xlsx', 'Build the Q3 report')
  expect(req.question.length).toBeLessThanOrEqual(8000)
  expect(req.context).toContain('Build the Q3 report'); expect(req.context).toContain('claimed file missing: report.xlsx')
  expect(buildCheckFailureAdvisorRequest('f'.repeat(100_000), 't').context.length).toBeLessThanOrEqual(32_000)
})

const streamOnly = (deltas: readonly LlmDelta[]): LlmClient => ({ async *stream() { for (const d of deltas) yield d } })

test('createAdvisorClientFromLlm collects a stream and prices it only when usage is known', async () => {
  const client = createAdvisorClientFromLlm(streamOnly([{ content: 'Use ' }, { content: 'the lockfile.' }, { usage: { inputTokens: 200, outputTokens: 30 } }]), 'big-model', 1024, (m, i, o) => (m === 'big-model' ? (i + o) / 1000 : undefined))
  expect(await client.complete({ system: 's', user: 'u', maxTokens: 2048, signal: new AbortController().signal })).toEqual({ text: 'Use the lockfile.', inputTokens: 200, outputTokens: 30, costUsd: 0.23, model: 'big-model' })
  const unpriced = await createAdvisorClientFromLlm(streamOnly([{ content: 'answer' }]), 'big-model', 1024, () => 0).complete({ system: 's', user: 'u', maxTokens: 2048, signal: new AbortController().signal })
  expect(unpriced.costUsd).toBeUndefined(); expect(unpriced.inputTokens).toBe(0)
})

test('createAdvisorClientFromLlm caps maxTokens and passes system and user messages', async () => {
  const requests: unknown[] = []
  const llm: LlmClient = { async *stream(req) { requests.push(req); yield { content: 'ok' } } }
  await createAdvisorClientFromLlm(llm, 'big-model', 512, () => undefined).complete({ system: 'SYS', user: 'USR', maxTokens: 2048, signal: new AbortController().signal })
  expect(requests[0]).toMatchObject({ model: 'big-model', maxTokens: 512, messages: [{ role: 'system', content: 'SYS' }, { role: 'user', content: 'USR' }] })
})
