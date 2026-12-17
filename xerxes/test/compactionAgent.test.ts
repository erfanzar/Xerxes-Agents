// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { CompactionAgent, CompactionResponseShapeError, completionText, type CompactionCompletionRequest } from '../src/agents/compactionAgent.js'
import { DEFAULT_COMPACTION_SUMMARY_MAX_TOKENS } from '../src/context/index.js'
import { SmartTokenCounter } from '../src/context/tokenCounter.js'

const history = (): Array<Record<string, unknown>> => [
  { role: 'system', content: 'Remain factual.' },
  { role: 'user', content: 'rename the daemon socket path '.repeat(40) },
  { role: 'assistant', content: 'renaming it now '.repeat(40) },
  { role: 'user', content: 'latest request' },
]

test('oversized recovery bounds every request and preserves both ends of the source', async () => {
  const requests: CompactionCompletionRequest[] = [], counter = new SmartTokenCounter()
  const agent = new CompactionAgent({ maxContextTokens: 4096, summaryMaxTokens: 256, completion: req => {
    requests.push(req); expect(counter.countTokens(req.prompt)).toBeLessThan(4096)
    return 'Summary of this chronological segment with the unfinished work.'
  } })
  expect(await agent.summarizeContext(`FIRST-MARKER\n${'Long execution output and important work. '.repeat(4000)}\nLAST-MARKER`)).toContain('unfinished work')
  expect(requests.length).toBeGreaterThan(2)
  expect(requests.some(r => r.prompt.includes('FIRST-MARKER'))).toBe(true)
  expect(requests.some(r => r.prompt.includes('LAST-MARKER'))).toBe(true)
})

test('a failed chunk leaves the original transcript untouched', async () => {
  let calls = 0
  const messages = history()
  messages.splice(2, 0, { role: 'assistant', content: 'important history '.repeat(20_000) })
  const before = structuredClone(messages)
  const agent = new CompactionAgent({ maxContextTokens: 4096, completion: () => { if (++calls === 2) throw new Error('provider unavailable'); return 'summary' } })
  await expect(agent.summarizeMessages(messages)).rejects.toThrow('provider unavailable')
  expect(messages).toEqual(before)
})

test('the live compaction call carries the sectioned template and a budget that fits it', async () => {
  const requests: CompactionCompletionRequest[] = []
  const agent = new CompactionAgent({ model: 'gpt-test', completion: req => { requests.push(req); return 'durable summary of the resolved request' } })
  await agent.summarizeMessages(history())
  expect(requests).toHaveLength(1)
  expect(requests[0]?.maxTokens).toBe(DEFAULT_COMPACTION_SUMMARY_MAX_TOKENS)
  expect(requests[0]?.maxTokens).toBeGreaterThan(2_048)
  for (const s of ['## User requests', '## Next step', 'preserved live tail', 'CONTEXT TO SUMMARIZE:', 'rename the daemon socket path']) expect(requests[0]?.prompt).toContain(s)
  expect(agent.summaryMaxTokens).toBe(DEFAULT_COMPACTION_SUMMARY_MAX_TOKENS)
  expect(new CompactionAgent({ completion: () => '', summaryMaxTokens: 32_000 }).summaryMaxTokens).toBe(32_000)
  expect(() => new CompactionAgent({ completion: () => '', summaryMaxTokens: 0 })).toThrow(RangeError)
})

test('the analysis scratchpad never reaches the stored summary', async () => {
  const agent = new CompactionAgent({ model: 'gpt-test', completion: () => ({ choices: [{ message: { content: '<analysis>\nuser turns: two\n</analysis>\n\n## User requests\n- rename the socket path' } }] }) })
  const stored = (await agent.summarizeMessages(history())).map(m => String(m.content)).join('\n')
  expect(stored).toContain('## User requests')
  expect(stored).not.toContain('<analysis>')
  expect(stored).not.toContain('user turns: two')
})

test('an unreadable response shape is typed data, not an indistinguishable provider failure', async () => {
  expect(completionText('plain text')).toEqual({ ok: true, text: 'plain text' })
  expect(completionText({ content: 'from content' })).toEqual({ ok: true, text: 'from content' })
  expect(completionText({ choices: [{ message: { content: 'from choices' } }] })).toEqual({ ok: true, text: 'from choices' })
  const failure = completionText({ choices: [{ message: { content: { unexpected: true } } }] })
  expect(failure.ok).toBe(false)
  expect(failure.ok === false && failure.detail).toBe('object with keys choices')

  const agent = new CompactionAgent({ model: 'gpt-test', completion: () => ({ content: 12 }) })
  const shape = await agent.summarizeContextResult('x'.repeat(400))
  expect(shape.ok).toBe(false)
  expect(shape.ok === false && shape.detail).toBe('object with keys content')

  const thrown = await agent.summarizeContext('x'.repeat(400)).catch((e: unknown) => e)
  expect(thrown).toBeInstanceOf(CompactionResponseShapeError)
  expect(String(thrown)).toContain('unusable response shape')

  const providerErr = await new CompactionAgent({ model: 'gpt-test', completion: () => { throw new Error('connection reset') } }).summarizeContext('x'.repeat(400)).catch((e: unknown) => e)
  expect(providerErr).toBeInstanceOf(Error)
  expect(providerErr).not.toBeInstanceOf(CompactionResponseShapeError)
})

test('large model windows do not expand individual compaction requests', async () => {
  const counter = new SmartTokenCounter(), requests: CompactionCompletionRequest[] = []
  const agent = new CompactionAgent({ maxContextTokens: 264_000, completion: req => { requests.push(req); expect(counter.countTokens(req.prompt)).toBeLessThanOrEqual(32_000); return 'Preserved work summary.' } })
  await agent.summarizeContext(`FIRST-MARKER\n${'Long command output from the existing session. '.repeat(18_000)}\nLAST-MARKER`)
  expect(requests.length).toBeGreaterThan(2)
  expect(requests.some(r => r.prompt.includes('FIRST-MARKER'))).toBe(true)
  expect(requests.some(r => r.prompt.includes('LAST-MARKER'))).toBe(true)
})

test('a late chunk timeout retries only that segment and retains earlier summaries', async () => {
  const requests: string[] = []
  let failed = false
  const agent = new CompactionAgent({ maxRequestTokens: 16000, completion: req => {
    requests.push(req.prompt)
    if (requests.length === 2 && !failed) { failed = true; throw new Error('The operation timed out.') }
    return 'Preserved completed work and remaining tasks.'
  } })
  await expect(agent.summarizeContext(`FIRST-SEGMENT-MARKER\n${'Important history and command evidence. '.repeat(10000)}`)).resolves.toContain('Preserved')
  expect(failed).toBe(true)
  expect(requests.filter(p => p.includes('FIRST-SEGMENT-MARKER'))).toHaveLength(1)
  expect(requests[2]!.length).toBeLessThan(requests[1]!.length)
})

test('independent summary segments run at most three at a time and retain source order', async () => {
  let active = 0, peak = 0, seq = 0
  const prompts: string[] = []
  const agent = new CompactionAgent({ maxRequestTokens: 4096, completion: async req => {
    const id = ++seq; prompts.push(req.prompt); active++; peak = Math.max(peak, active)
    await Bun.sleep(id % 3 === 0 ? 1 : 10); active--
    return `Preserved segment ${id} with its evidence.`
  } })
  await agent.summarizeContext('Chronological repository evidence and important user requests. '.repeat(3000))
  expect(peak).toBe(3)
  const combined = prompts.at(-1)!
  expect(combined.indexOf('Preserved segment 1')).toBeLessThan(combined.indexOf('Preserved segment 2'))
  expect(combined.indexOf('Preserved segment 2')).toBeLessThan(combined.indexOf('Preserved segment 3'))
})

test('a failed parallel segment drains its siblings before returning failure', async () => {
  let active = 0, calls = 0
  const failure = new Error('provider refused this summary')
  const agent = new CompactionAgent({ maxRequestTokens: 4096, completion: async () => {
    const id = ++calls; active++
    try { if (id === 1) throw failure; await Bun.sleep(20); return 'Completed summary.' } finally { active-- }
  } })
  await expect(agent.summarizeContext('Important user constraints and saved work. '.repeat(3000))).rejects.toBe(failure)
  expect(active).toBe(0)
  expect(calls).toBe(3)
})

test('a large carried summary is refreshed into one summary, instead of growing every pass', async () => {
  const counter = new SmartTokenCounter(), requests: CompactionCompletionRequest[] = []
  const agent = new CompactionAgent({
    model: 'gpt-test', maxContextTokens: 200_000, summaryMaxTokens: 2_048,
    completion: req => { requests.push(req); return 'CONSOLIDATED: goal, open work and recovery references.' },
  })
  const messages: Array<Record<string, unknown>> = [
    { role: 'user', content: `[CONTEXT COMPACTION — REFERENCE ONLY]\n\n${'OLD-DETAIL established fact. '.repeat(9_000)}` },
    ...Array.from({ length: 40 }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', content: `step ${i} `.repeat(400) })),
    { role: 'user', content: 'latest request' },
  ]
  const summaries = (await agent.summarizeMessages(messages)).filter(m => typeof m.content === 'string' && m.content.startsWith('[CONTEXT COMPACTION'))
  expect(summaries).toHaveLength(1)
  const summary = String(summaries[0]!.content)
  expect(summary).toContain('CONSOLIDATED')
  expect(summary).not.toContain('OLD-DETAIL')
  expect(summary.split('[CONTEXT COMPACTION').length).toBe(2)
  expect(counter.countTokens(summary)).toBeLessThan(2_048)
  // The carried summary is an input to the refresh, never appended to the output.
  expect(requests.find(r => r.prompt.includes('EXISTING SUMMARY TO REFRESH'))?.prompt).toContain('OLD-DETAIL')
  expect(requests.some(r => r.prompt.includes('Earlier summary of this session'))).toBe(false)
})

test('a small carried summary is refreshed in the single summary request, not appended to', async () => {
  const requests: CompactionCompletionRequest[] = []
  const agent = new CompactionAgent({ model: 'gpt-test', summaryMaxTokens: 2_048, completion: req => { requests.push(req); return 'NEW: this pass.' } })
  const messages: Array<Record<string, unknown>> = [
    { role: 'user', content: '[CONTEXT COMPACTION — REFERENCE ONLY]\n\nEARLIER: a short summary.' },
    ...Array.from({ length: 20 }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', content: `step ${i} `.repeat(300) })),
    { role: 'user', content: 'latest request' },
  ]
  const summary = String((await agent.summarizeMessages(messages)).find(m => String(m.content).startsWith('[CONTEXT COMPACTION'))?.content)
  expect(summary).toContain('NEW: this pass.')
  expect(summary).not.toContain('EARLIER: a short summary.')
  expect(requests).toHaveLength(1)
  expect(requests[0]?.prompt).toContain('EXISTING SUMMARY TO REFRESH')
  expect(requests[0]?.prompt).toContain('EARLIER: a short summary.')
})
