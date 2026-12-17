// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import {
  AdvancedCompactionStrategy, COMPACTION_LENGTH_INSTRUCTIONS, COMPACTION_SUMMARY_PREFIX,
  CompactionProvisioner, CompactionStrategy, PriorityBasedStrategy, SlidingWindowStrategy,
  SmartCompactionStrategy, SmartTokenCounter, SummarizationStrategy, TruncateStrategy,
  buildCompactionPromptFromText, getCompactionStrategy, renderMessagesForSummary,
  stripCompactionAnalysis, type CompactionModelRequest,
} from '../src/context/index.js'

const messages = (): Array<Record<string, unknown>> => [
  { role: 'system', content: 'Keep the response factual.' },
  { role: 'user', content: 'old request '.repeat(90) },
  { role: 'assistant', content: 'old answer '.repeat(90) },
  { role: 'user', content: 'latest request' },
]

const prov = (extra: Record<string, unknown> = {}) =>
  new CompactionProvisioner({ model: 'gpt-4o', maxContextTokens: 240, thresholdTokens: 1, targetTokens: 80, ...extra })

test('provisioner preserves interleaved system-message ordering during compaction', () => {
  const history = [
    { role: 'system', content: 'opening policy' },
    { role: 'user', content: 'old request '.repeat(90) },
    { role: 'system', content: 'policy update after request' },
    { role: 'assistant', content: 'old answer '.repeat(90) },
    { role: 'user', content: 'latest request' },
  ]
  const res = prov({ summaryAgent: () => 'short durable summary' }).compact(history, { force: true })
  expect(res.compacted).toBe(true)
  expect(res.messages.map(m => m.content)).toEqual(['opening policy', expect.stringContaining('short durable summary'), 'policy update after request', 'latest request'])
})

test('synchronous summary agents cannot persist analysis scratchpads', () => {
  const res = prov({ summaryAgent: () => '<analysis>private reasoning</analysis>\n\n## User requests\n- keep this' }).compact(messages(), { force: true })
  expect(res.compacted).toBe(true)
  const stored = res.messages.map(m => String(m.content)).join('\n')
  expect(stored).toContain('## User requests')
  expect(stored).not.toContain('<analysis>')
  expect(stored).not.toContain('private reasoning')
})

test('provisioner compacts through an injected model port and preserves the live tail', () => {
  const requests: CompactionModelRequest[] = []
  const res = prov({
    summaryMaxTokens: 700,
    modelPort: (req: CompactionModelRequest) => { requests.push(req); return 'AGENT MEMORY: old request was resolved.' },
  }).compact(messages(), { force: true, previousSummary: 'prior durable state' })

  expect(res.compacted).toBe(true)
  expect(res.reason).toBe('compacted')
  expect(res.messages[0]).toEqual(messages()[0])
  expect(res.messages.at(-1)).toEqual(messages().at(-1))
  expect(res.messages.some(m => String(m.content).startsWith(COMPACTION_SUMMARY_PREFIX))).toBe(true)
  expect(res.messages.some(m => String(m.content).includes('AGENT MEMORY'))).toBe(true)
  expect(res.tokensAfter).toBeLessThan(res.tokensBefore)
  expect(requests).toHaveLength(1)
  expect(requests[0]).toMatchObject({ model: 'gpt-4o', maxTokens: 700, temperature: 0.2, previousSummary: 'prior durable state' })
  for (const s of ['CONTEXT TO SUMMARIZE:', 'old request', 'EXISTING SUMMARY TO REFRESH', 'prior durable state']) expect(requests[0]?.prompt).toContain(s)
})

test('the shared compaction template covers every high-loss section and its own placement', () => {
  const prompt = buildCompactionPromptFromText({
    context: 'Message 1 [USER]\nrename the daemon socket path',
    preserveTopics: ['socket path', 'daemon restart'],
    targetLength: 'detailed',
  })
  for (const s of [
    'Write only the final summary.', '## User requests', '## Current task', '## Files touched',
    '## Decisions', '## Errors and fixes', '## Open questions', '## Next step',
    'Preserve unresolved user requests, corrections and standing constraints.',
    'Group completed requests and repeated continuation prompts', 'quoted VERBATIM', 'absolute path',
    'preserved live tail', 'do not re-describe the recent turns that follow you',
    COMPACTION_LENGTH_INSTRUCTIONS.detailed, '- Ensure these topics are covered: socket path, daemon restart',
  ]) expect(prompt).toContain(s)
  expect(prompt).not.toContain('<analysis>')
  expect(prompt).not.toContain('EXISTING SUMMARY TO REFRESH')
  expect(prompt.endsWith('Begin with ## User requests.')).toBe(true)
})

test('the analysis scratchpad is stripped, including from a response truncated inside the block', () => {
  expect(stripCompactionAnalysis('<analysis>counting turns</analysis>\n\n## User requests\n- one')).toBe('## User requests\n- one')
  expect(stripCompactionAnalysis('## Next step\nrun the tests\n<analysis>still thinking about')).toBe('## Next step\nrun the tests')
  expect(stripCompactionAnalysis('<analysis>a</analysis>x<analysis>b</analysis>y')).toBe('xy')
  expect(stripCompactionAnalysis('## Decisions\nnone')).toBe('## Decisions\nnone')
})

test('tool traffic renders as linked actions and outcomes without duplicated results', () => {
  const rendered = renderMessagesForSummary([
    { role: 'user', content: 'read the config' },
    { role: 'assistant', content: 'Reading it now.', tool_calls: [
      { id: 'call-1', type: 'function', function: { name: 'ReadFile', arguments: '{"path": "/repo/a.ts"}' } },
      { id: 'call-2', type: 'function', function: { name: 'Bash', arguments: '{"command": "bun test"}' } },
    ] },
    { role: 'tool', tool_call_id: 'call-1', content: 'export const port = 4_000\n' },
    { role: 'tool', tool_call_id: 'call-2', content: '1 fail', is_error: true },
  ])
  for (const s of [
    '[ACTION] ReadFile({"path":"/repo/a.ts"}) call_id="call-1"',
    '[OBSERVATION] call_id="call-1" export const port = 4_000',
    '[ACTION] Bash({"command":"bun test"}) call_id="call-2"',
    '[ERROR] call_id="call-2" 1 fail',
    '[ASSISTANT] Reading it now.',
  ]) expect(rendered).toContain(s)
  expect(rendered).not.toContain('tool_calls=')
  expect(rendered.match(/export const port = 4_000/g)).toHaveLength(1)
  expect(rendered.match(/1 fail/g)).toHaveLength(1)
})

test('rendering keeps unpaired tool results and truncates oversized call payloads', () => {
  const rendered = renderMessagesForSummary([
    { role: 'tool', tool_call_id: 'orphan-1', content: 'result from before this window' },
    { role: 'assistant', tool_calls: [{ id: 'call-9', name: 'WriteFile', input: { body: 'x'.repeat(400) } }] },
  ])
  for (const s of [
    '[OBSERVATION] call_id="orphan-1" result from before this window',
    '[ACTION] WriteFile(', '(no result in this slice)',
    '[argument preview clipped by the renderer: showing 200 of 411 chars; original arguments unchanged]',
  ]) expect(rendered).toContain(s)
  expect(rendered.length).toBeLessThan(500)
})

test('provisioner does not drop history without an agent and surfaces agent failures deterministically', () => {
  const history = messages(), incoming = [{ role: 'user', content: 'incoming turn '.repeat(90) }]
  const noAgent = prov()
  const skipped = noAgent.compactBeforeAppend(history, incoming)
  expect(skipped).toMatchObject({ compacted: false, messages: history, reason: 'no_summary_agent' })
  expect(noAgent.shouldCompact(history, { force: true })).toBe(true)

  const failing = prov({ summaryAgent: () => { throw new Error('model unavailable') } }).compact(history, { force: true })
  expect(failing).toMatchObject({ compacted: false, messages: history, reason: 'summary_agent_failed', error: 'model unavailable' })
})

test('provisioner retains the shared compressor prune-only result without invoking the model', () => {
  let modelCalls = 0
  const res = new CompactionProvisioner({
    model: 'gpt-4o', maxContextTokens: 2_000, thresholdTokens: 1_500, targetTokens: 1_000,
    modelPort: () => { modelCalls += 1; return 'unused summary' },
  }).compact([
    { role: 'user', content: 'keep this request' },
    { role: 'tool', content: 'x'.repeat(10_000) },
    { role: 'user', content: 'latest request' },
  ])
  expect(res).toMatchObject({ compacted: true, reason: 'pruned', summarizedCount: 0 })
  expect(modelCalls).toBe(0)
  expect(res.tokensAfter).toBeLessThan(res.tokensBefore)
})

test('an oversized tool round is summarized using full-input tokens, including system instructions', () => {
  const history = [
    { role: 'system', content: 's'.repeat(4_000) },
    { role: 'user', content: 'previous compacted working record' },
    { role: 'user', content: 'older instruction' },
    { role: 'assistant', content: '', tool_calls: [
      { id: 'screenshot', type: 'function', function: { name: 'plugin_ui_audit', arguments: '{}' } },
      { id: 'status', type: 'function', function: { name: 'get_goal', arguments: '{}' } },
    ] },
    { role: 'tool', tool_call_id: 'screenshot', content: 'x'.repeat(10_000) },
    { role: 'tool', tool_call_id: 'status', content: '{"ok":true}' },
    { role: 'user', content: 'latest request' },
  ]
  const counter = new SmartTokenCounter({ model: 'gpt-4o' })
  const fullTokens = counter.countTokens(history)
  expect(counter.countTokens(history.filter(m => m.role !== 'system'))).toBeLessThan(fullTokens * 0.75)
  let summarized: readonly Record<string, unknown>[] = []
  const res = new CompactionProvisioner({
    model: 'gpt-4o', maxContextTokens: fullTokens, tokenCounter: counter,
    summaryAgent: c => { summarized = c; return 'compact record of the screenshot round and the latest request' },
  }).compact(history, { force: true })
  // The trailing user request stays verbatim in the live tail; everything before it is summarized.
  expect(summarized).toHaveLength(history.length - 2)
  expect(res.messages.at(-1)).toEqual(history.at(-1))
  expect(res.compacted).toBe(true)
  expect(res.tokensAfter).toBeLessThan(res.tokensBefore * 0.5)
  expect(res.messages[0]).toEqual(history[0])
  expect(JSON.stringify(res.messages)).not.toContain('x'.repeat(1_000))
})

test('summary rendering and strategy selection are stable and model-backed smart compaction is tagged', () => {
  const rendered = renderMessagesForSummary([{ role: 'assistant', content: { z: 1, a: 2 }, tool_calls: [{ id: 'call-1', name: 'ReadFile' }] }])
  expect(rendered).toContain('{"a":2,"z":1}')
  expect(rendered).toContain('[ACTION] ReadFile() call_id="call-1" (no result in this slice)')

  const opts = { model: 'gpt-4o', targetTokens: 80, modelPort: () => 'strategy summary' }
  expect(getCompactionStrategy(CompactionStrategy.SUMMARIZE, opts)).toBeInstanceOf(SummarizationStrategy)
  expect(getCompactionStrategy('sliding_window', opts)).toBeInstanceOf(SlidingWindowStrategy)
  expect(getCompactionStrategy('priority_based', opts)).toBeInstanceOf(PriorityBasedStrategy)
  expect(getCompactionStrategy('truncate', opts)).toBeInstanceOf(TruncateStrategy)
  expect(getCompactionStrategy('advanced', opts)).toBeInstanceOf(AdvancedCompactionStrategy)
  expect(getCompactionStrategy('unknown', opts)).toBeInstanceOf(SummarizationStrategy)

  const smart = getCompactionStrategy('smart', opts)
  expect(smart).toBeInstanceOf(SmartCompactionStrategy)
  expect(smart.compact(messages()).stats).toMatchObject({ strategy: 'smart', summaryCreated: true, substrategy: 'summarization' })
})

test('tool previews keep emoji whole at both compaction truncation boundaries', () => {
  const history = [
    { role: 'assistant', content: '', tool_calls: [{ id: 'unicode', function: { name: 'exec_command', arguments: 'a'.repeat(199) + '😀tail' } }] },
    { role: 'tool', tool_call_id: 'unicode', content: 'b'.repeat(1_199) + '🚀tail' },
  ]
  const before = JSON.stringify(history), prompt = renderMessagesForSummary(history)
  expect(prompt.isWellFormed()).toBe(true)
  expect(prompt).toContain('a'.repeat(199))
  expect(prompt).toContain('[argument preview clipped by the renderer: showing 199 of 205 chars; original arguments unchanged]')
  expect(prompt).toContain('b'.repeat(1_199))
  expect(prompt).toContain('[preview clipped by the renderer: showing 1199 of 1205 chars;')
  expect(JSON.stringify(history)).toBe(before)
})

test('the summarizer sees failures in far more detail than ordinary results', () => {
  const trace = 'E'.repeat(3_500), listing = 'L'.repeat(3_500)
  const prompt = renderMessagesForSummary([
    { role: 'assistant', content: '', tool_calls: [
      { id: 'fail', type: 'function', function: { name: 'exec_command', arguments: '{"cmd":"bun"}' } },
      { id: 'ok', type: 'function', function: { name: 'ListDir', arguments: '{}' } },
    ] },
    { role: 'tool', tool_call_id: 'fail', content: trace, is_error: true },
    { role: 'tool', tool_call_id: 'ok', content: listing },
  ])
  expect(prompt).toContain(trace)
  expect(prompt).not.toContain(listing)
  expect(prompt).toContain('[preview clipped by the renderer: showing 1200 of 3500 chars;')
})
