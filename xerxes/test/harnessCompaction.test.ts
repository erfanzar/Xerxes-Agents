// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { CompactionAgent, type CompactionCompletionRequest } from '../src/agents/compactionAgent.js'
import { CompactionResponseShapeError } from '../src/agents/compactionAgent.js'
import { compactMessagesIfNeeded, compactionAttemptIsRetryable, compactionSummaryBudgets } from '../src/daemon/compactionRunner.js'
import { CompactionProvisioner, buildCompactionPromptFromText } from '../src/context/compactionProvisioner.js'
import { ContextCompressor, PINNED_REQUESTS_OPEN_TAG, parsePinnedRequests, type ContextMessage } from '../src/context/compressor.js'
import { withSessionStart } from '../src/context/sessionStart.js'
import { DEFAULT_SWE_WORKING_SET_BUDGET_CHARS, SWE_WORKING_SET_OPEN_TAG } from '../src/context/sweWorkingSet.js'
import { SmartTokenCounter } from '../src/context/tokenCounter.js'
import { renderTrajectory } from '../src/context/trajectory.js'
import { RESUME_REPLAY_SENTINEL, isInterruptedToolResult, repairResumedTranscript } from '../src/session/resumeRepair.js'

const counter = new SmartTokenCounter({ model: 'gpt-4o' })
const filler = (label: string, n = 60) => `${label} ${'detail '.repeat(n)}`

const conversation = (): ContextMessage[] => [
  { role: 'system', content: 'policy' },
  { role: 'user', content: 'FIRST: port the parser to Bun and keep the public API identical.' },
  { role: 'assistant', content: filler('a1') },
  { role: 'user', content: filler('u2') },
  { role: 'assistant', content: filler('a2') },
  { role: 'user', content: 'LATEST: also add a --strict flag that rejects trailing commas.' },
  { role: 'assistant', content: filler('a3') },
  { role: 'user', content: 'continue' },
  { role: 'assistant', content: '', tool_calls: [{ id: 'w1', type: 'function', function: { name: 'WriteFile', arguments: JSON.stringify({ file_path: 'src/parser.ts', content: 'x' }) } }] },
  { role: 'tool', tool_call_id: 'w1', content: 'Wrote src/parser.ts' },
]

test('(1)(3) the first and latest unfulfilled requests are pinned verbatim by code, and the last tool group stays whole', () => {
  let summarized: readonly ContextMessage[] = []
  const res = new CompactionProvisioner({
    model: 'gpt-4o', maxContextTokens: 100_000, targetTokens: 120, tokenCounter: counter,
    summaryAgent: c => { summarized = c; return 'SUMMARY PROSE' },
  }).compact(conversation(), { force: true })
  expect(res.compacted).toBe(true)
  const summary = String(res.messages.find(m => typeof m.content === 'string' && m.content.includes('SUMMARY PROSE'))?.content)
  expect(summary).toContain(PINNED_REQUESTS_OPEN_TAG)
  const pins = parsePinnedRequests(summary)
  expect(pins.first).toBe('FIRST: port the parser to Bun and keep the public API identical.')
  // "continue" is a continuation prompt, so the latest substantive request is pinned instead.
  expect(pins.latest).toBe('LATEST: also add a --strict flag that rejects trailing commas.')
  // Mid-turn tail: the trailing assistant call + result group is kept verbatim and never summarized.
  expect(res.messages.slice(-2)).toEqual(conversation().slice(-2))
  expect(summarized.some(m => m.tool_call_id === 'w1')).toBe(false)
})

test('(1c) a long session start never pushes the user\'s own words out of a clipped pin', () => {
  const request = 'FIRST: port the parser to Bun and keep the public API identical.'
  const opening = withSessionStart(request, [], '2027-01-01 Friday', ' M src/some/changed/file.ts\n'.repeat(80), '/home/scratch/aaaaaaaa1111')
  const messages = conversation().map((m, i) => i === 1 ? { ...m, content: opening } : m)
  const res = new CompactionProvisioner({
    model: 'gpt-4o', maxContextTokens: 100_000, targetTokens: 120, tokenCounter: counter, summaryAgent: () => 'SUMMARY PROSE',
  }).compact(messages, { force: true })
  const summary = String(res.messages.find(m => String(m.content).includes('SUMMARY PROSE'))?.content)
  expect(parsePinnedRequests(summary).first).toBe(request)
})

test('(3) a trailing oversized tool group is still kept whole instead of being split', () => {
  const big = 'r'.repeat(6_000)
  const msgs: ContextMessage[] = [
    { role: 'user', content: filler('task', 200) }, { role: 'assistant', content: filler('plan', 200) },
    { role: 'assistant', content: '', tool_calls: [{ id: 'g1', type: 'function', function: { name: 'ReadFile', arguments: '{"file_path":"a.ts"}' } }, { id: 'g2', type: 'function', function: { name: 'ReadFile', arguments: '{"file_path":"b.ts"}' } }] },
    { role: 'tool', tool_call_id: 'g1', content: big }, { role: 'tool', tool_call_id: 'g2', content: 'small' },
  ]
  const res = new CompactionProvisioner({ model: 'gpt-4o', maxContextTokens: 100_000, targetTokens: 200, tokenCounter: counter, summaryAgent: () => 'S' }).compact(msgs, { force: true })
  const ids = res.messages.filter(m => m.role === 'tool').map(m => m.tool_call_id)
  expect(ids).toEqual(['g1', 'g2'])
  expect(res.messages.at(-3)?.tool_calls).toEqual(msgs[2]!.tool_calls)
})

test('(2) the working set is never silently dropped and the default budget is raised', () => {
  expect(DEFAULT_SWE_WORKING_SET_BUDGET_CHARS).toBeGreaterThan(1_600)
  const many: ContextMessage[] = [
    { role: 'system', content: 'sys' },
    { role: 'assistant', content: filler('work', 120), tool_calls: Array.from({ length: 25 }, (_, i) => ({ id: `f${i}`, type: 'function', function: { name: 'WriteFile', arguments: JSON.stringify({ file_path: `src/m${i}.ts`, content: 'x' }) } })) },
    ...Array.from({ length: 25 }, (_, i) => ({ role: 'tool', tool_call_id: `f${i}`, content: 'ok' })),
    { role: 'user', content: 'done?' },
  ]
  // A prose summary larger than the cap used to drop the working set entirely.
  const res = new ContextCompressor({
    contextWindow: 100_000, threshold: 0.1, forceSummarize: true, protectFirst: 1, protectLast: 1,
    summaryMinTokens: 1, summaryMaxTokens: 320, summarizer: () => 'prose '.repeat(400), tokenCounter: counter,
  }).compress(many)
  const summary = String(res.messages[1]?.content)
  const kept = summary.includes(SWE_WORKING_SET_OPEN_TAG)
  expect(kept || summary.includes('[working set omitted to fit the summary budget:')).toBe(true)
  expect(kept).toBe(true)
  expect(summary).toContain('src/m24.ts')
})

test('(4) the summarizer prompt no longer claims a preserved session opening', () => {
  const prompt = buildCompactionPromptFromText({ context: 'x' })
  expect(prompt).not.toContain('preserved opening of the session')
  expect(prompt).toContain('pins the session\'s first user request')
  expect(prompt).toContain('preserved live tail')
})

test('(5) the previous summary is passed to the summarizer and refreshed into one summary', async () => {
  const requests: CompactionCompletionRequest[] = []
  const agent = new CompactionAgent({ model: 'gpt-test', summaryMaxTokens: 2_048, completion: req => { requests.push(req); return 'REFRESHED SUMMARY' } })
  const messages: ContextMessage[] = [
    { role: 'user', content: '[CONTEXT COMPACTION — REFERENCE ONLY]\n\nOLD SUMMARY TEXT' },
    ...Array.from({ length: 20 }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', content: `step ${i} `.repeat(300) })),
    { role: 'user', content: 'latest request' },
  ]
  const out = await agent.summarizeMessages(messages)
  expect(requests).toHaveLength(1)
  expect(requests[0]!.prompt).toContain('EXISTING SUMMARY TO REFRESH')
  expect(requests[0]!.prompt).toContain('OLD SUMMARY TEXT')
  const summaries = out.filter(m => typeof m.content === 'string' && m.content.startsWith('[CONTEXT COMPACTION'))
  expect(summaries).toHaveLength(1)
  expect(String(summaries[0]!.content)).toContain('REFRESHED SUMMARY')
  expect(String(summaries[0]!.content)).not.toContain('OLD SUMMARY TEXT')
  expect(String(summaries[0]!.content)).not.toContain('\n---\n')
})

test('(6) path-like arguments render first and are never clipped', () => {
  const rendered = renderTrajectory([
    { role: 'assistant', tool_calls: [{ id: 'e1', name: 'FileEditTool', input: { new_string: 'n'.repeat(500), old_string: 'o'.repeat(500), file_path: '/repo/src/deep/nested/module/file.ts' } }] },
  ], { maxArgumentChars: 50 })
  expect(rendered).toContain('FileEditTool({"file_path":"/repo/src/deep/nested/module/file.ts",')
  expect(rendered).toContain('[argument preview clipped by the renderer')
  // Unparsed / non-path arguments keep the old behaviour.
  expect(renderTrajectory([{ role: 'assistant', tool_calls: [{ id: 'x', name: 'T', input: { b: 1, a: 2 } }] }])).toContain('T({"a":2,"b":1})')
})

test('(7) an interrupted call gets an honest is_error placeholder naming the tool, and legacy sentinels are still recognised', () => {
  const repair = repairResumedTranscript([{ role: 'assistant', content: '', tool_calls: [{ id: 'c1', function: { name: 'exec_command', arguments: '{"cmd":"rm"}' } }] }])
  const placeholder = repair.messages[1]!
  expect(placeholder).toMatchObject({ role: 'tool', tool_call_id: 'c1', name: 'exec_command', is_error: true })
  expect(String(placeholder.content)).toContain('exec_command')
  expect(String(placeholder.content)).toContain('outcome is unknown')
  expect(String(placeholder.content)).not.toContain('pending replay')
  expect(isInterruptedToolResult(placeholder.content)).toBe(true)
  expect(isInterruptedToolResult(RESUME_REPLAY_SENTINEL)).toBe(true)
  expect(isInterruptedToolResult('real output')).toBe(false)
})

test('(5b) an explicit refreshesPriorSummary flag wins over arity, so rest-parameter agents refresh', () => {
  const prior: ContextMessage = { role: 'user', content: '[CONTEXT COMPACTION — REFERENCE ONLY]\n\nPRIOR PROSE', xerxes_compaction_summary: true }
  const msgs = (): ContextMessage[] => [prior, ...conversation().slice(1)]
  const seen: Array<string | undefined> = []
  const restAgent = (...args: [readonly ContextMessage[], string?]) => { seen.push(args[1]); return 'NEW PROSE' }
  expect(restAgent.length).toBe(0)
  const summaryOf = (res: { messages: ContextMessage[] }) => String(res.messages.find(m => String(m.content).includes('NEW PROSE'))?.content)
  const opts = { model: 'gpt-4o', maxContextTokens: 100_000, targetTokens: 120, tokenCounter: counter, summaryAgent: restAgent }
  const refreshed = new CompactionProvisioner({ ...opts, refreshesPriorSummary: true }).compact(msgs(), { force: true })
  expect(seen.at(-1)).toContain('PRIOR PROSE')
  expect(summaryOf(refreshed)).not.toContain('PRIOR PROSE')
  // Without the flag, the arity fallback treats it as a one-argument agent and appends.
  const appended = new CompactionProvisioner(opts).compact(msgs(), { force: true })
  expect(summaryOf(appended)).toContain('PRIOR PROSE')
})

test('(F1) mid-turn summaries scale with the window and get one bounded retry', async () => {
  expect(compactionSummaryBudgets(128_000, { midTurn: true })).toEqual([4_096])
  expect(compactionSummaryBudgets(400_000, { midTurn: true })).toEqual([8_000])
  expect(compactionSummaryBudgets(5_000_000, { midTurn: true })).toEqual([16_384])
  expect(compactionAttemptIsRetryable(new CompactionResponseShapeError('summary did not finish (length); original history retained'))).toBe(true)
  expect(compactionAttemptIsRetryable(new CompactionResponseShapeError('object with no keys'))).toBe(false)
  const filler = 'transcript filler '.repeat(300)
  const messages = [{ role: 'user', content: `first ${filler}` }, { role: 'assistant', content: `second ${filler}` }, { role: 'user', content: 'go on with the task' }]
  let calls = 0
  const outcome = await compactMessagesIfNeeded({
    model: 'gpt-4', messages, reason: 'mid-turn-auto-compact', summaryBudgets: [4_096],
    completion: async () => { calls += 1; if (calls === 1) throw Object.assign(new Error('upstream 503 service unavailable'), { status: 503 }); return 'mid-turn summary' },
  })
  expect(outcome.compacted).toBe(true)
  expect(calls).toBe(2)
  let failing = 0
  const failed = await compactMessagesIfNeeded({
    model: 'gpt-4', messages, reason: 'mid-turn-auto-compact', summaryBudgets: [4_096],
    completion: async () => { failing += 1; throw Object.assign(new Error('upstream 503 service unavailable'), { status: 503 }) },
  })
  expect(failed.compacted).toBe(false)
  expect(failing).toBe(2)
})

test('(1b) harness nudges are never pinned, never hide the latest request, and stale harness pins are dropped', async () => {
  const { EMPTY_REPLY_NUDGE } = await import('../src/streaming/loop.js')
  const f = (s: string) => `${s}${' detail'.repeat(80)}`
  const call = (id: string, name: string, args: Record<string, unknown>) => ({ role: 'assistant', content: f(id), tool_calls: [{ id, type: 'function', function: { name, arguments: JSON.stringify(args) } }] })
  const base: ContextMessage[] = [
    { role: 'user', content: 'FIRST: fix the parser.' }, { role: 'assistant', content: f('a') },
    { role: 'user', content: 'LATEST: add --strict.' },
    call('w', 'WriteFile', { file_path: 'src/p.ts', content: 'x' }), { role: 'tool', tool_call_id: 'w', content: 'ok' },
    { role: 'assistant', content: '' }, { role: 'user', content: EMPTY_REPLY_NUDGE, origin: 'harness' },
  ]
  const pinsOf = (msgs: ContextMessage[]) => {
    const res = new CompactionProvisioner({ model: 'gpt-4o', maxContextTokens: 100_000, targetTokens: 120, tokenCounter: counter, summaryAgent: () => 'S' }).compact(msgs, { force: true })
    return parsePinnedRequests(String(res.messages.find(m => String(m.content).includes(PINNED_REQUESTS_OPEN_TAG))?.content ?? ''))
  }
  // Repro: the nudge in the middle is not pinned as latest.
  expect(pinsOf([...base, call('r', 'ReadFile', { file_path: 'a' }), { role: 'tool', tool_call_id: 'r', content: 'z' }]))
    .toEqual({ first: 'FIRST: fix the parser.', latest: 'LATEST: add --strict.' })
  // A nudge (origin harness, or bare [harness] text) in the live tail does not suppress the latest pin.
  const tailNudge = pinsOf([...base.slice(0, 5), { role: 'user', content: '[harness] verify your edits before finishing.' }])
  expect(tailNudge.latest).toBe('LATEST: add --strict.')
  // A carried prior.latest holding harness text (saved before this fix) is dropped, not carried forward.
  const stale: ContextMessage = {
    role: 'user', xerxes_compaction_summary: true,
    content: `[CONTEXT COMPACTION — REFERENCE ONLY]\n\n${PINNED_REQUESTS_OPEN_TAG}\nh\n<user-request kind="first" chars="5">\nFIRST\n</user-request>\n<user-request kind="latest" chars="${EMPTY_REPLY_NUDGE.length}">\n${EMPTY_REPLY_NUDGE}\n</user-request>\n</pinned-user-requests>\n\nold prose`,
  }
  expect(parsePinnedRequests(String(stale.content)).latest).toBe(EMPTY_REPLY_NUDGE)
  const carried = pinsOf([stale, { role: 'assistant', content: f('x') }, call('q', 'ReadFile', { file_path: 'b' }), { role: 'tool', tool_call_id: 'q', content: 'y' }])
  expect(carried.first).toBe('FIRST')
  expect(carried.latest).toBeUndefined()
})

