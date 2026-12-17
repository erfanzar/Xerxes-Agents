// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { normalizeDaemonTranscript } from '../src/session/daemonTranscript.js'
import { describeTranscriptRepair, interruptedToolResult, repairResumedTranscript, replayPendingToolCalls, summarizeTranscriptRepair, type ResumeReplayExecutor } from '../src/session/resumeRepair.js'

// Placeholder for a call whose result was never recorded: honest "outcome unknown" text, the tool name, and is_error.
const interrupted = (id: string, name: string) => ({ role: 'tool', tool_call_id: id, name, content: interruptedToolResult(name), is_error: true })

test('resume repair strips assistant markers, retains matching replies, and removes orphan tool messages', () => {
  const source = [
    { role: 'assistant', content: 'I will inspect it. ASSISTANT_TOOL_CALLS: {"name":"hidden","input":{}}', tool_calls: [
      { id: 'call-read', function: { name: 'ReadFile', arguments: '{"path":"README.md"}' } },
      { id: 'call-search', name: 'GrepTool', input: { pattern: 'TODO' } },
    ] },
    { role: 'tool', tool_call_id: 'call-read', content: 'contents' },
    { role: 'tool', tool_call_id: 'orphan', content: 'discard me' },
    { role: 'user', content: 'continue' },
    { role: 'tool', tool_call_id: 'call-search', content: 'too late' },
  ]
  const repair = repairResumedTranscript(source)
  expect(repair.messages).toEqual([
    { role: 'assistant', content: 'I will inspect it.', tool_calls: source[0]?.tool_calls },
    { role: 'tool', tool_call_id: 'call-read', content: 'contents' },
    interrupted('call-search', 'GrepTool'),
    { role: 'user', content: 'continue' },
  ])
  expect(repair.pendingReplays).toEqual([{ tool_call_id: 'call-search', name: 'GrepTool', arguments: '{"pattern":"TODO"}' }])
  expect(source[0]?.content).toContain('ASSISTANT_TOOL_CALLS')
  expect(repair.stats).toEqual({ assistantMarkersStripped: 1, orphanedToolRepliesDropped: 2, replaySentinelsInserted: 1 })
})

test('a load that changes nothing reports nothing', () => {
  const s = summarizeTranscriptRepair([{ role: 'user', content: 'hello' }, { role: 'assistant', content: 'hi' }])
  expect(s).toEqual({ malformedMessagesDropped: 0, stats: { assistantMarkersStripped: 0, orphanedToolRepliesDropped: 0, replaySentinelsInserted: 0 } })
  expect(describeTranscriptRepair(s)).toBe('')
})

test('a load that drops messages says so in one line covering every category', () => {
  const s = summarizeTranscriptRepair([
    'not a message', 42,
    { role: 'assistant', content: 'go ASSISTANT_TOOL_CALLS: {"name":"x","input":{}}', tool_calls: [{ id: 'c1', name: 'X', input: {} }] },
    { role: 'tool', tool_call_id: 'orphan', content: 'no matching call' },
  ])
  expect(s).toEqual({ malformedMessagesDropped: 2, stats: { assistantMarkersStripped: 1, orphanedToolRepliesDropped: 1, replaySentinelsInserted: 1 } })
  expect(describeTranscriptRepair(s)).toBe('Resume repaired this transcript: dropped 2 malformed messages, dropped 1 orphaned tool reply, inserted 1 interrupted-call placeholder, stripped tool-call markers from 1 assistant message.')
})

test('the repair summary pluralizes orphaned tool replies correctly', () => {
  expect(describeTranscriptRepair(summarizeTranscriptRepair([{ role: 'tool', tool_call_id: 'a', content: 'x' }, { role: 'tool', tool_call_id: 'b', content: 'y' }])))
    .toBe('Resume repaired this transcript: dropped 2 orphaned tool replies.')
})

test('resume repair flushes unresolved calls before a subsequent assistant message', () => {
  const repair = repairResumedTranscript([
    { role: 'assistant', content: 'first', tool_calls: [{ id: 'call-one', name: 'First', input: {} }] },
    { role: 'assistant', content: 'second', tool_calls: [] },
  ])
  expect(repair.messages).toEqual([
    { role: 'assistant', content: 'first', tool_calls: [{ id: 'call-one', name: 'First', input: {} }] },
    interrupted('call-one', 'First'),
    { role: 'assistant', content: 'second', tool_calls: [] },
  ])
  expect(repair.pendingReplays).toEqual([{ tool_call_id: 'call-one', name: 'First', arguments: '{}' }])
})

test('pending replay remains inert without an executor and uses an injected executor when requested', async () => {
  const repair = repairResumedTranscript([{ role: 'assistant', content: '', tool_calls: [{ id: 'call-a', name: 'ReadFile', input: { path: 'README.md' } }] }])
  expect(await replayPendingToolCalls(repair)).toEqual(repair)
  const calls: Array<readonly [string, Record<string, unknown>]> = []
  const replayed = await replayPendingToolCalls(repair, { executor: { execute(n, a) { calls.push([n, a]); return 'actual file contents' } } })
  expect(calls).toEqual([['ReadFile', { path: 'README.md' }]])
  expect(replayed.messages).toEqual([
    { role: 'assistant', content: '', tool_calls: [{ id: 'call-a', name: 'ReadFile', input: { path: 'README.md' } }] },
    { role: 'tool', tool_call_id: 'call-a', name: 'ReadFile', content: 'actual file contents' },
  ])
  expect(replayed.pendingReplays).toEqual([])
  expect(repair.messages[1]).toEqual(interrupted('call-a', 'ReadFile'))
})

test('replay makes invalid arguments and executor failures explicit without fabricating results', async () => {
  const tool_calls = [{ id: 'invalid', function: { name: 'BadArguments', arguments: '{not-json' } }, { id: 'failed', function: { name: 'Fails', arguments: '{}' } }]
  const repair = repairResumedTranscript([{ role: 'assistant', content: '', tool_calls }])
  const executor: ResumeReplayExecutor = { execute(n) { throw new Error(n === 'Fails' ? 'tool backend unavailable' : 'unexpected executor call') } }
  const replayed = await replayPendingToolCalls(repair, { executor })
  expect(replayed.messages).toEqual([
    { role: 'assistant', content: '', tool_calls },
    expect.objectContaining({ tool_call_id: 'invalid', is_error: true, content: expect.stringContaining('[replay error: invalid arguments —') }),
    { role: 'tool', tool_call_id: 'failed', name: 'Fails', content: '[replay error: tool backend unavailable]', is_error: true },
  ])
  expect(replayed.pendingReplays).toEqual([])
})

test('replay records an explicit error instead of a fabricated empty result', async () => {
  const tool_calls = [{ id: 'call-null', name: 'ReturnsNull', input: {} }, { id: 'call-undefined', name: 'ReturnsUndefined', input: {} }]
  const replayed = await replayPendingToolCalls(repairResumedTranscript([{ role: 'assistant', content: '', tool_calls }]), {
    executor: { execute: n => n === 'ReturnsNull' ? null : undefined },
  })
  expect(replayed.messages).toEqual([
    { role: 'assistant', content: '', tool_calls },
    { role: 'tool', tool_call_id: 'call-null', name: 'ReturnsNull', content: '[replay error: empty result]', is_error: true },
    { role: 'tool', tool_call_id: 'call-undefined', name: 'ReturnsUndefined', content: '[replay error: empty result]', is_error: true },
  ])
  expect(replayed.pendingReplays).toEqual([])
})

test('daemon transcript loading adopts repaired messages and exposes pending replay descriptors', () => {
  const normalized = normalizeDaemonTranscript({
    session_id: 'a1b2c3d4',
    messages: [{ role: 'assistant', content: '', tool_calls: [{ id: 'call-a', name: 'ReadFile', input: {} }] }, { role: 'tool', tool_call_id: 'orphan', content: 'discard' }],
  }, { currentProjectDirectory: '/project', requestedSessionKey: 'a1b2c3d4' })
  expect(normalized?.messages).toEqual([
    { role: 'assistant', content: '', tool_calls: [{ id: 'call-a', name: 'ReadFile', input: {} }] },
    interrupted('call-a', 'ReadFile'),
  ])
  expect(normalized?.pendingResumeReplays).toEqual([{ tool_call_id: 'call-a', name: 'ReadFile', arguments: '{}' }])
})
