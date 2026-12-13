// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import {
  AuxiliaryClient, DEFAULT_AUXILIARY_MAX_TOKENS, DEFAULT_AUXILIARY_QUERY_SOURCE,
  MAX_RENDERED_TRANSCRIPT_CHARS, type AuxiliaryBackendRequest, type AuxiliaryMessage,
} from '../src/runtime/index.js'

const capture = (reply: string | ((r: AuxiliaryBackendRequest) => string) = 'S') => {
  const reqs: AuxiliaryBackendRequest[] = []
  const client = new AuxiliaryClient({ backend: r => { reqs.push(r); return typeof reply === 'function' ? reply(r) : reply } })
  return { client, reqs, last: () => reqs.at(-1) }
}

test('auxiliary client delivers a resolved typed request to a synchronous injected backend', async () => {
  let captured: AuxiliaryBackendRequest | undefined
  const ts = [100, 117]
  const client = new AuxiliaryClient({
    backend: r => { captured = r; return 'summary text' }, model: 'test-aux-model', monotonicNow: () => ts.shift() ?? 117,
  })
  const res = await client.call({ purpose: 'summary', messages: [{ role: 'user', content: 'hi' }] })
  expect(client.model).toBe('test-aux-model')
  expect(res).toEqual({
    text: 'summary text', purpose: 'summary', querySource: DEFAULT_AUXILIARY_QUERY_SOURCE,
    model: 'test-aux-model', durationMs: 17, requestTokens: 0, responseTokens: 0,
  })
  expect(captured).toEqual({
    purpose: 'summary', querySource: DEFAULT_AUXILIARY_QUERY_SOURCE, messages: [{ role: 'user', content: 'hi' }],
    maxTokens: DEFAULT_AUXILIARY_MAX_TOKENS, temperature: 0, metadata: {}, model: 'test-aux-model',
  })
})

test('auxiliary client supports asynchronous backends and preserves their usage accounting', async () => {
  const client = new AuxiliaryClient({ backend: async r => ({ text: `completed ${r.purpose}`, requestTokens: 12, responseTokens: 7 }) })
  await expect(client.call({ purpose: 'extract', messages: [{ role: 'user', content: 'body' }], maxTokens: 80 }))
    .resolves.toMatchObject({ text: 'completed extract', requestTokens: 12, responseTokens: 7 })
})

test('summarize renders messages under a compaction instruction and honors its budget', async () => {
  const { client, last } = capture()
  await expect(client.summarize([{ role: 'user', content: 'hi' }, { role: 'assistant', content: 'there' }], { budgetTokens: 42 })).resolves.toBe('S')
  expect(last()?.purpose).toBe('summarize')
  expect(last()?.maxTokens).toBe(42)
  expect(last()?.messages[0]).toMatchObject({ role: 'system', content: expect.stringContaining('Summarize') })
  expect(last()?.messages[1]).toMatchObject({ role: 'user', content: '[USER] hi\n[ASSISTANT] there' })
})

test('summarize preserves non-string content and rejects malformed message roles', async () => {
  const { client, last } = capture()
  await client.summarize([{ role: 'user', content: null }])
  expect(last()?.messages[1]).toMatchObject({ role: 'user', content: '[USER] null' })
  await expect(client.summarize([{ role: 7 } as unknown as AuxiliaryMessage])).rejects.toThrow('auxiliary message 0 role must be a string')
  await expect(client.summarize([null as unknown as AuxiliaryMessage])).rejects.toThrow('auxiliary message 0 must be an object')
  await expect(client.summarize(null as unknown as readonly AuxiliaryMessage[])).rejects.toThrow('auxiliary messages must be an array')
})

test('summary and title helpers use shared action/result grammar and disclose tool preview clipping', async () => {
  const { client, reqs } = capture()
  const messages = [
    { role: 'assistant', tool_calls: [{ id: 'r', name: 'ReadFile', input: { path: '/repo/a' } }] },
    { role: 'tool', tool_call_id: 'r', content: 'x'.repeat(2_100) },
    { role: 'tool', tool_call_id: 'orphan', content: '{"ok":false}' },
  ]
  await client.summarize(messages)
  await client.title(messages)
  const rendered = reqs[0]?.messages[1]?.content
  expect(reqs[1]?.messages[1]?.content).toBe(rendered)
  for (const s of [
    '[ACTION] ReadFile({"path":"/repo/a"}) call_id="r"', '[OBSERVATION] call_id="r" ',
    '[preview clipped by the renderer: showing 2000 of 2100 chars;', '[ERROR] call_id="orphan" {"ok":false}',
  ]) expect(rendered).toContain(s)
})

test('title strips display delimiters and extract preserves the caller instruction', async () => {
  const { client, reqs } = capture(r => (r.purpose === 'title' ? '  "My Cool Title"  ' : 'extracted'))
  await expect(client.title([{ role: 'user', content: 'hi' }])).resolves.toBe('My Cool Title')
  await expect(client.extract('body text', { instruction: 'Extract emails' })).resolves.toBe('extracted')
  expect(reqs[0]).toMatchObject({ purpose: 'title', maxTokens: 64 })
  expect(reqs[1]).toMatchObject({
    purpose: 'extract', messages: [{ role: 'system', content: 'Extract emails' }, { role: 'user', content: 'body text' }],
  })
})

test('summarize caps oversized transcripts with an explicit head+tail truncation marker', async () => {
  const { client, last } = capture()
  const middle = Array.from({ length: 200 }, (_, i) => ({ role: 'assistant', content: `turn ${i} ` + 'x'.repeat(2_000) }))
  await client.summarize([{ role: 'user', content: 'H'.repeat(10_000) }, ...middle, { role: 'user', content: 'T'.repeat(10_000) }])
  const rendered = last()?.messages[1]?.content
  expect(typeof rendered).toBe('string')
  const text = rendered as string
  expect(text.length).toBeLessThanOrEqual(MAX_RENDERED_TRANSCRIPT_CHARS)
  expect(text.length).toBeGreaterThan(MAX_RENDERED_TRANSCRIPT_CHARS / 2)
  expect(text).toContain('transcript truncated')
  expect(text.startsWith('[USER] ' + 'H'.repeat(100))).toBe(true)
  expect(text.endsWith('T'.repeat(100))).toBe(true)
  expect(text).not.toContain('turn 100')
})

test('short transcripts pass through to the auxiliary model unclipped', async () => {
  const { client, last } = capture()
  await client.summarize([{ role: 'user', content: 'small' }])
  expect(last()?.messages[1]).toMatchObject({ role: 'user', content: '[USER] small' })
})

test('every built-in helper tags its backend request with its own housekeeping source', async () => {
  const { client, reqs } = capture('ok')
  await client.summarize([{ role: 'user', content: 'hi' }])
  await client.title([{ role: 'user', content: 'hi' }])
  await client.extract('body', { instruction: 'Extract' })
  await client.summarize([{ role: 'user', content: 'hi' }], { querySource: 'tool_result_summary' })
  expect(reqs.map(r => r.querySource)).toEqual(['compaction', 'session_title', 'memory_extraction', 'tool_result_summary'])
  expect(reqs.every(r => r.querySource !== 'main')).toBe(true)
})

test('an auxiliary client cannot be configured or called as the main loop', async () => {
  expect(() => new AuxiliaryClient({ backend: () => 'x', defaultQuerySource: 'main' })).toThrow("must not be 'main'")
  const client = new AuxiliaryClient({ backend: () => 'x', defaultQuerySource: 'speculation' })
  expect(client.querySource).toBe('speculation')
  await expect(client.call({ purpose: 'draft', querySource: 'main', messages: [{ role: 'user', content: 'hi' }] })).rejects.toThrow("must not be 'main'")
  await expect(client.call({ purpose: 'draft', messages: [] })).resolves.toMatchObject({ querySource: 'speculation' })
})

test('backend failures propagate without a fallback response', async () => {
  const client = new AuxiliaryClient({ backend: () => { throw new Error('backend unavailable') } })
  await expect(client.summarize([{ role: 'user', content: 'x' }])).rejects.toThrow('backend unavailable')
})
