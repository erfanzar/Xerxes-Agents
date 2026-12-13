// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import {
  COMPACTION_REFERENCE_PREFIX, ContextCompressor, ProviderTokenCounter,
  naiveSummarizer, pruneToolResult, repairToolMessageSequence,
} from '../src/context/index.js'

test('token counting serializes tool_calls and other token-bearing message fields', () => {
  const base = [{ role: 'assistant', content: 'working' }]
  const withCalls = [{ role: 'assistant', content: 'working', tool_calls: [{ id: 'call-1', name: 'WriteFile', input: { path: 'big.ts', content: 'x'.repeat(2_000) } }] }]
  expect(ProviderTokenCounter.countTokensForProvider(withCalls, 'openai')).toBeGreaterThan(ProviderTokenCounter.countTokensForProvider(base, 'openai') + 400)
  const serialized = ProviderTokenCounter.messagesToText(withCalls)
  expect(serialized).toContain('tool_calls=')
  expect(serialized).toContain('call-1')
  const toolMsg = ProviderTokenCounter.messagesToText([{ role: 'tool', tool_call_id: 'call-1', name: 'WriteFile', content: 'done' }])
  expect(toolMsg).toContain('tool_call_id=call-1')
  expect(toolMsg).toContain('name=WriteFile')
  expect(ProviderTokenCounter.messagesToText([{ role: 'user', content: 'hello' }])).toBe('user: hello')
})

test('compressor returns an unchanged result when already under threshold with nothing pruned', () => {
  let calls = 0
  const messages = [{ role: 'system', content: 'system' }, { role: 'user', content: 'small question' }, { role: 'assistant', content: 'small answer' }, { role: 'user', content: 'latest' }]
  const res = new ContextCompressor({ contextWindow: 100_000, threshold: 0.75, protectFirst: 1, protectLast: 1, summarizer: () => { calls++; return 'summary' } }).compress(messages)
  expect(res).toMatchObject({ compressed: false, messages, tokensAfter: res.tokensBefore, compressedCount: 0 })
  expect(calls).toBe(0)
})

test('pre-pruning with a zero tail does not re-append the whole body', () => {
  const text = Array.from({ length: 100 }, (_, i) => `line-${i}`).join('\n')
  const res = pruneToolResult(text, { maxChars: 80, headLines: 2, tailLines: 0 })
  expect(res.pruned).toBe(true)
  const content = String(res.content)
  expect(content).toContain('line-0')
  expect(content).toContain('line-1')
  expect(content).toContain('98 lines omitted')
  expect(content).not.toContain('line-99')
  expect(content.length).toBeLessThan(text.length)

  const zeroHead = String(pruneToolResult(text, { maxChars: 80, headLines: 0, tailLines: 2 }).content)
  expect(zeroHead).not.toContain('line-0')
  expect(zeroHead).toContain('line-99')
  expect(zeroHead.length).toBeLessThan(text.length)
})

test('compressor output is provider-safe without caller-side tool-pair repair', () => {
  const res = new ContextCompressor({ contextWindow: 200, threshold: 0.1, protectFirst: 2, protectLast: 1, summaryMinTokens: 1, summarizer: naiveSummarizer }).compress([
    { role: 'system', content: 'system' },
    { role: 'assistant', content: '', tool_calls: [{ id: 'call-1', name: 'ReadFile', input: { path: 'a.ts' } }] },
    { role: 'tool', tool_call_id: 'call-1', name: 'ReadFile', content: 'middle result '.repeat(50) },
    { role: 'user', content: 'middle question '.repeat(50) },
    { role: 'tool', tool_call_id: 'orphan', name: 'GrepTool', content: 'orphan result' },
  ])
  expect(res.compressed).toBe(true)
  const idx = res.messages.findIndex(m => m.role === 'assistant')
  expect(idx).toBeGreaterThanOrEqual(0)
  expect(res.messages[idx + 1]).toMatchObject({ role: 'tool', tool_call_id: 'call-1', is_error: true })
  expect(res.messages.some(m => m.tool_call_id === 'orphan')).toBe(false)
  expect(repairToolMessageSequence(res.messages)).toEqual(res.messages)
})

test('compressor reports protectedFirst exactly for both prior-summary positions', () => {
  const prior = { role: 'user', content: `${COMPACTION_REFERENCE_PREFIX}\n\nearlier state` }
  const opts = { contextWindow: 100, threshold: 0.1, protectLast: 1, summaryMinTokens: 1, summarizer: naiveSummarizer } as const
  const make = () => [{ role: 'system', content: 'system' }, prior, { role: 'user', content: 'middle '.repeat(100) }, { role: 'user', content: 'latest' }]
  expect(new ContextCompressor({ ...opts, protectFirst: 2 }).compress(make())).toMatchObject({ metadata: { strategy: 'iterative' }, protectedFirst: 2 })
  expect(new ContextCompressor({ ...opts, protectFirst: 1 }).compress(make())).toMatchObject({ metadata: { strategy: 'iterative' }, protectedFirst: 1 })
})

test('token estimator weights punctuation runs and keeps the Google adjustment consistent', () => {
  const dense = ProviderTokenCounter.countTokensForProvider('{}'.repeat(500), 'openai')
  expect(dense).toBeLessThanOrEqual(600)
  expect(dense).toBeGreaterThanOrEqual(250)
  const prose = 'the quick brown fox jumps over the lazy dog', openai = ProviderTokenCounter.countTokensForProvider(prose, 'openai')
  expect(openai).toBeGreaterThan(0)
  expect(ProviderTokenCounter.countTokensForProvider(prose, 'google')).toBe(Math.ceil(openai * 1.1))
})
