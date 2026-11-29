// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import {
  compactMessagesIfNeeded,
  compactionCompletionPort,
  THINKING_SHED_MIN_SHARE,
  withoutEarlierTurnThinking,
} from '../src/daemon/compactionRunner.js'
import { createLlmClient } from '../src/llms/client.js'

const LONG_THINKING = 'Let me check every row again before I answer. '.repeat(400)

/** Two finished turns that each thought at length, then a new request. */
function thoughtfulHistory(): Record<string, unknown>[] {
  return [
    { role: 'user', content: 'fix expenses.csv' },
    { role: 'assistant', content: '', thinking: LONG_THINKING, tool_calls: [{ id: 'c1', type: 'function', function: { name: 'ReadFile', arguments: '{}' } }] },
    { role: 'tool', tool_call_id: 'c1', content: 'date,vendor\n2026-10-01,Amazn' },
    { role: 'assistant', content: 'Fixed the vendor names.', thinking: LONG_THINKING },
    { role: 'user', content: 'now make a one page pdf' },
    { role: 'assistant', content: '', thinking: 'Which PDF tools are installed?', tool_calls: [{ id: 'c2', type: 'function', function: { name: 'exec_command', arguments: '{}' } }] },
    { role: 'tool', tool_call_id: 'c2', content: 'pandoc not found' },
  ]
}

/** The same turns with tool output that dwarfs the thinking (under the shed-first share). */
function bulkyHistory(): Record<string, unknown>[] {
  return thoughtfulHistory().map(message => message.role === 'tool' ? { ...message, content: 'row '.repeat(40_000) } : message)
}

async function withArchive(run: (archivePath: string) => Promise<void>): Promise<void> {
  const directory = await mkdtemp(join(tmpdir(), 'xerxes-thinking-shed-'))
  try { await run(join(directory, 'abc12345.precompact.jsonl')) } finally { await rm(directory, { recursive: true, force: true }) }
}

test('earlier turns lose their thinking; the turn in progress keeps it', () => {
  const messages = thoughtfulHistory()
  const lighter = withoutEarlierTurnThinking(messages)
  expect(lighter).toHaveLength(messages.length)
  expect(lighter[1]).not.toHaveProperty('thinking')
  expect(lighter[3]).not.toHaveProperty('thinking')
  expect(lighter[3]!.content).toBe('Fixed the vendor names.')
  // After the latest user message: the model still reads its own reasoning back.
  expect(lighter[5]!.thinking).toBe('Which PDF tools are installed?')
  // Signed thinking (Anthropic) goes with its text.
  const signed = withoutEarlierTurnThinking([
    { role: 'user', content: 'a' },
    { role: 'assistant', content: 'b', thinking: 't', thinking_signature: 's' },
    { role: 'user', content: 'c' },
  ])
  expect(signed[1]).toEqual({ role: 'assistant', content: 'b' })
  // Nothing to drop: the same array, so callers can tell nothing changed.
  const plain = [{ role: 'user', content: 'a' }, { role: 'assistant', content: 'b' }, { role: 'user', content: 'c' }]
  expect(withoutEarlierTurnThinking(plain)).toBe(plain)
  const oneTurn = thoughtfulHistory().slice(0, 4)
  expect(withoutEarlierTurnThinking(oneTurn)).toBe(oneTurn)
})

test('automatic compaction drops earlier thinking instead of summarizing when that frees enough room', async () => {
  await withArchive(async archivePath => {
    const messages = thoughtfulHistory()
    let summaryCalls = 0
    const completion = async () => { summaryCalls += 1; return 'summary' }
    const outcome = await compactMessagesIfNeeded({ model: 'ternary-bonsai-2-27b', messages, reason: 'auto-compact', archivePath, maxContextTokens: 20_000, completion, deterministicFallback: true })
    if (!outcome.compacted) throw new Error(`expected a compaction: ${outcome.reason}`)
    expect(summaryCalls).toBe(0)
    expect(outcome.stamp).toMatchObject({ fallback: 'shed-thinking', messages_summarized: 0, reason: 'auto-compact' })
    expect(outcome.stamp.tokens_after).toBeLessThanOrEqual(outcome.stamp.tokens_before * (1 - THINKING_SHED_MIN_SHARE))
    expect(outcome.messages).toEqual([...withoutEarlierTurnThinking(messages)])
    // The original, thinking included, is archived before the swap.
    const archive = (await Bun.file(archivePath).text()).trim().split('\n').map(line => JSON.parse(line) as { reason: string; messages: unknown[] })
    expect(archive.at(-1)!.reason).toBe('auto-compact:shed-thinking')
    expect(archive.at(-1)!.messages).toEqual(messages)
  })
})

test('an explicit /compact, or thinking too small to matter, still writes a summary', async () => {
  await withArchive(async archivePath => {
    let summaryCalls = 0
    const completion = async () => { summaryCalls += 1; return 'The user asked for a PDF; pandoc is missing.' }
    // No deterministic steps on an explicit /compact: the person asked for a summary.
    await compactMessagesIfNeeded({ model: 'ternary-bonsai-2-27b', messages: bulkyHistory(), reason: 'compact', archivePath, maxContextTokens: 20_000, completion })
    expect(summaryCalls).toBeGreaterThan(0)

    summaryCalls = 0
    const outcome = await compactMessagesIfNeeded({ model: 'ternary-bonsai-2-27b', messages: bulkyHistory(), reason: 'auto-compact', archivePath, maxContextTokens: 20_000, completion, deterministicFallback: true })
    expect(summaryCalls).toBeGreaterThan(0)
    if (outcome.compacted) expect(outcome.stamp.fallback).toBeUndefined()
  })
})

test('a failed summary sheds earlier thinking even when there are few old tool outputs', async () => {
  await withArchive(async archivePath => {
    // Under the shed-first share: tool output dominates, so the summary runs first and fails.
    const messages = bulkyHistory()
    const failing = async () => { throw new Error('The operation timed out.') }
    const outcome = await compactMessagesIfNeeded({ model: 'ternary-bonsai-2-27b', messages, reason: 'auto-compact', archivePath, maxContextTokens: 20_000, completion: failing, deterministicFallback: true })
    if (!outcome.compacted) throw new Error(`fallback did not run: ${outcome.error}`)
    // Two tool results are all recent, so nothing but the earlier thinking could go, and the stamp says so.
    expect(outcome.stamp).toMatchObject({ fallback: 'shed-thinking', summary_error: 'The operation timed out.' })
    expect(outcome.messages[1]).not.toHaveProperty('thinking')
    expect(outcome.messages[5]!.thinking).toBe('Which PDF tools are installed?')
  })
})

test('the summary request turns a Bonsai model\'s thinking off', async () => {
  let seenBody: Record<string, unknown> = {}
  const client = createLlmClient('ternary-bonsai-2-27b', { provider: 'custom', base_url: 'http://127.0.0.1:9/v1', api_key: 'local' }, {
    fetchImplementation: (async (_url: string, init?: RequestInit) => {
      seenBody = JSON.parse(String(init?.body)) as Record<string, unknown>
      return new Response(
        'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"Summary."},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
        { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
      )
    }) as never,
  })
  const summary = await compactionCompletionPort(client, 'ternary-bonsai-2-27b')({ prompt: 'Summarize this conversation.', maxTokens: 1024, temperature: 0, stream: false })
  expect(summary).toBe('Summary.')
  expect(seenBody.chat_template_kwargs).toMatchObject({ enable_thinking: false })
})
