// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import type { LlmClient, LlmDelta, TokenUsage } from '../src/llms/client.js'
import { createAgentState } from '../src/streaming/events.js'
import { runTurn } from '../src/streaming/loop.js'

/** One reply that is stopped once `stopAfter` pieces have arrived. */
async function stopped(pieces: readonly LlmDelta[], stopAfter: number) {
  const stop = new AbortController(), counted: (TokenUsage & { model: string })[] = []
  const llm: LlmClient = { async *stream() {
    for (const [i, piece] of pieces.entries()) { if (i === stopAfter) { stop.abort(); stop.signal.throwIfAborted() } yield piece }
  } }
  let reason: string | undefined
  for await (const event of runTurn({ model: 'bonsai', state: createAgentState(), userMessage: 'Read the letters '.repeat(40) }, { llm, unfinishedReply: u => counted.push(u) }, stop.signal)) if (event.type === 'turn_done') reason = event.reason
  return { counted, reason }
}

test('the work of a stopped reply is counted: the prompt it read and what it had written', async () => {
  const { counted, reason } = await stopped([{ thinking: 'a'.repeat(400) }, { content: 'b'.repeat(200) }, { content: 'c' }], 2)
  expect(reason).toBe('aborted'); expect(counted).toHaveLength(1)
  expect(counted[0]).toMatchObject({ model: 'bonsai', outputTokens: 150 }); expect(counted[0]!.inputTokens).toBeGreaterThan(100)
})

test('what the provider had reported is used as it is', async () => {
  const { counted } = await stopped([{ usage: { inputTokens: 9, outputTokens: 1, cacheReadTokens: 5_000 } }, { content: 'b'.repeat(200) }, { content: 'c' }], 2)
  expect(counted).toEqual([{ model: 'bonsai', inputTokens: 9, outputTokens: 50, cacheReadTokens: 5_000 }])
})

test('a reply that finished, or never began, adds nothing', async () => {
  expect((await stopped([{ content: 'done', usage: { inputTokens: 9, outputTokens: 1 } }], 5)).counted).toEqual([])
  expect((await stopped([{ content: 'never' }], 0)).counted).toEqual([])
})
