// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import {
  ConfigurationError, ContextCompressor, CostTracker, QueryEngine, naiveSummarizer,
  type LlmClient,
} from '../src/index.js'
import { seedModelsDev } from './fixtures/modelsDev.js'
import { deferred } from './support/tempWorkspace.js'

seedModelsDev()

const replyLlm: LlmClient = { async *stream() { yield { content: 'A deliberately useful assistant response.' } } }
const usageLlm: LlmClient = {
  async *stream() { yield { content: 'A priced response.', usage: { inputTokens: 1_000, outputTokens: 500, cacheReadTokens: 100, cacheCreationTokens: 20 } } },
}

test('query engine applies an injected context compressor at its configured turn boundary', async () => {
  const engine = new QueryEngine({ llm: replyLlm }, {
    config: { compactAfterTurns: 2, model: 'configured-test-model' },
    contextCompressor: new ContextCompressor({ contextWindow: 1, threshold: 0.5, protectFirst: 1, protectLast: 1, summaryMinTokens: 1, summarizer: naiveSummarizer }),
  })
  await engine.submit('first context')
  await engine.submit('second context')
  expect(engine.config.permissionMode).toBe('accept-all')
  expect(engine.state.messages).toHaveLength(3)
  expect(engine.state.messages[1]).toMatchObject({ role: 'user', content: expect.stringContaining('CONTEXT COMPACTION') })
  expect(engine.state.metadata.lastCompaction).toMatchObject({ strategy: 'first-pass', compressed_count: 2 })
})

test('query engine rejects execution without an explicitly configured model', () => {
  expect(() => new QueryEngine({ llm: replyLlm })).toThrow(ConfigurationError)
  expect(() => new QueryEngine({ llm: replyLlm })).toThrow('select a provider model or pass an explicit model')
})

test('query engine serializes overlapping submissions and preserves cancellation while queued', async () => {
  const firstStarted = deferred<void>(), releaseFirst = deferred<void>()
  let calls = 0
  const llm: LlmClient = {
    async *stream() {
      const c = ++calls
      if (c === 1) { firstStarted.resolve(); await releaseFirst.promise }
      yield { content: `response-${c}`, usage: { inputTokens: c, outputTokens: c } }
    },
  }
  const tracker = new CostTracker({ now: () => new Date('2026-08-03T10:00:00.000Z') })
  const engine = new QueryEngine({ llm }, { config: { model: 'configured-test-model' }, costTracker: tracker })
  const first = engine.submit('first')
  await firstStarted.promise
  const second = engine.submit('second')
  const cancelled = new AbortController(), reason = new Error('cancel queued query')
  const third = engine.submit('third', cancelled.signal).catch(e => e as unknown)
  cancelled.abort(reason)
  await Bun.sleep(0)
  expect(calls).toBe(1)
  expect(engine.state.messages).toEqual([{ role: 'user', content: 'first' }])
  releaseFirst.resolve()
  expect(await first).toMatchObject({ prompt: 'first', output: 'response-1' })
  expect(await second).toMatchObject({ prompt: 'second', output: 'response-2' })
  expect(await third).toBe(reason)
  expect(calls).toBe(2)
  expect(engine.state.messages).toHaveLength(4)
  expect(engine.state.messages).toMatchObject([
    { role: 'user', content: 'first' }, { role: 'assistant', content: 'response-1' },
    { role: 'user', content: 'second' }, { role: 'assistant', content: 'response-2' },
  ])
  expect(tracker.events.map(e => e.label)).toEqual(['turn_1', 'turn_2'])
})

test('query engine records each completed provider turn in its session cost ledger', async () => {
  const tracker = new CostTracker({ now: () => new Date('2026-07-13T10:00:00.000Z') })
  const engine = new QueryEngine({ llm: usageLlm }, { config: { agentId: 'planner', model: 'gpt-4o' }, costTracker: tracker, sessionId: 'cost-session' })
  expect(await engine.submit('price this response')).toMatchObject({ inputTokens: 1_000, outputTokens: 500 })
  expect(tracker.asRecords()).toMatchObject([{
    model: 'gpt-4o', in_tokens: 1_000, out_tokens: 500, cache_read_tokens: 100, cache_creation_tokens: 20, session_id: 'cost-session', agent_id: 'planner',
  }])
  expect(engine.totalCost).toBeCloseTo(0.007625, 12)
})
