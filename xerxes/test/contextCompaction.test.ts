// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'

import { COMPACTION_REFERENCE_PREFIX, COMPACTION_SUMMARY_MARKER, ContextCompressor, isCompactionSummaryMessage, naiveSummarizer } from '../src/context/index.js'
import { compactMessagesIfNeeded, compactionThresholdTokens, lazyCompactionCompletionPort, precompactArchivePathFor } from '../src/daemon/compactionRunner.js'
import type { LlmClient } from '../src/llms/client.js'
import { withTempDir } from './support/tempWorkspace.js'

const stubClient = (content: string, onClose?: () => void): LlmClient => ({
  complete: async () => ({ content, toolCalls: [] }),
  async *stream() { yield { content, finishReason: 'stop' } },
  ...(onClose ? { close: async () => onClose() } : {}),
}) as unknown as LlmClient

const COMPRESSOR_OPTS = { contextWindow: 100, protectFirst: 2, protectLast: 1, summarizer: naiveSummarizer, summaryMinTokens: 1, threshold: 0.1 } as const

function transcript(): Record<string, unknown>[] {
  const filler = 'word '.repeat(4_000)
  return [
    { role: 'user', content: `first request ${filler}` }, { role: 'assistant', content: `first answer ${filler}` },
    { role: 'user', content: 'second request' }, { role: 'assistant', content: 'second answer' },
    { role: 'user', content: 'third request' }, { role: 'assistant', content: 'third answer' },
  ]
}

test('a compressor summary carries a typed marker, not just its prefix', () => {
  const res = new ContextCompressor(COMPRESSOR_OPTS).compress([
    { role: 'system', content: 'system' }, { role: 'user', content: 'first' }, { role: 'user', content: 'middle '.repeat(100) }, { role: 'user', content: 'latest' },
  ])
  const summary = res.messages.find(m => m[COMPACTION_SUMMARY_MARKER] === true)
  expect(summary).toBeDefined()
  expect(String(summary?.content)).toStartWith(COMPACTION_REFERENCE_PREFIX)
  expect(isCompactionSummaryMessage(summary)).toBe(true)
})

test('an assistant turn quoting the summary marker is content, not a prior summary', () => {
  const quoted = { role: 'assistant', content: `${COMPACTION_REFERENCE_PREFIX}\n\nthe agent read an old summary back` }
  expect(isCompactionSummaryMessage(quoted)).toBe(false)
  const res = new ContextCompressor(COMPRESSOR_OPTS).compress([
    { role: 'system', content: 'system' }, quoted, { role: 'user', content: 'middle '.repeat(100) }, { role: 'user', content: 'latest' },
  ])
  expect(res.metadata.strategy).toBe('first-pass')
  expect(JSON.stringify(res.messages)).toContain('the agent read an old summary back')
})

test('a persisted summary without the marker is still recognised by its prefix', () => {
  const persisted = { role: 'user', content: `${COMPACTION_REFERENCE_PREFIX}\n\nearlier state` }
  expect(isCompactionSummaryMessage(persisted)).toBe(true)
  const res = new ContextCompressor(COMPRESSOR_OPTS).compress([
    { role: 'system', content: 'system' }, persisted, { role: 'user', content: 'middle '.repeat(100) }, { role: 'user', content: 'latest' },
  ])
  expect(res.metadata.strategy).toBe('iterative')
})

test('the shared threshold is a fraction of the prompt budget, and 0 disables it', () => {
  expect(compactionThresholdTokens(100_000, 0.9)).toBe(90_000)
  expect(compactionThresholdTokens(100_000, 0)).toBe(0)
  expect(compactionThresholdTokens(0, 0.9)).toBe(0)
  expect(compactionThresholdTokens(100_000, 4)).toBe(100_000)
})

test('a transcript under the threshold is left alone and costs no provider call', async () => {
  let calls = 0
  const outcome = await compactMessagesIfNeeded({ completion: () => { calls += 1; return 'summary' }, messages: [{ role: 'user', content: 'tiny' }], model: 'gpt-4', reason: 'auto-compact', thresholdTokens: 90_000 })
  expect(outcome.compacted).toBe(false)
  expect(calls).toBe(0)
})

test('compaction archives the transcript it replaces before returning it', () => withTempDir(async root => {
  const archivePath = precompactArchivePathFor(root, 'a1b2c3d4e5f6'), messages = transcript()
  const outcome = await compactMessagesIfNeeded({ archivePath, completion: () => 'THE SUMMARY', messages, model: 'gpt-4', reason: 'auto-compact', thresholdTokens: 1_000 })
  if (!outcome.compacted) throw new Error(`expected compaction, got ${outcome.reason}`)
  expect(JSON.stringify(outcome.messages)).toContain('THE SUMMARY')
  expect(outcome.stamp).toMatchObject({ archive_path: archivePath, reason: 'auto-compact' })
  expect(outcome.stamp.archive_error).toBeUndefined()
  expect(outcome.stamp.tokens_after).toBeLessThan(outcome.stamp.tokens_before)
  expect(outcome.stamp.messages_summarized).toBeGreaterThan(0)
  expect(Date.parse(outcome.stamp.compacted_at)).toBeGreaterThan(0)

  const record = JSON.parse((await readFile(archivePath, 'utf8')).trim()) as { messages: Record<string, unknown>[]; retained_messages: number; tokens_before: number }
  expect(record.messages).toEqual(messages)
  expect(record.tokens_before).toBe(outcome.stamp.tokens_before)
  const summaryIdx = outcome.messages.findLastIndex(m => m.xerxes_compaction_summary === true)
  expect(summaryIdx).toBeGreaterThanOrEqual(0)
  expect(record.retained_messages).toBe(outcome.messages.length - summaryIdx - 1)
  expect(record.retained_messages).toBeGreaterThan(0)
  expect(record.messages.slice(-record.retained_messages)).toEqual(outcome.messages.slice(summaryIdx + 1))
}, 'xerxes-precompact-'))

test('a second compaction appends rather than overwriting the first archive', () => withTempDir(async root => {
  const archivePath = precompactArchivePathFor(root, 'a1b2c3d4e5f6')
  for (const label of ['first pass', 'second pass']) {
    expect((await compactMessagesIfNeeded({ archivePath, completion: () => label, messages: [...transcript(), { role: 'user', content: label }], model: 'gpt-4', reason: 'auto-compact', thresholdTokens: 1_000 })).compacted).toBe(true)
  }
  const lines = (await readFile(archivePath, 'utf8')).trim().split('\n')
  expect(lines).toHaveLength(2)
  expect(lines[0]).toContain('first pass')
  expect(lines[1]).toContain('second pass')
}, 'xerxes-precompact-'))

test('an unwritable archive path aborts transcript replacement', () => withTempDir(async root => {
  const archivePath = join(root, 'not-a-directory.json', 'archive.jsonl')
  await Bun.write(join(root, 'not-a-directory.json'), '{}')
  const outcome = await compactMessagesIfNeeded({ archivePath, completion: () => 'THE SUMMARY', messages: transcript(), model: 'gpt-4', reason: 'compact', thresholdTokens: 1_000 })
  expect(outcome.compacted).toBe(false)
  if (outcome.compacted) throw new Error('archive failure must not replace the transcript')
  expect(outcome.reason).toBe('failed')
  expect(outcome.error).toBeTruthy()
}, 'xerxes-precompact-'))

test('a deferred compaction port does not build a client until a summary is actually requested', async () => {
  let constructed = 0
  const port = lazyCompactionCompletionPort(() => { constructed += 1; return stubClient('summary text') }, 'test-model')
  expect(constructed).toBe(0)
  await port.close()
  expect(constructed).toBe(0)
})

test('a deferred compaction port builds its client once and releases only what it built', async () => {
  let constructed = 0, closed = 0
  const port = lazyCompactionCompletionPort(() => { constructed += 1; return stubClient('summary text', () => { closed += 1 }) }, 'test-model')
  expect(await port.port({ prompt: 'first', maxTokens: 32, stream: false, temperature: 0 })).toBe('summary text')
  expect(await port.port({ prompt: 'second', maxTokens: 32, stream: false, temperature: 0 })).toBe('summary text')
  expect(constructed).toBe(1)
  await port.close()
  expect(closed).toBe(1)
})

test('a deferred compaction port reports an unconstructable provider without retrying construction', async () => {
  let attempts = 0
  const port = lazyCompactionCompletionPort(() => { attempts += 1; throw new Error('claude-code requires its dedicated adapter.') }, 'test-model')
  for (let i = 0; i < 3; i++) {
    await expect(port.port({ prompt: 'x', maxTokens: 32, stream: false, temperature: 0 })).rejects.toThrow('claude-code requires its dedicated adapter.')
  }
  expect(attempts).toBe(1)
  await port.close()
})
