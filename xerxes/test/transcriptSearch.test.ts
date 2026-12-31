// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { TranscriptSearchIndex, extractSearchableText, scanTranscript } from '../src/session/transcriptSearch.js'

test('search spans sessions, requires every term, and answers newest first', () => {
  const index = new TranscriptSearchIndex()
  index.index({ sessionId: 'aaaaaaaa', updatedAt: '2026-07-01T00:00:00.000Z', title: 'older work', messages: [{ role: 'user', content: 'please fix the retry backoff in the daemon' }, { role: 'assistant', content: 'the backoff is exponential' }] })
  index.index({ sessionId: 'bbbbbbbb', updatedAt: '2026-07-20T00:00:00.000Z', title: 'newer work', messages: [{ role: 'user', content: 'the retry backoff regressed again' }, { role: 'assistant', content: 'unrelated answer about colors' }] })

  const hits = index.search('retry backoff')
  expect(hits.map(h => [h.sessionId, h.messageIndex])).toEqual([['bbbbbbbb', 0], ['aaaaaaaa', 0]])
  expect(hits[0]).toMatchObject({ role: 'user', title: 'newer work' })
  expect(hits[0]?.excerpt).toContain('retry backoff regressed')
  expect(index.search('backoff')).toHaveLength(3)
  expect(index.search('backoff nonexistentterm')).toEqual([])
  expect(index.search('   ')).toEqual([])
})

test('a scoped or capped search stays within its bounds', () => {
  const index = new TranscriptSearchIndex()
  index.index({ sessionId: 'aaaaaaaa', updatedAt: '2026-07-01T00:00:00.000Z', messages: Array.from({ length: 12 }, () => ({ role: 'user', content: 'marker text' })) })
  index.index({ sessionId: 'bbbbbbbb', updatedAt: '2026-07-02T00:00:00.000Z', messages: [{ role: 'user', content: 'marker text' }] })
  expect(index.search('marker').map(h => h.sessionId)).toEqual(['bbbbbbbb', 'aaaaaaaa', 'aaaaaaaa', 'aaaaaaaa', 'aaaaaaaa', 'aaaaaaaa'])
  expect(index.search('marker', { limit: 2 })).toHaveLength(2)
  expect(index.search('marker', { sessionId: 'bbbbbbbb', perSession: 20 })).toHaveLength(1)
})

test('an unrecognized row indexes as empty and is counted rather than serialized', () => {
  const index = new TranscriptSearchIndex()
  index.index({ sessionId: 'aaaaaaaa', updatedAt: '2026-07-01T00:00:00.000Z', messages: [{ role: 'user', content: 'plain text row' }, { role: 'user', content: 42 }, { role: 'tool', content: { unexpected: 'record shape' } }, 'not a message at all'] })
  expect(index.stats()).toEqual({ indexedMessages: 4, searchableMessages: 1, sessions: 1, truncatedMessages: 0, unrecognizedMessages: 3 })
  expect(index.search('unexpected')).toEqual([])
  expect(index.search('role')).toEqual([])
  expect(index.search('plain text')).toHaveLength(1)
})

test('typed blocks without text are understood; shapeless blocks are not', () => {
  expect(extractSearchableText({ role: 'assistant', content: 'hello' })).toEqual({ recognized: true, text: 'hello' })
  expect(extractSearchableText({ role: 'assistant', content: [{ type: 'text', text: 'visible answer' }, { type: 'tool_use', name: 'ReadFile', input: { path: 'a.txt' } }, 'raw string part'] })).toEqual({ recognized: true, text: 'visible answer\nraw string part' })
  expect(extractSearchableText({ role: 'assistant', content: [{ noTypeNoText: true }] })).toEqual({ recognized: false, text: '' })
  expect(extractSearchableText({ role: 'assistant', tool_calls: [] })).toEqual({ recognized: true, text: '' })
  expect(extractSearchableText({ role: 'user', text: 'display text' })).toEqual({ recognized: true, text: 'display text' })
  expect(extractSearchableText({ role: 'user', text: 99 })).toEqual({ recognized: false, text: '' })
})

test('re-indexing replaces a session and removal drops it entirely', () => {
  const index = new TranscriptSearchIndex()
  index.index({ sessionId: 'aaaaaaaa', updatedAt: '2026-07-01T00:00:00.000Z', messages: [{ role: 'user', content: 'first revision' }] })
  index.index({ sessionId: 'aaaaaaaa', updatedAt: '2026-07-02T00:00:00.000Z', messages: [{ role: 'user', content: 'second revision' }] })
  expect(index.search('first')).toEqual([])
  expect(index.search('second')).toHaveLength(1)
  expect(index.has('aaaaaaaa')).toBe(true)
  expect(index.remove('aaaaaaaa')).toBe(true)
  expect(index.remove('aaaaaaaa')).toBe(false)
  expect(index.stats().sessions).toBe(0)
})

test('background indexing answers at once, extends a grown chat, and rebuilds an edited one', async () => {
  const index = new TranscriptSearchIndex(), chat = Array.from({ length: 5_000 }, (_, i) => ({ role: 'user', content: `line ${i} marker` }))
  const show = () => index.search('marker', { sessionId: 'aaaaaaaa', perSession: 9_999, limit: 9_999 }).length
  index.indexSoon({ sessionId: 'aaaaaaaa', messages: chat })
  expect(index.has('aaaaaaaa')).toBe(true)
  expect(show()).toBe(5_000)

  chat.push({ role: 'assistant', content: 'one more marker' })
  index.indexSoon({ sessionId: 'aaaaaaaa', messages: chat, title: 'renamed' })
  chat.push({ role: 'user', content: 'written after the snapshot marker' })
  expect(show()).toBe(5_001)
  expect(index.search('one more')[0]).toMatchObject({ messageIndex: 5_000, role: 'assistant', title: 'renamed' })
  expect(index.stats()).toMatchObject({ indexedMessages: 5_001, searchableMessages: 5_001 })

  index.indexSoon({ sessionId: 'aaaaaaaa', messages: [{ role: 'user', content: 'compacted' }] })
  await Bun.sleep(20)
  expect(show()).toBe(0)
  expect(index.stats().indexedMessages).toBe(1)

  index.indexSoon({ sessionId: 'aaaaaaaa', messages: chat })
  expect(index.remove('aaaaaaaa')).toBe(true)
  await Bun.sleep(20)
  expect(index.has('aaaaaaaa')).toBe(false)
})

test('an over-long message is truncated visibly rather than silently', () => {
  const index = new TranscriptSearchIndex()
  index.index({ sessionId: 'aaaaaaaa', updatedAt: '2026-07-01T00:00:00.000Z', messages: [{ role: 'user', content: `${'a '.repeat(9_000)}needleatend` }] })
  expect(index.stats().truncatedMessages).toBe(1)
  expect(index.search('needleatend')).toEqual([])
})

test('scanning a saved chat finds what the index would, and lets other work run', async () => {
  const messages = [{ role: 'user', content: 'fix the Retry backoff' }, { role: 'assistant', content: 'retrying backoffs is not a whole-word match' }, { role: 'tool', content: 42 }, { role: 'user', content: 'backoff, then retry' }, ...Array.from({ length: 40_000 }, () => ({ role: 'tool', content: 'filler text '.repeat(40) }))]
  const document = { sessionId: 'aaaaaaaa', title: 'saved', updatedAt: '2026-07-01T00:00:00.000Z', messages }, index = new TranscriptSearchIndex()
  index.index(document)
  let ticks = 0; const timer = setInterval(() => { ticks += 1 }, 1)
  const { hits, stats } = await scanTranscript(document, 'retry BACKOFF')
  clearInterval(timer)
  expect(ticks).toBeGreaterThan(0)
  expect(hits.map(h => h.messageIndex)).toEqual([0, 3])
  expect(hits).toEqual([...index.search('retry BACKOFF')])
  expect(stats).toEqual(index.stats())
  expect((await scanTranscript(document, 'backoff', { limit: 1 })).hits).toHaveLength(1)
  expect((await scanTranscript(document, '  ')).hits).toEqual([])
})
