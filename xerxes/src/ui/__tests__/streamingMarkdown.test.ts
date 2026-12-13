// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { describe, expect, it } from 'vitest'
import { fenceOpenAt, findStableBoundary, splitStreaming, splitStreamingRender, STREAMING_CHUNKS_EMPTY } from '../lib/streamingMarkdown.js'

describe('fenceOpenAt', () => {
  it.each([
    ['outside any fence', 'a\n\nb', 4, false],
    ['between an opening fence and its close', '```ts\ncode here\n', 16, true],
    ['once the fence closes', '```\ncode\n```\n', 13, false]
  ])('is %s', (_label, s, idx, expected) => expect(fenceOpenAt(s, idx)).toBe(expected))
})

describe('findStableBoundary', () => {
  it.each([
    ['returns -1 with no blank-line boundary', 'still typing the first paragraph', -1],
    ['finds the last blank-line boundary', 'para one\n\npara two in progress', 'para one\n\n'.length],
    ['refuses a boundary inside an open code fence', '```\nline one\n\nline two', -1],
    ['allows a boundary after a closed fence', '```\ncode\n```\n\nnext para', '```\ncode\n```\n\n'.length]
  ])('%s', (_label, text, expected) => expect(findStableBoundary(text)).toBe(expected))
})

describe('splitStreaming (monotonic)', () => {
  it.each([
    ['keeps everything unstable until first boundary', 'typing...', '', '', 'typing...'],
    ['freezes prefix once boundary appears', 'first block\n\nsecond', '', 'first block\n\n', 'second'],
    ['resets when text no longer starts with previous prefix', 'brand new turn', 'old prefix\n\n', '', 'brand new turn']
  ])('%s', (_label, text, prev, stablePrefix, unstableSuffix) => expect(splitStreaming(text, prev)).toEqual({ stablePrefix, unstableSuffix }))
  it('only advances the prefix, never retreats', () => {
    const s1 = splitStreaming('a\n\nb', '')
    expect(s1.stablePrefix).toBe('a\n\n')
    const s2 = splitStreaming('a\n\nb more text', s1.stablePrefix)
    expect(s2).toEqual({ stablePrefix: 'a\n\n', unstableSuffix: 'b more text' })
    expect(splitStreaming('a\n\nb more text\n\nc', s2.stablePrefix)).toEqual({ stablePrefix: 'a\n\nb more text\n\n', unstableSuffix: 'c' })
  })
})

describe('splitStreamingRender (render-ready chunks)', () => {
  it.each([
    ['keeps everything in the tail until first boundary', 'still typing', [], 'still typing', ''],
    ['strips trailing blank line from stabilized chunks', '# Heading\n\nnext', ['# Heading'], 'next', '# Heading\n\n'],
    ['keeps multi-block segments as one chunk with internal spacing', 'a\n\nb\n\nc', ['a\n\nb'], 'c', 'a\n\nb\n\n']
  ])('%s', (_label, input, chunks, tail, prefix) => {
    const r = splitStreamingRender(input, STREAMING_CHUNKS_EMPTY)
    expect(r.chunks).toEqual(chunks); expect(r.tail).toBe(tail); expect(r.state.prefix).toBe(prefix)
  })
  it('appends chunks monotonically across deltas without mutating prior chunks', () => {
    let state = STREAMING_CHUNKS_EMPTY
    const seen = ['para one', 'para one\n\npara tw', 'para one\n\npara two\n\n- a\n- b', 'para one\n\npara two\n\n- a\n- b\n\ntail'].map(d => {
      const r = splitStreamingRender(d, state); state = r.state; return [...r.chunks]
    })
    expect(seen).toEqual([[], ['para one'], ['para one', 'para two'], ['para one', 'para two', '- a\n- b']])
    expect(seen[2]![0]).toBe(seen[1]![0])
  })
  it('never splits inside an open code fence', () => {
    const mid = splitStreamingRender('intro\n\n```ts\nconst x = 1\n\nconst y = 2', STREAMING_CHUNKS_EMPTY)
    expect(mid.chunks).toEqual(['intro']); expect(mid.tail).toBe('```ts\nconst x = 1\n\nconst y = 2')
    const done = splitStreamingRender('intro\n\n```ts\nconst x = 1\n\nconst y = 2\n```\n\nafter', mid.state)
    expect(done.chunks).toEqual(['intro', '```ts\nconst x = 1\n\nconst y = 2\n```']); expect(done.tail).toBe('after')
  })
  it('resets cleanly when a new turn reuses the component', () => {
    const state = splitStreamingRender('old reply\n\nmore', STREAMING_CHUNKS_EMPTY).state
    expect(state.chunks).toEqual(['old reply'])
    const next = splitStreamingRender('new turn text', state)
    expect(next.chunks).toEqual([]); expect(next.tail).toBe('new turn text')
  })
  it('chunks joined with the tail reproduce the original buffer minus stripped boundaries', () => {
    const full = '# T\n\npara text\n\n- one\n- two\n\n```\ncode\n```\n\nlast', r = splitStreamingRender(full, STREAMING_CHUNKS_EMPTY)
    expect(r.chunks).toEqual(['# T\n\npara text\n\n- one\n- two\n\n```\ncode\n```']); expect(r.tail).toBe('last')
    expect(`${r.chunks.join('\n\n')}\n\n${r.tail}`).toBe(full)
  })
})
