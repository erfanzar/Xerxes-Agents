// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { ToolResultStorage, serializeToolResultPayload, sha1Short } from '../src/context/toolResultStorage.js'
import { withTempDir } from './support/tempWorkspace.js'

const refId = (value: string) => {
  const parsed = ToolResultStorage.parseRef(value)
  if (parsed === undefined) throw new Error('expected a tool-result reference')
  return parsed
}

test('tool-result storage retains small values inline and spills large text to a compatible reference', async () => {
  await withTempDir(dir => {
    const store = new ToolResultStorage(dir, { inlineLimit: 10 })
    expect(store.maybeStore('read_file', 'hello')).toBe('hello')
    expect(store.maybeStore('read_file', '😀')).toBe('😀')
    const ref = store.maybeStore('read_file', 'x'.repeat(100))
    expect(ToolResultStorage.isRef(ref)).toBe(true)
    expect(typeof ref).toBe('string')
    expect(ToolResultStorage.parseRef(ref as string)).toBe('read_file_' + sha1Short('x'.repeat(100)))
    expect(ref as string).toContain(':100:')
    expect(store.fetch(ref as string)).toBe('x'.repeat(100))
  })
})

test('tool-result storage reads JSON payloads back after LRU eviction and deduplicates identical results', async () => {
  await withTempDir(dir => {
    const store = new ToolResultStorage(dir, { inlineLimit: 10, lruSize: 2 })
    const data = { key: 'value'.repeat(100) }
    const first = store.maybeStore('structured', data) as string
    const repeated = store.maybeStore('structured', data) as string
    store.maybeStore('other_a', 'a'.repeat(100))
    store.maybeStore('other_b', 'b'.repeat(100))
    expect(first).toBe(repeated)
    expect(store.fetch(first)).toEqual(data)
    expect(store.listRefs()).toEqual([
      refId(store.maybeStore('other_a', 'a'.repeat(100)) as string),
      refId(store.maybeStore('other_b', 'b'.repeat(100)) as string),
      refId(first),
    ].sort())
  })
})

test('tool-result storage automatically prunes old spill files after writes', async () => {
  await withTempDir(dir => {
    const store = new ToolResultStorage(dir, { inlineLimit: 1, maxStoredResults: 2 })
    for (let i = 0; i < 5; i++) store.maybeStore('tool_' + i, 'payload_' + i)
    expect(store.listRefs()).toHaveLength(2)
  })
})

test('tool-result storage lists, prunes, and safely ignores missing references', async () => {
  await withTempDir(dir => {
    const store = new ToolResultStorage(dir, { inlineLimit: 1 })
    for (let i = 0; i < 5; i++) store.maybeStore('tool_' + i, 'payload_' + i)
    expect(store.listRefs()).toHaveLength(5)
    expect(store.prune(2)).toBe(3)
    expect(store.listRefs()).toHaveLength(2)
    expect(store.fetch('does_not_exist')).toBeUndefined()
    expect(ToolResultStorage.isRef('plain text')).toBe(false)
    expect(ToolResultStorage.parseRef('plain text')).toBeUndefined()
  })
})

test('tool-result payload serialization and input validation are explicit', () => {
  expect(serializeToolResultPayload({ key: 'value' })).toBe('{"key":"value"}')
  expect(() => new ToolResultStorage('')).toThrow('baseDirectory must be non-empty')
  expect(() => new ToolResultStorage('/tmp', { lruSize: 0 })).toThrow('lruSize must be a positive integer')
})

test('tool-result storage rejects session IDs that escape the configured base directory', () => {
  for (const sessionId of ['../outside', '/tmp/outside', '.']) {
    expect(() => new ToolResultStorage('/tmp/tool-results', { sessionId })).toThrow('sessionId must identify a directory within baseDirectory')
  }
})
