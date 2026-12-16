// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { messageTokenStats } from '../src/context/tokenCounter.js'

const call = (id: string, args: Record<string, unknown> = { operation: 'analyze', file_path: 'sample.csv' }) => ({
  id, type: 'function', function: { name: 'CSVProcessor', arguments: args },
})

// A fresh root forces a cold estimate, retaining the actual nested values (including holes).
function checkMutation(message: Record<string, unknown>, mutate: () => void): void {
  const previous = messageTokenStats(message)
  expect(messageTokenStats(message)).toBe(previous)
  mutate()
  const next = messageTokenStats(message)
  expect(next).not.toBe(previous)
  expect(next).toEqual(messageTokenStats({ ...message }))
}

test('rehydrated statistics validate the new root and stay bound to it, not to the prior message', () => {
  const prior = { role: 'user', content: 'first', origin: 'human' }
  const original = messageTokenStats(prior)
  const next = { ...prior }
  expect(messageTokenStats(next, prior)).toBe(original)
  prior.content = 'unrelated'.repeat(100)
  expect(messageTokenStats(next)).toBe(original)
  checkMutation(next, () => { next.content = 'a different request'.repeat(40) })

  const current = messageTokenStats(next)
  for (const changed of [
    { ...next, content: 'replacement' },
    { origin: next.origin, role: next.role, content: next.content },
    { ...next, get content() { return next.content } },
    { ...next, type: 'input_image' },
  ]) {
    const stats = messageTokenStats(changed, next)
    expect(stats).not.toBe(current)
    expect(stats).toEqual(messageTokenStats({ ...changed }))
  }
})

test('rehydration checks shared tool calls and arguments even when every root field still matches', () => {
  const args = { query: 'before' }
  const prior = { role: 'assistant', content: '', tool_calls: [call('a', args)] }
  const original = messageTokenStats(prior)
  const restored = { ...prior }
  expect(messageTokenStats(restored, prior)).toBe(original)
  args.query = '漢'.repeat(100)
  const next = { ...restored }
  const refreshed = messageTokenStats(next, restored)
  expect(refreshed).not.toBe(original)
  expect(refreshed).toEqual(messageTokenStats({ ...next }))
  expect(messageTokenStats(next)).toBe(refreshed)
  Object.defineProperty(args, 'query', { enumerable: true, get: () => 'new' })
  const accessor = { ...next }
  expect(messageTokenStats(accessor, next)).toEqual(messageTokenStats({ ...next }))
  expect(messageTokenStats(accessor)).not.toBe(messageTokenStats(accessor))
})

test('scalar tool arguments re-use stats but invalidate on ordered keys, values, field types and replacement', () => {
  const args: Record<string, unknown> = { operation: 'analyze', file_path: 'sample.csv', size: 12, flag: true, extra: null }
  const first = call('one', args), calls = [first, call('two')]
  const m = { role: 'assistant', content: '', tool_calls: calls }
  checkMutation(m, () => { args.file_path = '漢'.repeat(100) })
  checkMutation(m, () => { args.size = '12' })
  checkMutation(m, () => { delete args.operation; args.operation = 'analyze' })
  checkMutation(m, () => { args.newKey = false })
  checkMutation(m, () => { delete args.flag })
  checkMutation(m, () => { first.type = 'image' })
  expect(messageTokenStats(m).images).toBe(1)
  checkMutation(m, () => { first.type = 'function' })
  checkMutation(m, () => { args.type = 'input_image' })
  expect(messageTokenStats(m).images).toBe(1)
  checkMutation(m, () => { delete args.type })
  checkMutation(m, () => { first.function.arguments = { ...args } })
  checkMutation(m, () => { first.function = { ...first.function } })
  checkMutation(m, () => { first.function.name = 'Other' })
  checkMutation(m, () => { calls.reverse() })
  checkMutation(m, () => { calls[0] = { ...calls[0]! } })
  checkMutation(m, () => { calls.pop() })
  checkMutation(m, () => { m.tool_calls = [...calls] })
})

test('added tool names use bounded string snapshots, never array identity alone', () => {
  const names = ['ReadFile', 'CSVProcessor']
  const m = { role: 'tool', content: 'search result', added_tool_names: names }
  checkMutation(m, () => { names.reverse() })
  checkMutation(m, () => { names[0] = 'WriteFile' })
  checkMutation(m, () => { names.push('GrepTool') })
  checkMutation(m, () => { m.added_tool_names = [...names] })
  checkMutation(m, () => { delete m.added_tool_names[1] })
  expect(messageTokenStats(m)).not.toBe(messageTokenStats(m))
})

test('content checks include type, nested image URL, new fields, and parallel tool calls', () => {
  const part = { type: 'image_url', image_url: { url: 'https://example.org/a' } }
  const m = { role: 'assistant', content: [part], tool_calls: [call('one')] }
  checkMutation(m, () => { part.image_url.url += '/b' })
  checkMutation(m, () => { part.image_url = { ...part.image_url } })
  checkMutation(m, () => { part.type = 'text' })
  expect(messageTokenStats(m).images).toBe(0)
  checkMutation(m, () => { Object.assign(part, { text: 'caption' }) })
  checkMutation(m, () => { m.tool_calls[0]!.function.arguments.operation = 'list' })
  checkMutation(m, () => { m.content.length = 0 })
})

test('warm snapshots reject fields and array entries changed into getters even if they return the old value', () => {
  const args = { query: 'a' }, names = ['ToolSearchTool']
  const m = { role: 'assistant', content: 'hello', tool_calls: [call('a', args)], added_tool_names: names }
  for (const [object, key, value] of [[args, 'query', args.query], [names, 0, names[0]], [m, 'content', m.content]] as const) {
    checkMutation(m, () => { Object.defineProperty(object, key, { configurable: true, enumerable: true, get: () => value }) })
    expect(messageTokenStats(m)).not.toBe(messageTokenStats(m))
    Object.defineProperty(object, key, { configurable: true, enumerable: true, value })
  }
})

test('complex, oversized and non-data inputs bypass snapshots, including transitions from cached data', () => {
  const args: Record<string, unknown> = { query: 'start' }
  const m = { role: 'assistant', tool_calls: [call('a', args)] }
  const nested = { type: 'text', text: 'not an image' }
  checkMutation(m, () => { args.query = [nested] })
  nested.type = 'image'
  expect(messageTokenStats(m).images).toBe(1)
  for (const message of [m, { added_tool_names: Array(25).fill('tool') }, { added_tool_names: [123] },
    { tool_calls: [call('many', Object.fromEntries(Array.from({ length: 17 }, (_, i) => [i, i])))] },
    { tool_calls: [call('accessor', { get query() { return 'dynamic' } })] },
    { tool_calls: [call('custom', { toJSON: () => 'custom text' })] },
  ]) expect(messageTokenStats(message)).not.toBe(messageTokenStats(message))
})
