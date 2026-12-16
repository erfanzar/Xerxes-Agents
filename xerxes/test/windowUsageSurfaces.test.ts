// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { stableLocaleJson } from '../src/context/shared.js'
import { ProviderTokenCounter, SmartTokenCounter, type TokenCountInput } from '../src/context/tokenCounter.js'
import { estimateContextTokens, requestScaffoldingMessages } from '../src/context/windowUsage.js'

const schema = (name: string, description = '検索 🧭') => ({
  type: 'function', function: { name, description, parameters: { type: 'object', properties: { 東京: { type: 'string' }, a: { enum: ['a', 'b'] } } } },
})

test('rebuilt arrays reuse an ordered readonly surface without sorting its schemas again', () => {
  let traversals = 0
  const first = new Proxy(schema('read'), { ownKeys(target) { traversals++; return Reflect.ownKeys(target) } })
  const second = schema('write')
  const seed = [first, second]
  const expected = requestScaffoldingMessages({ toolSchemas: seed })
  expect(traversals).toBeGreaterThan(0)
  const before = traversals
  expect(requestScaffoldingMessages({ toolSchemas: [...seed] })).toEqual(expected)
  expect(traversals).toBe(before)
})

test('surface refresh, replacement, reordering and eviction preserve exact scaffolding and provider-specific counts', () => {
  const first = schema('read'), second = schema('write'), tools = [first, second]
  const validate = (toolSchemas: typeof tools) => {
    const expected = toolSchemas.length ? [{ role: 'system', content: `[available tool schemas]\n${stableLocaleJson(toolSchemas)}` }] : []
    expect(requestScaffoldingMessages({ toolSchemas })).toEqual(expected)
    for (const model of ['google/gemini', 'openai/gpt']) {
      expect(estimateContextTokens([], { model, toolSchemas: [...toolSchemas] })).toBe(ProviderTokenCounter.countTokensForProvider(expected, undefined, model))
    }
  }
  validate(tools)
  validate(tools.reverse())
  tools[1] = schema('read', 'A different tool description'.repeat(20))
  validate(tools)
  tools.pop()
  validate(tools)
  tools.length = 0
  validate(tools)
  for (let i = 0; i < 12; i++) validate([first, schema(String(i))])
  validate([first, second])
})

test('rebuilt surfaces still pass exact canonical bytes to each custom counter', () => {
  const tools = [schema('inspect'), schema('inspect', 'replacement')]
  estimateContextTokens([], { model: 'google/test', toolSchemas: tools })
  const seen: TokenCountInput[] = []
  class Custom extends SmartTokenCounter {
    override countTokens(input: TokenCountInput): number { seen.push(input); return 42 }
  }
  const messages = [{ role: 'user', content: 'hello' }]
  const tokens = estimateContextTokens(messages, { model: 'openai/test', tokenCounter: new Custom(), toolSchemas: [...tools], systemPrompt: 'instructions' })
  expect(tokens).toBe(42)
  expect(seen).toEqual([[{ role: 'system', content: 'instructions' }, { role: 'system', content: `[available tool schemas]\n${stableLocaleJson(tools)}` }, ...messages]])
})
