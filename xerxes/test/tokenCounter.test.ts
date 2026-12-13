// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { ProviderTokenCounter } from '../src/context/tokenCounter.js'

const estimate = (text: string, provider = 'openai') => ProviderTokenCounter.countTokensForProvider(text, provider)

test('pure-Latin inputs keep their exact legacy estimates', () => {
  for (const [input, expected] of [
    ['the quick brown fox jumps over the lazy dog', 11], ['{}'.repeat(500), 250], ['hello', 2],
    ['one two three four', 5], ['!!! ??? ...', 3], ['12345 678', 3], ['x'.repeat(2000), 500], ['', 0], ['   ', 1],
  ] as const) expect(estimate(input)).toBe(expected)
})

test('CJK text is estimated near 0.75 tokens per code point instead of one token per run', () => {
  const han = '漢'.repeat(720)
  expect(estimate(han)).toBe(Math.ceil(720 * 0.75))
  expect(estimate(han)).toBeGreaterThanOrEqual(486)
  expect(estimate(han)).toBeLessThanOrEqual(594)
  for (const ch of ['あ', 'ア', '한', '、', 'Ａ', '㐀', '豈']) expect(estimate(ch.repeat(100))).toBe(75)
})

test('mixed-script text combines the CJK contribution with the Latin remainder', () => {
  expect(estimate(`Hello ${'世'.repeat(100)} world`)).toBe(78)
  expect(estimate('你')).toBe(1)
  expect(estimate('a 你 b')).toBe(3)
})

test('provider adjustment and message serialization stay consistent for CJK payloads', () => {
  const han = '漢'.repeat(720)
  expect(ProviderTokenCounter.countTokensForProvider(han, 'google')).toBe(Math.ceil(540 * 1.1))
  const wrapped = ProviderTokenCounter.countTokensForProvider([{ role: 'user', content: han }], 'openai')
  expect(wrapped).toBeGreaterThanOrEqual(540)
  expect(wrapped).toBeLessThanOrEqual(545)
})

test('an image part is priced as one image, not as its base64 payload', () => {
  const data = 'iVBORw0KGgo'.repeat(30_000)
  const openai = [{ role: 'user', content: [{ type: 'text', text: 'what is on screen?' }, { type: 'image_url', image_url: { url: `data:image/png;base64,${data}` } }] }]
  const anthropic = [{ role: 'user', content: [{ type: 'image', source: { type: 'base64', media_type: 'image/png', data } }] }]
  const nested = [
    { role: 'tool', tool_call_id: 'shot', content: [{ type: 'image_url', image_url: { url: `data:image/png;base64,${data}` } }] },
    { role: 'assistant', content: 'done', meta: { parts: [{ type: 'image', data, mimeType: 'image/png' }] } },
  ]
  const textOnly = ProviderTokenCounter.countTokensForProvider([{ role: 'user', content: 'what is on screen?' }], 'openai')
  const withImage = ProviderTokenCounter.countTokensForProvider(openai, 'openai')
  expect(withImage).toBeGreaterThan(textOnly + 1_000)
  expect(withImage).toBeLessThan(textOnly + 2_000)
  expect(ProviderTokenCounter.countTokensForProvider(anthropic, 'anthropic')).toBeLessThan(2_000)
  expect(ProviderTokenCounter.countTokensForProvider(nested, 'openai')).toBeLessThan(4_000)
  expect(ProviderTokenCounter.messagesToText(openai)).not.toContain(data.slice(0, 64))
})
