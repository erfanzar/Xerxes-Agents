// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { compactMessagesIfNeeded } from '../src/daemon/compactionRunner.js'
import { shedToolResults } from '../src/context/toolResultPruner.js'
import { estimateContextTokens } from '../src/context/windowUsage.js'

const giantRound = (calls: number, resultChars: number): Array<Record<string, unknown>> => {
  const ids = Array.from({ length: calls }, (_, i) => `call_${i}`)
  return [
    { role: 'user', content: 'Review the source and update the README.' },
    { role: 'assistant', content: '', tool_calls: ids.map((id, i) => ({ id, type: 'function', function: { name: 'ReadFile', arguments: JSON.stringify({ path: 'core.py', offset: i }) } })) },
    ...ids.map((id, i) => ({ role: 'tool', tool_call_id: id, content: `line ${i}\n` + 'x'.repeat(resultChars) })),
    { role: 'user', content: 'Continue' },
    { role: 'user', content: 'continue' },
  ]
}

test('a round larger than the window is compacted by shedding its oldest results, without a summary call', async () => {
  const messages = giantRound(400, 6_000)
  const before = estimateContextTokens(messages, { model: 'claude-code/opus' })
  let summaryCalls = 0
  const outcome = await compactMessagesIfNeeded({
    model: 'claude-code/opus', messages, reason: 'test', maxContextTokens: 64_000,
    completion: async () => { summaryCalls++; return { content: 'summary' } },
  })
  expect(before).toBeGreaterThan(400_000)
  expect(outcome.compacted).toBe(true)
  if (!outcome.compacted) return
  expect(estimateContextTokens(outcome.messages, { model: 'claude-code/opus' })).toBeLessThanOrEqual(64_000)
  expect(summaryCalls).toBe(0)
  const results = outcome.messages.filter(m => m.role === 'tool')
  expect(results.map(m => m.tool_call_id)).toEqual(Array.from({ length: 400 }, (_, i) => `call_${i}`))
  expect(outcome.messages.filter(m => m.role === 'user').map(m => m.content)).toEqual(['Review the source and update the README.', 'Continue', 'continue'])
  expect(String(results.at(-1)!.content)).toStartWith('line 399')
  // The shed marker now also says how to recover the result (here a session_search query from tool name + path).
  expect(String(results[0]!.content)).toMatch(/^\[result omitted to fit the context window \([\d,]+ characters\); recover it with session_search query "ReadFile core\.py"\]$/)
})

test('shedding stops once the conversation fits and never touches the newest results', () => {
  const messages = giantRound(20, 4_000)
  const count = (list: readonly Record<string, unknown>[]) => list.reduce((t, m) => t + JSON.stringify(m).length, 0)
  const budget = count(messages) - 4 * 4_000 + 1_000
  const shed = shedToolResults(messages, { budgetTokens: budget, keepRecent: 8, count })
  expect(shed.shedCount).toBe(4)
  expect(count(shed.messages)).toBeLessThanOrEqual(budget)
  const contents = shed.messages.filter(m => m.role === 'tool').map(m => String(m.content))
  expect(contents.slice(0, 4).every(t => t.startsWith('[result omitted'))).toBe(true)
  expect(contents.slice(4).every(t => t.startsWith('line '))).toBe(true)
  expect(shedToolResults(messages, { budgetTokens: Number.MAX_SAFE_INTEGER, keepRecent: 8, count }).shedCount).toBe(0)
})
