// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { HeadroomResult, compressToolResult } from '../src/context/headroom.js'
import { estimateContextTokens, estimateRequestOverheadTokens, requestScaffoldingMessages } from '../src/context/windowUsage.js'

test('headroom compresses large JSON while retaining error-bearing samples within its conservative cap', () => {
  const payload: Array<Record<string, unknown>> = Array.from({ length: 50 }, (_, id) => ({ id, status: 'ok', payload: 'x'.repeat(120) }))
  payload.push({ id: 99, error: 'boom', traceback: 'frame\n'.repeat(80) })
  const res = compressToolResult('JSONProcessor', JSON.stringify(payload), { maxChars: 900 })
  expect(res).toBeInstanceOf(HeadroomResult)
  expect(res).toMatchObject({ contentType: 'json' })
  expect(res.originalChars).toBeGreaterThan(res.compressedChars)
  expect(res.compressed).toContain('boom')
  expect(res.compressed).toContain('omitted')
  expect(res.compressed.length).toBeLessThanOrEqual(900)
  expect(res.metadataLine()).toContain('json preview:')
})

test('headroom routes unified diffs, search matches, logs, and binary-like content to specialized previews', () => {
  const diffLines: string[] = []
  for (let f = 0; f < 14; f++) {
    diffLines.push(`diff --git a/src/file_${f}.ts b/src/file_${f}.ts`, `--- a/src/file_${f}.ts`, `+++ b/src/file_${f}.ts`)
    for (let h = 0; h < 8; h++) diffLines.push(`@@ -${h * 10},6 +${h * 10},6 @@`, ' context before', `-old value ${f}-${h}`, `+new value ${f}-${h}`, ' context after')
  }
  const diff = compressToolResult('exec_command', diffLines.join('\n'), { maxChars: 1_800 })
  expect(diff).toMatchObject({ contentType: 'diff' })
  for (const s of ['Xerxes headroom diff preview', 'diff --git a/src/file_0.ts b/src/file_0.ts', 'hunks omitted']) expect(diff.compressed).toContain(s)
  expect(diff.compressed.length).toBeLessThanOrEqual(1_800)

  const search = compressToolResult('GrepTool', Array.from({ length: 5 }, (_, f) => Array.from({ length: 12 }, (_, l) => `src/module_${f}.ts:${l}:export const value = ${l}`)).flat().join('\n'), { maxChars: 1_200 })
  expect(search).toMatchObject({ contentType: 'search' })
  expect(search.compressed).toContain('Xerxes headroom search preview')
  expect(search.compressed).toContain('more matches in this file')

  const logLines = Array.from({ length: 120 }, (_, i) => `INFO build line ${i}`)
  logLines[70] = 'ERROR tests/test_runtime.ts::test_case failed'
  logLines[71] = 'Traceback (most recent call last):'
  logLines.push('FAILED tests/test_runtime.ts::test_case - AssertionError', '1 failed, 200 passed in 12.34s')
  const log = compressToolResult('exec_command', logLines.join('\n'), { maxChars: 1_100 })
  expect(log).toMatchObject({ contentType: 'log' })
  for (const s of ['ERROR tests/test_runtime.ts::test_case failed', '1 failed, 200 passed', 'log lines omitted']) expect(log.compressed).toContain(s)

  const binary = compressToolResult('read_binary', 'a\u0000b', { maxChars: 600 })
  expect(binary).toMatchObject({ contentType: 'binary' })
  expect(binary.compressed).toContain('Binary-like')
})

test('window usage counts provider scaffolding separately and includes it in live request estimates', () => {
  const toolSchemas = [{ name: 'BigTool', description: 'large schema '.repeat(100), input_schema: { type: 'object', properties: { value: { type: 'string' } } } }]
  const systemPrompt = 'system prompt '.repeat(20), messages = [{ role: 'user', content: 'short prompt' }]
  const scaffolding = requestScaffoldingMessages({ systemPrompt, toolSchemas })
  expect(scaffolding).toHaveLength(2)
  expect(scaffolding[1]?.content).toContain('[available tool schemas]')
  expect(estimateRequestOverheadTokens({ model: 'gpt-4o', systemPrompt, toolSchemas })).toBeGreaterThan(0)
  expect(estimateContextTokens(messages, { model: 'gpt-4o', systemPrompt, toolSchemas })).toBeGreaterThan(estimateContextTokens(messages, { model: 'gpt-4o' }))
  expect(estimateContextTokens([], { model: 'gpt-4o' })).toBe(0)
})

test('window usage counts transcript system messages without guessing their provenance', () => {
  const systemPrompt = 'generated daemon bootstrap', callerSystem = 'caller-owned system instruction'
  expect(estimateContextTokens([{ role: 'system', content: systemPrompt }, { role: 'system', content: callerSystem }, { role: 'user', content: 'continue' }], { model: 'gpt-4o', systemPrompt }))
    .toBeGreaterThan(estimateContextTokens([{ role: 'system', content: callerSystem }, { role: 'user', content: 'continue' }], { model: 'gpt-4o', systemPrompt }))
})
