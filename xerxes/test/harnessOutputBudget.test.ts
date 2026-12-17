// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { spillToolResultPreview } from '../src/context/headroom.js'
import { extractSweWorkingSet } from '../src/context/sweWorkingSet.js'
import {
  DEFAULT_TOOL_RESULT_INLINE_LIMIT_CHARS, TOOL_RESULT_INLINE_BUDGET_CAP_CHARS, ToolResultStorage, toolResultInlineBudgetChars,
} from '../src/context/toolResultStorage.js'
import { boundedToolResultPreview, keepsToolResultInline, spillReadToolFor, toolResultPreviewChars } from '../src/daemon/turnRunner.js'
import { withTempDir } from './support/tempWorkspace.js'

const numbered = (n: number, prefix = 'line') => Array.from({ length: n }, (_, i) => `${prefix} ${i + 1} ${'x'.repeat(60)}`).join('\n')

test('inline budget is ~15% of the context window in chars, floored at 16k and capped at 100k', () => {
  expect(toolResultInlineBudgetChars(undefined)).toBe(DEFAULT_TOOL_RESULT_INLINE_LIMIT_CHARS)
  expect(toolResultInlineBudgetChars(0)).toBe(16_000)
  expect(toolResultInlineBudgetChars(8_000)).toBe(16_000)
  expect(toolResultInlineBudgetChars(128_000)).toBe(76_800)
  expect(toolResultInlineBudgetChars(200_000)).toBe(TOOL_RESULT_INLINE_BUDGET_CAP_CHARS)
  expect(toolResultInlineBudgetChars(1_000_000)).toBe(100_000)
  expect(toolResultPreviewChars(16_000)).toBe(8_000)
})

test('spill preview is capped at 16k chars however large the window is', () => {
  expect(toolResultPreviewChars(toolResultInlineBudgetChars(1_000_000))).toBe(16_000)
  expect(toolResultPreviewChars(toolResultInlineBudgetChars(128_000))).toBe(16_000)
  expect(toolResultPreviewChars(toolResultInlineBudgetChars(40_000))).toBe(12_000)
  const spill = spillToolResultPreview('exec_command', numbered(5_000), toolResultPreviewChars(toolResultInlineBudgetChars(1_000_000)))
  expect(spill.preview.length).toBeLessThanOrEqual(16_000)
  expect(spill.omittedLines).toBeDefined()
})

test('paging hint names the read tool the session actually has', () => {
  const def = (name: string) => ({ type: 'function', function: { name, description: '', parameters: { type: 'object', properties: {} } } }) as never
  expect(spillReadToolFor(undefined)).toBe('ReadFile')
  expect(spillReadToolFor([def('read_file')])).toBe('read_file')
  expect(spillReadToolFor([def('read_file'), def('ReadFile')])).toBe('ReadFile')
  expect(spillReadToolFor([def('GrepTool')])).toBe('ReadFile')
  const content = numbered(2_000)
  const spill = spillToolResultPreview('exec_command', content, 4_000)
  const range = spill.omittedLines!
  const coding = boundedToolResultPreview('exec_command', content, spill, '/tmp/spill.json', 'read_file')
  expect(coding).toContain(`call read_file with file_path="/tmp/spill.json" start_line=${range.first} end_line=${range.first + 399}`)
  expect(coding).not.toContain('ReadFile')
  const full = boundedToolResultPreview('exec_command', content, spill, '/tmp/spill.json')
  expect(full).toContain(`call ReadFile with file_path="/tmp/spill.json" offset=${range.first - 1} limit=400`)
  expect(full).not.toContain('start_line')
})

test('a 20k exec_command result stays inline on a 128k window but spills on an unknown window', () => {
  const out = 'y'.repeat(20_000)
  expect(keepsToolResultInline(out, toolResultInlineBudgetChars(128_000), 'exec_command')).toBe(true)
  expect(keepsToolResultInline(out, toolResultInlineBudgetChars(undefined), 'exec_command')).toBe(false)
})

test('ReadFile results (self-windowed, up to 40k) are never wrapped into a lossy preview', () => {
  const read = numbered(550) // ~37k chars, within ReadFile's 40k window
  expect(read.length).toBeGreaterThan(16_000)
  expect(keepsToolResultInline(read, toolResultInlineBudgetChars(undefined), 'ReadFile')).toBe(true)
  expect(keepsToolResultInline(read, toolResultInlineBudgetChars(undefined), 'read_file')).toBe(true)
  expect(keepsToolResultInline(read, toolResultInlineBudgetChars(undefined), 'GrepTool')).toBe(false)
  // Hard cap still applies to absurd payloads.
  expect(keepsToolResultInline('z'.repeat(150_000), 16_000, 'ReadFile')).toBe(false)
})

test('file-like output keeps the head, command output keeps the tail, with exact omitted line ranges', () => {
  const text = numbered(2_000)
  const head = spillToolResultPreview('GrepTool', text, 8_000)
  expect(head.mode).toBe('head')
  expect(head.preview.length).toBeLessThanOrEqual(8_000)
  expect(head.preview.startsWith('line 1 ')).toBe(true)
  expect(head.omittedLines?.first).toBeGreaterThan(80)

  const tail = spillToolResultPreview('exec_command', text, 8_000)
  expect(tail.mode).toBe('tail')
  expect(tail.preview.length).toBeLessThanOrEqual(8_000)
  expect(tail.preview.endsWith(`line 2000 ${'x'.repeat(60)}`)).toBe(true)
  const range = tail.omittedLines!
  expect(range.last).toBeLessThan(2_000 - 80)
  expect(tail.preview).toContain(`[... lines ${range.first}-${range.last} omitted`)
  const lines = tail.text.split('\n')
  // The lines adjacent to the marker are exactly the ones on either side of the omitted range.
  expect(tail.preview).toContain(`${lines[range.first - 2]}\n[... lines ${range.first}-${range.last}`)
  expect(tail.preview).toContain(`omitted (`)
  expect(tail.preview).toContain(`...]\n${lines[range.last]}`)
})

test('command JSON is rendered as stream text so the tail shows the end of stdout, and is paged from disk by line', async () => {
  const stdout = Array.from({ length: 3_000 }, (_, i) => i === 2_990 ? 'FAIL tests/foo.test.ts > adds numbers' : `ok ${i}`).join('\n') + '\n12 passed, 1 failed'
  const content = JSON.stringify({ command: ['bun', 'test'], cwd: '.', exitCode: 1, stdout, stderr: '', timedOut: false, truncated: false })
  const budget = toolResultInlineBudgetChars(undefined)
  expect(keepsToolResultInline(content, budget, 'exec_command')).toBe(false)
  await withTempDir(dir => {
    const spill = spillToolResultPreview('exec_command', content, 2_000)
    const store = new ToolResultStorage(dir, { inlineLimit: 0, sessionId: 's1' })
    const ref = ToolResultStorage.parseRef(store.maybeStore('exec_command', spill.text) as string)!
    const path = store.pathFor(ref)
    const envelope = boundedToolResultPreview('exec_command', content, spill, path)
    expect(envelope.startsWith('<persisted-output tool="exec_command"')).toBe(true)
    expect(envelope).toContain(`path=${JSON.stringify(path)}`)
    expect(envelope).toContain('kept="tail"')
    expect(envelope).toContain('FAIL tests/foo.test.ts')
    expect(envelope).toContain('12 passed, 1 failed')
    const range = spill.omittedLines!
    expect(envelope).toContain(`offset=${range.first - 1}`)
    expect(envelope).toContain(`file_path=${JSON.stringify(path)}`)
    const disk = readFileSync(path, 'utf8').split('\n')
    expect(disk[0]).toContain('"exitCode":1')
    expect(disk[1]).toBe('--- stdout ---')
    expect(disk[range.first - 1]).toBe(spill.text.split('\n')[range.first - 1]!)
  })
})

test('envelope without a retained file says so, and sweWorkingSet still unwraps the new envelope', () => {
  const content = numbered(1_000)
  const spill = spillToolResultPreview('exec_command', content, 4_000)
  expect(boundedToolResultPreview('exec_command', content, spill, undefined)).toContain('The full output was not retained.')
  const envelope = boundedToolResultPreview('exec_command', content, spill, '/tmp/spill.json')
  expect(envelope.split('\n').at(-2)).toMatch(/^The full output is on disk at the path above/)
  // Composes with the working-set extractor (it must not throw or treat the hint as a failure).
  const set = extractSweWorkingSet([
    { role: 'assistant', content: '', tool_calls: [{ id: 'c1', type: 'function', function: { name: 'exec_command', arguments: JSON.stringify({ cmd: 'bun', args: ['test'] }) } }] },
    { role: 'tool', tool_call_id: 'c1', name: 'exec_command', content: envelope },
  ] as never)
  expect(set).toBeDefined()
})
