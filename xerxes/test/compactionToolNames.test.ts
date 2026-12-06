// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { compressToolResult } from '../src/context/headroom.js'

const previewType = (name: string, lines: string[]) =>
  compressToolResult(name, lines.join('\n'), { maxChars: 512 }).contentType

test('analyze_code_structure symbol names are source, not log warnings', () => {
  const symbols = Array.from({ length: 45 }, (_, i) => `  • Class${i}`)
  expect(previewType('analyze_code_structure', ['Code Structure Analysis: example.ts', 'Classes (46):', ...symbols, '  • Timeout'])).toBe('text')
})

test('apply_diff returns the patched text, not diagnostics from running it', () => {
  const source = Array.from({ length: 50 }, (_, i) => `const line${i} = ${i};`)
  source[25] = 'const example = "Error: deliberately invalid";'
  expect(previewType('apply_diff', source)).toBe('text')
})

test('GrepTool matching diagnostic literals still gets a file-and-line search preview', () => {
  const matches = Array.from({ length: 45 }, (_, i) => `src/sample.ts:${i + 1}:const text${i} = "TypeError: missing";`)
  expect(previewType('GrepTool', matches)).toBe('search')
  expect(previewType('exec_command', matches)).toBe('log')
})
