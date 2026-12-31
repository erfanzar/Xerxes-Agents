// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { factoryReviewParts } from '../src/daemon/factoryPatch.js'

const header = 'diff --git a/file b/file\n'
function edit(name: string, lines: number, content: string): string {
  return `diff --git a/${name} b/${name}\nindex abc1234..def5678 100644\n--- a/${name}\n+++ b/${name}\n@@ -1 +1,${lines} @@\n-old\n${`+${content}\n`.repeat(lines)}`
}

function split(diff: string): string[] {
  const parts = factoryReviewParts(diff)
  expect(parts.join('') === diff).toBe(true)
  expect(parts.length).toBeGreaterThan(1)
  for (const part of parts) {
    expect(part.length).toBeLessThanOrEqual(48_000)
    expect(part.length).toBeGreaterThanOrEqual(10_000)
    expect(part.isWellFormed()).toBe(true)
  }
  return parts
}

test('keeps small text edits, blank context, CRLF and marker-like source intact', () => {
  const patch = header + 'index abc1234..def5678 100755\n--- a/file\n+++ b/file\n@@ -1,5 +1,7 @@\n' +
    ' GIT binary patch\n \n\n-deleted file mode 120000\n-index abc1234..def5678 160000\n' +
    '+new file mode 160000\r\n+Binary files a/foo and b/foo differ\n' +
    '+code\rGIT binary patch\n+more\u2028old mode 120000\n\\ No newline at end of file\n'
  expect(factoryReviewParts(patch)).toEqual([patch])
  const modeOnly = header + 'old mode 100644\nnew mode 100755\n'
  expect(factoryReviewParts(modeOnly)).toEqual([modeOnly])
})

test('splits a >120k multiline change on complete lines', () => {
  const parts = split(edit('long.txt', 12_000, 'many new lines\r'))
  expect(parts.every(part => part.endsWith('\n'))).toBe(true)
})

test('prefers file boundaries over closer newlines and packs many small changes', () => {
  const a = edit('first', 3_000, '12345678')
  const b = edit('second', 3_000, '12345678')
  expect(split(a + b)).toEqual([a, b])
  const many = Array.from({ length: 7_000 }, (_, i) => edit(`f${i}`, 1, 'ok')).join('')
  const parts = split(many)
  expect(parts.length).toBeLessThan(20)
  expect(parts.every(part => part.startsWith('diff --git '))).toBe(true)
})

test('splits even a giant Unicode line losslessly without a tiny header or tail', () => {
  const prefix = edit('huge', 1, '').slice(0, -1)
  split(prefix + 'x'.repeat(47_999 - prefix.length) + '😀'.repeat(48_001) + '\n')
})

test('handles the full 1 MiB text bound but caps the number of review parts', () => {
  const prefix = edit('limit', 1, '').slice(0, -1)
  const parts = split(prefix + 'x'.repeat(1_048_576 - prefix.length - 1) + '\n')
  expect(parts.length).toBeLessThanOrEqual(24)
  expect(() => factoryReviewParts(prefix + 'x'.repeat(3_000_000))).toThrow(/too many|split/i)
})

test('rejects empty or undecodable input instead of reviewing a lossy patch', () => {
  for (const empty of ['', ' \t\r\n']) expect(() => factoryReviewParts(empty)).toThrow(/empty/i)
  for (const bad of ['\ufffd', '\ud800', '\udfff']) expect(() => factoryReviewParts(edit('bad', 1, bad))).toThrow(/UTF-8/i)
})

test('detects binary records even after a large text change', () => {
  const text = edit('text', 14_000, 'ordinary')
  for (const binary of ['GIT binary patch\nliteral 4\nLc${NkU|;|M00aO5\n', 'Binary files a/file and b/file differ\n', '+a\0b\n']) {
    expect(() => factoryReviewParts(text + header + binary)).toThrow(/binary/i)
  }
})

test('rejects Git submodule summaries but not the same line in a text edit', () => {
  const summary = 'Submodule vendor abc1234..def5678:'
  expect(() => factoryReviewParts(summary + '\n')).toThrow(/submodule/i)
  const text = edit('example.txt', 1, summary)
  expect(factoryReviewParts(text)).toEqual([text])
})

for (const [mode, cause] of [['120000', /symlink|symbolic link/i], ['160000', /submodule/i]] as const) {
  test(`identifies ${mode} on creation, deletion, modification and both mode transitions`, () => {
    for (const record of [`new file mode ${mode}`, `deleted file mode ${mode}`, `index abc1234..def5678 ${mode}`,
      `old mode 100644\nnew mode ${mode}`, `old mode ${mode}\nnew mode 100644`]) {
      expect(() => factoryReviewParts(header + record + '\n')).toThrow(cause)
    }
  })
}
