// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { changedRange, CodeCell, diffRows } from '../src/desktop/renderer/DiffLines.js'
import { DiffPreview } from '../src/desktop/renderer/DiffPreview.js'
import { parseUnifiedDiff } from '../src/workspace/gitDiff.js'

const plain = (html: string): string => html.replace(/<[^>]+>/gu, '')
const rowsOf = (patch: string, path = '') => diffRows(parseUnifiedDiff(patch).lines, path)

test('review diff exposes changed lines, real old/new numbers and keyboard scrolling', () => {
  const html = renderToStaticMarkup(createElement(DiffPreview, { label: 'Snapshot restore diff', diff: 'diff --git a/file.ts b/file.ts\n--- a/file.ts\n+++ b/file.ts\n@@ -41,2 +41,2 @@\n context\n-before\n+after\n' }))
  expect(html).toContain('aria-label="Snapshot restore diff"')
  expect(html).toContain('tabindex="0"')
  expect(html).toContain('aria-hidden="true">42</span>')
  expect(html).toContain('studio-diff-add')
  expect(html).toContain('studio-diff-del')
  expect(plain(html)).toContain('+after')
  expect(plain(html)).toContain('−before')
})

test('diffs parse in the Desktop window, which has no Buffer', () => {
  const saved = globalThis.Buffer
  Reflect.set(globalThis, 'Buffer', undefined)
  let lines: ReturnType<typeof parseUnifiedDiff>['lines']
  try { lines = parseUnifiedDiff('diff --git "a/caf\\303\\251.ts" "b/caf\\303\\251.ts"\n@@ -1 +1 @@\n-é\n+ü').lines }
  finally { Reflect.set(globalThis, 'Buffer', saved) }
  expect(lines.map(l => l.text)).toEqual(['café.ts', '@@ -1 +1 @@', '-é', '+ü'])
})

test('git plumbing is hidden and hunk headers count the unchanged lines between them', () => {
  const rows = rowsOf('diff --git a/a.py b/a.py\nindex e4863a694..85f738e7d 100644\n--- a/a.py\n+++ b/a.py\n@@ -10,2 +10,3 @@ class Config:\n a\n+b\n c\n@@ -20 +21 @@\n-x\n+y\n@@ -30,0 +32 @@\n+z')
  expect(rows.some(r => r.text.startsWith('index ') || r.text.includes('@@'))).toBe(false)
  expect(rows.filter(r => r.kind === 'hunk')).toEqual([{ kind: 'hunk', text: 'class Config:', skipped: 9 }, { kind: 'hunk', text: '', skipped: 8 }, { kind: 'hunk', text: '', skipped: 10 }])
  expect(rowsOf('new file mode 100644\n@@ -0,0 +1 @@\n+a').map(r => r.kind)).toEqual(['meta', 'add'])
  // A pure deletion: Git names line 4, the line before the removed one.
  expect(rowsOf('@@ -5,1 +4,0 @@\n-gone')[0]).toEqual({ kind: 'hunk', text: '', skipped: 4 })
})

test('each side of a hunk is highlighted for its own file type', () => {
  const rows = rowsOf('diff --git a/a.ts b/a.ts\n@@ -1,2 +1,2 @@\n-const a = `open\n+const a = 1\n return a')
  const spans = (kind: string) => rows.flatMap(r => r.kind === kind && 'spans' in r ? r.spans ?? [] : [])
  expect(spans('add')).toContainEqual({ text: 'const', className: 'hljs-keyword' })
  // The unterminated string exists only on the removed side.
  expect(spans('context')).toContainEqual({ text: 'return', className: 'hljs-keyword' })
  for (const r of rows) if ('spans' in r && r.spans) expect(r.spans.map(s => s.text).join('')).toBe(r.text)
  expect(rowsOf('@@ -1 +1 @@\n+const a = 1', 'notes.unknown').at(-1)).toMatchObject({ kind: 'add', spans: undefined })
})

test('only the words that changed are marked, and unrelated lines are not compared', () => {
  const range = changedRange('  retries = 3,', '  retries = 25,')!
  expect('  retries = 3,'.slice(...range.before)).toBe('3')
  expect('  retries = 25,'.slice(...range.after)).toBe('25')
  const word = changedRange('let sampleRate = 1', 'let sampleRatio = 1')!
  expect('let sampleRatio = 1'.slice(...word.after)).toBe('sampleRatio')
  const added = changedRange('call(first)', 'call(first, second)')!
  expect('call(first, second)'.slice(...added.after)).toBe(', second')
  expect(changedRange('import os', 'return {}')).toBeNull()
  expect(changedRange('same', 'same')).toBeNull()
  // One edited line followed by new ones is still compared with its old version.
  const marks = rowsOf('@@ -1 +1,3 @@\n-limit = field(default=3)\n+limit = field(default=25)\n+other = 1\n+return {}').flatMap(r => 'mark' in r && r.mark ? [r.text.slice(...r.mark)] : [])
  expect(marks).toEqual(['3', '25'])
})

test('a code line keeps its exact text while marks and colours split it', () => {
  const text = '\t  <b>x</b> = 1'
  const html = renderToStaticMarkup(createElement(CodeCell, { text, spans: [{ text: '\t  <b>', className: 'hljs-keyword' }, { text: 'x</b> = 1' }], mark: [6, 7] }))
  expect(plain(html)).toBe('\t  &lt;b&gt;x&lt;/b&gt; = 1')
  expect(html).toContain('--code-hang:8ch')
  expect(html).toContain('<span class="diff-indent">\t  </span>')
  expect(html).toContain('<span class="diff-mark">x</span>')
  expect(renderToStaticMarkup(createElement(CodeCell, { text: '' }))).toContain('<br/>')
})
