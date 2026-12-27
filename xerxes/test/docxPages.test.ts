// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { documentBlocks } from '../src/tools/office/blocks.js'
import { docxItems, docxLength, type DocxLengthOptions } from '../src/tools/office/docxPages.js'
import type { DocxOptions } from '../src/tools/office/docx.js'

const LOOK: DocxOptions = { title: 'Memo', author: '', showTitle: false, pageNumbers: true, pageSize: 'letter', landscape: false, margin: 1440, font: 'Helvetica', accent: '1F4E79', now: new Date(0) }
const items = (markdown: string, look: Partial<DocxOptions> = {}) => docxItems(documentBlocks(markdown, 'markdown'), new Map(), { ...LOOK, ...look }, 468, 648)
const length = (markdown: string, options: DocxLengthOptions = {}, look: Partial<DocxOptions> = {}) => docxLength(documentBlocks(markdown, 'markdown'), new Map(), { ...LOOK, ...look }, options)

test('every kind of block is measured with the size and gap the Word file gives it', () => {
  const made = items('# Plan\n\nText **bold**.\n\n- one\n  - two\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n\\pagebreak\n\nEnd', { showTitle: true })
  expect(made.map(i => i.k)).toEqual(['p', 'p', 'p', 'p', 'p', 'r', 'r', 'g', 'b', 'p'])
  expect(made[0]).toMatchObject({ c: [{ t: 'Memo', s: 24, b: true }], n: true })
  expect(made[1]).toMatchObject({ c: [{ t: 'Plan', s: 16 }], u: 18, n: true })
  expect(made[2]).toMatchObject({ c: [{ t: 'Text bold.', s: 11, w: 468 }], d: 7 })
  expect(made.slice(3, 5).map(i => i.k === 'p' && i.c[0].w)).toEqual([432, 414])
})

test('a length is left out, and nothing fails, where it cannot be measured', async () => {
  const answer = (over: object) => ({ runner: async () => ({ code: 0, stdout: '{"pages":2,"last":0.4}', stderr: '', timedOut: false, ...over }), platform: 'darwin' as const })
  expect(await length('Hello', answer({}))).toEqual({ pages: 2, lastPage: 0.4 })
  expect(await length('Hello', { ...answer({}), platform: 'linux' })).toBeUndefined()
  for (const over of [{ code: 1 }, { timedOut: true }, { stdout: 'no' }, { stdout: '{}' }]) expect(await length('Hello', answer(over))).toBeUndefined()
  expect(await length('Hello', { platform: 'darwin', runner: async () => { throw new Error('no osascript') } })).toBeUndefined()
})

test.skipIf(process.platform !== 'darwin')('pages are counted from the real font', async () => {
  expect(await length('Hello.')).toMatchObject({ pages: 1 })
  // 11 pt Helvetica with these gaps puts 30 one-line paragraphs on a letter page.
  expect(await length(Array(28).fill('Line').join('\n\n'))).toMatchObject({ pages: 1 })
  expect(await length(Array(40).fill('Line').join('\n\n'))).toMatchObject({ pages: 2 })
  expect(await length('A\n\n\\pagebreak\n\nB\n\n\\pagebreak\n\nC')).toMatchObject({ pages: 3 })
  // Wide text takes fewer lines on a page on its side, and a small page holds less.
  const rows = `| Name | Amount |\n|---|---|\n${Array.from({ length: 60 }, (_, i) => `| Person ${i} | ${i} |`).join('\n')}`
  expect(await length(rows)).toMatchObject({ pages: 2 })
  expect(await length(rows, {}, { landscape: true })).toMatchObject({ pages: 3 })
}, 20_000)
