// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { copyFile } from 'node:fs/promises'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { readFile } from '../src/tools/fileTools.js'
import { ocrPageText, OcrError, readPdfPagesByOcr, readPictureText, type OcrLine } from '../src/tools/ocrText.js'
import { pdfTextView, readPdfText } from '../src/tools/pdfText.js'
import type { PdfCommandRunner } from '../src/tools/pdfRender.js'
import { withTempWorkspace } from './support/tempWorkspace.js'

const line = (text: string, x: number, y: number, width = 0.1, height = 0.02): OcrLine => ({ text, x, y, width, height })
const answer = (stdout: string, code = 0, stderr = ''): PdfCommandRunner => async () => ({ code, stdout, stderr, timedOut: false })

test('words on the same height become one row, so amounts stay beside their labels', () => {
  expect(ocrPageText([line('Total', 0.1, 0.5), line('$42.00', 0.7, 0.502), line('Receipt', 0.1, 0.9), line('Thank', 0.1, 0.1, 0.05), line('you', 0.16, 0.1)])).toBe('Receipt\nTotal\t$42.00\nThank you')
})

test('two columns of prose are read one column at a time', () => {
  const prose = (side: string, x: number): OcrLine[] => [0.9, 0.8, 0.7, 0.6, 0.5].map((y, i) => line(`${side} column line ${i + 1} with enough words to be prose`, x, y, 0.4))
  const text = ocrPageText([...prose('Left', 0.05), ...prose('Right', 0.55)]).split('\n')
  expect(text.slice(0, 5).every(l => l.startsWith('Left'))).toBe(true); expect(text).toHaveLength(10)
})

test('a PDF asks for its empty pages only, and says which were read from the picture', async () => {
  const asked: string[] = []
  const runner: PdfCommandRunner = async argv => {
    const ocr = argv.join(' ').includes('VNRecognizeTextRequest')
    if (ocr) asked.push(argv.at(-1)!)
    return { code: 0, stderr: '', timedOut: false, stdout: ocr ? JSON.stringify([[['Signed page', 0.1, 0.5, 0.3, 0.02]], []]) : JSON.stringify({ count: 3, pages: ['Typed', '', ''] }) }
  }
  const pdf = await readPdfText('/a.pdf', { platform: 'darwin', runner })
  expect(asked).toEqual(['1,2']); expect(pdf.pages).toEqual(['Typed', 'Signed page', '']); expect(pdf.recognized).toEqual([2])
  const { note } = pdfTextView(pdf)
  expect(note).toContain('page 2 were read from the picture'); expect(note).toContain('Page 3 has no text')
  expect((await readPdfText('/a.pdf', { platform: 'darwin', runner, ocr: false })).pages).toEqual(['Typed', '', ''])
})

test('other systems and damaged pictures give a reason', async () => {
  await expect(readPictureText('/a.png', { platform: 'linux' })).rejects.toBeInstanceOf(OcrError)
  await expect(readPictureText('/a.png', { platform: 'darwin', runner: answer('', 1, 'execution error: Error: Error: the picture is damaged or in a format macOS cannot open (-2700)') })).rejects.toThrow('the picture is damaged')
  expect(await readPdfPagesByOcr('/a.pdf', [], { platform: 'linux' })).toEqual([])
})

const onMac = process.platform === 'darwin' ? test : test.skip
onMac('ReadFile reads the words in a real picture and a real scan', () => withTempWorkspace(async ({ dir, paths }) => {
  for (const name of ['scan.pdf', 'photo.png']) await copyFile(join(import.meta.dir, 'fixtures', 'ocr', name), join(dir, name))
  const photo = await readFile({ file_path: 'photo.png', limit: -1 }, paths), scan = await readFile({ file_path: 'scan.pdf', limit: -1 }, paths)
  for (const text of [photo, scan]) { expect(text).toContain('Invoice 1042'); expect(text).toMatch(/Total due\s+\$2,937\.00/u); expect(text).toContain('may contain mistakes') }
}), 60_000)
