// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

import { pdfTextView, readPdfText, type PdfTextOptions } from '../src/tools/pdfText.js'
import { readFile } from '../src/tools/fileTools.js'
import { withTempWorkspace } from './support/tempWorkspace.js'

const answering = (stdout: string, code = 0, stderr = '', timedOut = false): PdfTextOptions => ({ platform: 'darwin', runner: async () => ({ code, stdout, stderr, timedOut }) })

/** A one-page PDF with a text layer, written by hand so that the test needs no writer. */
function smallPdf(text: string): string {
  const stream = `BT /F1 18 Tf 72 700 Td (${text}) Tj ET`
  const objects = [
    '<< /Type /Catalog /Pages 2 0 R >>', '<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>',
    `<< /Length ${stream.length} >>\nstream\n${stream}\nendstream`, '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
  ]
  let body = '%PDF-1.4\n'
  const offsets = objects.map((object, i) => { const at = body.length; body += `${i + 1} 0 obj\n${object}\nendobj\n`; return at })
  const start = body.length
  return `${body}xref\n0 6\n0000000000 65535 f \n${offsets.map(o => `${String(o).padStart(10, '0')} 00000 n \n`).join('')}trailer << /Size 6 /Root 1 0 R >>\nstartxref\n${start}\n%%EOF\n`
}

test('a PDF is given as text by page, and pages without text are named', async () => {
  const seen: string[][] = []
  const pdf = await readPdfText('/docs/a "b".pdf', { platform: 'darwin', runner: async argv => { seen.push([...argv]); return { code: 0, stdout: JSON.stringify({ count: 4, pages: ['First  \r\nline', '', '', 'Last'] }), stderr: '', timedOut: false } } })
  expect(seen[0]!.at(-2)).toBe('/docs/a "b".pdf')
  expect(seen[0]!.join(' ').split('/docs/a')).toHaveLength(2)
  const view = pdfTextView(pdf)
  expect(view.text).toStartWith('--- Page 1 ---\nFirst\nline\n\n--- Page 2 ---')
  expect(view.note).toBe('Pages 2-3 have no text and may be scanned or pictures.')
  expect(pdfTextView({ pageCount: 2, pages: ['', ''] }).note).toContain('probably a scan')
  expect(pdfTextView({ pageCount: 5000, pages: ['x'] }).note).toContain('Only the first 1 of its 5000 pages')
})

test('a PDF that cannot be read says why', async () => {
  await expect(readPdfText('/x.pdf', answering('', 1, 'execution error: Error: Error: it is protected with a password (-2700)'))).rejects.toThrow(/could not be read: .*password/)
  await expect(readPdfText('/x.pdf', answering('', null as never, '', true))).rejects.toThrow(/took longer than/)
  await expect(readPdfText('/x.pdf', answering('nonsense'))).rejects.toThrow(/could not be read/)
  await expect(readPdfText('/x.pdf', { platform: 'linux' })).rejects.toThrow(/needs macOS/)
})

test.if(process.platform === 'darwin')('ReadFile reads a real PDF with what macOS has', () => withTempWorkspace(async ({ dir, paths }) => {
  await Bun.write(join(dir, 'invoice.pdf'), smallPdf('Invoice 4471 total 1,204.50 EUR'))
  const text = await readFile({ file_path: 'invoice.pdf' }, paths)
  expect(text).toContain('Text extracted from a .pdf document'); expect(text).toContain('--- Page 1 ---'); expect(text).toContain('Invoice 4471 total 1,204.50 EUR')
}, 'xerxes-pdf-'))
