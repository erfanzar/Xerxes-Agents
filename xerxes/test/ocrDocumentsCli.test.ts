// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { OCR_DOCUMENTS_CLI_USAGE, runOcrDocumentsCli, type OcrDocumentsCliDependencies } from '../src/skills/ocrDocuments/cli.js'
import type { OcrDocumentFilesystemPort, PdfTextConversionPort } from '../src/skills/ocrDocuments/types.js'

function createPdfConverter(): PdfTextConversionPort {
  return {
    open: async () => ({
      metadata: { creator: 'PDF.js', format: 'PDF 1.7', title: 'Quarterly report' },
      pageCount: 2,
      page: async i => i === 0
        ? { extractImages: async () => [{ bytes: new Uint8Array([1]) }], extractTables: async () => [{ headers: ['Item', 'Value'], rows: [['Revenue', 42]] }], extractText: async () => 'Revenue rose.' }
        : { extractImages: async () => [{ bytes: new Uint8Array([2]) }], extractTables: async () => [], extractText: async () => 'Expenses fell.' },
    }),
    toMarkdown: async (_p, pages) => { expect(pages).toEqual([1]); return '# Page two' },
  }
}

function createFs(): { files: Map<string, number[]>; port: OcrDocumentFilesystemPort } {
  const files = new Map<string, number[]>()
  return { files, port: { ensureDirectory: async () => {}, join: (d, n) => `${d}/${n}`, writeFile: async (p, b) => { files.set(p, [...b]) } } }
}

test('OCR document CLI exposes help and refuses ambient PDF engine discovery', async () => {
  const out: string[] = [], writeLine = (l: string) => { out.push(l) }
  expect(await runOcrDocumentsCli([], { writeLine })).toBe(0)
  expect(out).toEqual([OCR_DOCUMENTS_CLI_USAGE])
  out.length = 0
  expect(await runOcrDocumentsCli(['pymupdf', 'report.pdf'], { writeLine })).toBe(2)
  expect(out[0]).toContain('caller-provided Bun-native pdfConverter')
})

test('OCR document CLI maps every former PyMuPDF helper mode through an explicit native adapter', async () => {
  const out: string[] = [], fs = createFs()
  let adapterPath = ''
  const deps: OcrDocumentsCliDependencies = {
    loadAdapter: p => { adapterPath = p; return { filesystem: fs.port, pdfConverter: createPdfConverter() } },
    writeLine: l => { out.push(l) },
  }
  const adapter = ['--adapter', './fixture.ocr-documents.ts']

  expect(await runOcrDocumentsCli([...adapter, 'pymupdf', 'report.pdf', '--pages', '0'], deps)).toBe(0)
  expect(out.at(-1)).toBe('\n--- Page 1/2 ---\n\nRevenue rose.')
  expect(await runOcrDocumentsCli([...adapter, 'pymupdf', 'report.pdf', '--markdown', '--pages', '1'], deps)).toBe(0)
  expect(out.at(-1)).toBe('# Page two')
  expect(await runOcrDocumentsCli([...adapter, 'pymupdf', 'report.pdf', '--tables'], deps)).toBe(0)
  expect(out.at(-1)).toContain('--- Page 1, Table 1 ---')
  expect(await runOcrDocumentsCli([...adapter, 'pymupdf', 'report.pdf', '--images', 'pdf-images'], deps)).toBe(0)
  expect(out.at(-1)).toBe('Extracted 2 images to pdf-images/')
  expect([...fs.files.keys()]).toEqual(['pdf-images/page1_img1.png', 'pdf-images/page2_img1.png'])
  expect(await runOcrDocumentsCli([...adapter, 'pymupdf', 'report.pdf', '--metadata'], deps)).toBe(0)
  expect(JSON.parse(out.at(-1) ?? '{}')).toMatchObject({ pages: 2, title: 'Quarterly report' })
  expect(adapterPath).toBe('./fixture.ocr-documents.ts')
})

test('OCR document CLI maps marker checks and conversion flags through explicit native ports', async () => {
  const diagnostics: string[] = [], out: string[] = [], fs = createFs(), requests: unknown[] = []
  const deps: OcrDocumentsCliDependencies = {
    diskSpace: { freeBytes: async () => 5 * 1024 ** 3 }, filesystem: fs.port,
    markerConverter: { convert: async req => { requests.push(req); return { images: { 'scan.png': new Uint8Array([7, 8]) }, markdown: '# Scan\n\nRecovered text.', metadata: { confidence: 0.98, language: 'en' } } } },
    writeDiagnostic: l => { diagnostics.push(l) }, writeLine: l => { out.push(l) },
  }
  expect(await runOcrDocumentsCli(['marker', '--check'], deps)).toBe(0)
  expect(out.at(-1)).toBe('✓ 5.0GB free — sufficient for marker-pdf')
  expect(await runOcrDocumentsCli(['marker', 'scanned.pdf', '--json', '--output_dir', 'ocr-images', '--use_llm'], deps)).toBe(0)
  expect(requests).toEqual([{ path: 'scanned.pdf', useLlm: true }])
  expect(JSON.parse(out.at(-1) ?? '{}')).toEqual({ markdown: '# Scan\n\nRecovered text.', metadata: { confidence: 0.98, language: 'en' } })
  expect(diagnostics).toEqual(['Saved 1 image(s) to ocr-images/'])
  expect([...fs.files.entries()]).toContainEqual(['ocr-images/scan.png', [7, 8]])

  const insufficient: string[] = []
  expect(await runOcrDocumentsCli(['marker', '--check', '--path', '/workspace'], { diskSpace: { freeBytes: async () => 5 * 1024 ** 3 - 1 }, writeLine: l => { insufficient.push(l) } })).toBe(1)
  expect(insufficient).toEqual([expect.stringContaining('Only 5.0GB free. marker-pdf needs ~5GB')])
})
