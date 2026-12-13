// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { requiredText } from '../../core/parse.js'
import type {
  OcrDocumentFilesystemPort, PdfExtractedTable, PdfSourceMetadata,
  PdfTextConversionPort, PdfTextDocumentPort, PdfTextPagePort,
} from './types.js'

const PAGE_RANGE_RE = /^(\d+)\s*-\s*(\d+)$/
const PAGE_NUM_RE = /^\d+$/

export class PdfExtractionError extends Error {
  constructor(message: string, options: { readonly cause?: unknown } = {}) { super(message, options); this.name = 'PdfExtractionError' }
}

export interface PdfDocumentMetadata { readonly author: string; readonly creator: string; readonly format: string; readonly pages: number; readonly producer: string; readonly subject: string; readonly title: string }
export interface ExtractedPdfTextPage { readonly pageIndex: number; readonly pageNumber: number; readonly text: string }
export interface PdfTextExtraction { readonly metadata: PdfDocumentMetadata; readonly pages: readonly ExtractedPdfTextPage[] }
export interface ExtractedPdfTable { readonly pageIndex: number; readonly pageNumber: number; readonly table: PdfExtractedTable; readonly tableNumber: number }
export interface PdfTableExtraction { readonly metadata: PdfDocumentMetadata; readonly tables: readonly ExtractedPdfTable[] }
export interface WrittenPdfImage { readonly pageIndex: number; readonly pageNumber: number; readonly path: string }
export interface PdfImageExtraction { readonly images: readonly WrittenPdfImage[]; readonly metadata: PdfDocumentMetadata; readonly outputDirectory: string }

export function parsePdfPageSelection(value: string): readonly number[] {
  const text = requiredText(value, 'page selection')
  const range = PAGE_RANGE_RE.exec(text)
  if (range) {
    const start = Number(range[1]), end = Number(range[2])
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || end < start) {
      throw new RangeError('page selection range must contain ascending non-negative safe integers')
    }
    const size = end - start + 1
    if (!Number.isSafeInteger(size) || size > 100_000) throw new RangeError('page selection range is too large')
    return Array.from({ length: size }, (_, offset) => start + offset)
  }
  if (!PAGE_NUM_RE.test(text)) throw new TypeError('page selection must be a zero-based page number or inclusive range such as "0-4"')
  const page = Number(text)
  if (!Number.isSafeInteger(page)) throw new RangeError('page selection must be a non-negative safe integer')
  return [page]
}

export const formatPdfTextExtraction = (extraction: PdfTextExtraction): string =>
  extraction.pages.map(p => `\n--- Page ${p.pageNumber}/${extraction.metadata.pages} ---\n\n${p.text}`).join('\n')

export function formatPdfTable(table: PdfExtractedTable): string {
  if (!table.headers.length) throw new PdfExtractionError('extracted table must have at least one header column')
  const headers = table.headers.map((h, i) => normalizeCell(h, `header ${i + 1}`))
  const width = headers.length
  const lines = [`| ${headers.join(' | ')} |`, `| ${Array<string>(width).fill('---').join(' | ')} |`]
  for (let r = 0; r < table.rows.length; r += 1) {
    const row = table.rows[r]!
    if (row.length !== width) throw new PdfExtractionError(`extracted table row ${r + 1} has ${row.length} cells; expected ${width}`)
    lines.push(`| ${row.map((cell, c) => normalizeCell(cell, `row ${r + 1}, column ${c + 1}`)).join(' | ')} |`)
  }
  return lines.join('\n')
}

export const formatPdfTableExtraction = (extraction: PdfTableExtraction): string =>
  extraction.tables.map(t => `\n--- Page ${t.pageNumber}, Table ${t.tableNumber} ---\n\n${formatPdfTable(t.table)}`).join('\n')

export const formatPdfMetadata = (metadata: PdfDocumentMetadata): string => JSON.stringify(metadata, null, 2)

export class PdfDocumentExtractor {
  constructor(private readonly converter: PdfTextConversionPort) {}

  async extractText(path: string, pages?: readonly number[]): Promise<PdfTextExtraction> {
    return this.withDocument(path, async (doc, metadata) => {
      validatePageIndexes(pages)
      const selected = pages === undefined ? Array.from({ length: doc.pageCount }, (_, i) => i) : pages.filter(p => p < doc.pageCount)
      const output: ExtractedPdfTextPage[] = []
      for (const pageIndex of selected) {
        const text = await (await loadPdfPage(doc, pageIndex)).extractText()
        if (typeof text !== 'string') throw new PdfExtractionError(`PDF text converter returned non-text content for page ${pageIndex + 1}`)
        output.push({ pageIndex, pageNumber: pageIndex + 1, text })
      }
      return { metadata, pages: output }
    })
  }

  async extractMarkdown(path: string, pages?: readonly number[]): Promise<string> {
    const normalizedPath = requiredText(path, 'path')
    if (!this.converter.toMarkdown) throw new PdfExtractionError('PDF text converter does not support markdown extraction')
    validatePageIndexes(pages)
    const markdown = await this.converter.toMarkdown(normalizedPath, pages)
    if (typeof markdown !== 'string') throw new PdfExtractionError('PDF text converter returned non-text markdown output')
    return markdown
  }

  async extractTables(path: string): Promise<PdfTableExtraction> {
    return this.withDocument(path, async (doc, metadata) => {
      const tables: ExtractedPdfTable[] = []
      for (let pageIndex = 0; pageIndex < doc.pageCount; pageIndex += 1) {
        const page = await loadPdfPage(doc, pageIndex)
        if (!page.extractTables) throw new PdfExtractionError('PDF text converter does not support table extraction')
        const pageTables = await page.extractTables()
        if (!Array.isArray(pageTables)) throw new PdfExtractionError(`PDF text converter returned invalid tables for page ${pageIndex + 1}`)
        for (let i = 0; i < pageTables.length; i += 1) tables.push({ pageIndex, pageNumber: pageIndex + 1, table: pageTables[i]!, tableNumber: i + 1 })
      }
      return { metadata, tables }
    })
  }

  async extractImages(path: string, outputDirectory: string, filesystem: OcrDocumentFilesystemPort): Promise<PdfImageExtraction> {
    const normalizedDirectory = requiredText(outputDirectory, 'outputDirectory')
    return this.withDocument(path, async (doc, metadata) => {
      await filesystem.ensureDirectory(normalizedDirectory)
      const images: WrittenPdfImage[] = []
      for (let pageIndex = 0; pageIndex < doc.pageCount; pageIndex += 1) {
        const page = await loadPdfPage(doc, pageIndex)
        if (!page.extractImages) throw new PdfExtractionError('PDF text converter does not support embedded-image extraction')
        const pageImages = await page.extractImages()
        if (!Array.isArray(pageImages)) throw new PdfExtractionError(`PDF text converter returned invalid images for page ${pageIndex + 1}`)
        for (let i = 0; i < pageImages.length; i += 1) {
          const img = pageImages[i]
          if (!img || typeof img !== 'object' || !(img.bytes instanceof Uint8Array)) {
            throw new PdfExtractionError(`PDF text converter returned an invalid image ${i + 1} for page ${pageIndex + 1}`)
          }
          const imagePath = filesystem.join(normalizedDirectory, `page${pageIndex + 1}_img${i + 1}.png`)
          await filesystem.writeFile(imagePath, img.bytes)
          images.push({ pageIndex, pageNumber: pageIndex + 1, path: imagePath })
        }
      }
      return { images, metadata, outputDirectory: normalizedDirectory }
    })
  }

  async metadata(path: string): Promise<PdfDocumentMetadata> {
    return this.withDocument(path, (_doc, metadata) => metadata)
  }

  private async withDocument<T>(path: string, op: (doc: PdfTextDocumentPort, metadata: PdfDocumentMetadata) => Promise<T> | T): Promise<T> {
    const doc = await this.converter.open(requiredText(path, 'path'))
    if (!doc || typeof doc !== 'object') throw new PdfExtractionError('PDF text converter returned no document')
    if (!Number.isSafeInteger(doc.pageCount) || doc.pageCount < 0) throw new PdfExtractionError('PDF text converter returned an invalid page count')
    if (!doc.metadata || typeof doc.metadata !== 'object') throw new PdfExtractionError('PDF text converter returned invalid metadata')
    try { return await op(doc, normalizeMetadata(doc.pageCount, doc.metadata)) } finally { await doc.close?.() }
  }
}

function normalizeMetadata(pages: number, m: PdfSourceMetadata): PdfDocumentMetadata {
  const str = (v: unknown, name: string): string => {
    if (v === undefined || v === null) return ''
    if (typeof v !== 'string') throw new PdfExtractionError(`PDF text converter returned non-text ${name} metadata`)
    return v
  }
  return {
    author: str(m.author, 'author'), creator: str(m.creator, 'creator'), format: str(m.format, 'format'),
    pages, producer: str(m.producer, 'producer'), subject: str(m.subject, 'subject'), title: str(m.title, 'title'),
  }
}

function validatePageIndexes(pages: readonly number[] | undefined): void {
  if (pages === undefined) return
  for (const p of pages) if (!Number.isSafeInteger(p) || p < 0) throw new RangeError('page indexes must be non-negative safe integers')
}

async function loadPdfPage(doc: PdfTextDocumentPort, pageIndex: number): Promise<PdfTextPagePort> {
  const page = await doc.page(pageIndex)
  if (!page || typeof page !== 'object' || typeof page.extractText !== 'function') {
    throw new PdfExtractionError(`PDF text converter returned an invalid page ${pageIndex + 1}`)
  }
  return page
}

function normalizeCell(value: string | number | boolean | null, label: string): string {
  if (value !== null && typeof value !== 'string' && typeof value !== 'number' && typeof value !== 'boolean') {
    throw new PdfExtractionError(`extracted table ${label} is not a printable value`)
  }
  return String(value ?? '').replaceAll('|', '\\|').replace(/\r?\n/g, '<br>')
}
