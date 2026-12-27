// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'
import { MAX_OCR_PAGES, readPdfPagesByOcr } from './ocrText.js'
import { DEFAULT_OSASCRIPT_PATH, osascriptError, runPdfCommand, type PdfCommandRunner } from './pdfRender.js'

/** The text of each page, in order; a page with no text (a scan or a picture) is an empty string. */
export interface PdfText {
  readonly pages: readonly string[]; readonly pageCount: number
  /** Pages whose words came from text recognition, counted from 1. */
  readonly recognized?: readonly number[]
  readonly fields?: readonly PdfField[]
}
/** A blank a form asks to be filled. `options` are the names a choice or tick box takes. */
export interface PdfField { readonly name: string; readonly value: string; readonly options?: readonly string[] }
export interface PdfTextOptions { readonly platform?: NodeJS.Platform; readonly osascriptPath?: string; readonly runner?: PdfCommandRunner; readonly timeoutMs?: number; readonly signal?: AbortSignal
  /** Read the words on scanned pages from their picture. On by default. */
  readonly ocr?: boolean }

export class PdfTextError extends Error { override readonly name = 'PdfTextError' }

const MAX_PDF_PAGES = 1_000, TIMEOUT_MS = 120_000

/** PDFKit's own text layer, run with `osascript -l JavaScript`. The path arrives through argv, never in the source. */
export const PDF_TEXT_JXA = `ObjC.import('Quartz')
function run(argv) {
  var doc = $.PDFDocument.alloc.initWithURL($.NSURL.fileURLWithPath(argv[0])), max = Number(argv[1])
  if (doc.isNil()) throw new Error('the file is damaged or is not a PDF')
  if (doc.isLocked) throw new Error('it is protected with a password')
  var n = Number(doc.pageCount), pages = []
  for (var i = 0; i < Math.min(n, max); i++) {
    var page = doc.pageAtIndex(i), text = page.isNil() || page.string.isNil() ? '' : ObjC.unwrap(page.string)
    pages.push(String(text))
  }
  var fields = {}, order = [], str = function (v) { return v.isNil() ? '' : String(ObjC.unwrap(v)) }
  for (var p = 0; p < Math.min(n, max); p++) {
    var notes = doc.pageAtIndex(p).annotations
    for (var j = 0; j < Number(notes.count); j++) {
      var a = notes.objectAtIndex(j), name = str(a.type) === 'Widget' ? str(a.fieldName) : ''
      if (!name) continue
      if (!fields[name]) { fields[name] = { name: name, value: '', options: [] }; order.push(name) }
      var f = fields[name], kind = str(a.widgetFieldType)
      if (kind === '/Btn') { var option = str(a.buttonWidgetStateString); if (option && f.options.indexOf(option) < 0) f.options.push(option); if (Number(a.buttonWidgetState) === 1) f.value = option || 'ticked' }
      else { f.value = str(a.widgetStringValue); if (kind === '/Ch' && !a.choices.isNil()) f.options = ObjC.deepUnwrap(a.choices).map(String) }
    }
  }
  return JSON.stringify({ count: n, pages: pages, fields: order.slice(0, 400).map(function (k) { return fields[k] }) })
}`

/** Read a PDF's text on this computer with what macOS already has. Nothing is installed and nothing is sent anywhere. */
export async function readPdfText(path: string, options: PdfTextOptions = {}): Promise<PdfText> {
  if ((options.platform ?? process.platform) !== 'darwin') throw new PdfTextError('is a PDF, and reading its text needs macOS; use a PDF tool or skill if one is listed, or say it cannot be read here')
  const osascript = options.osascriptPath ?? DEFAULT_OSASCRIPT_PATH, timeoutMs = options.timeoutMs ?? TIMEOUT_MS
  const result = await (options.runner ?? runPdfCommand)([osascript, '-l', 'JavaScript', '-e', PDF_TEXT_JXA, path, String(MAX_PDF_PAGES)], { timeoutMs, ...(options.signal === undefined ? {} : { signal: options.signal }) })
  if (result.timedOut) throw new PdfTextError(`is a PDF that took longer than ${Math.round(timeoutMs / 1000)} seconds to read`)
  if (result.code !== 0) throw new PdfTextError(`is a PDF that could not be read: ${osascriptError(result.stderr) || `osascript exited with code ${String(result.code)}`}`)
  let parsed: unknown
  try { parsed = JSON.parse(result.stdout) } catch { throw new PdfTextError('is a PDF whose text could not be read') }
  if (!isRecord(parsed) || typeof parsed.count !== 'number' || !Array.isArray(parsed.pages)) throw new PdfTextError('is a PDF whose text could not be read')
  const pages = parsed.pages.map(p => typeof p === 'string' ? tidyPage(p) : '')
  const fields = (Array.isArray(parsed.fields) ? parsed.fields : []).flatMap((f): PdfField[] => isRecord(f) && typeof f.name === 'string' && typeof f.value === 'string'
    ? [{ name: f.name, value: f.value, ...(Array.isArray(f.options) && f.options.length ? { options: f.options.map(String) } : {}) }] : [])
  const form = fields.length ? { fields } : {}
  if (options.ocr === false) return { pageCount: parsed.count, pages, ...form }
  const scanned = pages.flatMap((page, i) => page ? [] : [i]).slice(0, MAX_OCR_PAGES)
  // A scan that cannot be recognized is still reported as pages without text, as it was before.
  const words = await readPdfPagesByOcr(path, scanned, options).catch(() => [])
  const recognized = scanned.filter((page, i) => { if (!words[i]) return false; pages[page] = words[i]; return true })
  return { pageCount: parsed.count, pages, ...form, ...(recognized.length ? { recognized: recognized.map(i => i + 1) } : {}) }
}

const tidyPage = (text: string): string => text.replace(/\r\n?/gu, '\n').split('\n').map(line => line.trimEnd()).join('\n').trim()

const ranges = (numbers: readonly number[]): string => {
  const parts: string[] = []
  for (let i = 0; i < numbers.length; i++) {
    const start = numbers[i]!
    while (numbers[i + 1] === numbers[i]! + 1) i++
    parts.push(start === numbers[i] ? String(start) : `${start}-${numbers[i]}`)
  }
  return parts.join(', ')
}

/** The pages as one text with a line naming each page, and what a reader has to know about pages without text. */
export function pdfTextView(pdf: PdfText): { readonly text: string; readonly note: string } {
  const empty = pdf.pages.flatMap((page, i) => page ? [] : [i + 1])
  const seen = pdf.recognized ?? []
  const note = [
    seen.length ? `${seen.length === pdf.pages.length ? 'This is a scan: its words' : `The words on page${seen.length === 1 ? '' : 's'} ${ranges(seen)}`} were read from the picture and may contain mistakes, so check names, dates and amounts that matter.` : '',
    pdf.pageCount > pdf.pages.length ? `Only the first ${pdf.pages.length} of its ${pdf.pageCount} pages are read.` : '',
    empty.length === pdf.pages.length ? 'No page has text: it is probably a scan, so its words cannot be read here. Say so instead of guessing.'
      : empty.length ? `Page${empty.length === 1 ? '' : 's'} ${ranges(empty)} ${empty.length === 1 ? 'has' : 'have'} no text and may be scanned or pictures.` : '',
  ].filter(Boolean).join(' ')
  const form = pdf.fields?.length ? `\n\n--- Form fields ---\n${pdf.fields.map(f => `${f.name}: ${f.value || '(empty)'}${f.options ? ` [${f.options.slice(0, 40).join(' | ')}]` : ''}`).join('\n')}` : ''
  return { text: pdf.pages.map((page, i) => `--- Page ${i + 1} ---\n${page}`).join('\n\n') + form, note: pdf.fields?.length ? `${note} This is a form; PdfEditor fills its fields.`.trim() : note }
}
