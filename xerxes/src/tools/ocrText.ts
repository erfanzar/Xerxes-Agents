// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { extname } from 'node:path'

import { isRecord } from '../core/parse.js'
import { DEFAULT_OSASCRIPT_PATH, osascriptError, runPdfCommand, type PdfCommandRunner } from './pdfRender.js'

export interface OcrOptions { readonly platform?: NodeJS.Platform; readonly osascriptPath?: string; readonly runner?: PdfCommandRunner; readonly timeoutMs?: number; readonly signal?: AbortSignal }
/** One recognized line: text, then its box as fractions of the page, measured from the bottom left. */
export interface OcrLine { readonly text: string; readonly x: number; readonly y: number; readonly width: number; readonly height: number }

export class OcrError extends Error { override readonly name = 'OcrError' }

/** Each page takes about half a second, so a very long scan is read in part rather than stalling the reply. */
export const MAX_OCR_PAGES = 60
export const MAX_OCR_IMAGE_BYTES = 60_000_000
const TIMEOUT_MS = 150_000
const PICTURE_TYPES = new Set(['.png', '.jpg', '.jpeg', '.heic', '.heif', '.tif', '.tiff', '.webp', '.gif', '.bmp'])

export const isPictureFile = (path: string): boolean => PICTURE_TYPES.has(extname(path).toLowerCase())

/**
 * Text recognition with macOS's own Vision, run with `osascript -l JavaScript`. Every value arrives through argv.
 * argv: file, then "picture" or a comma list of zero-based PDF pages. Prints one array of lines per page.
 */
export const OCR_JXA = `ObjC.import('AppKit')
ObjC.import('Quartz')
ObjC.import('Vision')
function lines(image) {
  var cg = image.CGImageForProposedRectContextHints(null, $(), $())
  if (!cg) throw new Error('the picture could not be opened')
  var request = $.VNRecognizeTextRequest.alloc.init
  request.recognitionLevel = 0
  request.usesLanguageCorrection = true
  try { request.automaticallyDetectsLanguage = true } catch (e) {}
  var handler = $.VNImageRequestHandler.alloc.initWithCGImageOptions(cg, $.NSDictionary.dictionary)
  if (!handler.performRequestsError($.NSArray.arrayWithObject(request), $())) throw new Error('text recognition failed')
  var out = [], results = request.results, n = results.isNil() ? 0 : Number(results.count)
  for (var i = 0; i < n; i++) {
    var hit = results.objectAtIndex(i), best = hit.topCandidates(1)
    if (Number(best.count) === 0) continue
    var box = hit.boundingBox
    out.push([String(ObjC.unwrap(best.objectAtIndex(0).string)), Number(box.origin.x), Number(box.origin.y), Number(box.size.width), Number(box.size.height)])
  }
  return out
}
function run(argv) {
  var url = $.NSURL.fileURLWithPath(argv[0]), pages = []
  if (argv[1] === 'picture') {
    var picture = $.NSImage.alloc.initWithContentsOfURL(url)
    if (picture.isNil()) throw new Error('the picture is damaged or in a format macOS cannot open')
    pages.push(lines(picture))
  } else {
    var doc = $.PDFDocument.alloc.initWithURL(url)
    if (doc.isNil()) throw new Error('the file is damaged or is not a PDF')
    argv[1].split(',').forEach(function (index) {
      var page = doc.pageAtIndex(Number(index))
      if (page.isNil()) { pages.push([]); return }
      var box = page.boundsForBox(1), w = Number(box.size.width), h = Number(box.size.height), k = 2600 / Math.max(w, h, 1)
      pages.push(lines(page.thumbnailOfSizeForBox($.NSMakeSize(w * k, h * k), 1)))
    })
  }
  return JSON.stringify(pages)
}`

async function recognize(path: string, target: string, options: OcrOptions): Promise<OcrLine[][]> {
  if ((options.platform ?? process.platform) !== 'darwin') throw new OcrError('needs macOS to read the words in a picture')
  const timeoutMs = options.timeoutMs ?? TIMEOUT_MS
  const result = await (options.runner ?? runPdfCommand)([options.osascriptPath ?? DEFAULT_OSASCRIPT_PATH, '-l', 'JavaScript', '-e', OCR_JXA, path, target], { timeoutMs, ...(options.signal === undefined ? {} : { signal: options.signal }) })
  if (result.timedOut) throw new OcrError(`took longer than ${Math.round(timeoutMs / 1000)} seconds to read`)
  if (result.code !== 0) throw new OcrError(`could not be read: ${osascriptError(result.stderr) || `osascript exited with code ${String(result.code)}`}`)
  let parsed: unknown
  try { parsed = JSON.parse(result.stdout) } catch { throw new OcrError('could not be read') }
  if (!Array.isArray(parsed)) throw new OcrError('could not be read')
  return parsed.map(page => Array.isArray(page) ? page.flatMap(readLine) : [])
}

function readLine(raw: unknown): OcrLine[] {
  if (!Array.isArray(raw)) return []
  const [text, x, y, width, height] = raw as unknown[]
  return typeof text === 'string' && text.trim() && [x, y, width, height].every(n => typeof n === 'number' && Number.isFinite(n))
    ? [{ text: text.trim(), x: x as number, y: y as number, width: width as number, height: height as number }] : []
}

/**
 * Lines as text a person would read. Pieces on the same height become one row, so the amounts in a receipt or table stay
 * beside their labels. A page set in two columns of prose keeps Vision's own order, which reads one column at a time.
 */
export function ocrPageText(lines: readonly OcrLine[]): string {
  const rows: OcrLine[][] = []
  for (const line of [...lines].sort((a, b) => (b.y + b.height / 2) - (a.y + a.height / 2))) {
    const row = rows.at(-1), first = row?.[0], middle = line.y + line.height / 2
    if (row && first && Math.abs(first.y + first.height / 2 - middle) < Math.min(first.height, line.height) * 0.6) row.push(line)
    else rows.push([line])
  }
  const paired = rows.filter(r => r.length === 2 && r.every(l => l.text.length > 35)).length
  if (paired >= 4 && paired > rows.length / 2) return lines.map(l => l.text).join('\n')
  return rows.map(row => {
    const sorted = row.sort((a, b) => a.x - b.x)
    return sorted.map((l, i) => i === 0 ? l.text : `${l.x - (sorted[i - 1]!.x + sorted[i - 1]!.width) > 0.03 ? '\t' : ' '}${l.text}`).join('')
  }).join('\n')
}

/** The words in a photo, screenshot or scanned picture. Nothing is installed and nothing leaves this computer. */
export const readPictureText = async (path: string, options: OcrOptions = {}): Promise<string> => ocrPageText((await recognize(path, 'picture', options))[0] ?? [])

/** The words on the given zero-based PDF pages, in the same order. */
export async function readPdfPagesByOcr(path: string, pages: readonly number[], options: OcrOptions = {}): Promise<string[]> {
  if (!pages.length) return []
  const read = await recognize(path, pages.join(','), options)
  return pages.map((_, i) => ocrPageText(read[i] ?? []))
}
