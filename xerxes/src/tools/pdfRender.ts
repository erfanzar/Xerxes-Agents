// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'

/** One render job: a prepared UTF-8 HTML file on disk in, a PDF file on disk out. Sizes are PDF points (72 per inch). */
export interface PdfRenderRequest {
  readonly htmlPath: string; readonly pdfPath: string
  readonly pageWidth: number; readonly pageHeight: number; readonly margin: number
  readonly title: string; readonly pageBreakMarker: string; readonly maxPages: number; readonly pageNumbers: boolean
}
export interface PdfRenderResult { readonly pages: number; readonly images: number; readonly scaledImages: number }
/** Renders prepared HTML to PDF. Throws a plain Error whose message is fit to show the model. */
export interface PdfRenderPort { render(request: PdfRenderRequest, signal?: AbortSignal): Promise<PdfRenderResult> }

export interface PdfCommandResult { readonly code: number | null; readonly stdout: string; readonly stderr: string; readonly timedOut: boolean }
export type PdfCommandRunner = (argv: readonly string[], options: { readonly timeoutMs: number; readonly signal?: AbortSignal }) => Promise<PdfCommandResult>
export interface MacOSPdfRendererOptions { readonly osascriptPath?: string; readonly runner?: PdfCommandRunner; readonly timeoutMs?: number }

export const DEFAULT_OSASCRIPT_PATH = '/usr/bin/osascript'
export const DEFAULT_PDF_RENDER_TIMEOUT_MS = 180_000
// The renderer needs no secrets, so it never sees the daemon's environment (API keys, tokens).
const RENDER_ENV: Readonly<Record<string, string>> = Object.freeze({ PATH: '/usr/bin:/bin:/usr/sbin:/sbin', LANG: 'en_US.UTF-8' })
const MAX_ERROR_CHARS = 600

/**
 * AppKit renderer, run with `osascript -l JavaScript -e <script> <argv...>`. Every value arrives through argv, never
 * spliced into the source. TextKit 1 is built explicitly: NSTextView's default TextKit 2 drops HTML tables and doubles
 * list bullets. One text container per page gives real page breaks (a form feed ends a container), each page is drawn
 * to PDF on its own and PDFKit joins them, so no printer setting or print panel is involved. JXA returns struct fields
 * as strings, hence the Number() calls; it also maps NSTextAlignmentCenter to Intel values, so labels are centered by hand.
 */
export const PDF_RENDER_JXA = `ObjC.import('AppKit')
ObjC.import('Quartz')
function run(argv) {
  var htmlPath = argv[0], pdfPath = argv[1], pageW = Number(argv[2]), pageH = Number(argv[3]), m = Number(argv[4])
  var title = argv[5], marker = argv[6], maxPages = Number(argv[7]), numbers = argv[8] === '1'
  var data = $.NSData.dataWithContentsOfFile(htmlPath)
  if (data.isNil()) throw new Error('could not read the prepared HTML file')
  var opts = $.NSMutableDictionary.alloc.init
  opts.setObjectForKey($.NSHTMLTextDocumentType, $.NSDocumentTypeDocumentOption)
  var text = $.NSAttributedString.alloc.initWithDataOptionsDocumentAttributesError(data, opts, null, null)
  if (text.isNil()) throw new Error('macOS could not read the HTML')
  var storage = $.NSTextStorage.alloc.init
  storage.setAttributedString(text)
  var w = pageW - 2 * m, h = pageH - 2 * m
  if (marker) {
    // As in CSS, adjacent breaks act as one, and a break with no content before or after it makes no blank page.
    var s = ObjC.unwrap(storage.string), hits = []
    for (var i = s.indexOf(marker); i >= 0; i = s.indexOf(marker, i + marker.length)) {
      hits.push({ at: i, len: s.charAt(i + marker.length) === '\\n' ? marker.length + 1 : marker.length, keep: false })
    }
    for (var a = 0; a < hits.length; ) {
      var b = a
      while (b + 1 < hits.length && !/\\S/.test(s.slice(hits[b].at + hits[b].len, hits[b + 1].at))) b++
      var before = s.slice(a === 0 ? 0 : hits[a - 1].at + hits[a - 1].len, hits[a].at)
      var after = s.slice(hits[b].at + hits[b].len, b + 1 < hits.length ? hits[b + 1].at : s.length)
      hits[a].keep = /\\S/.test(before) && /\\S/.test(after)
      a = b + 1
    }
    for (var q = hits.length - 1; q >= 0; q--) {
      var hit = hits[q]
      storage.replaceCharactersInRangeWithString($.NSMakeRange(hit.at, hit.len), hit.keep ? '\\f' : '')
      if (hit.keep && hit.at + 1 < Number(storage.length)) storage.setAttributesRange(storage.attributesAtIndexEffectiveRange(hit.at + 1, null), $.NSMakeRange(hit.at, 1))
    }
  }
  var images = 0, scaled = 0, t = ObjC.unwrap(storage.string)
  for (var j = t.indexOf('\\uFFFC'); j >= 0; j = t.indexOf('\\uFFFC', j + 1)) {
    var att = storage.attributeAtIndexEffectiveRange($.NSAttachmentAttributeName, j, null)
    if (att.isNil() || att.attachmentCell.isNil() || att.attachmentCell.image.isNil()) continue
    var img = att.attachmentCell.image, iw = Number(img.size.width), ih = Number(img.size.height)
    images++
    var k = Math.min(1, w / iw, (h * 0.9) / ih)
    if (k > 0 && k < 1) { img.size = $.NSMakeSize(iw * k, ih * k); scaled++ }
  }
  var layout = $.NSLayoutManager.alloc.init
  storage.addLayoutManager(layout)
  var views = [], stalled = 0
  for (;;) {
    var c = $.NSTextContainer.alloc.initWithContainerSize($.NSMakeSize(w, h))
    layout.addTextContainer(c)
    views.push($.NSTextView.alloc.initWithFrameTextContainer($.NSMakeRect(m, m, w, h), c))
    var r = layout.glyphRangeForTextContainer(c)
    if (Number(r.location) + Number(r.length) >= Number(layout.numberOfGlyphs)) break
    stalled = Number(r.length) === 0 ? stalled + 1 : 0
    if (stalled >= 3) throw new Error('part of the document is too large to fit on a page')
    if (views.length >= maxPages) throw new Error('the document is longer than ' + maxPages + ' pages')
  }
  var n = views.length, doc = $.PDFDocument.alloc.init
  for (var p = 0; p < n; p++) {
    var page = $.NSView.alloc.initWithFrame($.NSMakeRect(0, 0, pageW, pageH))
    page.addSubview(views[p])
    if (numbers && n > 1) {
      var label = $.NSTextField.alloc.initWithFrame($.NSMakeRect(0, 0, pageW, 14))
      label.stringValue = (p + 1) + ' / ' + n
      label.bezeled = false; label.drawsBackground = false; label.editable = false; label.selectable = false
      label.font = $.NSFont.systemFontOfSize(9)
      label.textColor = $.NSColor.grayColor
      label.sizeToFit
      label.setFrameOrigin($.NSMakePoint((pageW - Number(label.frame.size.width)) / 2, Math.max(4, m / 2 - 7)))
      page.addSubview(label)
    }
    var one = $.PDFDocument.alloc.initWithData(page.dataWithPDFInsideRect(page.bounds))
    if (one.isNil() || Number(one.pageCount) < 1) throw new Error('macOS could not draw page ' + (p + 1))
    doc.insertPageAtIndex(one.pageAtIndex(0), Number(doc.pageCount))
  }
  var attrs = $.NSMutableDictionary.alloc.init
  if (title) attrs.setObjectForKey(title, $.PDFDocumentTitleAttribute)
  attrs.setObjectForKey('Xerxes', $.PDFDocumentCreatorAttribute)
  doc.documentAttributes = attrs
  if (!doc.writeToFile(pdfPath)) throw new Error('macOS could not save the PDF')
  return JSON.stringify({ pages: n, images: images, scaled: scaled })
}`

/** Default runner: direct argv spawn (no shell), a scrubbed environment, a hard timeout, and abort support. */
export async function runPdfCommand(argv: readonly string[], options: { readonly timeoutMs: number; readonly signal?: AbortSignal }): Promise<PdfCommandResult> {
  const [command, ...args] = argv
  if (command === undefined) throw new Error('the PDF renderer needs an executable')
  if (options.signal?.aborted) throw abortError()
  const proc = Bun.spawn([command, ...args], { env: { ...RENDER_ENV }, stdin: 'ignore', stdout: 'pipe', stderr: 'pipe' })
  let timedOut = false
  const kill = (): void => { try { proc.kill() } catch { /* already exited */ } }
  const timer = setTimeout(() => { timedOut = true; kill() }, options.timeoutMs)
  timer.unref?.()
  options.signal?.addEventListener('abort', kill, { once: true })
  try {
    const [stdout, stderr, code] = await Promise.all([new Response(proc.stdout).text(), new Response(proc.stderr).text(), proc.exited])
    if (options.signal?.aborted) throw abortError()
    return { code, stdout, stderr, timedOut }
  } finally {
    clearTimeout(timer)
    options.signal?.removeEventListener('abort', kill)
  }
}

/** The zero-install macOS renderer: AppKit's HTML importer and PDFKit, through the system osascript. */
export function createMacOSPdfRenderer(options: MacOSPdfRendererOptions = {}): PdfRenderPort {
  const osascript = options.osascriptPath ?? DEFAULT_OSASCRIPT_PATH, runner = options.runner ?? runPdfCommand
  const timeoutMs = options.timeoutMs ?? DEFAULT_PDF_RENDER_TIMEOUT_MS
  return {
    async render(request, signal) {
      const argv = [
        osascript, '-l', 'JavaScript', '-e', PDF_RENDER_JXA,
        request.htmlPath, request.pdfPath, String(request.pageWidth), String(request.pageHeight), String(request.margin),
        request.title, request.pageBreakMarker, String(request.maxPages), request.pageNumbers ? '1' : '0',
      ]
      let result: PdfCommandResult
      try { result = await runner(argv, { timeoutMs, ...(signal === undefined ? {} : { signal }) }) } catch (error) {
        if ((error as NodeJS.ErrnoException | undefined)?.code === 'ENOENT') throw new Error(`${osascript} was not found, so macOS cannot render the PDF`)
        throw error
      }
      if (result.timedOut) throw new Error(`rendering the PDF took longer than ${Math.round(timeoutMs / 1000)} seconds and was stopped; split the document or shrink its images`)
      if (result.code !== 0) throw new Error(`macOS could not render the PDF: ${osascriptError(result.stderr) || `osascript exited with code ${String(result.code)}`}`)
      return parseRenderResult(result.stdout)
    },
  }
}

/** The script's own message from osascript's "execution error: Error: <message> (-2700)" line. */
export function osascriptError(stderr: string): string {
  const text = stderr.trim()
  const match = /execution error:\s*(?:Error:\s*)?([\s\S]*?)(?:\s*\(-?\d+\))?\s*$/u.exec(text)
  const message = (match?.[1] ?? text).replace(/\s+/gu, ' ').trim()
  return message.length > MAX_ERROR_CHARS ? `${message.slice(0, MAX_ERROR_CHARS - 1)}…` : message
}

function parseRenderResult(stdout: string): PdfRenderResult {
  const line = stdout.trim().split('\n').at(-1) ?? ''
  let parsed: unknown
  try { parsed = JSON.parse(line) } catch { throw new Error(`the PDF renderer returned an unexpected reply: ${line.slice(0, 200)}`) }
  const count = (key: string): number => {
    const v = isRecord(parsed) ? parsed[key] : undefined
    if (typeof v !== 'number' || !Number.isInteger(v) || v < 0) throw new Error(`the PDF renderer returned an unexpected reply: ${line.slice(0, 200)}`)
    return v
  }
  return { pages: count('pages'), images: count('images'), scaledImages: count('scaled') }
}

function abortError(): Error {
  const error = new Error('PDF rendering was cancelled')
  error.name = 'AbortError'
  return error
}
