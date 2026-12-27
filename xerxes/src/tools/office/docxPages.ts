// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { isRecord } from '../../core/parse.js'
import { DEFAULT_OSASCRIPT_PATH, runPdfCommand, type PdfCommandRunner } from '../pdfRender.js'
import { inlineText, type Block, type Cell } from './blocks.js'
import { columnWidths, WORD_PAGES, type DocxOptions } from './docx.js'
import type { PictureInfo } from './package.js'

/**
 * About how many pages a Word file takes. Nothing here opens Word: macOS measures the text with the same
 * font and spacing the file asks for, and the heights are put on pages. Without this a model has no way
 * to keep to "one page" but to make the document again as a PDF, over and over.
 */
export interface DocxLength { readonly pages: number; /** How much of the last page is used, 0 to 1. */ readonly lastPage: number }
export interface DocxLengthOptions { readonly platform?: NodeJS.Platform; readonly osascriptPath?: string; readonly runner?: PdfCommandRunner; readonly timeoutMs?: number }

interface Text { readonly t: string; readonly s: number; readonly w: number; readonly b?: boolean; readonly f?: string }
/** One thing on the page: a paragraph that may be split between lines, a table row that may not, a fixed gap, or a new page. */
type Item =
  | { readonly k: 'p'; readonly c: readonly [Text]; readonly m: number; readonly u: number; readonly d: number; /** Kept with what follows. */ readonly n?: boolean }
  | { readonly k: 'r'; readonly c: readonly Text[]; readonly m: number; readonly u: number; readonly d: number }
  | { readonly k: 'g'; readonly h: number }
  | { readonly k: 'b' }

const MAX_ITEMS = 5_000, TIMEOUT_MS = 10_000, BODY = 11, HEADINGS = [{ s: 16, u: 18, d: 6 }, { s: 13, u: 14, d: 4 }, { s: 11.5, u: 11, d: 3 }, { s: 11, u: 10, d: 2 }]

/** The sizes and gaps of `stylesXml`, in points. */
export function docxItems(blocks: readonly Block[], pictures: ReadonlyMap<string, PictureInfo>, options: Pick<DocxOptions, 'title' | 'showTitle' | 'subtitle'>, width: number, height: number): Item[] {
  const items: Item[] = [], text = (t: string, s: number, m: number, u: number, d: number, more: { b?: boolean; f?: string; n?: boolean; in?: number } = {}): void => {
    items.push({ k: 'p', c: [{ t: t || ' ', s, w: width - (more.in ?? 0), ...(more.b ? { b: true } : {}), ...(more.f ? { f: more.f } : {}) }], m, u, d, ...(more.n ? { n: true } : {}) })
  }
  const walk = (list: readonly Block[], inset: number, level: number): void => list.forEach((block, i) => {
    switch (block.kind) {
      case 'heading': { const h = HEADINGS[Math.min(block.level, 4) - 1]!; text(inlineText(block.inlines), h.s, 1.05, h.u, h.d, { b: true, n: true }); return }
      case 'paragraph': text(inlineText(block.inlines), BODY, 1.13, 0, 7, { in: inset }); return
      case 'quote': walk(block.blocks, inset + 36, level); return
      case 'code': for (const line of block.text.split('\n')) text(line, 9.5, 1, 0, 0, { f: 'Courier New', in: inset }); return
      case 'rule': text('', BODY, 1.13, 3, 9); return
      case 'pageBreak': items.push({ k: 'b' }); return
      case 'image': {
        const picture = pictures.get(block.src)
        if (!picture) { if (block.alt) text(`[Picture: ${block.alt}]`, BODY, 1.13, 0, 7, { in: inset }); return }
        const w = picture.width * 0.75, h = picture.height * 0.75
        items.push({ k: 'g', h: h * Math.min(1, (width - inset) / w, height * 0.8 / h) + 7 }); return
      }
      case 'list': for (const item of block.items) {
        const [first, ...rest] = item, lead = first?.kind === 'paragraph' ? first : undefined, inner = 36 + level * 18
        text(lead ? inlineText(lead.inlines) : '', BODY, 1.13, 0, 3.5, { in: inner })
        walk(lead ? rest : item, inner, level + 1)
      } return
      case 'table': {
        const widths = columnWidths(block.header, block.rows, width), row = (cells: readonly Cell[], b: boolean): void => {
          items.push({ k: 'r', c: widths.map((w, c) => ({ t: inlineText(cells[c]?.inlines ?? []) || ' ', s: 10, w: Math.max(12, w - 10.8), ...(b ? { b: true } : {}) })), m: 1.05, u: 3, d: 3.5 })
        }
        row(block.header, true)
        for (const cells of block.rows) row(cells, false)
        const next = list[i + 1]
        items.push({ k: 'g', h: next === undefined || next.kind === 'table' ? 15 : 9 })
      }
    }
  })
  if (options.showTitle) text(options.title, 24, 1, 0, 6, { b: true, n: true })
  if (options.subtitle) text(options.subtitle, 13, 1.13, 0, 16)
  walk(blocks, 0, 0)
  return items
}

/** Measures every text, then fills pages: paragraphs break between lines, rows stay whole, a heading goes with what follows it. */
export const DOCX_LENGTH_JXA = `ObjC.import('AppKit')
function run(argv) {
  var raw = $.NSString.stringWithContentsOfFileEncodingError(argv[0], 4, null)
  if (raw.isNil()) throw new Error('could not read the measurements')
  var job = JSON.parse(ObjC.unwrap(raw)), H = job.height, fonts = {}, manager = $.NSFontManager.sharedFontManager
  function font(name, size, bold) {
    var key = name + '|' + size + '|' + (bold ? 1 : 0)
    if (!fonts[key]) {
      var f = $.NSFont.fontWithNameSize(name, size), away = f.isNil(), calibri = away && /^calibri/i.test(name)
      // Word brings Calibri along and a Mac without Word does not have it: Helvetica is a tenth wider, with lower lines.
      if (away) f = $.NSFont.fontWithNameSize('Helvetica', size)
      if (bold) f = manager.convertFontToHaveTrait(f, 2)
      var own = Number(f.ascender) - Number(f.descender) + Number(f.leading)
      fonts[key] = { font: f, own: own, line: calibri ? size * 1.22 : own, wide: calibri ? 1.11 : 1 }
    }
    return fonts[key]
  }
  function lines(c) {
    var f = font(c.f || job.font, c.s, c.b), text = $.NSTextStorage.alloc.init, layout = $.NSLayoutManager.alloc.init, box = $.NSTextContainer.alloc.initWithContainerSize($.NSMakeSize(c.w * f.wide, 1e7))
    text.replaceCharactersInRangeWithString($.NSMakeRange(0, 0), c.t)
    text.addAttributeValueRange($.NSFontAttributeName, f.font, $.NSMakeRange(0, Number(text.length)))
    box.lineFragmentPadding = 0
    layout.addTextContainer(box); text.addLayoutManager(layout); layout.glyphRangeForTextContainer(box)
    return { n: Math.max(1, Math.round(Number(layout.usedRectForTextContainer(box).size.height) / f.own)), h: f.line }
  }
  var pages = 1, y = 0, held = 0
  function turn() { pages++; y = 0 }
  for (var i = 0; i < job.items.length; i++) {
    var it = job.items[i]
    if (it.k === 'b') { if (y > 0) turn(); held = 0; continue }
    if (it.k === 'g') { if (y > 0 && y + it.h > H + 9) turn(); y += Math.min(it.h, H); held = 0; continue }
    var tall = 0, line = 0
    it.c.forEach(function (c) { var l = lines(c); if (l.n * l.h > tall) { tall = l.n * l.h; line = l.h } })
    line *= it.m; tall *= it.m
    var top = y > 0 ? it.u : (it.k === 'r' ? it.u : 0)
    if (it.k === 'r' || it.n) {
      if (y > 0 && y + top + tall > H) { var carry = held; turn(); y = carry; top = it.k === 'r' ? it.u : 0 }
      y += top + tall + it.d
      held = it.n ? held + top + tall + it.d : 0
      continue
    }
    var left = Math.round(tall / line)
    y += top
    if (held > 0 && y + line * Math.min(left, 2) > H) { var c2 = held; turn(); y = c2 }
    while (left > 0) {
      var fit = Math.floor((H - y + 0.5) / line)
      if (fit >= left) { y += left * line; break }
      if (fit < 2) fit = 0
      left -= fit; turn()
    }
    y += it.d; held = 0
  }
  return JSON.stringify({ pages: pages, last: Math.min(1, y / H) })
}`

/** Undefined wherever this computer cannot tell; a length is a help, never a reason for a document to fail. */
export async function docxLength(blocks: readonly Block[], pictures: ReadonlyMap<string, PictureInfo>, options: DocxOptions, given: DocxLengthOptions = {}, signal?: AbortSignal): Promise<DocxLength | undefined> {
  if ((given.platform ?? process.platform) !== 'darwin') return undefined
  const [w, h] = WORD_PAGES[options.pageSize], [pageWidth, pageHeight] = options.landscape ? [h, w] : [w, h], width = (pageWidth - 2 * options.margin) / 20, height = (pageHeight - 2 * options.margin) / 20
  const items = docxItems(blocks, pictures, options, width, height)
  if (!items.length || items.length > MAX_ITEMS) return undefined
  let scratch: string | undefined
  try {
    scratch = await mkdtemp(join(tmpdir(), 'xerxes-docx-'))
    const job = join(scratch, 'job.json')
    await writeFile(job, JSON.stringify({ font: options.font, height, items }), 'utf8')
    const result = await (given.runner ?? runPdfCommand)([given.osascriptPath ?? DEFAULT_OSASCRIPT_PATH, '-l', 'JavaScript', '-e', DOCX_LENGTH_JXA, job], { timeoutMs: given.timeoutMs ?? TIMEOUT_MS, ...(signal === undefined ? {} : { signal }) })
    const parsed: unknown = result.code === 0 && !result.timedOut ? JSON.parse(result.stdout) : undefined
    return isRecord(parsed) && typeof parsed.pages === 'number' && typeof parsed.last === 'number' ? { pages: parsed.pages, lastPage: parsed.last } : undefined
  } catch { return undefined }
  finally { if (scratch) await rm(scratch, { recursive: true, force: true }) }
}
