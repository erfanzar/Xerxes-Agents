// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Buffer } from 'node:buffer'
import { readFile, stat } from 'node:fs/promises'
import { extname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { ValidationError } from '../core/errors.js'
import { errorMessage } from '../core/parse.js'

export type PdfSourceKind = 'markdown' | 'html' | 'text'
export interface PdfHtmlInput {
  readonly kind: PdfSourceKind; readonly text: string
  /** Folder that relative image paths are read from; undefined means the workspace root. */
  readonly baseDir?: string
  /** Plain ASCII token the renderer turns into page breaks. */
  readonly pageBreakMarker: string
}
export interface PdfHtmlPorts {
  /** Resolve a path the agent may read. Throws when it escapes the workspace or names private data. */
  readonly resolveReadable: (candidate: string) => Promise<string>
  readonly readBytes?: (path: string) => Promise<Uint8Array>
  readonly fileSize?: (path: string) => Promise<number>
  readonly markdownToHtml?: (markdown: string) => string
}
export interface PreparedPdfHtml {
  readonly html: string; readonly title?: string; readonly warnings: readonly string[]
  readonly embeddedImages: number; readonly pageBreaks: number
}

export const MAX_PDF_IMAGE_BYTES = 20_000_000
export const MAX_PDF_IMAGES_TOTAL_BYTES = 60_000_000
const MAX_WARNINGS = 8, MAX_TITLE_CHARS = 200, MAX_SHOWN_SRC = 80
const IMAGE_TYPES: Readonly<Record<string, string>> = {
  '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.gif': 'image/gif', '.bmp': 'image/bmp',
  '.tif': 'image/tiff', '.tiff': 'image/tiff', '.webp': 'image/webp', '.heic': 'image/heic', '.svg': 'image/svg+xml',
}
// Elements that run code, load other documents or media, or redirect the import. None of them draw in a PDF.
const DROPPED_ELEMENTS = 'script, iframe, frame, frameset, object, embed, applet, base, audio, video, source, track, template, portal'
const DATA_IMAGE = /^data:image\/[a-z0-9.+-]+[;,]/iu
const URL_SCHEME = /^[a-z][a-z0-9+.-]*:/iu
const BREAK_BEFORE = /(?:^|;)\s*(?:page-break-before\s*:\s*(?:always|page|left|right)|break-before\s*:\s*(?:page|left|right|recto|verso))\b/iu
const BREAK_AFTER = /(?:^|;)\s*(?:page-break-after\s*:\s*(?:always|page|left|right)|break-after\s*:\s*(?:page|left|right|recto|verso))\b/iu
const BREAK_CLASS = /(?:^|\s)(?:page-break|pagebreak|new-page)(?:\s|$)/iu
const MARKDOWN_BREAK_LINE = /^[ \t]*\\(?:pagebreak|newpage)[ \t]*$/gmu
const SVG_NS = 'http://www.w3.org/2000/svg', XLINK_NS = 'http://www.w3.org/1999/xlink'

/**
 * Base look for Markdown, plain text and unstyled HTML. Only CSS that AppKit's HTML importer honours: fonts, colours,
 * margins, padding, table borders and backgrounds. Author styles come later in the document, so they win.
 */
export const PDF_BASE_CSS = [
  'body { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; font-size: 10.5pt; line-height: 1.4; color: #1f1f1f; }',
  'h1 { font-size: 22pt; margin: 0 0 10pt 0; } h2 { font-size: 15pt; margin: 18pt 0 6pt 0; } h3 { font-size: 12.5pt; margin: 14pt 0 4pt 0; }',
  'h4, h5, h6 { font-size: 11pt; margin: 12pt 0 4pt 0; } p { margin: 0 0 8pt 0; } ul, ol { margin: 0 0 8pt 0; }',
  'table { border-collapse: collapse; margin: 4pt 0 12pt 0; } th, td { border: 0.5pt solid #bdbdbd; padding: 3pt 7pt; } th { background-color: #f1f1f1; }',
  'code { font-family: Menlo, Monaco, monospace; font-size: 9pt; }',
  'pre { font-family: Menlo, Monaco, monospace; font-size: 8.5pt; background-color: #f5f5f5; padding: 8pt; margin: 0 0 10pt 0; }',
  'pre.xerxes-plain-text { white-space: pre-wrap; background-color: transparent; padding: 0; font-size: 9.5pt; }',
  'blockquote { color: #555555; margin: 0 0 8pt 14pt; } a { color: #0b57d0; }',
].join('\n')

/** Markdown, plain text or HTML in; one self-contained, sanitized UTF-8 HTML document out, ready for the renderer. */
export async function preparePdfHtml(input: PdfHtmlInput, ports: PdfHtmlPorts): Promise<PreparedPdfHtml> {
  if (!/^[A-Z0-9]{8,}$/u.test(input.pageBreakMarker)) throw new ValidationError('pageBreakMarker', 'must be 8 or more uppercase ASCII letters or digits')
  const source = input.kind === 'markdown' ? wrapBody(renderMarkdown(input.text, ports.markdownToHtml))
    : input.kind === 'text' ? wrapBody(`<pre class="xerxes-plain-text">${escapeHtml(input.text)}</pre>`)
      : input.text
  const scan = scanDocument(source)
  const warnings = new Set<string>()
  const images = await loadImages(scan.imageSources, input.baseDir, ports, warnings)
  let pageBreaks = 0
  const marker = `<p>${input.pageBreakMarker}</p>`
  const cleaned = new HTMLRewriter()
    .on(DROPPED_ELEMENTS, { element(e) { e.remove() } })
    .on('meta', { element(e) { if (e.hasAttribute('charset') || e.hasAttribute('http-equiv')) e.remove() } })
    .on('link', { element(e) {
      if (/\bstylesheet\b/iu.test(e.getAttribute('rel') ?? '')) warnings.add('A linked stylesheet was not loaded; put the CSS in a <style> element.')
      e.remove()
    } })
    .on('img', { element(e) {
      const data = images.get((e.getAttribute('src') ?? '').trim())
      if (data === undefined) { e.remove(); return }
      e.setAttribute('src', data)
    } })
    .on('input', { element(e) {
      if ((e.getAttribute('type') ?? '').toLowerCase() === 'checkbox') e.replace(e.hasAttribute('checked') ? '\u2611 ' : '\u2610 ')
    } })
    .on('style', cssTextHandler(warnings))
    .on('*', { element(e) {
      const tag = e.tagName.toLowerCase()
      for (const [name, value] of [...e.attributes]) {
        const lower = name.toLowerCase(), target = value.trim()
        if (lower.startsWith('on') || lower === 'srcset' || lower === 'formaction' || lower === 'background') e.removeAttribute(name)
        else if (lower === 'style') e.setAttribute(name, sanitizeCss(value, warnings))
        else if (lower !== 'href' && lower !== 'xlink:href' && lower !== 'src') continue
        // Links stay clickable; anything else may only point inside the document or carry an inline image.
        else if (tag === 'a' && lower === 'href' ? /^(?:javascript|vbscript|data):/iu.test(target) : !(target.startsWith('#') || DATA_IMAGE.test(target))) e.removeAttribute(name)
      }
      const style = e.getAttribute('style') ?? ''
      if (BREAK_BEFORE.test(style) || BREAK_CLASS.test(e.getAttribute('class') ?? '')) { e.before(marker, { html: true }); pageBreaks += 1 }
      if (BREAK_AFTER.test(style)) { e.after(marker, { html: true }); pageBreaks += 1 }
    } })
    .transform(source)
  const { html: withSvg, converted } = inlineSvgAsImages(cleaned)
  const css = input.kind === 'html' && scan.styled ? '' : `<style>\n${PDF_BASE_CSS}\n</style>`
  const html = withHead(withSvg, `<meta charset="utf-8">${css}`)
  const title = cleanTitle(scan.title) ?? cleanTitle(scan.heading)
  return { html, ...(title === undefined ? {} : { title }), warnings: [...warnings].slice(0, MAX_WARNINGS), embeddedImages: [...images.values()].length + converted, pageBreaks }
}

function renderMarkdown(markdown: string, convert: ((markdown: string) => string) | undefined): string {
  const text = markdown.replace(MARKDOWN_BREAK_LINE, '<div style="page-break-after: always"></div>')
  if (convert !== undefined) return convert(text)
  const md = (Bun as { markdown?: { html?: (source: string, options?: Bun.markdown.Options) => string } }).markdown
  if (typeof md?.html !== 'function') throw new ValidationError('markdown', 'cannot be converted: this Bun has no Markdown renderer; pass html instead')
  return md.html(text, { tables: true, strikethrough: true, tasklists: true, autolinks: true })
}

const wrapBody = (body: string): string => `<!DOCTYPE html>\n<html><head></head><body>\n${body}\n</body></html>`
export const escapeHtml = (text: string): string => text.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;')

interface DocumentScan { readonly imageSources: readonly string[]; readonly styled: boolean; readonly title: string; readonly heading: string }

function scanDocument(html: string): DocumentScan {
  const sources: string[] = []
  let styled = false, title = '', heading = '', headingDone = false, inHeading = false
  new HTMLRewriter()
    .on('img', { element(e) { const src = e.getAttribute('src')?.trim(); if (src) sources.push(src) } })
    .on('style', { element() { styled = true } })
    .on('[style]', { element() { styled = true } })
    .on('title', { text(t) { title += t.text } })
    .on('h1', {
      element(e) { if (headingDone) return; inHeading = true; e.onEndTag(() => { inHeading = false; headingDone = true }) },
      text(t) { if (inHeading && !headingDone) heading += t.text },
    })
    .transform(html)
  return { imageSources: [...new Set(sources)], styled, title, heading }
}

async function loadImages(sources: readonly string[], baseDir: string | undefined, ports: PdfHtmlPorts, warnings: Set<string>): Promise<Map<string, string>> {
  const out = new Map<string, string>(), size = ports.fileSize ?? (async (p: string) => (await stat(p)).size)
  const read = ports.readBytes ?? (async (p: string) => new Uint8Array(await readFile(p)))
  let total = 0
  for (const src of sources) {
    const shown = src.length > MAX_SHOWN_SRC ? `${src.slice(0, MAX_SHOWN_SRC - 1)}…` : src
    if (src.toLowerCase().startsWith('data:')) {
      if (DATA_IMAGE.test(src)) out.set(src, src)
      else warnings.add('A data: URL that is not an image was left out.')
      continue
    }
    if (src.startsWith('//') || (URL_SCHEME.test(src) && !src.toLowerCase().startsWith('file:'))) {
      warnings.add(`Image ${shown} was left out: remote images are never fetched. Save it in the workspace and use its path.`)
      continue
    }
    const type = IMAGE_TYPES[extname(localPath(src)).toLowerCase()]
    if (type === undefined) { warnings.add(`Image ${shown} was left out: use a .png, .jpg, .gif, .svg, .webp, .heic, .tiff or .bmp file.`); continue }
    try {
      const path = await ports.resolveReadable(src.toLowerCase().startsWith('file:') ? fileURLToPath(src) : baseDir === undefined ? localPath(src) : join(baseDir, localPath(src)))
      const bytes = await size(path)
      if (bytes > MAX_PDF_IMAGE_BYTES) { warnings.add(`Image ${shown} was left out: it is larger than ${MAX_PDF_IMAGE_BYTES / 1_000_000} MB.`); continue }
      if (total + bytes > MAX_PDF_IMAGES_TOTAL_BYTES) { warnings.add(`Image ${shown} was left out: images together may not pass ${MAX_PDF_IMAGES_TOTAL_BYTES / 1_000_000} MB.`); continue }
      total += bytes
      out.set(src, `data:${type};base64,${Buffer.from(await read(path)).toString('base64')}`)
    } catch (error) {
      warnings.add(`Image ${shown} was left out: ${errorMessage(error)}`)
    }
  }
  return out
}

/** Local image paths that Markdown or HTML text names, for policy checks before the tool runs. Remote and data: images are skipped. */
export function documentImagePaths(text: string): string[] {
  const out = new Set<string>()
  const add = (raw: string | undefined): void => {
    const src = raw?.trim()
    if (!src || src.startsWith('//') || src.toLowerCase().startsWith('data:')) return
    if (src.toLowerCase().startsWith('file:')) { try { out.add(fileURLToPath(src)) } catch { /* not a local file URL */ } return }
    if (!URL_SCHEME.test(src)) out.add(localPath(src))
  }
  for (const m of text.matchAll(/<img\b[^>]*?\bsrc\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))/giu)) add(m[1] ?? m[2] ?? m[3])
  for (const m of text.matchAll(/!\[[^\]]*\]\(\s*(?:<([^>]*)>|([^)\s]+))/gu)) add(m[1] ?? m[2])
  return [...out]
}

function localPath(src: string): string {
  const bare = src.replace(/[?#].*$/u, '')
  try { return decodeURIComponent(bare) } catch { return bare }
}

/** Buffer a <style> element's text (it can arrive in chunks), then emit it sanitized. */
function cssTextHandler(warnings: Set<string>): HTMLRewriterTypes.HTMLRewriterElementContentHandlers {
  let buffer = ''
  return {
    text(chunk) {
      buffer += chunk.text
      if (!chunk.lastInTextNode) { chunk.remove(); return }
      chunk.replace(sanitizeCss(buffer, warnings).replace(/<\//gu, '<\\/'), { html: true })
      buffer = ''
    },
  }
}

/** Drop @import rules and every url() that is not an inline image, so CSS can never reach out of the document. */
export function sanitizeCss(css: string, warnings?: Set<string>): string {
  let out = css.replace(/@import\b[^;]*;?/giu, () => { warnings?.add('A CSS @import was dropped; put the CSS in the document.'); return '' })
  out = out.replace(/url\(\s*(['"]?)([\s\S]*?)\1\s*\)/giu, (whole, _q: string, target: string) => {
    if (DATA_IMAGE.test(target.trim())) return whole
    warnings?.add('A CSS url() was dropped; only inline data: images are allowed in CSS.')
    return 'none'
  })
  return out
}

/** AppKit draws an inline <svg> as bare text, but renders the same SVG as an image, so each top-level one becomes an <img>. */
export function inlineSvgAsImages(html: string): { readonly html: string; readonly converted: number } {
  const lower = html.toLowerCase()
  let out = '', cursor = 0, converted = 0
  for (let start = findTag(lower, 'svg', 0); start >= 0; start = findTag(lower, 'svg', cursor)) {
    let depth = 0, at = start, end = -1
    while (at >= 0) {
      const open = findTag(lower, 'svg', at), close = lower.indexOf('</svg', at)
      if (close < 0) break
      if (open >= 0 && open < close) { depth += 1; at = open + 4; continue }
      depth -= 1; at = close + 5
      if (depth === 0) { end = lower.indexOf('>', close); break }
    }
    if (end < 0) break
    out += html.slice(cursor, start) + svgImage(html.slice(start, end + 1))
    cursor = end + 1; converted += 1
  }
  return { html: out + html.slice(cursor), converted }
}

function findTag(lower: string, tag: string, from: number): number {
  for (let i = lower.indexOf(`<${tag}`, from); i >= 0; i = lower.indexOf(`<${tag}`, i + 1)) {
    if (/[\s/>]/u.test(lower.charAt(i + tag.length + 1))) return i
  }
  return -1
}

function svgImage(svg: string): string {
  const open = /^<svg\b[^>]*>/iu.exec(svg)?.[0] ?? '<svg>'
  let tag = open
  if (!/\sxmlns\s*=/iu.test(tag)) tag = tag.replace(/^<svg\b/iu, `<svg xmlns="${SVG_NS}"`)
  if (svg.includes('xlink:') && !/\sxmlns:xlink\s*=/iu.test(tag)) tag = tag.replace(/^<svg\b/iu, `<svg xmlns:xlink="${XLINK_NS}"`)
  const box = /\sviewBox\s*=\s*["']\s*[-\d.]+[\s,]+[-\d.]+[\s,]+([\d.]+)[\s,]+([\d.]+)\s*["']/iu.exec(tag)
  if (box && !/\swidth\s*=/iu.test(tag)) tag = tag.replace(/^<svg\b/iu, `<svg width="${box[1]}"`)
  if (box && !/\sheight\s*=/iu.test(tag)) tag = tag.replace(/^<svg\b/iu, `<svg height="${box[2]}"`)
  const document = tag + svg.slice(open.length)
  return `<img alt="" src="data:image/svg+xml;base64,${Buffer.from(document, 'utf8').toString('base64')}">`
}

/** Put the head markup right after the doctype (or first), so the charset is declared before any text. */
function withHead(html: string, head: string): string {
  const body = html.replace(/^\uFEFF/u, '')
  const doctype = /^\s*<!doctype[^>]*>/iu.exec(body)
  return doctype ? `${doctype[0]}${head}${body.slice(doctype[0].length)}` : `${head}${body}`
}

function cleanTitle(raw: string): string | undefined {
  const text = decodeEntities(raw).replace(/\s+/gu, ' ').trim()
  if (!text) return undefined
  return text.length > MAX_TITLE_CHARS ? `${text.slice(0, MAX_TITLE_CHARS - 1)}…` : text
}

const ENTITIES: Readonly<Record<string, string>> = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ' }
function decodeEntities(text: string): string {
  return text.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/giu, (whole, entity: string) => {
    const named = ENTITIES[entity.toLowerCase()]
    if (named !== undefined) return named
    if (!entity.startsWith('#')) return whole
    const code = entity[1] === 'x' || entity[1] === 'X' ? Number.parseInt(entity.slice(2), 16) : Number.parseInt(entity.slice(1), 10)
    return Number.isInteger(code) && code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : whole
  })
}
