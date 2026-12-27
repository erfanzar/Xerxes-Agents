// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../../core/errors.js'
import { parseXmlTree, type XmlNode } from '../../daemon/previews/xmlTree.js'

export interface Inline {
  readonly text: string; readonly bold?: boolean; readonly italic?: boolean; readonly code?: boolean; readonly strike?: boolean
  readonly underline?: boolean; readonly raised?: 'superscript' | 'subscript'; readonly link?: string
  /** A line break; `text` is empty. */
  readonly lineBreak?: boolean
}
export type Align = 'left' | 'center' | 'right'
export interface Cell { readonly inlines: readonly Inline[]; readonly align?: Align }
export type Block =
  | { readonly kind: 'heading'; readonly level: number; readonly inlines: readonly Inline[] }
  | { readonly kind: 'paragraph'; readonly inlines: readonly Inline[]; readonly align?: Align }
  | { readonly kind: 'quote'; readonly blocks: readonly Block[] }
  | { readonly kind: 'list'; readonly ordered: boolean; readonly start: number; readonly items: readonly (readonly Block[])[] }
  | { readonly kind: 'table'; readonly header: readonly Cell[]; readonly rows: readonly (readonly Cell[])[] }
  | { readonly kind: 'code'; readonly text: string }
  | { readonly kind: 'image'; readonly src: string; readonly alt: string }
  | { readonly kind: 'rule' }
  | { readonly kind: 'pageBreak' }

type Marks = Omit<Inline, 'text' | 'lineBreak'>
const BREAK_LINE = /^[ \t]*\\(?:pagebreak|newpage)[ \t]*$/gmu
const VOID_TAG = /<(br|hr|img|input|wbr|col)\b((?:[^>"']|"[^"]*"|'[^']*')*?)\/?>/giu
const CHECKED = /\schecked(?=\s|$)/iu
const HTML_ENTITIES: Readonly<Record<string, string>> = {
  nbsp: '\u00a0', copy: '©', reg: '®', trade: '™', hellip: '…', mdash: '—', ndash: '–', lsquo: '‘', rsquo: '’', ldquo: '“', rdquo: '”',
  bull: '•', middot: '·', euro: '€', pound: '£', yen: '¥', cent: '¢', sect: '§', para: '¶', deg: '°', times: '×', divide: '÷', plusmn: '±', rarr: '→', larr: '←',
}
const BLOCK_TAGS = new Set(['p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'ul', 'ol', 'table', 'pre', 'blockquote', 'hr', 'div', 'section', 'article', 'header', 'footer', 'main', 'figure', 'img', 'dl'])
const SKIPPED = new Set(['script', 'style', 'head', 'iframe', 'object', 'svg', 'template', 'noscript'])

/** Markdown (or simple HTML) as document blocks. `\pagebreak` on its own line starts a new page. */
export function documentBlocks(source: string, kind: 'markdown' | 'html'): Block[] {
  let html = source
  if (kind === 'markdown') {
    const md = (Bun as { markdown?: { html?: (text: string, options?: Bun.markdown.Options) => string } }).markdown
    if (typeof md?.html !== 'function') throw new ValidationError('markdown', 'cannot be converted: this Bun has no Markdown reader')
    html = md.html(source.replace(BREAK_LINE, '\n<div class="page-break"></div>\n'), { tables: true, strikethrough: true, tasklists: true, autolinks: true })
  }
  const named = html.replace(/&([a-z]+);/giu, (whole, name: string) => HTML_ENTITIES[name] ?? whole)
  return readBlocks(parseXmlTree(named.replace(VOID_TAG, (_, tag: string, rest: string) => `<${tag.toLowerCase()}${rest.replace(CHECKED, ' checked="checked"')}/>`)))
}

const tagOf = (node: XmlNode): string => node.name.toLowerCase()
const alignOf = (node: XmlNode): Align | undefined => {
  const value = (node.attributes['align'] ?? /text-align\s*:\s*(\w+)/iu.exec(node.attributes['style'] ?? '')?.[1] ?? '').toLowerCase()
  return value === 'left' || value === 'center' || value === 'right' ? value : undefined
}

function readBlocks(parent: XmlNode): Block[] {
  const blocks: Block[] = []
  let loose: Inline[] = []
  const flush = (): void => { const text = trimInlines(loose); if (text.length) blocks.push({ kind: 'paragraph', inlines: text }); loose = [] }
  for (const child of parent.children) {
    if (typeof child === 'string') { loose.push(...textInline(child, {})); continue }
    const tag = tagOf(child)
    if (SKIPPED.has(tag)) continue
    if (!BLOCK_TAGS.has(tag) && !hasBlock(child)) { loose.push(...readInlines(child, {})); continue }
    flush()
    blocks.push(...readBlock(child, tag))
  }
  flush()
  return blocks
}

const hasBlock = (node: XmlNode): boolean => node.children.some(c => typeof c !== 'string' && (BLOCK_TAGS.has(tagOf(c)) || hasBlock(c)))

function readBlock(node: XmlNode, tag: string): Block[] {
  if (/^h[1-6]$/u.test(tag)) return [{ kind: 'heading', level: Number(tag[1]), inlines: trimInlines(childInlines(node, {})) }]
  switch (tag) {
    case 'hr': return [{ kind: 'rule' }]
    case 'img': return [{ kind: 'image', src: node.attributes['src'] ?? '', alt: node.attributes['alt'] ?? '' }]
    case 'pre': return [{ kind: 'code', text: plainText(node).replace(/\n$/u, '') }]
    case 'blockquote': return [{ kind: 'quote', blocks: readBlocks(node) }]
    case 'ul': case 'ol': return [readList(node, tag === 'ol')]
    case 'table': return readTable(node)
    case 'p': {
      // A picture in a paragraph becomes its own block, between the words around it.
      const out: Block[] = [], align = alignOf(node)
      let run: (XmlNode | string)[] = []
      const flush = (): void => {
        const inlines = trimInlines(childInlines({ ...node, children: run }, {}))
        if (inlines.length) out.push({ kind: 'paragraph', inlines, ...(align === undefined ? {} : { align }) })
        run = []
      }
      for (const child of node.children) {
        if (typeof child !== 'string' && tagOf(child) === 'img') { flush(); out.push(...readBlock(child, 'img')) }
        else run.push(child)
      }
      flush()
      return out
    }
    default: {
      const style = node.attributes['style'] ?? '', broken = /(?:^|\s)(?:page-break|pagebreak|new-page)(?:\s|$)/iu.test(node.attributes['class'] ?? '')
      const inner = readBlocks(node)
      return [...(broken || /break-before\s*:\s*(?:page|always)/iu.test(style) ? [{ kind: 'pageBreak' } as const] : []), ...inner,
        ...(/break-after\s*:\s*(?:page|always)/iu.test(style) ? [{ kind: 'pageBreak' } as const] : [])]
    }
  }
}

function readList(node: XmlNode, ordered: boolean): Block {
  const start = Number.parseInt(node.attributes['start'] ?? '1', 10)
  const items = node.children.filter((c): c is XmlNode => typeof c !== 'string' && tagOf(c) === 'li').map(readBlocks)
  return { kind: 'list', ordered, start: Number.isInteger(start) && start >= 0 ? start : 1, items }
}

function readTable(node: XmlNode): Block[] {
  const rows: { readonly cells: Cell[]; readonly head: boolean }[] = []
  const visit = (parent: XmlNode, inHead: boolean): void => {
    for (const child of parent.children) {
      if (typeof child === 'string') continue
      const tag = tagOf(child)
      if (tag !== 'tr') { visit(child, inHead || tag === 'thead'); continue }
      const cells = child.children.filter((c): c is XmlNode => typeof c !== 'string' && (tagOf(c) === 'td' || tagOf(c) === 'th'))
      if (cells.length) rows.push({ head: inHead || cells.every(c => tagOf(c) === 'th'), cells: cells.map(c => { const align = alignOf(c); return { inlines: trimInlines(childInlines(c, {})), ...(align === undefined ? {} : { align }) } }) })
    }
  }
  visit(node, false)
  if (!rows.length) return []
  const head = rows[0]!.head ? rows[0]!.cells : []
  return [{ kind: 'table', header: head, rows: rows.slice(head.length ? 1 : 0).map(r => r.cells) }]
}

const childInlines = (node: XmlNode, marks: Marks): Inline[] => node.children.flatMap(c => typeof c === 'string' ? textInline(c, marks) : readInlines(c, marks))
const textInline = (text: string, marks: Marks): Inline[] => { const plain = marks.code ? text : text.replace(/[ \t\r\n]+/gu, ' '); return plain ? [{ text: plain, ...marks }] : [] }

function readInlines(node: XmlNode, marks: Marks): Inline[] {
  switch (tagOf(node)) {
    case 'br': return [{ text: '', lineBreak: true }]
    case 'strong': case 'b': return childInlines(node, { ...marks, bold: true })
    case 'em': case 'i': case 'cite': return childInlines(node, { ...marks, italic: true })
    case 'del': case 's': case 'strike': return childInlines(node, { ...marks, strike: true })
    case 'u': case 'ins': return childInlines(node, { ...marks, underline: true })
    case 'sup': return childInlines(node, { ...marks, raised: 'superscript' })
    case 'sub': return childInlines(node, { ...marks, raised: 'subscript' })
    case 'code': case 'kbd': case 'samp': return childInlines(node, { ...marks, code: true })
    case 'a': { const href = node.attributes['href']?.trim() ?? ''; return childInlines(node, /^(?:https?|mailto|tel):/iu.test(href) ? { ...marks, link: href } : marks) }
    case 'input': return (node.attributes['type'] ?? '').toLowerCase() === 'checkbox' ? [{ text: node.attributes['checked'] !== undefined ? '☑ ' : '☐ ' }] : []
    case 'img': return node.attributes['alt'] ? [{ text: node.attributes['alt'], italic: true }] : []
    default: return SKIPPED.has(tagOf(node)) ? [] : childInlines(node, marks)
  }
}

/** Drop spaces at the edges of a block and around line breaks, as a browser does. */
function trimInlines(inlines: readonly Inline[]): Inline[] {
  const out: Inline[] = []
  for (const item of inlines) {
    const last = out.at(-1)
    if (item.lineBreak) { if (last && !last.lineBreak) out[out.length - 1] = { ...last, text: last.text.trimEnd() }; out.push(item); continue }
    const text = !item.code && (!last || last.lineBreak || (last.text.endsWith(' ') && item.text.startsWith(' '))) ? item.text.trimStart() : item.text
    if (text) out.push({ ...item, text })
  }
  while (out.length) {
    const last = out.at(-1)!, text = last.text.trimEnd()
    if (text) { out[out.length - 1] = { ...last, text }; break }
    out.pop()
  }
  return out
}

const plainText = (node: XmlNode | string): string => typeof node === 'string' ? node : node.children.map(plainText).join('')
export const inlineText = (inlines: readonly Inline[]): string => inlines.map(i => i.lineBreak ? '\n' : i.text).join('')
const NUMERIC = /^[(\-–+]?\s*(?:[$€£¥]|[A-Z]{2,3}\s)?\s*[(\-–]?\d[\d,.\s]*(?:%|[kKmMbB]n?|x)?\)?\s*(?:[$€£¥]|[A-Z]{3})?$/u
/** Whether every filled cell in a column reads as an amount, so the column can be right-aligned. */
export const isNumericColumn = (rows: readonly (readonly string[])[], column: number): boolean => {
  const filled = rows.map(r => (r[column] ?? '').trim()).filter(t => t && t !== '-' && t !== '–' && t !== '—')
  return filled.length > 0 && filled.every(t => NUMERIC.test(t))
}

/** Local picture paths the blocks name, in order, without repeats. */
export function blockImages(blocks: readonly Block[]): string[] {
  const out = new Set<string>()
  const visit = (list: readonly Block[]): void => {
    for (const b of list) {
      if (b.kind === 'image' && b.src) out.add(b.src)
      else if (b.kind === 'quote') visit(b.blocks)
      else if (b.kind === 'list') b.items.forEach(visit)
    }
  }
  visit(blocks)
  return [...out]
}
