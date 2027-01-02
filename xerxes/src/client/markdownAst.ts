// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Browser-pure GFM Markdown AST parser & O(delta) incremental streaming splitter (`types: []` safe). */

export type GfmAlertKind = 'note' | 'tip' | 'important' | 'warning' | 'caution'
export type TableAlign = 'left' | 'center' | 'right' | undefined

export const GFM_ALERT_LABELS: Readonly<Record<GfmAlertKind, string>> = {
  note: 'Note', tip: 'Tip', important: 'Important', warning: 'Warning', caution: 'Caution',
}

export type InlineNode =
  | { readonly kind: 'text'; readonly text: string }
  | { readonly kind: 'code'; readonly text: string }
  | { readonly kind: 'link'; readonly label: readonly InlineNode[]; readonly href: string; readonly rawLabel: string }
  | { readonly kind: 'autolink'; readonly href: string; readonly text: string }
  | { readonly kind: 'image'; readonly alt: string; readonly src: string }
  | { readonly kind: 'strong'; readonly children: readonly InlineNode[] }
  | { readonly kind: 'em'; readonly children: readonly InlineNode[] }
  | { readonly kind: 'strong_em'; readonly children: readonly InlineNode[] }
  | { readonly kind: 'del'; readonly children: readonly InlineNode[] }
  | { readonly kind: 'math'; readonly tex: string }
  | { readonly kind: 'break' }

export interface ListLineItem { readonly indent: number; readonly ordered: boolean; readonly start: number; readonly checked: boolean | null; text: string }
export interface ListTreeNode { readonly line: ListLineItem; readonly children: ListTreeNode[] }

export type BlockNode =
  | { readonly kind: 'code'; readonly language: string; readonly info: string; readonly code: string; readonly closed: boolean }
  | { readonly kind: 'carousel'; readonly slides: readonly string[] }
  | { readonly kind: 'math'; readonly tex: string }
  | { readonly kind: 'heading'; readonly level: number; readonly text: string }
  | { readonly kind: 'hr' }
  | { readonly kind: 'table'; readonly header: readonly string[]; readonly alignments: readonly TableAlign[]; readonly rows: readonly (readonly string[])[] }
  | { readonly kind: 'alert'; readonly alertKind: GfmAlertKind; readonly body: string; readonly children: readonly BlockNode[] }
  | { readonly kind: 'blockquote'; readonly body: string; readonly children: readonly BlockNode[] }
  | { readonly kind: 'list'; readonly groups: readonly (readonly ListTreeNode[])[] }
  | { readonly kind: 'paragraph'; readonly lines: readonly { readonly text: string; readonly hardBreak: boolean }[] }

export interface InlineParseOptions { readonly images?: boolean; readonly math?: boolean; readonly bareUrls?: boolean }
export interface BlockParseOptions { readonly maxDepth?: number; readonly mathBlocks?: boolean; readonly streaming?: boolean }
export interface StreamingPrefixState { readonly offset: number; readonly chunks: readonly string[] }

export const EMPTY_STREAMING_PREFIX: StreamingPrefixState = Object.freeze({ offset: 0, chunks: [] })

const GFM_ALERT_RE = /^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\](?:\s+(.*))?$/i
const FENCE_OPEN_RE = /^\s*(```+|~~~+)\s*([^\s`]*)(.*)$/
const FENCE_CLOSE_RE = /^\s*(```+|~~~+)\s*$/
const HEADING_RE = /^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/
const HR_RE = /^\s*(-{3,}|\*{3,}|_{3,})\s*$/
const LIST_RE = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/
const CHECK_RE = /^\[([ xX])\]\s*(.*)$/
const QUOTE_RE = /^\s*>\s?(.*)$/
const TABLE_DIVIDER_RE = /^\s*\|?[\s:|-]*-[\s:|-]*\|?\s*$/
const CAROUSEL_SLIDE_RE = /^\s*<!--\s*slide\s*-->\s*$/i
const AUTOLINK_RE = /^https?:\/\/[^\s<>()]+(?:\([^\s<>()]*\)[^\s<>()]*)*/i
/** A line holding only <br> tags. Models write these as spacing; no other HTML is interpreted. */
const BREAK_LINE_RE = /^\s*(?:<br\s*\/?>\s*)+$/i
const BREAK_TAG_RE = /^<br\s*\/?>/i
const CODE_OR_BREAK_RE = /(`+)[^\n]*?\1|<br\s*\/?>/gi
const WORD_CHAR = /\w/
const ESCAPABLE = new Set(['\\', '`', '*', '_', '{', '}', '[', ']', '(', ')', '#', '+', '-', '.', '!', '~', '|'])
const MAX_INLINE_DEPTH = 8

export const safeHref = (href: string): string | undefined => (/^(https?:\/\/|mailto:)/i.test(href) ? href : undefined)
export const isFileHref = (href: string): boolean => /^file:\/\//i.test(href)
/** For renderers that take Markdown text: turn <br> tags on one line outside a fence into line breaks. Inline code is kept. */
export function replaceBreakTags(line: string): string {
  if (!line.includes('<')) return line
  if (BREAK_LINE_RE.test(line)) return ''
  // A table row has to stay on one line.
  const separator = /^\s*\|/.test(line) ? ' ' : '\n'
  return line.replace(CODE_OR_BREAK_RE, (match, ticks: string | undefined) => ticks ? match : separator)
}
export const isTableHeaderPair = (line: string, next: string | undefined): boolean =>
  next !== undefined && line.includes('|') && next.includes('|') && TABLE_DIVIDER_RE.test(next)

export function fenceOpen(line: string): { readonly marker: string; readonly language: string; readonly info: string } | undefined {
  const m = FENCE_OPEN_RE.exec(line)
  if (!m) return undefined
  const marker = m[1]!, lang = m[2] ?? '', info = m[3] ?? ''
  return marker[0] === '`' && `${lang}${info}`.includes('`') ? undefined : { marker, language: lang, info: info.trim() }
}

export function closesFence(line: string, marker: string): boolean {
  const m = FENCE_CLOSE_RE.exec(line)
  return m !== null && m[1]![0] === marker[0] && m[1]!.length >= marker.length
}

export function splitTableRow(line: string): string[] {
  let s = line.trim()
  if (s.startsWith('|')) s = s.slice(1)
  if (s.endsWith('|')) {
    let slashes = 0
    for (let k = s.length - 2; k >= 0 && s[k] === '\\'; k -= 1) slashes += 1
    if (slashes % 2 === 0) s = s.slice(0, -1)
  }
  const cells: string[] = []
  let cur = '', inCode = 0
  for (let i = 0; i < s.length; i += 1) {
    const ch = s[i]!
    if (ch === '`') {
      let ticks = 1
      while (i + ticks < s.length && s[i + ticks] === '`') ticks += 1
      cur += s.slice(i, i + ticks)
      inCode = inCode === 0 ? ticks : inCode === ticks ? 0 : inCode
      i += ticks - 1
      continue
    }
    if (ch === '\\' && s[i + 1] === '|') { cur += '|'; i += 1; continue }
    if (ch === '|' && inCode === 0) { cells.push(cur.trim()); cur = ''; continue }
    cur += ch
  }
  cells.push(cur.trim())
  return cells
}

export const parseTableAlignments = (divider: string): TableAlign[] => splitTableRow(divider).map(c => {
  const t = c.trim(), l = t.startsWith(':'), r = t.endsWith(':')
  return l && r ? 'center' : r ? 'right' : l ? 'left' : undefined
})

export function splitCarouselSlides(linesOrSource: string | readonly string[]): string[] {
  const lines = typeof linesOrSource === 'string' ? (linesOrSource.includes('\r') ? linesOrSource.replace(/\r\n?/g, '\n') : linesOrSource).split('\n') : linesOrSource
  const slides: string[] = []
  let cur: string[] = [], nested: string | undefined
  const push = (): void => { const text = cur.join('\n').trim(); if (text) slides.push(text); cur = [] }
  for (const line of lines) {
    if (nested !== undefined) { cur.push(line); if (closesFence(line, nested)) nested = undefined; continue }
    const inner = fenceOpen(line)
    if (inner) { nested = inner.marker; cur.push(line); continue }
    if (CAROUSEL_SLIDE_RE.test(line)) { push(); continue }
    cur.push(line)
  }
  push()
  return slides
}

function findCodeClose(text: string, start: number, ticks: number): number {
  for (let i = start; i < text.length;) {
    if (text[i] === '`') {
      let run = 0
      while (i + run < text.length && text[i + run] === '`') run += 1
      if (run === ticks) return i
      i += run
    } else i += 1
  }
  return -1
}

function skipCodeSpan(text: string, i: number): number {
  let ticks = 0
  while (i + ticks < text.length && text[i + ticks] === '`') ticks += 1
  const close = findCodeClose(text, i + ticks, ticks)
  return close >= 0 ? close + ticks : i + ticks
}

function parseLinkAt(text: string, start: number): { readonly label: string; readonly href: string; readonly end: number } | undefined {
  let i = start + 1, depth = 1
  while (i < text.length && depth > 0) {
    const ch = text[i]!
    if (ch === '\\' && i + 1 < text.length) { i += 2; continue }
    if (ch === '`') { i = skipCodeSpan(text, i); continue }
    if (ch === '[') depth += 1
    else if (ch === ']') depth -= 1
    i += 1
  }
  if (depth !== 0 || text[i] !== '(') return undefined
  const label = text.slice(start + 1, i - 1), hrefStart = i + 1
  let j = hrefStart, parens = 1
  while (j < text.length && parens > 0) {
    const ch = text[j]!
    if (ch === '\\' && j + 1 < text.length) { j += 2; continue }
    if (ch === '\n' || /\s/.test(ch)) break
    if (ch === '(') parens += 1
    else if (ch === ')') parens -= 1
    if (parens > 0) j += 1
  }
  const href = text.slice(hrefStart, j)
  if (parens === 0) return { label, href, end: j + 1 }
  for (let k = j; k < text.length && text[k] !== '\n'; k += 1) if (text[k] === ')') return { label, href, end: k + 1 }
  return undefined
}

function findDelimClose(text: string, start: number, delim: string, singleWordSafe: boolean): number {
  const len = delim.length, marker = delim[0]!
  for (let i = start; i + len <= text.length;) {
    const ch = text[i]!
    if (ch === '\\' && i + 1 < text.length) { i += 2; continue }
    if (ch === '`') { i = skipCodeSpan(text, i); continue }
    if (text.startsWith(delim, i)) {
      const prev = i > start ? text[i - 1]! : '', after = text[i + len] ?? ''
      if (prev && !/\s/.test(prev) && after !== marker && (!singleWordSafe || !(after && WORD_CHAR.test(after)))) {
        if (len === 1 && prev === marker) { i += 1; continue }
        return i
      }
    }
    i += 1
  }
  return -1
}

const boundaryOk = (text: string, i: number, ch: string): boolean => {
  if (i === 0) return true
  const prev = text[i - 1]!
  return !(prev === ch || WORD_CHAR.test(prev) || (ch === '*' && (prev === '/' || prev === '\\')))
}

export function parseInlineMarkdown(text: string, options: InlineParseOptions = {}, depth = 0): InlineNode[] {
  if (!text) return []
  if (depth >= MAX_INLINE_DEPTH) return [{ kind: 'text', text }]
  const bareUrls = options.bareUrls !== false, out: InlineNode[] = []
  let plain = ''
  const flush = (): void => { if (plain) { out.push({ kind: 'text', text: plain }); plain = '' } }
  for (let i = 0; i < text.length;) {
    const ch = text[i]!
    if (ch === '\\' && i + 1 < text.length && ESCAPABLE.has(text[i + 1]!)) { plain += text[i + 1]!; i += 2; continue }
    if (ch === '`') {
      let ticks = 0
      while (i + ticks < text.length && text[i + ticks] === '`') ticks += 1
      const close = findCodeClose(text, i + ticks, ticks)
      if (close >= 0) {
        flush()
        let content = text.slice(i + ticks, close)
        if (content.length >= 2 && content.startsWith(' ') && content.endsWith(' ') && content.trim()) content = content.slice(1, -1)
        out.push({ kind: 'code', text: content }); i = close + ticks; continue
      }
      plain += text.slice(i, i + ticks); i += ticks; continue
    }
    if (options.images && ch === '!' && text[i + 1] === '[') {
      const parsed = parseLinkAt(text, i + 1)
      if (parsed?.href) { flush(); out.push({ kind: 'image', alt: parsed.label, src: parsed.href }); i = parsed.end; continue }
    }
    if (ch === '[') {
      const parsed = parseLinkAt(text, i)
      if (parsed && parsed.label.length > 0) {
        flush()
        out.push({ kind: 'link', rawLabel: parsed.label, label: parseInlineMarkdown(parsed.label, { ...options, bareUrls: false }, depth + 1), href: parsed.href })
        i = parsed.end; continue
      }
    }
    if (ch === '<') {
      const tag = BREAK_TAG_RE.exec(text.slice(i, i + 16))
      if (tag) { flush(); out.push({ kind: 'break' }); i += tag[0].length; continue }
      const close = text.indexOf('>', i + 1)
      if (close > i + 1) {
        const inner = text.slice(i + 1, close), href = !/\s/.test(inner) ? safeHref(inner) : undefined
        if (href) { flush(); out.push({ kind: 'autolink', href, text: inner }); i = close + 1; continue }
      }
    }
    if (bareUrls && (ch === 'h' || ch === 'H') && (i === 0 || !WORD_CHAR.test(text[i - 1]!)) && /^https?:\/\//i.test(text.slice(i, i + 8))) {
      const match = AUTOLINK_RE.exec(text.slice(i))
      if (match) {
        const url = match[0]!.replace(/[.,;:!?]+$/, ''), href = safeHref(url)
        if (href) { flush(); out.push({ kind: 'autolink', href, text: url }); i += url.length; continue }
      }
    }
    if (options.math && ch === '$' && text[i + 1] && text[i + 1] !== '$' && !/\s/.test(text[i + 1]!)) {
      const close = text.indexOf('$', i + 1)
      if (close > i + 1 && !/\s/.test(text[close - 1]!) && !WORD_CHAR.test(text[close + 1] ?? '') && !text.slice(i + 1, close).includes('\n')) {
        flush(); out.push({ kind: 'math', tex: text.slice(i + 1, close) }); i = close + 1; continue
      }
    }
    if (ch === '~' && text[i + 1] === '~' && text[i + 2] && !/\s/.test(text[i + 2]!)) {
      const close = findDelimClose(text, i + 2, '~~', false)
      if (close > i + 2) { flush(); out.push({ kind: 'del', children: parseInlineMarkdown(text.slice(i + 2, close), options, depth + 1) }); i = close + 2; continue }
    }
    if (ch === '*' || ch === '_') {
      const span = text[i + 1] === ch && text[i + 2] === ch ? 3 : text[i + 1] === ch ? 2 : 1
      const next = text[i + span] ?? ''
      if (boundaryOk(text, i, ch) && next && !/\s/.test(next) && (span !== 3 || next !== ch)) {
        const close = findDelimClose(text, i + span, ch.repeat(span), true)
        if (close > i + span) {
          flush()
          out.push({ kind: span === 3 ? 'strong_em' : span === 2 ? 'strong' : 'em', children: parseInlineMarkdown(text.slice(i + span, close), options, depth + 1) })
          i = close + span; continue
        }
      }
    }
    plain += ch; i += 1
  }
  flush()
  return out
}

function nestListLines(lines: readonly ListLineItem[]): ListTreeNode[][] {
  const roots: ListTreeNode[] = [], stack: ListTreeNode[] = [], groups: ListTreeNode[][] = []
  for (const line of lines) {
    const node: ListTreeNode = { line, children: [] }
    while (stack.length > 0 && stack.at(-1)!.line.indent >= line.indent) stack.pop()
    const parent = stack.at(-1)
    if (parent) parent.children.push(node)
    else roots.push(node)
    stack.push(node)
  }
  for (const root of roots) {
    const last = groups.at(-1)
    if (last && last[0]!.line.ordered === root.line.ordered) last.push(root)
    else groups.push([root])
  }
  return groups
}

const startsBlock = (line: string, next: string | undefined): boolean =>
  fenceOpen(line) !== undefined || HEADING_RE.test(line) || HR_RE.test(line) || LIST_RE.test(line) || QUOTE_RE.test(line) || isTableHeaderPair(line, next)

export function parseMarkdownBlocks(markdown: string, options: BlockParseOptions = {}, depth = 0): BlockNode[] {
  const maxDepth = options.maxDepth ?? 6
  const lines = (markdown.includes('\r') ? markdown.replace(/\r\n?/g, '\n') : markdown).split('\n')
  const out: BlockNode[] = []
  for (let i = 0; i < lines.length;) {
    const line = lines[i]!
    if (!line.trim() || BREAK_LINE_RE.test(line)) { i += 1; continue }
    const fence = fenceOpen(line)
    if (fence) {
      const body: string[] = []
      let j = i + 1
      while (j < lines.length && !closesFence(lines[j]!, fence.marker)) body.push(lines[j++]!)
      if (fence.language.toLowerCase() === 'carousel' && depth < maxDepth) {
        const slides = splitCarouselSlides(body)
        if (slides.length > 0) { out.push({ kind: 'carousel', slides }); i = j + 1; continue }
      }
      out.push({ kind: 'code', language: fence.language, info: fence.info, code: body.join('\n'), closed: j < lines.length })
      i = j + 1; continue
    }
    if (options.mathBlocks) {
      const mo = /^\s*(\$\$|\\\[)(.*)$/.exec(line)
      if (mo) {
        const close = mo[1] === '$$' ? '$$' : '\\]', rest = mo[2] ?? '', closeAt = rest.lastIndexOf(close)
        if (closeAt >= 0 && !rest.slice(closeAt + close.length).trim()) { out.push({ kind: 'math', tex: rest.slice(0, closeAt).trim() }); i += 1; continue }
        let j = i + 1
        const body: string[] = rest.trim() ? [rest] : []
        for (; j < lines.length; j += 1) {
          const next = lines[j]!, at = next.indexOf(close)
          if (at >= 0) { if (next.slice(0, at).trim()) body.push(next.slice(0, at)); break }
          body.push(next)
        }
        if (j < lines.length || (options.streaming && (mo[1] === '\\[' || !rest.trim() || /^\s/.test(rest)))) {
          out.push({ kind: 'math', tex: body.join('\n').trim() }); i = j + 1; continue
        }
      }
    }
    const heading = HEADING_RE.exec(line)
    if (heading) { out.push({ kind: 'heading', level: heading[1]!.length, text: heading[2] ?? '' }); i += 1; continue }
    if (HR_RE.test(line)) { out.push({ kind: 'hr' }); i += 1; continue }
    if (isTableHeaderPair(line, lines[i + 1])) {
      const header = splitTableRow(line), alignments = parseTableAlignments(lines[i + 1]!), rows: string[][] = []
      let j = i + 2
      while (j < lines.length && lines[j]!.trim() && lines[j]!.includes('|')) rows.push(splitTableRow(lines[j++]!))
      out.push({ kind: 'table', header, alignments, rows }); i = j; continue
    }
    if (QUOTE_RE.test(line)) {
      const quoted: string[] = []
      let j = i
      while (j < lines.length) { const m = QUOTE_RE.exec(lines[j]!); if (!m) break; quoted.push(m[1] ?? ''); j += 1 }
      const first = quoted.findIndex(e => e.trim() !== '')
      const alert = first >= 0 ? GFM_ALERT_RE.exec(quoted[first]!.trim()) : null
      if (alert) {
        const trailing = (alert[2] ?? '').trim()
        const body = [...(trailing ? [trailing] : []), ...quoted.slice(first + 1)].join('\n').trim()
        out.push({ kind: 'alert', alertKind: alert[1]!.toLowerCase() as GfmAlertKind, body, children: body && depth < maxDepth ? parseMarkdownBlocks(body, options, depth + 1) : [] })
      } else {
        const body = quoted.join('\n')
        out.push({ kind: 'blockquote', body, children: depth < maxDepth ? parseMarkdownBlocks(body, options, depth + 1) : [] })
      }
      i = j; continue
    }
    if (LIST_RE.test(line)) {
      const items: ListLineItem[] = []
      let j = i
      while (j < lines.length) {
        const cur = lines[j]!, item = LIST_RE.exec(cur)
        if (item && !HR_RE.test(cur)) {
          const marker = item[2]!, ordered = /\d/.test(marker), rawText = item[3] ?? ''
          const check = !ordered ? CHECK_RE.exec(rawText) : null
          items.push({
            indent: item[1]!.replace(/\t/g, '    ').length, ordered,
            start: ordered ? Number.parseInt(marker, 10) : 1,
            checked: check ? check[1]!.toLowerCase() === 'x' : null,
            text: check ? (check[2] ?? '') : rawText,
          })
          j += 1; continue
        }
        const prev = items.at(-1)
        if (prev && /^\s+\S/.test(cur) && !fenceOpen(cur)) { prev.text = `${prev.text} ${cur.trim()}`; j += 1; continue }
        break
      }
      out.push({ kind: 'list', groups: nestListLines(items) }); i = j; continue
    }
    const paragraph: { readonly text: string; readonly hardBreak: boolean }[] = []
    let j = i
    while (j < lines.length && lines[j]!.trim() && (j === i || !startsBlock(lines[j]!, lines[j + 1]))) {
      const raw = lines[j]!, last = paragraph.at(-1)
      if (last && BREAK_LINE_RE.test(raw)) { paragraph[paragraph.length - 1] = { text: last.text, hardBreak: true }; j += 1; continue }
      paragraph.push({ text: raw, hardBreak: /  +$/.test(raw) || /\\$/.test(raw.trimEnd()) })
      j += 1
    }
    out.push({ kind: 'paragraph', lines: paragraph }); i = j
  }
  return out
}

export function advanceStreamingMarkdown(
  markdown: string,
  prev: StreamingPrefixState = EMPTY_STREAMING_PREFIX,
  mathFences = true,
): { readonly chunks: readonly string[]; readonly tail: string; readonly openFence: boolean; readonly state: StreamingPrefixState } {
  const baseOffset = prev.offset <= markdown.length && (prev.offset === 0 || markdown[prev.offset - 1] === '\n') ? prev.offset : 0
  const baseChunks = baseOffset === prev.offset ? prev.chunks : []
  let openFence: string | undefined, openMath: '$$' | '\\]' | undefined, hasContent = false, lastSafe = baseOffset
  for (let i = baseOffset; i < markdown.length;) {
    const nl = markdown.indexOf('\n', i), end = nl < 0 ? markdown.length : nl
    const raw = markdown.slice(i, end), line = raw.endsWith('\r') ? raw.slice(0, -1) : raw
    const nextPos = nl < 0 ? markdown.length : nl + 1
    if (openFence !== undefined) { if (closesFence(line, openFence)) openFence = undefined }
    else if (openMath !== undefined) { if (line.includes(openMath)) openMath = undefined }
    else if (!line.trim()) { if (hasContent) lastSafe = nextPos }
    else {
      hasContent = true
      const fence = fenceOpen(line)
      if (fence) openFence = fence.marker
      else if (mathFences) {
        const mo = /^\s*(\$\$|\\\[)(.*)$/.exec(line)
        if (mo) {
          const close = mo[1] === '$$' ? '$$' : '\\]', rest = mo[2] ?? '', at = rest.lastIndexOf(close)
          if (!(at >= 0 && !rest.slice(at + close.length).trim())) openMath = close
        }
      }
    }
    i = nextPos
  }
  const isOpen = openFence !== undefined || openMath !== undefined
  if (lastSafe <= baseOffset) return { chunks: baseChunks, tail: markdown.slice(baseOffset), openFence: isOpen, state: { offset: baseOffset, chunks: baseChunks } }
  const fresh = markdown.slice(baseOffset, lastSafe).replace(/\r?\n$/, '').replace(/\r?\n$/, '')
  const chunks = fresh ? [...baseChunks, fresh] : baseChunks
  return { chunks, tail: markdown.slice(lastSafe), openFence: isOpen, state: { offset: lastSafe, chunks } }
}
