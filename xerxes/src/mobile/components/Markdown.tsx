// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Full-featured safe markdown renderer for chat replies on the phone.
 *
 * Builds React elements only (no HTML parsing, no dangerouslySetInnerHTML),
 * so model-written text can never inject markup. Supports nested inline
 * formatting (code/links inside bold/italic/strikethrough), safe http(s)/mailto
 * links, clean non-clickable file:// labels, bare autolinks, headings, tables,
 * GFM alerts, checklists, nested lists, blockquotes, carousels, and fenced code.
 */

import type { ReactElement } from 'react'
import { Fragment, memo } from 'react'

const GFM_ALERT_RE = /^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\](?:\s+(.*))?$/i
const GFM_ALERT_LABELS: Readonly<Record<'note' | 'tip' | 'important' | 'warning' | 'caution', string>> = {
  note: 'Note',
  tip: 'Tip',
  important: 'Important',
  warning: 'Warning',
  caution: 'Caution',
}
// The info string may hold anything after the language (`ts title="a b"`); a backtick fence's info has no backtick.
const FENCE_OPEN = /^\s*(```+|~~~+)\s*([^\s`]*)(.*)$/
const FENCE_CLOSE = /^\s*(```+|~~~+)\s*$/

/** A fence opener, or undefined. Backtick fences may not carry a backtick in their info string. */
function fenceOpen(line: string): { readonly marker: string; readonly language: string } | undefined {
  const match = FENCE_OPEN.exec(line)
  if (!match) return undefined
  const marker = match[1]!
  if (marker.startsWith('`') && `${match[2] ?? ''}${match[3] ?? ''}`.includes('`')) return undefined
  return { marker, language: match[2] ?? '' }
}

/** Closes only with the same marker character, at least as long as the opener. */
function closesFence(line: string, marker: string): boolean {
  const match = FENCE_CLOSE.exec(line)
  return match !== null && match[1]![0] === marker[0] && match[1]!.length >= marker.length
}
const HEADING = /^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/
const HR = /^\s*(-{3,}|\*{3,}|_{3,})\s*$/
const LIST = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/
const QUOTE = /^\s*>\s?(.*)$/
const TABLE_DIVIDER = /^\s*\|?[\s:|-]*-[\s:|-]*\|?\s*$/
const CHECK = /^\[([ xX])\]\s*(.*)$/

const MAX_INLINE_DEPTH = 8
const ESCAPABLE = new Set(['\\', '`', '*', '_', '{', '}', '[', ']', '(', ')', '#', '+', '-', '.', '!', '~', '|'])
const AUTOLINK_RE = /^https?:\/\/[^\s<>()]+(?:\([^\s<>()]*\)[^\s<>()]*)*/i
const WORD_CHAR = /\w/

function safeHref(href: string): string | undefined {
  return /^(https?:\/\/|mailto:)/i.test(href) ? href : undefined
}

function isFileHref(href: string): boolean {
  return /^file:\/\//i.test(href)
}

/** Find matching closing backtick run of exact length `ticks`, starting from `start`. */
function findCodeClose(text: string, start: number, ticks: number): number {
  let i = start
  while (i < text.length) {
    if (text[i] === '`') {
      let run = 0
      while (i + run < text.length && text[i + run] === '`') run += 1
      if (run === ticks) return i
      i += run
      continue
    }
    i += 1
  }
  return -1
}

/** Parse `[label](target)` starting at `[` index `start`, supporting nested `[...]` and code spans. */
function parseLinkAt(text: string, start: number): { readonly label: string; readonly href: string; readonly end: number } | undefined {
  let i = start + 1
  let bracketDepth = 1
  while (i < text.length && bracketDepth > 0) {
    const ch = text[i]!
    if (ch === '\\' && i + 1 < text.length) { i += 2; continue }
    if (ch === '`') {
      let ticks = 0
      while (i + ticks < text.length && text[i + ticks] === '`') ticks += 1
      const close = findCodeClose(text, i + ticks, ticks)
      if (close >= 0) { i = close + ticks; continue }
      i += ticks
      continue
    }
    if (ch === '[') bracketDepth += 1
    else if (ch === ']') bracketDepth -= 1
    i += 1
  }
  if (bracketDepth !== 0) return undefined
  const labelEnd = i - 1
  if (text[i] !== '(') return undefined
  const hrefStart = i + 1
  let j = hrefStart
  let parenDepth = 1
  while (j < text.length && parenDepth > 0) {
    const ch = text[j]!
    if (ch === '\\' && j + 1 < text.length) { j += 2; continue }
    if (ch === '\n' || /\s/.test(ch)) {
      // Allow optional title after whitespace (`[x](url "title")`) or bail if unclosed
      break
    }
    if (ch === '(') parenDepth += 1
    else if (ch === ')') parenDepth -= 1
    if (parenDepth > 0) j += 1
  }
  const href = text.slice(hrefStart, j)
  if (parenDepth === 0) {
    return { label: text.slice(start + 1, labelEnd), href, end: j + 1 }
  }
  // Skip optional link title inside quotes until closing `)` on same line
  let k = j
  while (k < text.length && text[k] !== '\n') {
    if (text[k] === ')') {
      return { label: text.slice(start + 1, labelEnd), href, end: k + 1 }
    }
    k += 1
  }
  return undefined
}

/**
 * Find the closing delimiter (`**`, `__`, `*`, `_`, `~~`, `***`, `___`) skipping
 * inline code spans and backslash escapes so `**`~/.cache/uv`**` and nested links match cleanly.
 */
function findDelimClose(text: string, start: number, delim: string, singleWordSafe: boolean): number {
  const len = delim.length
  const marker = delim[0]!
  let i = start
  while (i + len <= text.length) {
    const ch = text[i]!
    if (ch === '\\' && i + 1 < text.length) { i += 2; continue }
    if (ch === '`') {
      let ticks = 0
      while (i + ticks < text.length && text[i + ticks] === '`') ticks += 1
      const close = findCodeClose(text, i + ticks, ticks)
      if (close >= 0) { i = close + ticks; continue }
      i += ticks
      continue
    }
    if (text.startsWith(delim, i)) {
      const prev = i > start ? text[i - 1]! : ''
      const after = text[i + len] ?? ''
      const notSpaceBefore = prev !== '' && !/\s/.test(prev)
      const notExtraSame = after !== marker
      const wordOk = !singleWordSafe || !(after !== '' && WORD_CHAR.test(after))
      // For single `*`, don't treat `**` as closing `*` unless part of `***`
      if (notSpaceBefore && notExtraSame && wordOk) {
        if (len === 1 && prev === marker) {
          i += 1
          continue
        }
        return i
      }
    }
    i += 1
  }
  return -1
}

/** Trim trailing sentence punctuation from a bare autolink URL. */
function trimAutolink(raw: string): string {
  let url = raw
  while (url.length > 0 && /[.,;:!?]$/.test(url)) url = url.slice(0, -1)
  return url
}

/** Split one run of text into recursive code / bold / italic / strike / link / plain spans. */
export function inlinePieces(text: string, depth = 0): ReactElement[] {
  if (depth >= MAX_INLINE_DEPTH || text === '') {
    return text === '' ? [] : [<Fragment key={0}>{text}</Fragment>]
  }
  const pieces: ReactElement[] = []
  let plain = ''
  let key = 0
  const flush = (): void => {
    if (plain !== '') {
      pieces.push(<Fragment key={key++}>{plain}</Fragment>)
      plain = ''
    }
  }

  let i = 0
  while (i < text.length) {
    const ch = text[i]!

    // 1. Backslash escape
    if (ch === '\\' && i + 1 < text.length && ESCAPABLE.has(text[i + 1]!)) {
      plain += text[i + 1]!
      i += 2
      continue
    }

    // 2. Inline code span (`...` or ``...``) — literal, highest precedence
    if (ch === '`') {
      let ticks = 0
      while (i + ticks < text.length && text[i + ticks] === '`') ticks += 1
      const close = findCodeClose(text, i + ticks, ticks)
      if (close >= 0) {
        flush()
        let content = text.slice(i + ticks, close)
        if (content.length >= 2 && content.startsWith(' ') && content.endsWith(' ') && content.trim() !== '') {
          content = content.slice(1, -1)
        }
        pieces.push(<code key={key++}>{content}</code>)
        i = close + ticks
        continue
      }
      plain += text.slice(i, i + ticks)
      i += ticks
      continue
    }

    // 3. Markdown link `[label](href)` (recursively parses label; hides raw file:// URLs)
    if (ch === '[') {
      const parsed = parseLinkAt(text, i)
      if (parsed && parsed.label.length > 0) {
        flush()
        const children = inlinePieces(parsed.label, depth + 1)
        const href = safeHref(parsed.href)
        if (href !== undefined) {
          pieces.push(<a key={key++} href={href} target="_blank" rel="noopener noreferrer">{children}</a>)
        } else if (isFileHref(parsed.href)) {
          pieces.push(<span key={key++} className="md-file-ref">{children}</span>)
        } else {
          pieces.push(<Fragment key={key++}>{children}</Fragment>)
        }
        i = parsed.end
        continue
      }
    }

    // 4. Angle-bracket autolink `<https://...>`
    if (ch === '<') {
      const close = text.indexOf('>', i + 1)
      if (close > i + 1) {
        const inner = text.slice(i + 1, close)
        const href = !/\s/.test(inner) ? safeHref(inner) : undefined
        if (href !== undefined) {
          flush()
          pieces.push(<a key={key++} href={href} target="_blank" rel="noopener noreferrer">{inner}</a>)
          i = close + 1
          continue
        }
      }
    }

    // 5. Bare http(s):// autolink
    if ((ch === 'h' || ch === 'H') && (i === 0 || !WORD_CHAR.test(text[i - 1]!)) && /^https?:\/\//i.test(text.slice(i, i + 8))) {
      const match = AUTOLINK_RE.exec(text.slice(i))
      if (match) {
        const url = trimAutolink(match[0]!)
        const href = safeHref(url)
        if (href !== undefined) {
          flush()
          pieces.push(<a key={key++} href={href} target="_blank" rel="noopener noreferrer">{url}</a>)
          i += url.length
          continue
        }
      }
    }

    // 6. Strikethrough `~~...~~`
    if (ch === '~' && text[i + 1] === '~' && text[i + 2] !== undefined && !/\s/.test(text[i + 2]!)) {
      const close = findDelimClose(text, i + 2, '~~', false)
      if (close > i + 2) {
        flush()
        pieces.push(<del key={key++}>{inlinePieces(text.slice(i + 2, close), depth + 1)}</del>)
        i = close + 2
        continue
      }
    }

    // 7. Bold-italic `***...***` / `___...___`
    if ((ch === '*' || ch === '_') && text.startsWith(ch.repeat(3), i)) {
      const prev = i > 0 ? text[i - 1]! : ''
      const next = text[i + 3] ?? ''
      const boundaryOk = prev === '' || !(prev === ch || WORD_CHAR.test(prev) || (ch === '*' && (prev === '/' || prev === '\\')))
      if (boundaryOk && next !== '' && !/\s/.test(next) && next !== ch) {
        const close = findDelimClose(text, i + 3, ch.repeat(3), true)
        if (close > i + 3) {
          flush()
          pieces.push(<strong key={key++}><em>{inlinePieces(text.slice(i + 3, close), depth + 1)}</em></strong>)
          i = close + 3
          continue
        }
      }
    }

    // 8. Bold `**...**` / `__...__` (recurses into nested code, links, italics)
    if ((ch === '*' || ch === '_') && text[i + 1] === ch && text[i + 2] !== ch) {
      const prev = i > 0 ? text[i - 1]! : ''
      const next = text[i + 2] ?? ''
      const boundaryOk = prev === '' || !(prev === ch || WORD_CHAR.test(prev) || (ch === '*' && (prev === '/' || prev === '\\')))
      if (boundaryOk && next !== '' && !/\s/.test(next)) {
        const close = findDelimClose(text, i + 2, ch + ch, true)
        if (close > i + 2) {
          flush()
          pieces.push(<strong key={key++}>{inlinePieces(text.slice(i + 2, close), depth + 1)}</strong>)
          i = close + 2
          continue
        }
      }
    }

    // 9. Italic `*...*` / `_..._` (strict word boundaries so globs and snake_case stay literal)
    if ((ch === '*' || ch === '_') && text[i + 1] !== ch) {
      const prev = i > 0 ? text[i - 1]! : ''
      const next = text[i + 1] ?? ''
      const boundaryOk = prev === '' || !(prev === ch || WORD_CHAR.test(prev) || (ch === '*' && (prev === '/' || prev === '\\')))
      if (boundaryOk && next !== '' && !/\s/.test(next)) {
        const close = findDelimClose(text, i + 1, ch, true)
        if (close > i + 1) {
          flush()
          pieces.push(<em key={key++}>{inlinePieces(text.slice(i + 1, close), depth + 1)}</em>)
          i = close + 1
          continue
        }
      }
    }

    plain += ch
    i += 1
  }

  flush()
  return pieces
}

interface ListLine {
  readonly indent: number
  readonly ordered: boolean
  readonly start: number
  text: string
}

interface ListNode {
  readonly line: ListLine
  readonly children: ListNode[]
}

function nest(lines: readonly ListLine[]): ListNode[] {
  const roots: ListNode[] = []
  const stack: ListNode[] = []
  for (const line of lines) {
    const node: ListNode = { line, children: [] }
    while (stack.length > 0 && stack.at(-1)!.line.indent >= line.indent) stack.pop()
    const parent = stack.at(-1)
    if (parent) parent.children.push(node)
    else roots.push(node)
    stack.push(node)
  }
  return roots
}

function ListItemText({ text }: { text: string }): ReactElement {
  const check = CHECK.exec(text)
  if (!check) return <>{inlinePieces(text)}</>
  const done = check[1]!.toLowerCase() === 'x'
  return <><span className={`md-box${done ? ' is-done' : ''}`} aria-label={done ? 'done' : 'not done'}>{done ? '✓' : ''}</span>{inlinePieces(check[2] ?? '')}</>
}

function ListView({ nodes }: { nodes: readonly ListNode[] }): ReactElement {
  const first = nodes[0]
  const items = nodes.map((node, index) => (
    <li key={index}>
      <ListItemText text={node.line.text} />
      {node.children.length > 0 ? <ListView nodes={node.children} /> : null}
    </li>
  ))
  if (first?.line.ordered === true) return first.line.start === 1 ? <ol>{items}</ol> : <ol start={first.line.start}>{items}</ol>
  return <ul>{items}</ul>
}

function splitRow(line: string): string[] {
  const trimmed = line.trim().replace(/^\|/, '').replace(/\|$/, '')
  const cells: string[] = []
  let current = ''
  let inCode = false
  for (let i = 0; i < trimmed.length; i += 1) {
    const ch = trimmed[i]!
    if (ch === '\\' && trimmed[i + 1] === '|') {
      current += '|'
      i += 1
      continue
    }
    if (ch === '`') inCode = !inCode
    if (ch === '|' && !inCode) {
      cells.push(current.trim())
      current = ''
      continue
    }
    current += ch
  }
  cells.push(current.trim())
  return cells
}

function parseTableAlign(divider: string): ReadonlyArray<'left' | 'center' | 'right' | undefined> {
  return splitRow(divider).map(cell => {
    const trimmed = cell.trim()
    const left = trimmed.startsWith(':')
    const right = trimmed.endsWith(':')
    if (left && right) return 'center'
    if (right) return 'right'
    if (left) return 'left'
    return undefined
  })
}

function isTableStart(line: string, next: string | undefined): boolean {
  return line.includes('|') && next !== undefined && TABLE_DIVIDER.test(next)
}

function startsBlock(line: string, next: string | undefined): boolean {
  return fenceOpen(line) !== undefined || HEADING.test(line) || HR.test(line) || LIST.test(line) || QUOTE.test(line) || isTableStart(line, next)
}

const CAROUSEL_SLIDE = /^\s*<!--\s*slide\s*-->\s*$/i

function splitCarousel(lines: readonly string[]): string[] {
  const slides: string[] = []
  let current: string[] = []
  let nestedMarker: string | undefined
  const push = (): void => {
    const text = current.join('\n').trim()
    if (text !== '') slides.push(text)
    current = []
  }
  for (const line of lines) {
    if (nestedMarker !== undefined) {
      current.push(line)
      if (closesFence(line, nestedMarker)) nestedMarker = undefined
      continue
    }
    const inner = fenceOpen(line)
    if (inner !== undefined) {
      nestedMarker = inner.marker
      current.push(line)
      continue
    }
    if (CAROUSEL_SLIDE.test(line)) { push(); continue }
    current.push(line)
  }
  push()
  return slides
}

const MAX_QUOTE_DEPTH = 6

/** Fold markdown into display blocks: headings, lists, code, tables, quotes, paragraphs. */
export function markdownBlocks(markdown: string, depth = 0): ReactElement[] {
  const lines = markdown.replace(/\r\n?/g, '\n').split('\n')
  const out: ReactElement[] = []
  let key = 0
  let i = 0
  while (i < lines.length) {
    const line = lines[i]!
    if (line.trim() === '') { i += 1; continue }

    const fence = fenceOpen(line)
    if (fence) {
      const body: string[] = []
      let j = i + 1
      while (j < lines.length && !closesFence(lines[j]!, fence.marker)) body.push(lines[j++]!)
      const language = fence.language
      if (language.toLowerCase() === 'carousel' && depth < MAX_QUOTE_DEPTH) {
        const slides = splitCarousel(body)
        if (slides.length > 0) {
          out.push(
            <div key={key++} className="md-carousel" role="region" aria-label={`Slides (${slides.length})`}>
              {slides.map((slide, s) => (
                <div key={s} className="md-carousel-slide">
                  <p className="md-carousel-label">Slide {s + 1} of {slides.length}</p>
                  {markdownBlocks(slide, depth + 1)}
                </div>
              ))}
            </div>,
          )
          i = j + 1
          continue
        }
      }
      out.push(
        <pre key={key++} className="md-code" data-lang={language === '' ? undefined : language}>
          <code>{body.join('\n')}</code>
        </pre>,
      )
      i = j + 1
      continue
    }

    const heading = HEADING.exec(line)
    if (heading) {
      const text = inlinePieces(heading[2] ?? '')
      out.push(heading[1]!.length <= 2 ? <h3 key={key++}>{text}</h3> : <h4 key={key++}>{text}</h4>)
      i += 1
      continue
    }

    if (HR.test(line)) { out.push(<hr key={key++} />); i += 1; continue }

    if (isTableStart(line, lines[i + 1])) {
      const head = splitRow(line)
      const aligns = parseTableAlign(lines[i + 1]!)
      const rows: string[][] = []
      let j = i + 2
      while (j < lines.length && lines[j]!.trim() !== '' && lines[j]!.includes('|')) rows.push(splitRow(lines[j++]!))
      out.push(
        <div key={key++} className="md-table" role="region" aria-label="Table" tabIndex={0}>
          <table>
            <thead><tr>{head.map((cell, c) => <th key={c} style={aligns[c] ? { textAlign: aligns[c] } : undefined}>{inlinePieces(cell)}</th>)}</tr></thead>
            <tbody>{rows.map((row, r) => <tr key={r}>{row.map((cell, c) => <td key={c} style={aligns[c] ? { textAlign: aligns[c] } : undefined}>{inlinePieces(cell)}</td>)}</tr>)}</tbody>
          </table>
        </div>,
      )
      i = j
      continue
    }

    if (QUOTE.test(line)) {
      const quoted: string[] = []
      let j = i
      for (; j < lines.length; j++) {
        const more = QUOTE.exec(lines[j]!)
        if (!more) break
        quoted.push(more[1] ?? '')
      }
      const firstNonEmpty = quoted.findIndex(entry => entry.trim() !== '')
      const alert = firstNonEmpty >= 0 ? GFM_ALERT_RE.exec(quoted[firstNonEmpty]!.trim()) : null
      if (alert) {
        const kind = alert[1]!.toLowerCase() as keyof typeof GFM_ALERT_LABELS
        const trailing = (alert[2] ?? '').trim()
        const body = [...(trailing ? [trailing] : []), ...quoted.slice(firstNonEmpty + 1)].join('\n').trim()
        const alertChildren = body
          ? (depth < MAX_QUOTE_DEPTH ? markdownBlocks(body, depth + 1) : [<p key={0}>{inlinePieces(body)}</p>])
          : null
        out.push(
          <aside key={key++} className={`md-alert md-alert--${kind}`} role="note" data-alert={kind}>
            <p className="md-alert-title">{GFM_ALERT_LABELS[kind]}</p>
            {alertChildren ? <div className="md-alert-body">{alertChildren}</div> : null}
          </aside>,
        )
      } else {
        const quoteBody = quoted.join('\n')
        const quoteChildren = depth < MAX_QUOTE_DEPTH ? markdownBlocks(quoteBody, depth + 1) : [<p key={0}>{inlinePieces(quoteBody)}</p>]
        out.push(<blockquote key={key++}>{quoteChildren}</blockquote>)
      }
      i = j
      continue
    }

    if (LIST.test(line)) {
      const items: ListLine[] = []
      let j = i
      while (j < lines.length) {
        const current = lines[j]!
        const item = LIST.exec(current)
        if (item && !HR.test(current)) {
          const marker = item[2]!
          const ordered = /\d/.test(marker)
          items.push({ indent: item[1]!.replace(/\t/g, '    ').length, ordered, start: ordered ? Number.parseInt(marker, 10) : 1, text: item[3] ?? '' })
          j += 1
          continue
        }
        const previous = items.at(-1)
        if (previous && /^\s+\S/.test(current) && fenceOpen(current) === undefined) {
          previous.text = `${previous.text} ${current.trim()}`
          j += 1
          continue
        }
        break
      }
      out.push(<Fragment key={key++}><ListView nodes={nest(items)} /></Fragment>)
      i = j
      continue
    }

    const paragraph: string[] = [line]
    let j = i + 1
    while (j < lines.length && lines[j]!.trim() !== '' && !startsBlock(lines[j]!, lines[j + 1])) paragraph.push(lines[j++]!)
    out.push(
      <p key={key++}>
        {paragraph.map((entry, index) => (
          <Fragment key={index}>{index > 0 ? <br /> : null}{inlinePieces(entry)}</Fragment>
        ))}
      </p>,
    )
    i = j
  }
  return out
}

export const Markdown = memo(function Markdown({ text, className }: { text: string; className?: string }): ReactElement {
  return <div className={className ? `md ${className}` : 'md'}>{markdownBlocks(text)}</div>
})
