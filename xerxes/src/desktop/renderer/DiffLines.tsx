// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { memo, useMemo, type CSSProperties, type ReactElement, type ReactNode } from 'react'
import type { DiffLine } from '../../workspace/gitDiff.js'
import { highlightLines, type LineSpan } from './codeHighlight.js'
import { grammarFor } from './syntax.js'

type Range = readonly [start: number, end: number]
export type DiffRow =
  | { readonly kind: 'file'; readonly text: string }
  | { readonly kind: 'meta'; readonly text: string }
  | { readonly kind: 'hunk'; readonly text: string; readonly skipped: number }
  | { readonly kind: 'add' | 'context' | 'del'; readonly text: string; readonly oldLine?: number | undefined; readonly newLine?: number | undefined; readonly spans?: readonly LineSpan[] | undefined; readonly mark?: Range | undefined }

const HUNK = /^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@ ?(.*)$/u
const WORD = /[\p{L}\p{N}\p{Cs}_$]/u
const TAB = 4, MAX_HANG = 24
const isWord = (s: string, i: number): boolean => WORD.test(s[i] ?? '')

/** The part that differs between two versions of a line, in whole words. Null when they are not versions of one line. */
export function changedRange(before: string, after: string): { readonly before: Range; readonly after: Range } | null {
  const max = Math.min(before.length, after.length)
  let start = 0, end = 0
  while (start < max && before[start] === after[start]) start += 1
  while (end < max - start && before[before.length - 1 - end] === after[after.length - 1 - end]) end += 1
  const shared = (before.slice(0, start) + before.slice(before.length - end)).trim().length
  if (before === after || shared * 2 < Math.min(before.trim().length, after.trim().length) || shared === 0) return null
  while (start > 0 && isWord(before, start - 1) && (isWord(before, start) || isWord(after, start))) start -= 1
  while (end > 0 && isWord(before, before.length - end) && (isWord(before, before.length - end - 1) || isWord(after, after.length - end - 1))) end -= 1
  return { before: [start, before.length - end], after: [start, after.length - end] }
}

function codeRows(body: readonly DiffLine[], language: string): DiffRow[] {
  // Each side is highlighted as its own text, so a removed quote never recolours the added lines.
  const highlight = (without: 'add' | 'del'): Map<DiffLine, readonly LineSpan[] | undefined> => {
    const side = body.filter(l => l.kind !== without), spans = highlightLines(side.map(l => l.text.slice(1)).join('\n'), language)
    return new Map(side.map((l, i) => [l, spans?.[i]]))
  }
  const after = highlight('del'), before = body.some(l => l.kind === 'del') ? highlight('add') : after
  const marks = new Map<DiffLine, Range>()
  for (let i = 0; i < body.length;) {
    let dels = i
    while (body[dels]?.kind === 'del') dels += 1
    let adds = dels
    while (body[adds]?.kind === 'add') adds += 1
    for (let n = 0; n < Math.min(dels - i, adds - dels); n += 1) {
      const old = body[i + n]!, next = body[dels + n]!, range = changedRange(old.text.slice(1), next.text.slice(1))
      if (range) { marks.set(old, range.before); marks.set(next, range.after) }
    }
    i = Math.max(adds, i + 1)
  }
  return body.map(l => ({ kind: l.kind as 'add' | 'context' | 'del', text: l.text.slice(1), oldLine: l.oldLine, newLine: l.newLine, spans: (l.kind === 'del' ? before : after).get(l), mark: marks.get(l) }))
}

/** Parsed patch lines as editor rows: no Git plumbing, and hunk headers become counts of the unchanged lines between them. */
export function diffRows(lines: readonly DiffLine[], path = ''): DiffRow[] {
  const rows: DiffRow[] = []
  let file = path, expected = 1, body: DiffLine[] = []
  const flush = (): void => { if (body.length) rows.push(...codeRows(body, grammarFor(file))); body = [] }
  for (const line of lines) {
    if (line.kind === 'add' || line.kind === 'del' || line.kind === 'context') { body.push(line); continue }
    flush()
    if (line.kind === 'file') { file = line.text; expected = 1; rows.push({ kind: 'file', text: line.text }) }
    else if (line.kind === 'meta') { if (!line.text.startsWith('index ')) rows.push({ kind: 'meta', text: line.text }) }
    else {
      const m = HUNK.exec(line.text)
      if (!m) { rows.push({ kind: 'hunk', text: line.text, skipped: 0 }); continue }
      // With a zero count Git names the line before the change, not the first line of it.
      const count = m[2] === undefined ? 1 : Number(m[2]), first = Number(m[1]) + (count === 0 ? 1 : 0), skipped = Math.max(0, first - expected), section = m[3]?.trim() ?? ''
      expected = first + count
      if (skipped > 0 || section) rows.push({ kind: 'hunk', text: section, skipped })
    }
  }
  flush()
  return rows
}

/** One line of code. Wrapped parts line up with the line's own indent, as in an editor. */
export function CodeCell({ text, spans, mark }: { text: string; spans?: readonly LineSpan[] | undefined; mark?: Range | undefined }): ReactElement {
  const lead = /^[ \t]*/u.exec(text)![0]
  let columns = 0
  for (const c of lead) columns += c === '\t' ? TAB - (columns % TAB) : 1
  const parts: ReactNode[] = []
  let at = 0
  for (const span of spans ?? [{ text }]) {
    const from = Math.max(at, lead.length), to = at + span.text.length
    const cuts = [from, ...(mark ?? []).filter(c => c > from && c < to), to]
    for (let i = 0; i + 1 < cuts.length; i += 1) {
      const a = cuts[i]!, b = cuts[i + 1]!
      if (b <= a) continue
      const piece = text.slice(a, b), marked = mark && a >= mark[0] && b <= mark[1], className = [span.className, marked ? 'diff-mark' : ''].filter(Boolean).join(' ')
      parts.push(className ? <span key={a} className={className}>{piece}</span> : piece)
    }
    at = to
  }
  return <span className="diff-code" style={{ '--code-hang': `${Math.min(columns, MAX_HANG) + 2}ch` } as CSSProperties}>{lead && <span className="diff-indent">{lead}</span>}{text ? parts : <br />}</span>
}

export const DiffLines = memo(function DiffLines({ lines, path = '' }: { lines: readonly DiffLine[]; path?: string }): ReactElement {
  const rows = useMemo(() => diffRows(lines, path), [lines, path])
  return <>{rows.map((row, i) => {
    if (row.kind === 'hunk') return <span key={i} className="studio-diff-hunk"><span className="diff-note">{row.skipped > 0 && <span>{row.skipped.toLocaleString('en-US')} unchanged {row.skipped === 1 ? 'line' : 'lines'}</span>}{row.text && <span className="diff-section">{row.text}</span>}</span></span>
    if (row.kind === 'file' || row.kind === 'meta') return <span key={i} className={`studio-diff-${row.kind}`}><span className="diff-note">{row.text}</span></span>
    return <span key={i} className={`studio-diff-${row.kind}`}>
      <span className="diff-gutter" aria-hidden="true">{row.oldLine ?? ''}</span><span className="diff-gutter" aria-hidden="true">{row.newLine ?? ''}</span>
      <span className="diff-sign">{row.kind === 'add' ? '+' : row.kind === 'del' ? '−' : ''}</span><CodeCell text={row.text} spans={row.spans} mark={row.mark} />
    </span>
  })}</>
})
