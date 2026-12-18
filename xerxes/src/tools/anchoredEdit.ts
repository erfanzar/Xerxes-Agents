// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'

export const ANCHOR_HINT = 'For complete lines in a small text file, use ReadFile(anchors=true,limit=-1), then FileEditTool with anchor="firstTag-lastTag" (or one tag) and new_string only.'

// A line alone (even with its position) cannot detect changes between two
// endpoints. Seed every tag with the session, canonical path and *entire* file, once.
function snapshot(scope: string, text: string) {
  const seed = new Bun.CryptoHasher('sha256').update(scope).update('\0').update(text).digest('hex')
  const bom = text.startsWith('\uFEFF') ? 1 : 0
  const lines = text.slice(bom).match(/[^\n]*\n|[^\n]+$/g) ?? []
  const tag = (n: number) => `${n}#${new Bun.CryptoHasher('sha256').update(`${seed}:${n}`).digest('hex').slice(0, 12)}`
  return { bom, lines, tag }
}

export function anchoredView(scope: string, text: string, limit: number, cap: number): string {
  if (!text || /[\0\uFFFD]|\r(?!\n)/u.test(text)) throw new ValidationError('anchors', 'requires nonempty UTF-8 text with LF or CRLF endings', true)
  const { lines, tag } = snapshot(scope, text)
  if (!lines.length || (limit !== -1 && limit < lines.length)) throw new ValidationError('anchors', 'requires a complete file; use limit=-1', true)
  // Count tags against the same budget as source text; never expose a partial tag or line.
  let view = ''
  for (const [i, line] of lines.entries()) {
    view += `${tag(i + 1)}|${line}`
    if (view.length > cap) throw new ValidationError('anchors', `tagged text exceeds ${cap} characters; remove max_chars or use ordinary windowed reads and old_string`, true)
  }
  return view
}

export function anchoredSpan(scope: string, text: string, anchor: string, replacement: string) {
  const match = /^([1-9]\d{0,4})#[a-f0-9]{12}(?:-([1-9]\d{0,4})#[a-f0-9]{12})?$/u.exec(anchor)
  const first = Number(match?.[1]), last = Number(match?.[2] ?? first)
  if (!match || first > last) throw new ValidationError('anchor', `expected ordered line#hash tags. ${ANCHOR_HINT}`, anchor)
  const { bom, lines, tag } = snapshot(scope, text)
  const expected = match[2] ? `${tag(first)}-${tag(last)}` : tag(first)
  if (last > lines.length || anchor !== expected) throw new ValidationError('anchor', `stale or mismatched tag; no edit applied. ${ANCHOR_HINT}`, anchor)
  if (!replacement.isWellFormed() || /\0|\r(?!\n)/u.test(replacement)) {
    throw new ValidationError('new_string', 'use complete UTF-8 text lines with LF or CRLF endings', undefined)
  }

  const start = bom + lines.slice(0, first - 1).join('').length
  const old = lines.slice(first - 1, last).join('')
  const finalEnding = /\r?\n$/u.exec(old)?.[0] ?? ''
  const fallback = /\r?\n/u.exec(old)?.[0] ?? /\r?\n/u.exec(text)?.[0] ?? '\n'
  // A trailing newline in the supplied block is optional. Preserve the final
  // boundary (including EOF without newline), and mixed endings line by line.
  const body = replacement.replace(/\r?\n$/u, '').split(/\r?\n/u)
  const next = replacement === '' ? '' : body.map((line, i) => {
    if (i === body.length - 1) return line + finalEnding
    const original = lines[Math.min(first + i, last) - 1]!
    return line + (/\r?\n$/u.exec(original)?.[0] ?? fallback)
  }).join('')
  if (old === next) throw new ValidationError('new_string', 'must change the anchored lines', undefined)
  const range = first === last ? `line ${first}` : `lines ${first}-${last}`
  return { range, span: { start, end: start + old.length, text: next } }
}
