// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Pure helpers behind the editor's completion popup (positions, triggers, edits). */

import { isPlainObject } from '../../client/wireSchema.js'

export interface CompletionItemView {
  readonly label: string; readonly kind?: number; readonly detail?: string; readonly documentation?: string
  readonly insertText: string; readonly replace?: { readonly start: number; readonly end: number }
}
export type Completer = (text: string, line: number, character: number) => Promise<readonly CompletionItemView[]>

export function completionItemsOf(value: unknown): CompletionItemView[] {
  if (!Array.isArray(value)) return []
  const items: CompletionItemView[] = []
  for (const item of value.slice(0, 200)) {
    if (!isPlainObject(item) || typeof item.label !== 'string' || !item.label || typeof item.insertText !== 'string') continue
    const r = item.replace
    const replace = isPlainObject(r) && Number.isSafeInteger(r.start) && Number.isSafeInteger(r.end) && Number(r.start) >= 0 && Number(r.end) >= Number(r.start)
      ? { start: Number(r.start), end: Number(r.end) } : undefined
    items.push({
      label: item.label, insertText: item.insertText,
      ...(typeof item.kind === 'number' ? { kind: item.kind } : {}),
      ...(typeof item.detail === 'string' ? { detail: item.detail } : {}),
      ...(typeof item.documentation === 'string' ? { documentation: item.documentation } : {}),
      ...(replace ? { replace } : {}),
    })
  }
  return items
}

export function cursorPosition(text: string, offset: number): { line: number; character: number; lineStart: number } {
  const before = text.slice(0, offset), lineStart = before.lastIndexOf('\n') + 1
  let line = 0
  for (let i = before.indexOf('\n'); i !== -1; i = before.indexOf('\n', i + 1)) line++
  return { line, character: offset - lineStart, lineStart }
}

export const completionPrefix = (text: string, offset: number): string => /[A-Za-z_][A-Za-z0-9_]*$/.exec(text.slice(0, offset))?.[0] ?? ''

export function shouldComplete(text: string, offset: number): boolean {
  const line = text.slice(cursorPosition(text, offset).lineStart, offset)
  if (/^\s*#/.test(line) || /(^|[^\\])(['"])(?:(?!\2).)*$/.test(line)) return false
  const last = line.at(-1)
  if (last === undefined) return false
  if (last === '.') return /(?<![0-9A-Za-z_])[A-Za-z_][A-Za-z0-9_]*\.$|[)\]]\.$/.test(line)
  if (last === ' ') return /^\s*(from\s+[\w.]+\s+import|import|from)\s+$/.test(line)
  return /[A-Za-z0-9_]/.test(last) && completionPrefix(text, offset).length >= 1
}

export function newlineIndent(text: string, offset: number, unit: string): string {
  const before = text.slice(cursorPosition(text, offset).lineStart, offset)
  const indent = /^[ \t]*/.exec(before)?.[0] ?? ''
  return /:\s*(#.*)?$/.test(before) ? indent + unit : indent
}

export function filterCompletions(items: readonly CompletionItemView[], prefix: string): CompletionItemView[] {
  if (!prefix) return [...items]
  const low = prefix.toLowerCase()
  const rank = (l: string): number => (l.startsWith(prefix) ? 0 : l.toLowerCase().startsWith(low) ? 1 : l.toLowerCase().includes(low) ? 2 : 3)
  return items.map((item, i) => ({ item, i, r: rank(item.label) })).filter(e => e.r < 3).sort((a, b) => a.r - b.r || a.i - b.i).map(e => e.item)
}

export function completionEdit(text: string, offset: number, item: CompletionItemView): { start: number; end: number; insert: string } {
  const { lineStart } = cursorPosition(text, offset)
  const nl = text.indexOf('\n', offset), lineEnd = nl === -1 ? text.length : nl
  if (item.replace && lineStart + item.replace.end <= lineEnd && item.replace.start <= offset - lineStart) {
    return { start: lineStart + item.replace.start, end: Math.max(offset, lineStart + item.replace.end), insert: item.insertText }
  }
  return { start: offset - completionPrefix(text, offset).length, end: offset, insert: item.insertText }
}

const KIND_TAGS: Readonly<Record<number, string>> = { 2: 'm', 3: 'ƒ', 4: 'c', 5: 'p', 6: 'v', 7: 'C', 9: 'M', 10: 'p', 13: 'e', 14: 'k', 20: 'e', 21: 'K', 22: 'C' }
export const completionKindTag = (kind: number | undefined): string => (kind !== undefined ? KIND_TAGS[kind] ?? '·' : '·')
