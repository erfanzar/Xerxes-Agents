// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type PythonTokenKind = 'comment' | 'name' | 'string' | 'symbol'
export type PythonScopeKind = 'class' | 'function' | 'generic' | 'module'
export interface PythonToken { end: number; kind: PythonTokenKind; plainString: boolean; start: number; text: string }
export interface PythonStatement { end: number; indent: number; start: number; tokens: readonly PythonToken[] }
export interface PythonScope { bodyIndent: number; id: number; kind: PythonScopeKind; statements: PythonStatement[] }
export interface PythonStatementContext { firstInScope: boolean; scope: PythonScope; statement: PythonStatement }
export interface PythonSourceAnalysis { comments: readonly PythonToken[]; contexts: readonly PythonStatementContext[]; scopes: readonly PythonScope[]; valid: boolean }
export interface SourceEdit { end: number; replacement: string; start: number }

const STRING_PREFIX = /^[bfru]+$/iu
const isNamePart = (c: string): boolean => /[A-Za-z0-9_]/u.test(c)
const isNameStart = (c: string): boolean => /[A-Za-z_]/u.test(c)
const endOfLine = (s: string, offset: number): number => { const nl = s.indexOf('\n', offset); return nl === -1 ? s.length : nl + 1 }

export function analyzePythonSource(source: string): PythonSourceAnalysis {
  const scanned = scanPythonSource(source)
  const moduleScope: PythonScope = { bodyIndent: 0, id: 0, kind: 'module', statements: [] }
  const scopes: PythonScope[] = [moduleScope], active: PythonScope[] = [moduleScope], contexts: PythonStatementContext[] = []
  let pending: { headerIndent: number; kind: PythonScopeKind } | undefined

  for (const stmt of scanned.statements) {
    if (pending) {
      if (stmt.indent > pending.headerIndent) {
        const sc: PythonScope = { bodyIndent: stmt.indent, id: scopes.length, kind: pending.kind, statements: [] }
        scopes.push(sc); active.push(sc)
      }
      pending = undefined
    }
    while (active.length > 1 && stmt.indent < active.at(-1)!.bodyIndent) active.pop()
    const scope = active.at(-1)!
    if (stmt.indent !== scope.bodyIndent) continue
    contexts.push({ firstInScope: scope.statements.length === 0, scope, statement: stmt })
    scope.statements.push(stmt)
    const kind = suiteKind(stmt)
    if (kind !== undefined) pending = { headerIndent: stmt.indent, kind }
  }
  return { comments: scanned.comments, contexts, scopes, valid: scanned.valid }
}

export function barePlainStringTokens(statement: PythonStatement): readonly PythonToken[] | undefined {
  let depth = 0, state: 'afterStrings' | 'beforeStrings' | 'done' | 'strings' = 'beforeStrings'
  const strings: PythonToken[] = []
  for (const t of statement.tokens) {
    if (t.kind === 'string') {
      if (!t.plainString || state === 'afterStrings' || state === 'done') return undefined
      strings.push(t); state = 'strings'; continue
    }
    if (t.kind !== 'symbol') return undefined
    if (t.text === '(') { if (state !== 'beforeStrings') return undefined; depth += 1; continue }
    if (t.text !== ')' || (state !== 'strings' && state !== 'afterStrings') || depth === 0) return undefined
    depth -= 1; state = depth === 0 ? 'done' : 'afterStrings'
  }
  return strings.length && depth === 0 && (state === 'strings' || state === 'done') ? strings : undefined
}

export function applySourceEdits(source: string, edits: readonly SourceEdit[]): string {
  if (!edits.length) return source
  let cursor = 0, result = ''
  for (const edit of [...edits].sort((a, b) => a.start - b.start || a.end - b.end)) {
    if (edit.start < cursor || edit.end < edit.start || edit.end > source.length) {
      throw new RangeError('Source edits must be ordered, non-overlapping, and within the source text.')
    }
    result += source.slice(cursor, edit.start) + edit.replacement; cursor = edit.end
  }
  return result + source.slice(cursor)
}

export function lineRemovalRange(source: string, start: number, end: number): SourceEdit {
  const lineStart = source.lastIndexOf('\n', Math.max(0, start - 1)) + 1
  let cursor = endOfLine(source, end)
  while (cursor < source.length) {
    const next = endOfLine(source, cursor)
    if (source.slice(cursor, next).replace(/[\r\n]+$/u, '').trim() !== '') break
    cursor = next
  }
  return { end: cursor, replacement: '', start: lineStart }
}

export function normalizeStrippedSource(source: string, sourceEndedWithNewline: boolean): string {
  const cleaned: string[] = []
  let start = 0
  const lines: string[] = []
  for (let i = 0; i < source.length; i += 1) {
    const c = source[i]
    if (c !== '\n' && c !== '\r') continue
    if (c === '\r' && source[i + 1] === '\n') i += 1
    lines.push(source.slice(start, i + 1)); start = i + 1
  }
  if (start < source.length) lines.push(source.slice(start))
  for (const line of lines) {
    const end = line.match(/(\r\n|\n|\r)$/u)?.[0] ?? ''
    const norm = `${(end ? line.slice(0, -end.length) : line).replace(/[\t ]+$/u, '')}${end}`
    const blank = norm.replace(/[\r\n]+$/u, '').trim() === ''
    if (blank && cleaned.length && cleaned.at(-1)!.replace(/[\r\n]+$/u, '').trim() === '') continue
    cleaned.push(norm)
  }
  while (cleaned.length && cleaned.at(-1)!.replace(/[\r\n]+$/u, '').trim() === '') cleaned.pop()
  const out = cleaned.join('')
  return sourceEndedWithNewline && !out.endsWith('\n') ? `${out}\n` : out
}

function scanPythonSource(source: string): { comments: PythonToken[]; statements: PythonStatement[]; valid: boolean } {
  const comments: PythonToken[] = [], statements: PythonStatement[] = []
  let cur: PythonToken[] = [], depth = 0, i = 0, valid = true
  const flush = () => {
    if (!cur.length) return
    statements.push({ end: cur.at(-1)!.end, indent: indentAt(source, cur[0]!.start), start: cur[0]!.start, tokens: cur })
    cur = []
  }
  while (i < source.length) {
    const c = source[i]!
    if (c === ' ' || c === '\t' || c === '\f') { i += 1; continue }
    if (c === '\r' || c === '\n') {
      const nlStart = i; i += c === '\r' && source[i + 1] === '\n' ? 2 : 1
      if (depth === 0 && !hasContinuation(source, nlStart)) flush()
      continue
    }
    if (c === '#') {
      const s = i; while (i < source.length && source[i] !== '\r' && source[i] !== '\n') i += 1
      comments.push({ end: i, kind: 'comment', plainString: false, start: s, text: source.slice(s, i) }); continue
    }
    const str = stringAt(source, i)
    if (str) {
      const sc = scanString(source, str.quoteStart); if (!sc.terminated) valid = false
      cur.push({ end: sc.end, kind: 'string', plainString: !/[bf]/iu.test(str.prefix), start: i, text: source.slice(i, sc.end) })
      i = sc.end; continue
    }
    if (isNameStart(c)) {
      const s = i++; while (i < source.length && isNamePart(source[i]!)) i += 1
      cur.push({ end: i, kind: 'name', plainString: false, start: s, text: source.slice(s, i) }); continue
    }
    if (c === '(' || c === '[' || c === '{') depth += 1
    else if (c === ')' || c === ']' || c === '}') { if (--depth < 0) { valid = false; depth = 0 } }
    cur.push({ end: i + 1, kind: 'symbol', plainString: false, start: i, text: c }); i += 1
  }
  flush()
  return { comments, statements, valid: valid && depth === 0 }
}

function suiteKind(stmt: PythonStatement): PythonScopeKind | undefined {
  const last = stmt.tokens.at(-1), first = stmt.tokens[0], second = stmt.tokens[1]
  if (last?.kind !== 'symbol' || last.text !== ':') return undefined
  if (first?.kind !== 'name') return 'generic'
  if (first.text === 'class') return 'class'
  if (first.text === 'def' || (first.text === 'async' && second?.kind === 'name' && second.text === 'def')) return 'function'
  return 'generic'
}

function stringAt(source: string, start: number): { prefix: string; quoteStart: number } | undefined {
  const c = source[start]
  if (c === '"' || c === "'") return { prefix: '', quoteStart: start }
  if (!c || !STRING_PREFIX.test(c) || (start > 0 && isNamePart(source[start - 1]!))) return undefined
  let q = start
  while (q < source.length && q - start < 3 && STRING_PREFIX.test(source[q]!)) q += 1
  return source[q] === '"' || source[q] === "'" ? { prefix: source.slice(start, q), quoteStart: q } : undefined
}

function scanString(source: string, qStart: number): { end: number; terminated: boolean } {
  const q = source[qStart]!, triple = source[qStart + 1] === q && source[qStart + 2] === q
  let i = qStart + (triple ? 3 : 1)
  while (i < source.length) {
    const c = source[i]!
    if (c === '\\') { i += 2; continue }
    if (!triple && (c === '\r' || c === '\n')) return { end: i, terminated: false }
    if (triple && c === q && source[i + 1] === q && source[i + 2] === q) return { end: i + 3, terminated: true }
    if (!triple && c === q) return { end: i + 1, terminated: true }
    i += 1
  }
  return { end: source.length, terminated: false }
}

function indentAt(source: string, offset: number): number {
  let col = 0
  for (let i = source.lastIndexOf('\n', Math.max(0, offset - 1)) + 1; i < offset; i += 1) {
    const c = source[i]
    if (c === ' ') col += 1; else if (c === '\t') col += 8 - (col % 8); else if (c !== '\f') break
  }
  return col
}

function hasContinuation(source: string, nlStart: number): boolean {
  let i = nlStart - 1, slashes = 0
  if (source[i] === '\r') i -= 1
  while (i >= 0 && source[i] === '\\') { slashes += 1; i -= 1 }
  return slashes % 2 === 1
}
