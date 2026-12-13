// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type DiffOp = { readonly kind: 'same' | 'add' | 'del'; readonly text: string }
export type DiffRow = DiffOp | { readonly kind: 'gap'; readonly count: number }
export const DIFF_CELL_LIMIT = 250_000

const splitLines = (text: string): string[] => (text === '' ? [] : text.replace(/\r\n?/g, '\n').split('\n'))

export function diffLines(before: string, after: string): DiffOp[] {
  const a = splitLines(before), b = splitLines(after)
  let start = 0, endA = a.length, endB = b.length
  while (start < endA && start < endB && a[start] === b[start]) start += 1
  while (endA > start && endB > start && a[endA - 1] === b[endB - 1]) { endA -= 1; endB -= 1 }
  const ops: DiffOp[] = a.slice(0, start).map(text => ({ kind: 'same', text }))
  const midA = a.slice(start, endA), midB = b.slice(start, endB), n = midA.length, m = midB.length
  if (n * m > DIFF_CELL_LIMIT) {
    for (const text of midA) ops.push({ kind: 'del', text })
    for (const text of midB) ops.push({ kind: 'add', text })
  } else {
    const w = m + 1, table = new Uint32Array((n + 1) * w)
    for (let i = n - 1; i >= 0; i -= 1)
      for (let j = m - 1; j >= 0; j -= 1)
        table[i * w + j] = midA[i] === midB[j] ? table[(i + 1) * w + j + 1]! + 1 : Math.max(table[(i + 1) * w + j]!, table[i * w + j + 1]!)
    let i = 0, j = 0
    while (i < n && j < m) {
      if (midA[i] === midB[j]) { ops.push({ kind: 'same', text: midA[i++]! }); j += 1 }
      else if (table[(i + 1) * w + j]! >= table[i * w + j + 1]!) ops.push({ kind: 'del', text: midA[i++]! })
      else ops.push({ kind: 'add', text: midB[j++]! })
    }
    while (i < n) ops.push({ kind: 'del', text: midA[i++]! })
    while (j < m) ops.push({ kind: 'add', text: midB[j++]! })
  }
  for (const text of a.slice(endA)) ops.push({ kind: 'same', text })
  return ops
}

export function diffRows(ops: readonly DiffOp[], context = 3): DiffRow[] {
  const changed = ops.map(op => op.kind !== 'same')
  if (!changed.includes(true)) return []
  const dist = new Array<number>(ops.length).fill(Infinity)
  let last = -Infinity
  for (let i = 0; i < ops.length; i += 1) { if (changed[i]) last = i; dist[i] = i - last }
  last = Infinity
  for (let i = ops.length - 1; i >= 0; i -= 1) { if (changed[i]) last = i; dist[i] = Math.min(dist[i]!, last - i) }
  const rows: DiffRow[] = []
  let gap = 0
  for (let i = 0; i < ops.length; i += 1) {
    if (dist[i]! <= context) { if (gap > 0) { rows.push({ kind: 'gap', count: gap }); gap = 0 } rows.push(ops[i]!) }
    else gap += 1
  }
  if (gap > 0) rows.push({ kind: 'gap', count: gap })
  return rows
}

export function diffCounts(ops: readonly DiffOp[]): { readonly added: number; readonly removed: number } {
  let added = 0, removed = 0
  for (const op of ops) { if (op.kind === 'add') added += 1; else if (op.kind === 'del') removed += 1 }
  return { added, removed }
}
