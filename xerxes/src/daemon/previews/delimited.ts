// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { capCell, TABLE_LIMITS, type TableLimits } from './limits.js'

export interface DelimitedTable {
  readonly delimiter: string; readonly encoding: 'utf-8' | 'utf-16le' | 'utf-16be' | 'windows-1252'
  readonly header: string[]; readonly rows: string[][]
  readonly totalRows: number; readonly totalColumns: number; readonly truncated: boolean
}

const UTF8 = new TextDecoder('utf-8'), UTF8_FATAL = new TextDecoder('utf-8', { fatal: true })
const UTF16LE = new TextDecoder('utf-16le'), UTF16BE = new TextDecoder('utf-16be'), WIN1252 = new TextDecoder('windows-1252')

export function decodeDelimitedText(bytes: Uint8Array): { text: string; encoding: DelimitedTable['encoding'] } {
  if (bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf) return { text: UTF8.decode(bytes.subarray(3)), encoding: 'utf-8' }
  if (bytes[0] === 0xff && bytes[1] === 0xfe) return { text: UTF16LE.decode(bytes.subarray(2)), encoding: 'utf-16le' }
  if (bytes[0] === 0xfe && bytes[1] === 0xff) return { text: UTF16BE.decode(bytes.subarray(2)), encoding: 'utf-16be' }
  try { return { text: UTF8_FATAL.decode(bytes), encoding: 'utf-8' } }
  catch { return { text: WIN1252.decode(bytes), encoding: 'windows-1252' } }
}

export function sniffDelimiter(text: string): string {
  const lines: string[] = []
  let start = 0, quoted = false
  for (let i = 0; i < text.length && lines.length < 20; i += 1) {
    const ch = text[i]
    if (ch === '"') quoted = !quoted
    else if (!quoted && (ch === '\n' || ch === '\r')) { if (i > start) lines.push(text.slice(start, i)); start = i + 1 }
  }
  if (lines.length < 20 && start < text.length) lines.push(text.slice(start))
  let best = ',', bestScore = 0
  for (const sep of [',', ';', '\t', '|']) {
    const counts = lines.map(line => { let n = 0, q = false; for (const ch of line) { if (ch === '"') q = !q; else if (!q && ch === sep) n += 1 } return n })
    const first = counts[0] ?? 0
    const score = first ? counts.filter(c => c === first).length * 1000 + first : 0
    if (score > bestScore) { best = sep; bestScore = score }
  }
  return best
}

export function parseDelimited(text: string, delimiter = sniffDelimiter(text), limits: TableLimits = TABLE_LIMITS): Omit<DelimitedTable, 'encoding'> {
  const kept: string[][] = [], len = text.length, delimCode = delimiter.charCodeAt(0)
  let records = 0, widest = 0, budget = limits.maxChars, full = false, truncated = false
  let field = '', record: string[] = [], quoted = false, i = 0
  const keepRecord = (): void => {
    if (record.length === 1 && record[0] === '') { record = []; return }
    records += 1; widest = Math.max(widest, record.length)
    if (!full && kept.length <= limits.maxRows) {
      const cells = record.slice(0, limits.maxColumns).map(c => capCell(c, limits.maxCellChars))
      const size = cells.reduce((sum, c) => sum + c.length, 0)
      if (size > budget) full = true
      else {
        if (record.length > limits.maxColumns || cells.some((c, idx) => c !== record[idx])) truncated = true
        budget -= size; kept.push(cells)
      }
    }
    record = []
  }
  while (i < len) {
    const ch = text[i]!
    if (quoted) {
      if (ch === '"') { if (text[i + 1] === '"') { field += '"'; i += 2 } else { quoted = false; i += 1 } }
      else { const next = text.indexOf('"', i), stop = next < 0 ? len : next; field += text.slice(i, stop); i = stop }
    } else if (ch === '"' && field === '') { quoted = true; i += 1 }
    else if (ch === delimiter) { record.push(field); field = ''; i += 1 }
    else if (ch === '\n' || ch === '\r') {
      record.push(field); field = ''; keepRecord(); i += ch === '\r' && text[i + 1] === '\n' ? 2 : 1
    } else {
      let stop = i + 1
      while (stop < len) { const c = text.charCodeAt(stop); if (c === delimCode || c === 10 || c === 13) break; stop += 1 }
      field += text.slice(i, stop); i = stop
    }
  }
  if (field !== '' || record.length > 0) { record.push(field); keepRecord() }
  const [header = [], ...rows] = kept, cols = Math.min(widest, limits.maxColumns)
  const pad = (row: string[]): string[] => row.length >= cols ? row : [...row, ...Array<string>(cols - row.length).fill('')]
  return { delimiter, header: pad(header), rows: rows.map(pad), totalRows: Math.max(0, records - 1), totalColumns: widest, truncated: truncated || rows.length < records - 1 }
}

export function readDelimited(bytes: Uint8Array, path: string, limits: TableLimits = TABLE_LIMITS): DelimitedTable {
  const { text, encoding } = decodeDelimitedText(bytes)
  return { ...parseDelimited(text, /\.(tsv|tab)$/i.test(path) ? '\t' : sniffDelimiter(text), limits), encoding }
}
