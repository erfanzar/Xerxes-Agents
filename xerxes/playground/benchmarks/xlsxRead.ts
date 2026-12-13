// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { posix } from 'node:path'

import { readOfficeZip } from '../../src/skills/powerpoint/zip.js'

export type SheetCell = string | number | boolean
export interface WorkbookSheet { readonly name: string; readonly cells: ReadonlyMap<string, SheetCell> }
export interface WorkbookCells { readonly sheets: readonly WorkbookSheet[] }
export interface PositionedRefs { readonly sheet?: string; readonly refs: readonly string[] }
export interface CellComparison { readonly total: number; readonly matched: number; readonly mismatches: readonly string[] }

const decoder = new TextDecoder()
const MAX_RANGE_CELLS = 100_000
const NAMED_ENTITIES: Readonly<Record<string, string>> = { lt: '<', gt: '>', amp: '&', quot: '"', apos: "'" }

export function readWorkbookCells(bytes: Uint8Array): WorkbookCells {
  const parts = readOfficeZip(bytes)
  const text = (name: string): string | undefined => { const d = parts.get(name); return d === undefined ? undefined : decoder.decode(d) }
  const workbook = text('xl/workbook.xml')
  if (workbook === undefined) throw new Error('not an xlsx workbook: xl/workbook.xml is missing')

  const rels = new Map<string, string>()
  for (const m of (text('xl/_rels/workbook.xml.rels') ?? '').matchAll(/<Relationship\b([^>]*?)\/?>/g)) {
    const id = attribute(m[1] ?? '', 'Id'), target = attribute(m[1] ?? '', 'Target')
    if (id !== undefined && target !== undefined) {
      const norm = target.replaceAll('\\', '/')
      rels.set(id, norm.startsWith('/') ? posix.normalize(norm.slice(1)) : posix.normalize(`xl/${norm}`))
    }
  }
  const shared = (text('xl/sharedStrings.xml') ?? '')
    ? [...(text('xl/sharedStrings.xml') ?? '').matchAll(/<si\b[^>]*?(?:\/>|>([\s\S]*?)<\/si>)/g)].map(m => joinText(m[1] ?? ''))
    : []
  const sheets: WorkbookSheet[] = []
  for (const m of workbook.matchAll(/<sheet\b([^>]*?)\/?>/g)) {
    const attrs = m[1] ?? '', name = attribute(attrs, 'name'), relId = attribute(attrs, 'r:id')
    if (name === undefined || relId === undefined) continue
    const part = rels.get(relId)
    const xml = part === undefined ? undefined : text(part)
    if (xml !== undefined) sheets.push({ cells: parseSheet(xml, shared), name: decodeEntities(name) })
  }
  return { sheets }
}

function attribute(attributes: string, name: string): string | undefined {
  return new RegExp(`(?:^|\\s)${name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}=(["'])(.*?)\\1`).exec(attributes)?.[2]
}

function joinText(xml: string): string {
  let value = ''
  for (const m of xml.replace(/<rPh\b[\s\S]*?<\/rPh>/g, '').matchAll(/<t\b[^>]*>([\s\S]*?)<\/t>/g)) value += m[1] ?? ''
  return decodeEntities(value)
}

function parseSheet(xml: string, shared: readonly string[]): Map<string, SheetCell> {
  const cells = new Map<string, SheetCell>()
  for (const m of xml.matchAll(/<c\b([^>]*?)(?:\/>|>([\s\S]*?)<\/c>)/g)) {
    const attrs = m[1] ?? '', body = m[2], ref = attribute(attrs, 'r')
    if (ref === undefined || body === undefined) continue
    const type = attribute(attrs, 't')
    let value: SheetCell | undefined
    if (type === 'inlineStr') value = joinText(/<is\b[^>]*>([\s\S]*?)<\/is>/.exec(body)?.[1] ?? '')
    else {
      const raw = /<v\b[^>]*>([\s\S]*?)<\/v>/.exec(body)?.[1]
      if (raw === undefined) continue
      if (type === 's') value = shared[Number(raw)]
      else if (type === 'b') value = raw.trim() === '1'
      else if (type === 'str' || type === 'e') value = decodeEntities(raw)
      else { const n = Number(raw); value = Number.isNaN(n) ? decodeEntities(raw) : n }
    }
    if (value !== undefined && value !== '') cells.set(normalizeRef(ref), value)
  }
  return cells
}

function decodeEntities(value: string): string {
  return value.replace(/&(#x[0-9a-f]+|#\d+|lt|gt|amp|quot|apos);/gi, (whole, entity: string) => {
    const lower = entity.toLowerCase()
    if (lower in NAMED_ENTITIES) return NAMED_ENTITIES[lower]!
    const cp = lower.startsWith('#x') ? Number.parseInt(lower.slice(2), 16) : Number.parseInt(lower.slice(1), 10)
    return !Number.isSafeInteger(cp) || cp <= 0 || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff) ? whole : String.fromCodePoint(cp)
  })
}

export function columnIndex(letters: string): number {
  let idx = 0
  for (const ch of letters.toUpperCase()) idx = idx * 26 + (ch.charCodeAt(0) - 64)
  return idx
}

export function columnLetters(index: number): string {
  let letters = ''
  for (let n = index; n > 0; n = Math.floor((n - 1) / 26)) letters = String.fromCharCode(65 + ((n - 1) % 26)) + letters
  return letters
}

export const normalizeRef = (ref: string): string => ref.replaceAll('$', '').toUpperCase()

export function expandRange(range: string): string[] {
  const m = /^([A-Z]+)(\d+)(?::([A-Z]+)(\d+))?$/.exec(normalizeRef(range.trim()))
  if (m === null) throw new Error(`unsupported cell range: ${JSON.stringify(range)}`)
  const c1 = columnIndex(m[1] ?? 'A'), r1 = Number(m[2])
  const c2 = m[3] === undefined ? c1 : columnIndex(m[3]), r2 = m[4] === undefined ? r1 : Number(m[4])
  const [cs, ce] = [Math.min(c1, c2), Math.max(c1, c2)], [rs, re] = [Math.min(r1, r2), Math.max(r1, r2)]
  if ((ce - cs + 1) * (re - rs + 1) > MAX_RANGE_CELLS) throw new Error(`cell range is too large (over ${MAX_RANGE_CELLS} cells): ${range}`)
  const refs: string[] = []
  for (let r = rs; r <= re; r += 1) for (let c = cs; c <= ce; c += 1) refs.push(`${columnLetters(c)}${r}`)
  return refs
}

export function parseAnswerPositions(spec: string): PositionedRefs[] {
  const parts: string[] = []
  let quoted = false, current = ''
  for (const ch of spec) {
    if (ch === "'") quoted = !quoted
    if (ch === ',' && !quoted) { parts.push(current); current = '' } else current += ch
  }
  parts.push(current)
  const positions: PositionedRefs[] = []
  for (const raw of parts) {
    const trimmed = raw.trim()
    if (!trimmed) continue
    const m = /^(?:'((?:[^']|'')+)'|([^!']+))!(.+)$/.exec(trimmed)
    if (m === null) { positions.push({ refs: expandRange(trimmed) }); continue }
    const sheet = m[1] !== undefined ? m[1].replaceAll("''", "'") : (m[2] ?? '').trim()
    positions.push({ refs: expandRange(m[3] ?? ''), sheet })
  }
  return positions
}

export function cellValuesEqual(expected: SheetCell | undefined, actual: SheetCell | undefined): boolean {
  if (expected === undefined || expected === '') return actual === undefined || actual === ''
  if (actual === undefined) return false
  if ((typeof expected === 'number' || typeof expected === 'string') && (typeof actual === 'number' || typeof actual === 'string') && (typeof expected === 'number' || typeof actual === 'number')) {
    const l = typeof expected === 'number' ? expected : Number(expected.trim())
    const r = typeof actual === 'number' ? actual : Number(actual.trim())
    return Number.isFinite(l) && Number.isFinite(r) && Math.abs(l - r) <= 1e-6 * Math.max(1, Math.abs(l))
  }
  return typeof expected === 'string' && typeof actual === 'string' ? expected.trim() === actual.trim() : expected === actual
}

export function compareCells(expected: WorkbookCells, actual: WorkbookCells, position?: string): CellComparison {
  const findSheet = (wb: WorkbookCells, name: string | undefined) => name === undefined ? wb.sheets[0] : wb.sheets.find(s => s.name.toLowerCase() === name.toLowerCase())
  const targets = position === undefined || !position.trim()
    ? (expected.sheets[0] === undefined ? [] : [{ refs: [...expected.sheets[0].cells.keys()].sort(), sheetName: expected.sheets[0].name }])
    : parseAnswerPositions(position).map(e => ({ refs: e.refs, sheetName: e.sheet }))

  let total = 0, matched = 0
  const mismatches: string[] = []
  for (const target of targets) {
    const expSheet = findSheet(expected, target.sheetName)
    const actSheet = findSheet(actual, target.sheetName ?? expSheet?.name)
    const label = target.sheetName ?? expSheet?.name ?? 'sheet'
    for (const ref of target.refs) {
      total += 1
      const want = expSheet?.cells.get(ref)
      if (actSheet === undefined) {
        if (want === undefined) matched += 1
        else if (mismatches.length < 5) mismatches.push(`${label}!${ref} sheet "${label}" is missing from the output`)
        continue
      }
      const got = actSheet.cells.get(ref)
      if (cellValuesEqual(want, got)) matched += 1
      else if (mismatches.length < 5) mismatches.push(`${label}!${ref} expected ${String(want ?? '(empty)')}, got ${String(got ?? '(empty)')}`)
    }
  }
  return { matched, mismatches, total }
}
