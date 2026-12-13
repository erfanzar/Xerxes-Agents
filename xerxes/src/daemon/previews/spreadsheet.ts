// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { relationshipTargetPartName } from '../../skills/powerpoint/package.js'
import { decodeXmlEntities, parseOoxmlRelationships, parseXmlAttributes, xmlLocalName } from '../../skills/powerpoint/xml.js'
import type { OfficeZipReader } from '../../skills/powerpoint/zip.js'
import { capCell, PREVIEW_PART_LIMIT, TABLE_LIMITS, type TableLimits } from './limits.js'
import { formatCellNumber, formatCodeOf, generalNumber } from './numberFormat.js'

export interface SheetSummary { readonly name: string; readonly hidden: boolean }
export interface WorkbookPreview {
  readonly sheets: SheetSummary[]; readonly sheet: number; readonly rows: string[][]
  readonly totalRows: number; readonly totalColumns: number; readonly truncated: boolean; readonly notice?: string
}
export class WorkbookFormatError extends Error {
  constructor(message: string) { super(message); this.name = 'WorkbookFormatError' }
}

const P = '(?:[\\w.-]+:)?', UTF8 = new TextDecoder(), ROWS_PER_SLICE = 2000
const tag = (n: string) => new RegExp(`<${P}${n}\\b([^>]*?)(?:/>|>([\\s\\S]*?)</${P}${n}>)`, 'g')
const wrapped = (n: string) => new RegExp(`<${P}${n}\\b[^>]*>([\\s\\S]*?)</${P}${n}>`)
const ROW = tag('row'), CELL = tag('c'), TEXT = tag('t'), SHARED_ITEM = tag('si'), NUMBER_FORMAT = tag('numFmt')
const PHONETIC = new RegExp(`<${P}rPh\\b[\\s\\S]*?</${P}rPh>`, 'g')
const INLINE = wrapped('is'), VALUE = wrapped('v'), FORMULA = wrapped('f'), CELL_XFS = wrapped('cellXfs')
const STYLE_XF = new RegExp(`<${P}xf\\b([^>]*?)/?>`, 'g'), SHEET = new RegExp(`<${P}sheet\\b([^>]*?)/?>`, 'g')
const HAS_TEXT = new RegExp(`<${P}(?:v|t|f)\\b[^>]*>[^<]`), WORKBOOK_PR = new RegExp(`<${P}workbookPr\\b([^>]*?)/?>`)

const attr = (attrs: Readonly<Record<string, string>>, local: string): string | undefined =>
  local in attrs ? attrs[local] : Object.entries(attrs).find(([k]) => xmlLocalName(k) === local)?.[1]
const readText = (zip: OfficeZipReader, part: string | undefined, limit: number): string | undefined => {
  const bytes = part === undefined ? undefined : zip.read(part, limit)
  return bytes === undefined ? undefined : UTF8.decode(bytes)
}
const runText = (inner: string): string => [...inner.replace(PHONETIC, '').matchAll(TEXT)].map(m => decodeXmlEntities(m[2] ?? '')).join('')

interface Rel { readonly type: string; readonly part: string }
interface CellContext { readonly shared: readonly string[]; readonly formats: readonly (string | undefined)[]; readonly date1904: boolean }

function relationships(zip: OfficeZipReader, part: string, limit: number): Map<string, Rel> {
  const slash = part.lastIndexOf('/'), rels = `${part.slice(0, slash + 1)}_rels/${part.slice(slash + 1)}.rels`
  const xml = readText(zip, rels, limit), out = new Map<string, Rel>()
  if (xml === undefined) return out
  for (const rel of parseOoxmlRelationships(xml)) {
    if (rel.targetMode?.toLowerCase() === 'external') continue
    try { out.set(rel.id, { type: rel.type, part: relationshipTargetPartName(rels, decodeXmlEntities(rel.target)) }) } catch { /* skip external */ }
  }
  return out
}

function styleFormats(xml: string | undefined): (string | undefined)[] {
  if (xml === undefined) return []
  const custom = new Map<number, string>()
  for (const m of xml.matchAll(NUMBER_FORMAT)) {
    const a = parseXmlAttributes(m[1] ?? ''), id = Number(attr(a, 'numFmtId')), code = attr(a, 'formatCode')
    if (Number.isInteger(id) && code !== undefined) custom.set(id, decodeXmlEntities(code))
  }
  return [...(CELL_XFS.exec(xml)?.[1] ?? '').matchAll(STYLE_XF)]
    .map(m => formatCodeOf(Number(attr(parseXmlAttributes(m[1] ?? ''), 'numFmtId') ?? 0), custom))
}

export function columnOf(reference: string): number | undefined {
  const letters = /^\$?([A-Za-z]{1,3})\$?\d*$/.exec(reference)?.[1]
  if (letters === undefined) return undefined
  let index = 0
  for (const ch of letters.toUpperCase()) index = index * 26 + (ch.charCodeAt(0) - 64)
  return index - 1
}

export function columnName(index: number): string {
  let name = ''
  for (let v = index + 1; v > 0; v = Math.floor((v - 1) / 26)) name = String.fromCharCode(65 + ((v - 1) % 26)) + name
  return name
}

function cellText(attrs: Readonly<Record<string, string>>, inner: string | undefined, ctx: CellContext): string {
  if (inner === undefined) return ''
  const type = attr(attrs, 't')
  if (type === 'inlineStr') { const is = INLINE.exec(inner)?.[1]; return is === undefined ? '' : runText(is) }
  const raw = VALUE.exec(inner)?.[1]
  if (raw === undefined) { const f = FORMULA.exec(inner)?.[1]; return f === undefined ? '' : '=' + decodeXmlEntities(f) }
  const val = decodeXmlEntities(raw)
  if (type === 's') return ctx.shared[Number.parseInt(val, 10)] ?? ''
  if (type === 'b') return val === '1' || val.toLowerCase() === 'true' ? 'TRUE' : 'FALSE'
  if (type === 'e' || type === 'str') return val
  if (type === 'd') return val.replace(/T00:00:00(?:\.0+)?Z?$/, '')
  const num = Number(val)
  if (val.trim() === '' || !Number.isFinite(num)) return val
  const style = Number(attr(attrs, 's') ?? 0), code = Number.isInteger(style) ? ctx.formats[style] : undefined
  return code === undefined ? generalNumber(num) : formatCellNumber(num, code, ctx.date1904)
}

async function sheetCells(xml: string, ctx: CellContext, limits: TableLimits): Promise<Omit<WorkbookPreview, 'sheets' | 'sheet'>> {
  const kept: string[][] = []
  let totalRows = 0, totalColumns = 0, budget = limits.maxChars, truncated = false, nextRow = 1, scanned = 0
  for (const rowMatch of xml.matchAll(ROW)) {
    if (++scanned % ROWS_PER_SLICE === 0) await new Promise<void>(r => setImmediate(r))
    const declared = Number(attr(parseXmlAttributes(rowMatch[1] ?? ''), 'r'))
    const row = Number.isInteger(declared) && declared >= 1 ? declared : nextRow
    nextRow = row + 1
    let cursor = 0
    for (const cellMatch of (rowMatch[2] ?? '').matchAll(CELL)) {
      const attrs = parseXmlAttributes(cellMatch[1] ?? ''), ref = attr(attrs, 'r'), inner = cellMatch[2]
      const col = (ref === undefined ? undefined : columnOf(ref)) ?? cursor
      cursor = col + 1
      if (row > limits.maxRows || col >= limits.maxColumns || budget <= 0) {
        if (inner !== undefined && HAS_TEXT.test(inner) && (attr(attrs, 't') !== 's' || Boolean(ctx.shared[Number.parseInt(VALUE.exec(inner)?.[1] ?? '', 10)]))) {
          totalRows = Math.max(totalRows, row); totalColumns = Math.max(totalColumns, col + 1); truncated = true
        }
        continue
      }
      const text = cellText(attrs, inner, ctx)
      if (!text) continue
      totalRows = Math.max(totalRows, row); totalColumns = Math.max(totalColumns, col + 1)
      const capped = capCell(text, limits.maxCellChars)
      if (capped !== text) truncated = true
      budget -= capped.length
      ;(kept[row - 1] ?? (kept[row - 1] = []))[col] = capped
    }
  }
  const height = Math.min(totalRows, limits.maxRows), width = Math.min(totalColumns, limits.maxColumns)
  return {
    rows: Array.from({ length: height }, (_, r) => Array.from({ length: width }, (_, c) => kept[r]?.[c] ?? '')),
    totalRows, totalColumns, truncated: truncated || totalRows > height || totalColumns > width,
  }
}

export async function readWorkbook(zip: OfficeZipReader, sheetIndex = 0, limits: TableLimits = TABLE_LIMITS, partLimit = PREVIEW_PART_LIMIT): Promise<WorkbookPreview> {
  const workbookPart = [...relationships(zip, '', partLimit).values()].find(r => r.type.endsWith('/officeDocument'))?.part ?? 'xl/workbook.xml'
  const workbook = readText(zip, workbookPart, partLimit)
  if (workbook === undefined) throw new WorkbookFormatError('The workbook part is missing, so this is not an Excel workbook')
  const rels = relationships(zip, workbookPart, partLimit)
  const entries = [...workbook.matchAll(SHEET)].flatMap(m => {
    const a = parseXmlAttributes(m[1] ?? ''), name = attr(a, 'name')
    if (name === undefined) return []
    const state = attr(a, 'state'), id = attr(a, 'id')
    return [{ summary: { name: decodeXmlEntities(name), hidden: state === 'hidden' || state === 'veryHidden' }, rel: id === undefined ? undefined : rels.get(id) }]
  })
  if (!entries.length) throw new WorkbookFormatError('The workbook lists no sheets')
  const sheets = entries.map(e => e.summary), index = Math.max(0, Math.min(entries.length - 1, Math.trunc(sheetIndex))), rel = entries[index]!.rel
  const notice = !rel ? 'This sheet has no data part in the workbook.'
    : rel.type.endsWith('/chartsheet') ? 'This sheet is a chart. Open the workbook to see it.'
    : !rel.type.endsWith('/worksheet') ? 'This kind of sheet cannot be previewed. Open the workbook to see it.' : undefined
  if (notice) return { sheets, sheet: index, rows: [], totalRows: 0, totalColumns: 0, truncated: false, notice }
  const sheetXml = readText(zip, rel!.part, partLimit)
  if (sheetXml === undefined) throw new WorkbookFormatError(`The sheet part ${rel!.part} is missing`)
  const findPart = (suffix: string) => [...rels.values()].find(r => r.type.endsWith(suffix))?.part
  const sharedXml = readText(zip, findPart('/sharedStrings'), partLimit)
  const ctx: CellContext = {
    shared: sharedXml === undefined ? [] : [...sharedXml.matchAll(SHARED_ITEM)].map(m => runText(m[2] ?? '')),
    formats: styleFormats(readText(zip, findPart('/styles'), partLimit)),
    date1904: ['1', 'true'].includes(attr(parseXmlAttributes(WORKBOOK_PR.exec(workbook)?.[1] ?? ''), 'date1904') ?? ''),
  }
  return { sheets, sheet: index, ...(await sheetCells(sheetXml, ctx, limits)) }
}
