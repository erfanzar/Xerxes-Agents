// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, readFile, stat, writeFile } from 'node:fs/promises'
import { basename, dirname, extname } from 'node:path'

import { isAlreadyExistsError, isMissingFileError } from '../core/atomicFs.js'
import { ValidationError } from '../core/errors.js'
import type { ToolRegistry } from '../executors/toolRegistry.js'
import { UnsupportedOfficeZipError } from '../skills/powerpoint/errors.js'
import { joinOfficePartName } from '../skills/powerpoint/package.js'
import { escapeXmlAttribute, parseOoxmlRelationships, parseXmlAttributes } from '../skills/powerpoint/xml.js'
import { createOfficeZip, readOfficeZip } from '../skills/powerpoint/zip.js'
import type { JsonObject, JsonValue, ToolDefinition } from '../types/toolCalls.js'
import { isJsonObject } from '../types/toolCalls.js'
import { parseCsv, stringifyCsv } from './dataTools.js'
import { optionalBoolean, optionalInteger, optionalString, requiredString } from './inputs.js'
import { sArr, sBool, sInt, sObj, sStr, toolDef } from './schemaKit.js'

/** One workbook cell as it crosses the tool boundary. `null` is an empty cell. */
export type XlsxCell = string | number | boolean | null
export interface XlsxToolOptions { readonly resolvePath: (candidate: string) => Promise<string> }

const MAX_SHEETS = 100, MAX_ROWS = 1_048_576, MAX_COLUMNS = 16_384, MAX_CELLS = 2_000_000, MAX_STRING_CHARS = 32_767
const MAX_SHEET_NAME = 31, MAX_READ_BYTES = 50_000_000, DEFAULT_READ_ROWS = 1000, MAX_READ_ROWS = 100_000, MAX_HEADER_COLUMNS = 50, MAX_HEADER_CHARS = 80
const MAIN_NS = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main', REL_NS = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
const PACKAGE_REL_NS = 'http://schemas.openxmlformats.org/package/2006/relationships', XML_HEADER = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
const XML_ENCODER = new TextEncoder(), XML_DECODER = new TextDecoder()
const INVALID_XML_CHARS = /[\u0000-\u0008\u000B\u000C\u000E-\u001F\uFFFE\uFFFF]/u, INVALID_XML_CHARS_G = /[\u0000-\u0008\u000B\u000C\u000E-\u001F\uFFFE\uFFFF]/gu
const FORBIDDEN_SHEET_CHARS = /[\[\]:*?/\\]/u, FORBIDDEN_SHEET_CHARS_G = /[\[\]:*?/\\]/gu, PLAIN_NUMBER = /^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$/u
const XML_ENTITIES: Readonly<Record<string, string>> = { lt: '<', gt: '>', amp: '&', quot: '"', apos: "'" }

export const XLSX_WRITER_DEFINITION: ToolDefinition = toolDef(
  'XlsxWriter',
  'Write a real Excel workbook (.xlsx) with one or more sheets of rows. Use this instead of WriteFile for .xlsx, because WriteFile stores plain text that Excel cannot open. Numbers stay numbers, booleans stay booleans, strings stay strings, and null leaves the cell empty; no dates or formulas are inferred. Refuses an existing file unless overwrite=true.',
  {
    path: sStr('Workspace-relative output path ending in .xlsx.'),
    sheets: sArr(sObj({
      name: sStr('Sheet name, at most 31 characters, none of []:*?/\\.'),
      rows: sArr(sArr({ type: ['string', 'number', 'boolean', 'null'] }), 'Rows of cells; each cell is a string, number, boolean or null.'),
    }, ['name', 'rows']), 'Sheets in order.'),
    overwrite: sBool('Allow replacing an existing file.', { default: false }),
  },
  ['path', 'sheets'],
)

export const XLSX_READER_DEFINITION: ToolDefinition = toolDef(
  'XlsxReader',
  `Read rows from one sheet of an .xlsx workbook. Cells come back as strings, numbers, booleans or null; dates are returned as the serial numbers stored in the file. Lists every sheet name; reads the first sheet unless \`sheet\` is given. At most max_rows rows are returned (default ${DEFAULT_READ_ROWS}, up to ${MAX_READ_ROWS}); check \`truncated\` before treating the rows as the whole sheet. Date serials count days from 1899-12-30, so convert them yourself rather than reporting the raw number as a date.`,
  { path: sStr('Workspace-relative .xlsx path.'), sheet: sStr('Sheet name. Defaults to the first sheet.'), max_rows: sInt(`Maximum rows to return (1 to ${MAX_READ_ROWS}).`, { default: DEFAULT_READ_ROWS }) },
  ['path'],
)

export const XLSX_CONVERT_DEFINITION: ToolDefinition = toolDef(
  'XlsxConvert',
  'Convert an .xlsx sheet to CSV, or a CSV to an .xlsx workbook. Use it so a script can work on a workbook with only its standard library. Replies with the row count and header only, never the rows. CSV text that is a plain decimal number becomes a number; everything else, including IDs with leading zeros, stays text. Refuses an existing output unless overwrite=true.',
  { path: sStr('The .xlsx or .csv file.'), output_path: sStr('The .csv or .xlsx file to write.'), sheet: sStr('Sheet name. Default: the first.'), overwrite: sBool(undefined, { default: false }) },
  ['path', 'output_path'],
)

export const XLSX_TOOL_DEFINITIONS: readonly ToolDefinition[] = [XLSX_WRITER_DEFINITION, XLSX_READER_DEFINITION, XLSX_CONVERT_DEFINITION]
const READER_CAPS = Object.freeze({ concurrencySafe: true, defer: false, destructive: false, openWorld: false, readOnly: true } as const)
const WRITER_CAPS = Object.freeze({ concurrencySafe: false, defer: false, destructive: true, interruptBehavior: 'block', openWorld: false, readOnly: false } as const)

/** Register XlsxWriter, XlsxReader and XlsxConvert. */
export function registerXlsxTools(registry: ToolRegistry, options: XlsxToolOptions): void {
  registry.register(XLSX_WRITER_DEFINITION, inputs => writeWorkbook(inputs, options), 'default', WRITER_CAPS)
  registry.register(XLSX_READER_DEFINITION, inputs => readWorkbook(inputs, options), 'default', READER_CAPS)
  registry.register(XLSX_CONVERT_DEFINITION, inputs => convertWorkbook(inputs, options), 'default', WRITER_CAPS)
}

interface SheetInput { readonly name: string; readonly rows: readonly (readonly XlsxCell[])[] }
const escapeText = (v: string): string => v.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')

function columnLetters(index: number): string {
  let letters = ''
  for (let n = index + 1; n > 0; n = Math.floor((n - 1) / 26)) letters = String.fromCharCode(65 + ((n - 1) % 26)) + letters
  return letters
}

function parseSheets(inputs: JsonObject): SheetInput[] {
  const raw = inputs['sheets']
  if (!Array.isArray(raw) || raw.length === 0) throw new ValidationError('sheets', 'must be a non-empty array', raw)
  if (raw.length > MAX_SHEETS) throw new ValidationError('sheets', `must have at most ${MAX_SHEETS} sheets`)
  const names = new Set<string>()
  let cells = 0
  return raw.map((entry, si) => {
    const field = `sheets[${si}]`
    if (!isJsonObject(entry)) throw new ValidationError(field, 'must be an object with name and rows', entry)
    const name = entry['name']
    if (typeof name !== 'string') throw new ValidationError(`${field}.name`, 'must be a string', name)
    validateSheetName(name, `${field}.name`)
    const key = name.toLowerCase()
    if (names.has(key)) throw new ValidationError(`${field}.name`, 'duplicates another sheet name (names are case-insensitive)', name)
    names.add(key)
    const rawRows = entry['rows']
    if (!Array.isArray(rawRows)) throw new ValidationError(`${field}.rows`, 'must be an array of rows', rawRows)
    if (rawRows.length > MAX_ROWS) throw new ValidationError(`${field}.rows`, `must have at most ${MAX_ROWS} rows`)
    return {
      name,
      rows: rawRows.map((rawRow, ri) => {
        if (!Array.isArray(rawRow)) throw new ValidationError(`${field}.rows[${ri}]`, 'must be an array of cells', rawRow)
        if (rawRow.length > MAX_COLUMNS) throw new ValidationError(`${field}.rows[${ri}]`, `must have at most ${MAX_COLUMNS} cells`)
        if ((cells += rawRow.length) > MAX_CELLS) throw new ValidationError('sheets', `must have at most ${MAX_CELLS} cells in total`)
        return rawRow.map((cell, ci) => validateCell(cell, `${field}.rows[${ri}][${ci}]`))
      }),
    }
  })
}

function validateSheetName(name: string, field: string): void {
  if (name.length === 0 || name.length > MAX_SHEET_NAME) throw new ValidationError(field, `must be 1 to ${MAX_SHEET_NAME} characters`, name)
  if (FORBIDDEN_SHEET_CHARS.test(name)) throw new ValidationError(field, 'must not contain any of [ ] : * ? / \\', name)
  if (name.startsWith("'") || name.endsWith("'")) throw new ValidationError(field, 'must not start or end with an apostrophe', name)
  if (INVALID_XML_CHARS.test(name)) throw new ValidationError(field, 'must not contain control characters', name)
}

function validateCell(cell: JsonValue | undefined, field: string): XlsxCell {
  if (cell === null || typeof cell === 'boolean') return cell
  if (typeof cell === 'number') { if (!Number.isFinite(cell)) throw new ValidationError(field, 'must be a finite number', cell); return cell }
  if (typeof cell === 'string') {
    if (cell.length > MAX_STRING_CHARS) throw new ValidationError(field, `must be at most ${MAX_STRING_CHARS} characters`)
    if (INVALID_XML_CHARS.test(cell)) throw new ValidationError(field, 'contains a control character that XML cannot store', cell)
    return cell
  }
  throw new ValidationError(field, 'must be a string, number, boolean or null', cell)
}

/** Build the bytes of a minimal, valid workbook. Exported so tests and other tools can reuse it. */
export function buildWorkbook(sheets: readonly SheetInput[]): Uint8Array {
  const shared: string[] = [], sharedIndex = new Map<string, number>(), entries: { name: string; data: Uint8Array }[] = []
  let sharedRefs = 0
  const intern = (v: string): number => {
    sharedRefs += 1
    const hit = sharedIndex.get(v)
    if (hit !== undefined) return hit
    sharedIndex.set(v, shared.length); shared.push(v)
    return shared.length - 1
  }
  const add = (name: string, xml: string): void => { entries.push({ name, data: XML_ENCODER.encode(XML_HEADER + xml) }) }

  sheets.forEach((sheet, si) => {
    const rowXml: string[] = []
    let maxCol = 0
    sheet.rows.forEach((row, ri) => {
      const cellXml: string[] = []
      row.forEach((cell, ci) => {
        if (cell === null) return
        const ref = `${columnLetters(ci)}${ri + 1}`
        maxCol = Math.max(maxCol, ci + 1)
        cellXml.push(typeof cell === 'string' ? `<c r="${ref}" t="s"><v>${intern(cell)}</v></c>` : typeof cell === 'boolean' ? `<c r="${ref}" t="b"><v>${cell ? 1 : 0}</v></c>` : `<c r="${ref}"><v>${String(cell)}</v></c>`)
      })
      if (cellXml.length > 0) rowXml.push(`<row r="${ri + 1}">${cellXml.join('')}</row>`)
    })
    add(`xl/worksheets/sheet${si + 1}.xml`, `<worksheet xmlns="${MAIN_NS}">${maxCol > 0 ? `<dimension ref="A1:${columnLetters(maxCol - 1)}${sheet.rows.length}"/>` : ''}<sheetData>${rowXml.join('')}</sheetData></worksheet>`)
  })

  add('xl/sharedStrings.xml', `<sst xmlns="${MAIN_NS}" count="${sharedRefs}" uniqueCount="${shared.length}">${shared.map(v => `<si><t${v !== v.trim() || v.includes('\n') ? ' xml:space="preserve"' : ''}>${escapeText(v)}</t></si>`).join('')}</sst>`)
  add('xl/styles.xml', `<styleSheet xmlns="${MAIN_NS}"><fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts><fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills><borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>`)
  add('xl/workbook.xml', `<workbook xmlns="${MAIN_NS}" xmlns:r="${REL_NS}"><sheets>${sheets.map((s, i) => `<sheet name="${escapeXmlAttribute(s.name)}" sheetId="${i + 1}" r:id="rId${i + 1}"/>`).join('')}</sheets></workbook>`)
  add('xl/_rels/workbook.xml.rels', `<Relationships xmlns="${PACKAGE_REL_NS}">${sheets.map((_, i) => `<Relationship Id="rId${i + 1}" Type="${REL_NS}/worksheet" Target="worksheets/sheet${i + 1}.xml"/>`).join('')}<Relationship Id="rId${sheets.length + 1}" Type="${REL_NS}/sharedStrings" Target="sharedStrings.xml"/><Relationship Id="rId${sheets.length + 2}" Type="${REL_NS}/styles" Target="styles.xml"/></Relationships>`)
  add('_rels/.rels', `<Relationships xmlns="${PACKAGE_REL_NS}"><Relationship Id="rId1" Type="${REL_NS}/officeDocument" Target="xl/workbook.xml"/></Relationships>`)
  add('[Content_Types].xml', `<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>${sheets.map((_, i) => `<Override PartName="/xl/worksheets/sheet${i + 1}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>`).join('')}<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/></Types>`)
  return createOfficeZip(entries)
}

async function writeWorkbook(inputs: JsonObject, options: XlsxToolOptions): Promise<JsonObject> {
  const path = requiredString(inputs, 'path')
  if (!path.toLowerCase().endsWith('.xlsx')) throw new ValidationError('path', 'must end in .xlsx', path)
  const sheets = parseSheets(inputs), bytes = buildWorkbook(sheets)
  await writeOutput(path, 'path', bytes, optionalBoolean(inputs, 'overwrite', false), options)
  return { success: true, file_path: path, sheets: sheets.length, rows: sheets.reduce((n, s) => n + s.rows.length, 0), bytes: bytes.byteLength }
}

async function writeOutput(path: string, field: string, bytes: Uint8Array | string, overwrite: boolean, options: XlsxToolOptions): Promise<void> {
  const target = await options.resolvePath(path)
  await mkdir(dirname(target), { recursive: true })
  const checked = await options.resolvePath(path)
  if (overwrite) { await writeFile(checked, bytes); return }
  try { await writeFile(checked, bytes, { flag: 'wx' }) }
  catch (error) { if (isAlreadyExistsError(error)) throw new ValidationError(field, 'already exists; pass overwrite=true to replace it', path); throw error }
}

const decodeXml = (value: string): string => value.replace(/&(#x[0-9a-fA-F]+|#\d+|lt|gt|amp|quot|apos);/gu, (whole, entity: string) => {
  const mapped = XML_ENTITIES[entity]
  if (mapped !== undefined) return mapped
  const code = entity[1] === 'x' ? Number.parseInt(entity.slice(2), 16) : Number.parseInt(entity.slice(1), 10)
  return Number.isInteger(code) && code >= 0 && code <= 0x10ffff ? String.fromCodePoint(code) : whole
})

const textRuns = (xml: string): string =>
  [...xml.replace(/<rPh\b[\s\S]*?<\/rPh>/gu, '').matchAll(/<t\b[^>]*?(?:\/>|>([\s\S]*?)<\/t>)/gu)].map(m => decodeXml(m[1] ?? '')).join('')

function columnIndex(reference: string): number | undefined {
  const letters = /^([A-Z]+)\d+$/u.exec(reference)?.[1]
  if (!letters) return undefined
  let index = 0
  for (const ch of letters) index = index * 26 + (ch.charCodeAt(0) - 64)
  return index - 1
}

function listSheets(files: ReadonlyMap<string, Uint8Array>): { readonly name: string; readonly part: string }[] {
  const workbook = files.get('xl/workbook.xml')
  if (workbook === undefined) throw new ValidationError('path', 'is not a workbook: xl/workbook.xml is missing')
  const relsBytes = files.get('xl/_rels/workbook.xml.rels')
  const rels = new Map(parseOoxmlRelationships(relsBytes === undefined ? '' : XML_DECODER.decode(relsBytes)).map(r => [r.id, r.target]))
  const sheets: { readonly name: string; readonly part: string }[] = []
  for (const m of XML_DECODER.decode(workbook).matchAll(/<sheet\b([^>]*?)\/?>/gu)) {
    const a = parseXmlAttributes(m[1] ?? ''), name = a['name'], target = a['r:id'] === undefined ? undefined : rels.get(a['r:id'])
    if (name !== undefined && target !== undefined) sheets.push({ name: decodeXml(name), part: joinOfficePartName('xl', target) })
  }
  if (sheets.length === 0) throw new ValidationError('path', 'is not a workbook: no sheets were found')
  return sheets
}

function parseSheetRows(xml: string, shared: readonly string[], maxRows: number): { rows: XlsxCell[][]; truncated: boolean } {
  const rows: XlsxCell[][] = []
  let nextRow = 1
  for (const rm of xml.matchAll(/<row\b([^>]*?)(?:\/>|>([\s\S]*?)<\/row>)/gu)) {
    const ra = parseXmlAttributes(rm[1] ?? '')
    const rowNumber = ra['r'] === undefined ? nextRow : Number.parseInt(ra['r'], 10)
    if (!Number.isInteger(rowNumber) || rowNumber < 1) continue
    nextRow = rowNumber + 1
    if (rowNumber > maxRows) return { rows, truncated: true }
    const cells: XlsxCell[] = []
    let cursor = 0
    for (const cm of (rm[2] ?? '').matchAll(/<c\b([^>]*?)(?:\/>|>([\s\S]*?)<\/c>)/gu)) {
      const ca = parseXmlAttributes(cm[1] ?? ''), col = ca['r'] === undefined ? cursor : columnIndex(ca['r']) ?? cursor
      if (col >= MAX_COLUMNS) continue
      cursor = col + 1
      while (cells.length < col) cells.push(null)
      cells[col] = cellValue(ca['t'], cm[2], shared)
    }
    while (rows.length < rowNumber - 1) rows.push([])
    rows[rowNumber - 1] = cells
  }
  return { rows, truncated: false }
}

function cellValue(type: string | undefined, inner: string | undefined, shared: readonly string[]): XlsxCell {
  if (inner === undefined) return null
  if (type === 'inlineStr') return textRuns(inner)
  const raw = /<v\b[^>]*?>([\s\S]*?)<\/v>/u.exec(inner)?.[1]
  if (raw === undefined) return null
  const value = decodeXml(raw)
  if (type === 's') return shared[Number.parseInt(value, 10)] ?? null
  if (type === 'b') return value === '1' || value.toLowerCase() === 'true'
  if (type === 'str' || type === 'e') return value
  const num = Number(value)
  return value.trim() === '' || Number.isNaN(num) ? value : num
}

async function resolveReadableFile(path: string, options: XlsxToolOptions, requireFile: boolean): Promise<string> {
  const target = await options.resolvePath(path)
  let size: number
  try {
    const info = await stat(target)
    if (requireFile && !info.isFile()) throw new ValidationError('path', 'is not a file', path)
    size = info.size
  } catch (error) {
    if (isMissingFileError(error)) throw new ValidationError('path', 'does not exist', path)
    throw error
  }
  if (size > MAX_READ_BYTES) throw new ValidationError('path', `is larger than ${MAX_READ_BYTES} bytes`, path)
  return target
}

async function loadSheet(path: string, wanted: string | undefined, maxRows: number, options: XlsxToolOptions): Promise<{
  readonly sheet: string; readonly sheets: string[]; readonly rows: XlsxCell[][]; readonly truncated: boolean
}> {
  const target = await resolveReadableFile(path, options, true)
  let files: ReadonlyMap<string, Uint8Array>
  try { files = readOfficeZip(new Uint8Array(await readFile(target))) }
  catch (error) { if (error instanceof UnsupportedOfficeZipError) throw new ValidationError('path', `is not a readable .xlsx workbook: ${error.message}`, path); throw error }
  const sheets = listSheets(files)
  const chosen = wanted === undefined ? sheets[0] : sheets.find(s => s.name === wanted) ?? sheets.find(s => s.name.toLowerCase() === wanted.toLowerCase())
  if (chosen === undefined) throw new ValidationError('sheet', `not found; available sheets: ${sheets.map(s => s.name).join(', ')}`, wanted)
  const sheetBytes = files.get(chosen.part)
  if (sheetBytes === undefined) throw new ValidationError('path', `is damaged: ${chosen.part} is missing`, path)
  const sharedBytes = files.get('xl/sharedStrings.xml')
  const shared = sharedBytes === undefined ? [] : [...XML_DECODER.decode(sharedBytes).matchAll(/<si\b[^>]*?(?:\/>|>([\s\S]*?)<\/si>)/gu)].map(m => m[1] === undefined ? '' : textRuns(m[1]))
  const parsed = parseSheetRows(XML_DECODER.decode(sheetBytes), shared, maxRows)
  const width = parsed.rows.reduce((w, r) => Math.max(w, r.length), 0)
  const rows = parsed.rows.map(r => (r.length === 0 || r.length >= width ? r : [...r, ...Array.from<null>({ length: width - r.length }).fill(null)]))
  return { sheet: chosen.name, sheets: sheets.map(s => s.name), rows, truncated: parsed.truncated }
}

async function readWorkbook(inputs: JsonObject, options: XlsxToolOptions): Promise<JsonObject> {
  const maxRows = optionalInteger(inputs, 'max_rows', DEFAULT_READ_ROWS)
  if (maxRows < 1 || maxRows > MAX_READ_ROWS) throw new ValidationError('max_rows', `must be between 1 and ${MAX_READ_ROWS}`, maxRows)
  const loaded = await loadSheet(requiredString(inputs, 'path'), optionalString(inputs, 'sheet'), maxRows, options)
  return { sheet: loaded.sheet, sheets: loaded.sheets, row_count: loaded.rows.length, rows: loaded.rows, truncated: loaded.truncated }
}

const csvText = (c: XlsxCell): string => (c === null ? '' : typeof c === 'boolean' ? (c ? 'TRUE' : 'FALSE') : String(c))
const csvCellValue = (t: string): XlsxCell => (t === '' ? null : PLAIN_NUMBER.test(t) && t.replace(/[-.]/gu, '').replace(/^0+/u, '').length <= 15 ? Number(t) : t)
const sheetNameFor = (p: string): string => basename(p, extname(p)).replace(FORBIDDEN_SHEET_CHARS_G, '').replace(INVALID_XML_CHARS_G, '').replace(/^'+|'+$/gu, '').trim().slice(0, MAX_SHEET_NAME) || 'Sheet1'
const headerOf = (rows: readonly (readonly XlsxCell[])[]): string[] => (rows[0] ?? []).slice(0, MAX_HEADER_COLUMNS).map(c => csvText(c).slice(0, MAX_HEADER_CHARS))

async function convertWorkbook(inputs: JsonObject, options: XlsxToolOptions): Promise<JsonObject> {
  const path = requiredString(inputs, 'path'), output = requiredString(inputs, 'output_path')
  const sheet = optionalString(inputs, 'sheet'), overwrite = optionalBoolean(inputs, 'overwrite', false)
  const from = extname(path).toLowerCase(), to = extname(output).toLowerCase()
  if (from === '.xlsx' && to === '.csv') {
    const loaded = await loadSheet(path, sheet, MAX_ROWS, options)
    await writeOutput(output, 'output_path', stringifyCsv(loaded.rows.map(r => r.map(csvText)), ','), overwrite, options)
    return { success: true, path, output_path: output, sheet: loaded.sheet, sheets: loaded.sheets, rows: loaded.rows.length, columns: loaded.rows[0]?.length ?? 0, header: headerOf(loaded.rows) }
  }
  if (from === '.csv' && to === '.xlsx') {
    const target = await resolveReadableFile(path, options, false)
    const table = parseCsv((await readFile(target, 'utf8')).replace(/^\uFEFF/u, ''), ',')
    const name = sheet ?? sheetNameFor(path)
    validateSheetName(name, 'sheet')
    const rows = parseSheets({ sheets: [{ name, rows: table.map(r => r.map(csvCellValue)) }] })
    await writeOutput(output, 'output_path', buildWorkbook(rows), overwrite, options)
    return { success: true, path, output_path: output, sheet: name, rows: table.length, columns: table.reduce((w, r) => Math.max(w, r.length), 0), header: headerOf(rows[0]?.rows ?? []) }
  }
  throw new ValidationError('output_path', 'must convert .xlsx to .csv or .csv to .xlsx', `${path} -> ${output}`)
}
