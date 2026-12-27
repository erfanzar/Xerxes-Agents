// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { realpathSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { basename, dirname, extname, isAbsolute, resolve } from 'node:path'
import { isMissingFileError } from '../core/atomicFs.js'
import { ValidationError } from '../core/errors.js'
import { errorMessage, finiteNumber, isRecord } from '../core/parse.js'
import { openOfficeZip, readOfficeZip } from '../skills/powerpoint/zip.js'

export const RESULT_CHECKS_ENV = 'XERXES_RESULT_CHECKS'
export type ChecksMode = 'off' | 'warn' | 'enforce'
export type CheckCode = 'xlsx_invalid' | 'xlsx_is_text' | 'office_invalid' | 'office_is_text' | 'pdf_invalid' | 'pdf_is_text' | 'csv_ragged' | 'csv_bad_date' | 'conflict_markers' | 'syntax_error' | 'input_modified' | 'unverified_claim'
export const CODE_CHECK_CODES: ReadonlySet<CheckCode> = new Set<CheckCode>(['conflict_markers', 'syntax_error'])
export interface CheckFinding { readonly code: CheckCode; readonly severity: 'error' | 'warn'; readonly path?: string; readonly message: string }
export interface ToolRunSummary { readonly name: string; readonly command?: string; readonly ok: boolean }
export interface ResultCheckInput {
  readonly workspaceRoot: string; readonly changedFiles: readonly string[]; readonly inputSnapshot?: ReadonlyMap<string, string>
  readonly baselineFindings?: ReadonlySet<string>; readonly finalText?: string; readonly toolRuns?: readonly ToolRunSummary[]
}

export function parseChecksConfig(runtime: Record<string, unknown>, env: Record<string, string | undefined>): ChecksMode {
  const fromEnv = env[RESULT_CHECKS_ENV]?.trim()
  if (fromEnv) return normalizeMode(fromEnv, RESULT_CHECKS_ENV)
  const fromFile = runtime['checks']
  return fromFile === undefined || fromFile === null ? 'warn' : normalizeMode(fromFile, 'checks')
}

function normalizeMode(value: unknown, field: string): ChecksMode {
  const normalized = typeof value === 'string' ? value.trim().toLowerCase() : ''
  if (normalized === 'off' || normalized === 'warn' || normalized === 'enforce') return normalized
  throw new ValidationError(field, "must be 'off', 'warn' or 'enforce'", value)
}

export async function snapshotInputs(paths: readonly string[]): Promise<Map<string, string>> {
  const snapshot = new Map<string, string>()
  for (const path of paths) { const bytes = await readBytes(path); if (bytes !== undefined) snapshot.set(path, sha256(bytes)) }
  return snapshot
}

export function findingFingerprint(workspaceRoot: string, finding: CheckFinding): string {
  const canonical = finding.path === undefined ? '' : canonicalPath(absolutePath(workspaceRoot, finding.path))
  return `${canonical}\u001f${finding.code}\u001f${finding.message.replace(/\bline \d+\b/gu, 'line #')}`
}

function canonicalPath(target: string): string {
  const abs = resolve(target)
  try { return realpathSync(abs) } catch {
    const parent = dirname(abs)
    return parent === abs ? abs : resolve(canonicalPath(parent), basename(abs))
  }
}

export async function captureCodeCheckBaseline(workspaceRoot: string, candidatePaths: readonly string[]): Promise<Set<string>> {
  const fingerprints = new Set<string>(), seen = new Set<string>()
  for (const candidate of candidatePaths) {
    if (!candidate) continue
    const absolute = absolutePath(workspaceRoot, candidate)
    if (seen.has(absolute)) continue
    seen.add(absolute)
    for (const f of await checkCodeFile(absolute, candidate)) fingerprints.add(findingFingerprint(workspaceRoot, f))
  }
  return fingerprints
}

export function extractPatchTargetPaths(patchText: string): string[] {
  const paths: string[] = [], seen = new Set<string>()
  const add = (raw: string): void => {
    const c = cleanPatchPath(raw)
    if (c && c !== '/dev/null' && !seen.has(c)) { seen.add(c); paths.push(c) }
  }
  const strip = (raw: string, prefix: 'a/' | 'b/'): string => { const c = cleanPatchPath(raw); return c.startsWith(prefix) ? c.slice(prefix.length) : c }
  for (const line of patchText.split(/\r?\n/u)) {
    const v4a = /^\*\*\*\s+(?:Update File|Add File|Delete File|Move to):\s+(.+?)\s*$/u.exec(line)
    if (v4a?.[1] !== undefined) { add(v4a[1]); continue }
    const git = /^diff --git\s+(.+?)\s+(.+?)\s*$/u.exec(line)
    if (git) { add(strip(git[1] ?? '', 'a/')); add(strip(git[2] ?? '', 'b/')); continue }
    const ren = /^rename (?:from|to)\s+(.+?)\s*$/u.exec(line)
    if (ren?.[1] !== undefined) { add(ren[1]); continue }
    if (line.startsWith('--- ') && !line.startsWith('--- /dev/null')) add(strip(line.slice(4).split('\t')[0] ?? '', 'a/'))
    else if (line.startsWith('+++ ') && !line.startsWith('+++ /dev/null')) add(strip(line.slice(4).split('\t')[0] ?? '', 'b/'))
  }
  return paths
}

function cleanPatchPath(raw: string): string {
  const t = raw.trim()
  return t.length >= 2 && ((t[0] === '"' && t.at(-1) === '"') || (t[0] === "'" && t.at(-1) === "'")) ? t.slice(1, -1).trim() : t
}

export async function runResultChecks(input: ResultCheckInput): Promise<CheckFinding[]> {
  const findings: CheckFinding[] = [], seen = new Set<string>()
  for (const file of input.changedFiles) {
    if (!file) continue
    const absolute = absolutePath(input.workspaceRoot, file)
    if (seen.has(absolute)) continue
    seen.add(absolute)
    const ext = extname(file).toLowerCase()
    if (ext === '.xlsx') { findings.push(...await checkXlsx(absolute, file)); continue }
    if (ext === '.docx' || ext === '.pptx') { findings.push(...await checkOffice(absolute, file, ext)); continue }
    if (ext === '.pdf') { findings.push(...await checkPdf(absolute, file)); continue }
    if (ext === '.csv') findings.push(...await checkCsv(absolute, file))
    for (const f of await checkCodeFile(absolute, file)) {
      if (!input.baselineFindings?.has(findingFingerprint(input.workspaceRoot, f))) findings.push(f)
    }
  }
  for (const [path, before] of input.inputSnapshot ?? []) {
    const bytes = await readBytes(absolutePath(input.workspaceRoot, path))
    if (bytes === undefined) findings.push({ code: 'input_modified', severity: 'error', path, message: 'An input file was deleted.' })
    else if (sha256(bytes) !== before) findings.push({ code: 'input_modified', severity: 'error', path, message: 'An input file was changed; inputs should stay read-only.' })
  }
  if (input.finalText !== undefined) {
    const claim = unverifiedClaim(input.finalText, input.toolRuns ?? [])
    if (claim !== undefined) findings.push(claim)
  }
  return findings
}

export function renderFindings(findings: readonly CheckFinding[]): string {
  if (!findings.length) return 'Result checks: no problems found.'
  const lines = findings.map(f => `- [${f.severity}] ${f.code}${f.path === undefined ? '' : ` ${f.path}`}: ${f.message}`)
  return `Result checks found ${findings.length} problem${findings.length === 1 ? '' : 's'}:\n${lines.join('\n')}`
}

const absolutePath = (root: string, path: string): string => (isAbsolute(path) ? resolve(path) : resolve(root, path))
const sha256 = (bytes: Uint8Array): string => new Bun.CryptoHasher('sha256').update(bytes).digest('hex')
const clipText = (s: string, limit: number): string => (s.length > limit ? `${s.slice(0, limit - 1)}…` : s)
const MAX_LISTED = 5
const listMore = (shown: number, total: number): string => (total > shown ? ` (and ${total - shown} more)` : '')

async function readBytes(path: string): Promise<Uint8Array | undefined> {
  try { return new Uint8Array(await readFile(path)) } catch (error) {
    if (isMissingFileError(error) || (error as NodeJS.ErrnoException | undefined)?.code === 'EISDIR') return undefined
    throw error
  }
}

function looksLikeText(bytes: Uint8Array): boolean {
  const sample = bytes.subarray(0, 8192)
  if (sample.includes(0)) return false
  try { new TextDecoder('utf-8', { fatal: true }).decode(sample); return true } catch { return false }
}

async function checkXlsx(absolute: string, display: string): Promise<CheckFinding[]> {
  const bytes = await readBytes(absolute)
  if (bytes === undefined) return []
  const fail = (code: 'xlsx_invalid' | 'xlsx_is_text', message: string): CheckFinding[] => [{ code, severity: 'error', path: display, message }]
  if (!bytes.byteLength) return fail('xlsx_invalid', 'The file is empty.')
  if (!(bytes.byteLength >= 4 && bytes[0] === 0x50 && bytes[1] === 0x4b && bytes[2] === 0x03 && bytes[3] === 0x04)) {
    return looksLikeText(bytes)
      ? fail('xlsx_is_text', 'The file holds plain text (such as CSV), not a workbook. Write it with XlsxWriter.')
      : fail('xlsx_invalid', 'The file is not a ZIP archive, so it is not a workbook.')
  }
  let names: string[]
  try { names = [...readOfficeZip(bytes).keys()] } catch (e) { return fail('xlsx_invalid', `The ZIP archive could not be read: ${errorMessage(e)}`) }
  const missing = [
    ...(!names.includes('[Content_Types].xml') ? ['[Content_Types].xml'] : []),
    ...(!names.includes('xl/workbook.xml') ? ['xl/workbook.xml'] : []),
    ...(!names.some(n => /^xl\/worksheets\/sheet[^/]*\.xml$/iu.test(n)) ? ['xl/worksheets/sheet*.xml'] : []),
  ]
  return missing.length ? fail('xlsx_invalid', `The workbook is missing: ${missing.join(', ')}.`) : []
}

async function checkOffice(absolute: string, display: string, ext: '.docx' | '.pptx'): Promise<CheckFinding[]> {
  const bytes = await readBytes(absolute), tool = ext === '.docx' ? 'DocxWriter' : 'SlidesWriter', main = ext === '.docx' ? 'word/document.xml' : 'ppt/presentation.xml'
  if (bytes === undefined) return []
  const fail = (code: 'office_invalid' | 'office_is_text', message: string): CheckFinding[] => [{ code, severity: 'error', path: display, message }]
  if (!bytes.byteLength) return fail('office_invalid', 'The file is empty.')
  if (looksLikeText(bytes)) return fail('office_is_text', `The file holds plain text, which ${ext === '.docx' ? 'Word' : 'PowerPoint'} cannot open. Make it with ${tool}.`)
  try { return openOfficeZip(bytes).names.includes(main) ? [] : fail('office_invalid', `The file is missing ${main}. Make it with ${tool}.`) }
  catch (e) { return fail('office_invalid', `The file could not be opened: ${errorMessage(e)}`) }
}

async function checkPdf(absolute: string, display: string): Promise<CheckFinding[]> {
  const bytes = await readBytes(absolute)
  if (bytes === undefined) return []
  const fail = (code: 'pdf_invalid' | 'pdf_is_text', message: string): CheckFinding[] => [{ code, severity: 'error', path: display, message }]
  if (!bytes.byteLength) return fail('pdf_invalid', 'The file is empty.')
  // Readers accept the header anywhere in the first 1024 bytes.
  if (new TextDecoder('latin1').decode(bytes.subarray(0, 1024)).includes('%PDF-')) return []
  return looksLikeText(bytes)
    ? fail('pdf_is_text', 'The file holds plain text, not a PDF. Make it with PdfWriter from Markdown or HTML.')
    : fail('pdf_invalid', 'The file has no PDF header, so it is not a PDF.')
}

interface CsvRecord { readonly line: number; readonly cells: string[] }

function parseCsvRecords(input: string): { readonly records: CsvRecord[]; readonly error?: string } {
  const text = input.charCodeAt(0) === 0xfeff ? input.slice(1) : input, records: CsvRecord[] = []
  let cells: string[] = [], field = '', quoted = false, fieldWasQuoted = false, line = 1, recordLine = 1, quoteLine = 1
  const endRecord = (): void => {
    cells.push(field)
    if (!(cells.length === 1 && cells[0] === '' && !fieldWasQuoted)) records.push({ line: recordLine, cells })
    cells = []; field = ''; fieldWasQuoted = false
  }
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i] ?? ''
    if (quoted) {
      if (ch === '"') { if (text[i + 1] === '"') { field += '"'; i += 1 } else quoted = false }
      else { if (ch === '\n') line += 1; field += ch }
    } else if (ch === '"' && field === '') { quoted = true; fieldWasQuoted = true; quoteLine = line }
    else if (ch === ',') { cells.push(field); field = ''; fieldWasQuoted = false }
    else if (ch === '\n' || ch === '\r') { if (ch === '\r' && text[i + 1] === '\n') i += 1; endRecord(); line += 1; recordLine = line }
    else field += ch
  }
  if (quoted) return { records, error: `A quoted field that starts on line ${quoteLine} is never closed.` }
  if (field !== '' || cells.length > 0 || fieldWasQuoted) endRecord()
  return { records }
}

async function checkCsv(absolute: string, display: string): Promise<CheckFinding[]> {
  const bytes = await readBytes(absolute)
  if (bytes === undefined) return []
  const parsed = parseCsvRecords(new TextDecoder().decode(bytes))
  const findings: CheckFinding[] = parsed.error === undefined ? [] : [{ code: 'csv_ragged', severity: 'error', path: display, message: parsed.error }]
  const [header, ...rows] = parsed.records
  if (header === undefined) return findings
  const expected = header.cells.length, ragged = rows.filter(r => r.cells.length !== expected)
  if (ragged.length) {
    const shown = ragged.slice(0, MAX_LISTED).map(r => `line ${r.line} has ${r.cells.length}`).join(', ')
    findings.push({
      code: 'csv_ragged', severity: 'error', path: display,
      message: `${ragged.length} row${ragged.length === 1 ? '' : 's'} do not have the header's ${expected} columns: ${shown}${listMore(MAX_LISTED, ragged.length)}.`,
    })
  }
  for (let col = 0; col < expected; col += 1) {
    const finding = checkDateColumn(header.cells[col] ?? '', col, rows, display)
    if (finding !== undefined) findings.push(finding)
  }
  return findings
}

const ISO_DATE = /^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$/u
const ISO_SHAPE = /^\d{4}-\d{1,2}-\d{1,2}(?:[T ]|$)/u
const validDay = (y: number, m: number, d: number): boolean => m >= 1 && m <= 12 && d >= 1 && d <= new Date(Date.UTC(y, m, 0)).getUTCDate()

function validIso(value: string): boolean {
  const m = ISO_DATE.exec(value)
  if (!m || !validDay(Number(m[1]), Number(m[2]), Number(m[3]))) return false
  return (m[4] === undefined || (Number(m[4]) <= 23 && Number(m[5]) <= 59)) && (m[6] === undefined || Number(m[6]) <= 60)
}

function validDayMonthYear(value: string): boolean {
  const m = /^(\d{1,4})[-/.](\d{1,2})[-/.](\d{1,4})$/u.exec(value)
  if (!m) return false
  const first = m[1] ?? '', last = m[3] ?? '', mid = Number(m[2])
  const year = last.length === 4 ? Number(last) : first.length === 4 ? Number(first) : undefined
  const other = last.length === 4 ? Number(first) : Number(last)
  return year !== undefined && (validDay(year, mid, other) || validDay(year, other, mid))
}

function checkDateColumn(name: string, column: number, rows: readonly CsvRecord[], display: string): CheckFinding | undefined {
  const values = rows.map(r => ({ line: r.line, value: (r.cells[column] ?? '').trim() })).filter(e => e.value !== '')
  if (!values.length) return undefined
  const mostlyIso = values.filter(e => ISO_SHAPE.test(e.value)).length / values.length >= 0.6
  if (!name.toLowerCase().includes('date') && !mostlyIso) return undefined
  const bad = values.filter(e => (mostlyIso ? !validIso(e.value) : !validDayMonthYear(e.value) && Number.isNaN(Date.parse(e.value))))
  if (!bad.length) return undefined
  const shown = bad.slice(0, MAX_LISTED).map(e => `line ${e.line} "${clipText(e.value, 30)}"`).join(', ')
  return {
    code: 'csv_bad_date', severity: 'warn', path: display,
    message: `Column "${name}" (number ${column + 1}) has ${bad.length} value${bad.length === 1 ? '' : 's'} that are not valid dates: ${shown}${listMore(MAX_LISTED, bad.length)}.`,
  }
}

type JsLikeLoader = 'ts' | 'tsx' | 'js' | 'jsx'
const JS_LIKE_EXTENSIONS: Readonly<Record<string, JsLikeLoader>> = { '.ts': 'ts', '.mts': 'ts', '.cts': 'ts', '.tsx': 'tsx', '.js': 'js', '.mjs': 'js', '.cjs': 'js', '.jsx': 'jsx' }
const TRANSPILERS = new Map<string, Bun.Transpiler>()
function getTranspiler(loader: JsLikeLoader, decorators: boolean): Bun.Transpiler {
  const key = `${decorators ? 1 : 0}:${loader}`
  let t = TRANSPILERS.get(key)
  if (!t) {
    t = new Bun.Transpiler(decorators ? { loader, target: 'bun', tsconfig: '{"compilerOptions":{"experimentalDecorators":true}}' } : { loader, target: 'bun' })
    TRANSPILERS.set(key, t)
  }
  return t
}

async function checkCodeFile(absolute: string, display: string): Promise<CheckFinding[]> {
  const bytes = await readBytes(absolute)
  if (bytes === undefined || (bytes.byteLength > 0 && !looksLikeText(bytes))) return []
  const text = new TextDecoder('utf-8').decode(bytes), ext = extname(display).toLowerCase()
  const conflicts = checkConflictMarkers(text, display, ext)
  if (conflicts.length) return conflicts
  if (ext === '.json') return checkJsonSyntax(text, display)
  const loader = JS_LIKE_EXTENSIONS[ext]
  return loader === undefined ? [] : checkTranspilerSyntax(text, display, loader)
}

const CONFLICT_RES: readonly (readonly [RegExp, 'start' | 'sep' | 'base' | 'end'])[] = [
  [/^<{7}(?: .*)?$/u, 'start'], [/^={7}$/u, 'sep'], [/^\|{7}(?: .*)?$/u, 'base'], [/^>{7}(?: .*)?$/u, 'end'],
]

function checkConflictMarkers(text: string, display: string, extension: string): CheckFinding[] {
  if (!text) return []
  const isMarkdown = extension === '.md' || extension === '.mdx' || extension === '.markdown'
  const hits: Array<{ readonly line: number; readonly kind: 'start' | 'sep' | 'base' | 'end'; readonly preview: string }> = []
  let closeFence: RegExp | undefined
  const rawLines = text.split('\n')
  for (let i = 0; i < rawLines.length; i += 1) {
    const raw = rawLines[i] ?? '', line = raw.endsWith('\r') ? raw.slice(0, -1) : raw
    if (isMarkdown) {
      if (closeFence === undefined) {
        const open = /^ {0,3}(`{3,}|~{3,})/u.exec(line)
        if (open?.[1] !== undefined) { closeFence = new RegExp(`^ {0,3}${open[1][0]}{${open[1].length},}[ \\t]*$`, 'u'); continue }
      } else { if (closeFence.test(line)) closeFence = undefined; continue }
    }
    for (const [re, kind] of CONFLICT_RES) {
      if (re.test(line)) { hits.push({ line: i + 1, kind, preview: kind === 'sep' ? '=======' : clipText(line.trimEnd(), 36) }); break }
    }
  }
  // Git always writes `<<<<<<<` and `>>>>>>>` around a conflict. A lone
  // `=======` or `|||||||` is a heading underline, a docstring rule or a
  // separator in a report (.rst, .txt, .py, .html, .csv), not a merge.
  if (!hits.some(h => h.kind === 'start' || h.kind === 'end')) return []
  const shown = hits.slice(0, MAX_LISTED).map(h => `line ${h.line} (${h.preview})`).join(', ')
  return [{ code: 'conflict_markers', severity: 'error', path: display, message: `Unresolved Git merge conflict marker${hits.length === 1 ? '' : 's'} at ${shown}${listMore(MAX_LISTED, hits.length)}.` }]
}

function extractTranspilerFailure(error: unknown): { readonly reason: string; readonly position?: { readonly line: number; readonly column: number; readonly lineText?: string } } {
  const c = isRecord(error) && Array.isArray(error.errors) && error.errors.length > 0 ? error.errors[0] : error
  const raw = c instanceof Error ? c.message : isRecord(c) && typeof c.message === 'string' ? c.message : String(c)
  const reason = raw.replace(/\s+/gu, ' ').trim() || 'Invalid syntax'
  if (isRecord(c) && isRecord(c.position)) {
    const line = finiteNumber(c.position.line), column = finiteNumber(c.position.column)
    const lineText = typeof c.position.lineText === 'string' ? c.position.lineText.trim() : undefined
    if (line !== undefined && column !== undefined) {
      return { reason, position: { line: Math.max(1, Math.trunc(line)), column: Math.max(1, Math.trunc(column)), ...(lineText ? { lineText: clipText(lineText, 60) } : {}) } }
    }
  }
  return { reason }
}

function checkTranspilerSyntax(text: string, display: string, loader: JsLikeLoader): CheckFinding[] {
  if (!text.trim()) return []
  const run = (decorators: boolean): void => { const t = getTranspiler(loader, decorators); t.scan(text); t.transformSync(text) }
  try { run(false); return [] } catch (primaryError) {
    if ((loader === 'ts' || loader === 'tsx') && text.includes('@')) { try { run(true); return [] } catch { /* report primary */ } }
    const { reason, position } = extractTranspilerFailure(primaryError)
    const loc = position === undefined ? '' : ` at line ${position.line}, column ${position.column}`
    return [{ code: 'syntax_error', severity: 'error', path: display, message: `Syntax error${loc}: ${reason}${position?.lineText ? ` ("${position.lineText}")` : ''}` }]
  }
}

function checkJsonSyntax(text: string, display: string): CheckFinding[] {
  const norm = display.replaceAll('\\', '/'), name = basename(norm).toLowerCase()
  const isJsonc = /^(?:ts|js)config(?:\.[^/]+)?\.json$/u.test(name) || name === 'devcontainer.json' || /(?:^|\/)\.vscode\/[^/]+\.json$/iu.test(norm)
  try { if (isJsonc) Bun.JSONC.parse(text); else JSON.parse(text); return [] } catch (error) {
    const rawReason = errorMessage(error), reason = rawReason.replace(/\s+/gu, ' ').trim() || 'Invalid JSON'
    const { line, column } = locateJsonErrorLineColumn(text, rawReason)
    const offending = (text.split('\n')[line - 1] ?? '').replace(/\r$/u, '').trim()
    return [{ code: 'syntax_error', severity: 'error', path: display, message: `Syntax error at line ${line}, column ${column}: ${reason}${offending ? ` ("${clipText(offending, 60)}")` : ''}` }]
  }
}

function locateJsonErrorLineColumn(text: string, message: string): { readonly line: number; readonly column: number } {
  const lc = /\bline\s+(\d+)\s+column\s+(\d+)\b/iu.exec(message)
  if (lc) return { line: Math.max(1, Number.parseInt(lc[1] ?? '1', 10)), column: Math.max(1, Number.parseInt(lc[2] ?? '1', 10)) }
  const pos = /\bposition\s+(\d+)\b/iu.exec(message)
  if (pos) { const off = Number.parseInt(pos[1] ?? '0', 10); if (Number.isFinite(off)) return offsetToLineColumn(text, off) }
  try { return offsetToLineColumn(text, findStrictJsonErrorOffset(text)) } catch { return { line: 1, column: 1 } }
}

function offsetToLineColumn(text: string, offset: number): { readonly line: number; readonly column: number } {
  const clamped = Math.max(0, Math.min(offset, text.length))
  let line = 1, lastNewline = -1
  for (let i = 0; i < clamped; i += 1) if (text.charCodeAt(i) === 10) { line += 1; lastNewline = i }
  return { line, column: clamped - lastNewline }
}

function findStrictJsonErrorOffset(text: string): number {
  const len = text.length
  if (len === 0 || text.charCodeAt(0) === 0xfeff) return 0
  let i = 0
  const isDigit = (c: number): boolean => c >= 48 && c <= 57
  const skipWs = (): void => { while (i < len && (text.charCodeAt(i) === 32 || text.charCodeAt(i) === 9 || text.charCodeAt(i) === 10 || text.charCodeAt(i) === 13)) i += 1 }
  const scanStr = (): boolean => {
    if (text.charCodeAt(i) !== 34) return false
    for (i += 1; i < len; i += 1) {
      const c = text.charCodeAt(i)
      if (c === 34) { i += 1; return true }
      if (c < 0x20) return false
      if (c === 92) {
        if (++i >= len) return false
        const esc = text.charCodeAt(i)
        if (esc === 117) {
          for (let h = 1; h <= 4; h += 1) {
            const x = text.charCodeAt(i + h)
            if (!((x >= 48 && x <= 57) || (x >= 65 && x <= 70) || (x >= 97 && x <= 102))) { i += h; return false }
          }
          i += 4; continue
        }
        if (!'"\\/bfnrt'.includes(String.fromCharCode(esc))) return false
      }
    }
    return false
  }
  const scanNum = (): boolean => {
    if (text.charCodeAt(i) === 45 && ++i >= len) return false
    const first = text.charCodeAt(i)
    if (first === 48) { i += 1; if (isDigit(text.charCodeAt(i))) return false }
    else if (first >= 49 && first <= 57) while (i < len && isDigit(text.charCodeAt(i))) i += 1
    else return false
    if (text.charCodeAt(i) === 46) { if (++i >= len || !isDigit(text.charCodeAt(i))) return false; while (i < len && isDigit(text.charCodeAt(i))) i += 1 }
    if (text.charCodeAt(i) === 101 || text.charCodeAt(i) === 69) {
      i += 1
      if (text.charCodeAt(i) === 43 || text.charCodeAt(i) === 45) i += 1
      if (i >= len || !isDigit(text.charCodeAt(i))) return false
      while (i < len && isDigit(text.charCodeAt(i))) i += 1
    }
    return true
  }
  const stack: Array<'v' | 'o0' | 'ok' | 'ov' | 'a0' | 'av'> = ['v']
  while (stack.length) {
    const frame = stack.pop()!; skipWs(); const ch = text.charCodeAt(i)
    if (frame === 'v') {
      if (i >= len) return i
      if (ch === 34) { if (!scanStr()) return i }
      else if (ch === 123) { i += 1; stack.push('o0') }
      else if (ch === 91) { i += 1; stack.push('a0') }
      else if (ch === 116 && text.startsWith('true', i)) i += 4
      else if (ch === 102 && text.startsWith('false', i)) i += 5
      else if (ch === 110 && text.startsWith('null', i)) i += 4
      else if (!scanNum()) return i
    } else if (frame === 'o0') { if (ch === 125) i += 1; else if (!scanStr()) return i; else stack.push('ok') }
    else if (frame === 'ok') { if (ch !== 58) return i; i += 1; stack.push('ov', 'v') }
    else if (frame === 'ov') { if (ch === 44) { i += 1; skipWs(); if (!scanStr()) return i; stack.push('ok') } else if (ch === 125) i += 1; else return i }
    else if (frame === 'a0') { if (ch === 93) i += 1; else stack.push('av', 'v') }
    else { if (ch === 44) { i += 1; stack.push('av', 'v') } else if (ch === 93) i += 1; else return i }
  }
  skipWs()
  return i
}

const CLAIM_PATTERNS: readonly RegExp[] = [
  /\bvalidat(?:ed|ion (?:passed|succeeded|completed?|is ok|ok))\b/giu,
  /\bverified\b/giu,
  /\bverification (?:passed|succeeded|completed?)\b/giu,
  /\b(?:all )?tests? (?:all )?(?:pass(?:ed|es)?|succeed(?:ed)?)\b/giu,
  /\b(?:all )?checks? (?:all )?(?:pass(?:ed)?|succeeded)\b/giu,
  /\b(?:i|we) (?:have )?(?:ran|run) (?:the |all )?(?:tests?|validation|validator|checks?)\b/giu,
]
const NEGATION = /\b(?:not|never|no|without|unable to|cannot|can't|couldn't|didn't|did not|n't)\b[^.\n]{0,25}$/iu
const CHECK_COMMAND = /\b(?:bun\s+(?:run\s+)?test|vitest|jest|pytest|mocha|go\s+test|cargo\s+test|(?:npm|pnpm|yarn)\s+(?:run\s+)?test|tsc|eslint|ruff|mypy|lint|validate|validator|verify|check)\b/iu
const OTHER_ECOSYSTEM_CHECK = /\b(?:(?:make|mvn|gradlew?|dotnet|deno|swift|mix|playwright)\s+test|rspec|phpunit|ctest|unittest|tox|nox|go\s+vet|cargo\s+clippy)\b/iu
const WRITE_TOOLS = new Set([
  'WriteFile', 'FileEditTool', 'ApplyPatchTool', 'XlsxWriter', 'XlsxConvert', 'PdfWriter', 'PdfEditor', 'DocxWriter', 'SlidesWriter', 'OfficeEditor', 'AppendFile', 'MultiEdit', 'Write', 'Edit',
  'NotebookEdit', 'NotebookEditTool', 'append_file', 'apply_patch', 'apply_patch_tool', 'edit_file', 'file_edit_tool',
  'notebook_edit_tool', 'replace_in_file', 'write_file', 'generate_image', 'copy_file', 'move_file', 'delete_file', 'find_and_replace',
])
const READ_BACK_TOOLS = new Set(['XlsxReader', 'CSVProcessor', 'csv_processor', 'ReadFile', 'read_file', 'FileOutlineTool', 'file_outline_tool'])

const isWrite = (run: ToolRunSummary): boolean =>
  WRITE_TOOLS.has(run.name)
  || ((run.name === 'CSVProcessor' || run.name === 'csv_processor') && /\b(?:write|convert)\b/iu.test(run.command ?? ''))
  || ((run.name === 'JSONProcessor' || run.name === 'json_processor') && /\bsave\b/iu.test(run.command ?? ''))

function isVerification(run: ToolRunSummary): boolean {
  if (READ_BACK_TOOLS.has(run.name)) return !isWrite(run)
  if (run.name === 'JSONProcessor' || run.name === 'json_processor') return /^load$/iu.test(run.command?.trim() ?? '')
  return run.command !== undefined && (CHECK_COMMAND.test(run.command) || OTHER_ECOSYSTEM_CHECK.test(run.command))
}

function unverifiedClaim(finalText: string, runs: readonly ToolRunSummary[]): CheckFinding | undefined {
  let claim: string | undefined
  for (const p of CLAIM_PATTERNS) {
    for (const m of finalText.matchAll(p)) if (!NEGATION.test(finalText.slice(Math.max(0, m.index - 40), m.index))) { claim = m[0]; break }
    if (claim !== undefined) break
  }
  if (claim === undefined) return undefined
  let lastWrite = -1
  runs.forEach((run, i) => { if (run.ok && isWrite(run)) lastWrite = i })
  if (runs.some((run, i) => i > lastWrite && run.ok && isVerification(run))) return undefined
  return { code: 'unverified_claim', severity: 'warn', message: `The reply says "${claim}", but no successful check (a test run, a validator, or reading the file back) ran after the last write.` }
}
