// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, stat, writeFile } from 'node:fs/promises'
import { dirname } from 'node:path'

import { isAlreadyExistsError, isMissingFileError } from '../core/atomicFs.js'
import { ValidationError } from '../core/errors.js'
import { errorMessage } from '../core/parse.js'
import { ToolRegistry } from '../executors/toolRegistry.js'
import { isJsonObject, type JsonObject, type JsonValue, type ToolDefinition } from '../types/toolCalls.js'
import { optionalBoolean, optionalInteger, optionalString, requiredString } from './inputs.js'
import { WorkspacePathResolver } from './pathSafety.js'
import { sArr, sBool, sEnum, sInt, sRec, sStr, toolDef } from './schemaKit.js'

const DEFAULT_CSV_DELIMITER = ',', DEFAULT_TIMEZONE = 'UTC'
const HASH_ALGORITHMS = ['md5', 'sha1', 'sha256', 'sha512'] as const
const MAX_REGEX_SUBJECT_CHARACTERS = 1_000_000, MAX_DATA_FILE_BYTES = 10_000_000, MAX_TZ_CACHE = 64

export const JSON_PROCESSOR_DEFINITION: ToolDefinition = toolDef(
  'JSONProcessor',
  'Five unrelated JSON operations, only two of which touch disk. load parses one workspace file; save writes `data` to file_path, creating parent directories and refusing an existing path unless overwrite=true (pretty, the default, means two-space indent plus a trailing newline). validate, query, and transform ignore file_path entirely and act on the inline `data` argument — query does NOT read a file, so load first and pass the result back in. query walks dot keys and numeric brackets only, as in users[0].name: no wildcards, filters, slices, or negative indices, and a missing key or out-of-range index is an error rather than a null result. validate can only detect malformed JSON when `data` is a string; any other value was already parsed before it arrived, so valid:true is vacuous there. transform transforms nothing — it reports the value\'s type, length, and top-level keys, plus a formatted copy when pretty.',
  {
    operation: sEnum(['load', 'save', 'validate', 'query', 'transform']),
    data: { description: 'JSON value used by save, validate, query, and transform.' },
    file_path: sStr('Workspace-relative JSON file path.'), query: sStr('Dot and numeric-bracket path, such as users[0].name.'),
    pretty: sBool(undefined, { default: true }), overwrite: sBool('Allow save to replace an existing file.', { default: false }),
  },
  ['operation'],
)

export const CSV_PROCESSOR_DEFINITION: ToolDefinition = toolDef(
  'CSVProcessor',
  'Whole-file CSV in and out of the workspace with RFC-4180 quoting. The file is parsed entirely in memory — there is no streaming — and every cell comes back as a string: numbers, booleans, and empty-versus-absent are never inferred, so do the arithmetic and the comparisons yourself. read returns header-keyed records under `data`, convert returns the same records under `json`. analyze ignores has_header, headers, and max_rows and always treats row 0 as the header row, so its total_rows counts that row too and sample_data is the first five data rows. `headers` is honoured only when has_header=false; with a header row present the file wins and the value you passed is silently discarded. max_rows=0 means unlimited, not zero. write refuses an existing file unless overwrite=true, derives columns from the union of every object key unless `headers` is given — supplied headers both order and select columns, silently dropping fields not listed — serializes non-string values as JSON, writes null and missing as empty, and always emits LF endings with a trailing newline. delimiter must be exactly one character and cannot be a quote or a newline. One unbalanced quote fails the entire parse, not just its row.',
  {
    operation: sEnum(['read', 'write', 'analyze', 'convert']), file_path: sStr('Workspace-relative CSV file path.'),
    data: sArr(sRec(), 'Rows for write.'), delimiter: sStr(undefined, { default: ',' }), headers: sArr(sStr()),
    has_header: sBool(undefined, { default: true }), max_rows: sInt(undefined, { minimum: 0 }),
    overwrite: sBool('Allow write to replace an existing file.', { default: false }),
  },
  ['operation'],
)

export const TEXT_PROCESSOR_DEFINITION: ToolDefinition = toolDef(
  'TextProcessor',
  `Statistics and regex work on the inline \`text\` argument only — it never opens a file, so the content has to be pasted in and the whole subject counts against a ${MAX_REGEX_SUBJECT_CHARACTERS}-character ceiling for the regex operations (exceeding it is an error, because a catastrophic backtrack would freeze the single-threaded daemon and a synchronous regex cannot be timed out). Patterns are JavaScript RegExp compiled with /u and always /g: unicode mode rejects some escapes that are legal elsewhere, and case_sensitive=false merely adds /i. extract accepts four shortcut names in place of a pattern — emails, urls, phones, numbers — and returns whole matches only, never capture groups. replace expands $1, $&, and $$ inside \`replacement\`, so a literal dollar must be written $$. split without a pattern splits on whitespace runs. format overloads \`pattern\` as the format name (title, upper, lower, sentence, no_punctuation) and returns the text unchanged for anything else, which looks exactly like a successful no-op. stats counts words as runs of letters, digits, and underscore, and measures length in code points rather than UTF-16 units.`,
  { text: sStr(), operation: sEnum(['stats', 'clean', 'extract', 'replace', 'split', 'format']), pattern: sStr(), replacement: sStr(), case_sensitive: sBool(undefined, { default: true }) },
  ['text', 'operation'],
)

export const DATA_CONVERTER_DEFINITION: ToolDefinition = toolDef(
  'DataConverter',
  'Re-encode or digest one value: from_format decodes the input, to_format encodes the result. Everything routes through a JavaScript string, so this is text-safe but not byte-safe — decoding base64 or hex whose bytes are not valid text in `encoding` substitutes replacement characters and the original bytes are then unrecoverable. Use encoding="latin1" for a lossless byte round trip; utf-8 (the default), utf16le, and ascii are the other choices and nothing else is accepted. Non-string inputs are JSON.stringify-d before encoding, so from_format="json" with to_format="base64" encodes the compact JSON text and not any binary payload. base64 input is not validated: stray characters are dropped and you get a shorter but plausible-looking result rather than an error, whereas hex input must be even-length hex. to_format="hash" returns all four digests at once under `output` — md5, sha1, sha256, sha512 — which suits checksum matching, not security decisions. to_format="json" only pretty-prints.',
  { data: { description: 'JSON value or encoded string to convert.' }, from_format: sEnum(['json', 'text', 'raw', 'base64', 'hex']), to_format: sEnum(['json', 'base64', 'hex', 'hash']), encoding: sStr(undefined, { default: 'utf-8' }) },
  ['data', 'from_format', 'to_format'],
)

export const DATE_TIME_PROCESSOR_DEFINITION: ToolDefinition = toolDef(
  'DateTimeProcessor',
  'Dependency-free date math with one trap that dominates the rest: `timezone` only changes how a result is rendered, never how input is parsed. Bare dates (2026-07-27, 2026/07/27) and every fmt-driven parse are interpreted in the host machine\'s local zone, so a UTC-looking answer can be off by the host offset — put an explicit offset or a Z in date_string when it matters. dd/mm/yyyy is read as day/month/year, so 03/04/2026 is 3 April; US m/d/yyyy silently misparses, or throws once the day exceeds 12. Timestamps in and out are seconds, not milliseconds, and the `iso` field is always UTC while its siblings are rendered in `timezone`. parse understands only %Y %m %d %H %M %S; format also understands %y %I %p %B %b %A %a %% and passes any other percent directive through unchanged instead of erroring. delta adds only days, hours, and minutes — never months or years — and works in absolute time, so a span crossing a DST boundary moves the wall clock by an hour.',
  {
    operation: sEnum(['now', 'parse', 'delta', 'format']), date_string: sStr(),
    fmt: sStr('strftime-style format for parse or format.'), timezone: sStr('IANA timezone, such as UTC or Europe/Istanbul.'),
    delta_days: sInt(undefined, { default: 0 }), delta_hours: sInt(undefined, { default: 0 }), delta_minutes: sInt(undefined, { default: 0 }),
  },
  ['operation'],
)

export const DATA_TOOL_DEFINITIONS: readonly ToolDefinition[] = [
  JSON_PROCESSOR_DEFINITION, CSV_PROCESSOR_DEFINITION, TEXT_PROCESSOR_DEFINITION, DATA_CONVERTER_DEFINITION, DATE_TIME_PROCESSOR_DEFINITION,
]
export const PURE_DATA_CAPABILITIES = Object.freeze({ concurrencySafe: true, destructive: false, openWorld: false, readOnly: true })

export function registerDataTools(registry: ToolRegistry, paths: WorkspacePathResolver): void {
  registry.register(JSON_PROCESSOR_DEFINITION, inputs => processJson(inputs, paths))
  registry.register(CSV_PROCESSOR_DEFINITION, inputs => processCsv(inputs, paths))
  registry.register(TEXT_PROCESSOR_DEFINITION, processText, 'default', PURE_DATA_CAPABILITIES)
  registry.register(DATA_CONVERTER_DEFINITION, convertData, 'default', PURE_DATA_CAPABILITIES)
  registry.register(DATE_TIME_PROCESSOR_DEFINITION, processDateTime, 'default', PURE_DATA_CAPABILITIES)
}

export async function processJson(inputs: JsonObject, paths: WorkspacePathResolver): Promise<JsonObject> {
  const op = requiredString(inputs, 'operation'), pretty = optionalBoolean(inputs, 'pretty', true)
  if (op === 'load') {
    const filePath = requiredString(inputs, 'file_path'), target = await resolveReadableFile(paths, filePath)
    try { return { data: JSON.parse(await Bun.file(target).text()) as JsonValue, success: true } }
    catch (error) { throw new ValidationError('file_path', 'must contain valid JSON: ' + errorMessage(error), filePath) }
  }
  if (op === 'save') {
    const data = requiredJsonValue(inputs, 'data'), payload = JSON.stringify(data, null, pretty ? 2 : undefined) + (pretty ? '\n' : '')
    return { file_path: await writeWorkspaceFile(paths, requiredString(inputs, 'file_path'), payload, optionalBoolean(inputs, 'overwrite', false)), success: true }
  }
  if (op === 'validate') {
    const data = requiredJsonValue(inputs, 'data')
    try { if (typeof data === 'string') JSON.parse(data); else JSON.stringify(data); return { valid: true } }
    catch (error) { return { error: errorMessage(error), valid: false } }
  }
  if (op === 'query') return { result: queryJson(requiredJsonValue(inputs, 'data'), requiredString(inputs, 'query')) }
  if (op === 'transform') {
    const data = requiredJsonValue(inputs, 'data')
    return {
      keys: isJsonObject(data) ? Object.keys(data) : null,
      length: typeof data === 'string' || Array.isArray(data) ? data.length : isJsonObject(data) ? Object.keys(data).length : null,
      type: data === null ? 'null' : Array.isArray(data) ? 'array' : typeof data,
      ...(pretty ? { formatted: JSON.stringify(data, null, 2) } : {}),
    }
  }
  throw new ValidationError('operation', 'must be load, save, validate, query, or transform', op)
}

export async function processCsv(inputs: JsonObject, paths: WorkspacePathResolver): Promise<JsonObject> {
  const op = requiredString(inputs, 'operation'), delimiter = csvDelimiter(optionalString(inputs, 'delimiter') ?? DEFAULT_CSV_DELIMITER)
  if (op === 'read' || op === 'convert' || op === 'analyze') {
    const rows = parseCsv(await Bun.file(await resolveReadableFile(paths, requiredString(inputs, 'file_path'))).text(), delimiter)
    if (op === 'analyze') {
      const headers = rows[0] ?? [], dataRows = rows.slice(1)
      let emptyCells = 0
      for (const row of dataRows) for (const cell of row) if (!cell.trim()) emptyCells += 1
      return { empty_cells: emptyCells, headers, sample_data: dataRows.slice(0, 5), total_columns: headers.length, total_rows: rows.length }
    }
    const hasHeader = optionalBoolean(inputs, 'has_header', true)
    const headers = hasHeader ? (rows[0] ?? []) : (optionalHeaders(inputs) ?? (rows[0] ?? []).map((_, i) => `col_${i}`))
    const maxRows = optionalMaxRows(inputs), dataRows = hasHeader ? rows.slice(1) : rows
    const records = (maxRows === undefined ? dataRows : dataRows.slice(0, maxRows)).map(row => {
      const rec: JsonObject = {}
      for (let i = 0; i < headers.length; i += 1) { const h = headers[i]; if (h !== undefined) rec[h] = row[i] ?? '' }
      return rec
    })
    return op === 'convert' ? { count: records.length, json: records } : { count: records.length, data: records, ...(headers.length > 0 ? { columns: headers } : {}) }
  }
  if (op === 'write') {
    const data = requiredRows(inputs, 'data'), headers = optionalHeaders(inputs) ?? collectHeaders(data)
    if (headers.length === 0) throw new ValidationError('data', 'must contain at least one object field or provide headers', data)
    const rows = [headers, ...data.map(row => headers.map(h => { const v = row[h]; return v === undefined || v === null ? '' : typeof v === 'string' ? v : JSON.stringify(v) }))]
    return { file_path: await writeWorkspaceFile(paths, requiredString(inputs, 'file_path'), stringifyCsv(rows, delimiter), optionalBoolean(inputs, 'overwrite', false)), rows_written: data.length, success: true }
  }
  throw new ValidationError('operation', 'must be read, write, analyze, or convert', op)
}

const NAMED_PATTERNS: Readonly<Record<string, string>> = {
  emails: '\\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}\\b', urls: 'https?://[^\\s<>()]+',
  phones: '\\+?(?:[0-9][0-9() .-]{5,}[0-9])', numbers: '-?\\d+(?:\\.\\d+)?',
}
const FORMATTERS: Readonly<Record<string, (text: string) => string>> = {
  title: t => t.replace(/\S+/gu, w => w.slice(0, 1).toLocaleUpperCase() + w.slice(1).toLocaleLowerCase()),
  upper: t => t.toLocaleUpperCase(), lower: t => t.toLocaleLowerCase(),
  sentence: t => t.replace(/(^|[.!?]\s+)([^\s])/gu, (_, p: string, c: string) => p + c.toLocaleUpperCase()),
  no_punctuation: t => t.replace(/[^\p{L}\p{N}_\s]/gu, ''),
}

export function processText(inputs: JsonObject): JsonObject {
  const text = inputs.text
  if (typeof text !== 'string') throw new ValidationError('text', 'must be a string', text)
  const op = requiredString(inputs, 'operation'), caseSensitive = optionalBoolean(inputs, 'case_sensitive', true)
  if (op === 'stats') {
    const lower = text.toLocaleLowerCase(), words = lower.match(/[\p{L}\p{N}_]+/gu) ?? []
    let length = 0, nonSpace = 0
    for (const ch of text) { length += 1; if (!/\s/u.test(ch)) nonSpace += 1 }
    const charCounts = new Map<string, number>()
    for (const ch of lower) if (/\p{L}/u.test(ch)) charCounts.set(ch, (charCounts.get(ch) ?? 0) + 1)
    return {
      characters_no_spaces: nonSpace, length, lines: text === '' ? 0 : text.split(/\r?\n/u).length,
      most_common_chars: topPairs(charCounts, 5), most_common_words: topPairs(countItems(words), 10), words: words.length,
    }
  }
  if (op === 'clean') {
    const pattern = optionalString(inputs, 'pattern')
    if (pattern !== undefined) requireRegexSubject(text)
    const cleaned = (pattern === undefined ? text : text.replace(regex(pattern, true), '')).replace(/\s+/gu, ' ').trim()
    return { cleaned_length: codePointLength(cleaned), cleaned_text: cleaned, original_length: codePointLength(text) }
  }
  if (op === 'extract') {
    const req = requiredString(inputs, 'pattern')
    requireRegexSubject(text)
    const matches = [...text.matchAll(regex(Object.hasOwn(NAMED_PATTERNS, req) ? NAMED_PATTERNS[req]! : req, caseSensitive))].map(m => m[0])
    return { count: matches.length, matches }
  }
  if (op === 'replace') {
    const expr = regex(requiredString(inputs, 'pattern'), caseSensitive), replacement = optionalString(inputs, 'replacement') ?? ''
    requireRegexSubject(text)
    let count = 0; for (const _ of text.matchAll(expr)) count += 1
    return { replaced_text: text.replace(expr, replacement), replacements_made: count }
  }
  if (op === 'split') {
    const pattern = optionalString(inputs, 'pattern')
    if (pattern !== undefined) requireRegexSubject(text)
    const parts = pattern === undefined ? text.trim().split(/\s+/u).filter(Boolean) : text.split(regex(pattern, caseSensitive))
    return { count: parts.length, parts }
  }
  if (op === 'format') {
    const fmt = optionalString(inputs, 'pattern'), fn = fmt !== undefined && Object.hasOwn(FORMATTERS, fmt) ? FORMATTERS[fmt] : undefined
    return { formatted_text: fn ? fn(text) : text }
  }
  throw new ValidationError('operation', 'must be stats, clean, extract, replace, split, or format', op)
}

export function convertData(inputs: JsonObject): JsonObject {
  const encoding = bufferEncoding(optionalString(inputs, 'encoding') ?? 'utf-8')
  const parsed = decodeData(requiredJsonValue(inputs, 'data'), requiredString(inputs, 'from_format'), encoding)
  const toFormat = requiredString(inputs, 'to_format')
  if (toFormat === 'json') return { output: JSON.stringify(parsed, null, 2), success: true }
  const text = typeof parsed === 'string' ? parsed : JSON.stringify(parsed)
  if (toFormat === 'base64' || toFormat === 'hex') return { output: Buffer.from(text, encoding).toString(toFormat), success: true }
  if (toFormat === 'hash') {
    const source = Buffer.from(text, encoding), hashes: JsonObject = {}
    for (const alg of HASH_ALGORITHMS) hashes[alg] = new Bun.CryptoHasher(alg).update(source).digest('hex')
    return { output: hashes, success: true }
  }
  throw new ValidationError('to_format', 'must be json, base64, hex, or hash', toFormat)
}

export function processDateTime(inputs: JsonObject): JsonObject {
  const op = requiredString(inputs, 'operation'), fmtBundle = getDateFormatters(optionalString(inputs, 'timezone') ?? DEFAULT_TIMEZONE)
  if (op === 'now') {
    const now = new Date()
    return { datetime: now.toISOString(), formatted: defaultDateFormats(now, fmtBundle), timestamp: now.getTime() / 1_000 }
  }
  if (op === 'parse') {
    const date = parseDate(requiredString(inputs, 'date_string'), optionalString(inputs, 'fmt'))
    return { components: dateComponents(date, fmtBundle), parsed: date.toISOString(), timestamp: date.getTime() / 1_000 }
  }
  if (op === 'delta') {
    const ds = optionalString(inputs, 'date_string'), orig = ds === undefined ? new Date() : parseDate(ds)
    const days = optionalInteger(inputs, 'delta_days', 0), hours = optionalInteger(inputs, 'delta_hours', 0), minutes = optionalInteger(inputs, 'delta_minutes', 0)
    const totalSeconds = days * 86_400 + hours * 3_600 + minutes * 60
    return { delta: { days, hours, minutes, total_seconds: totalSeconds }, new: new Date(orig.getTime() + totalSeconds * 1_000).toISOString(), original: orig.toISOString() }
  }
  if (op === 'format') {
    const ds = optionalString(inputs, 'date_string'), date = ds === undefined ? new Date() : parseDate(ds), fmt = optionalString(inputs, 'fmt')
    return fmt === undefined ? { formats: defaultDateFormats(date, fmtBundle) } : { formatted: strftime(date, fmt, fmtBundle) }
  }
  throw new ValidationError('operation', 'must be now, parse, delta, or format', op)
}

/** RFC-4180 rows of `text`; one unbalanced quote fails the whole parse. Shared with XlsxConvert. */
export function parseCsv(text: string, delimiter: string): string[][] {
  const rows: string[][] = []
  let row: string[] = [], field = '', quoted = false
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i] ?? ''
    if (quoted) {
      if (ch === '"') { if (text[i + 1] === '"') { field += '"'; i += 1 } else quoted = false }
      else field += ch
      continue
    }
    if (ch === '"') { if (field) throw new ValidationError('file_path', 'contains an invalid CSV quote sequence'); quoted = true }
    else if (ch === delimiter) { row.push(field); field = '' }
    else if (ch === '\n' || ch === '\r') { if (ch === '\r' && text[i + 1] === '\n') i += 1; row.push(field); rows.push(row); row = []; field = '' }
    else field += ch
  }
  if (quoted) throw new ValidationError('file_path', 'contains an unterminated CSV quote')
  if (field || row.length > 0) { row.push(field); rows.push(row) }
  return rows
}

/** `rows` as RFC-4180 text with LF endings and a trailing newline. Shared with XlsxConvert. */
export function stringifyCsv(rows: string[][], delimiter: string): string {
  return rows.map(row => row.map(c => (!c.includes(delimiter) && !c.includes('"') && !c.includes('\n') && !c.includes('\r') ? c : `"${c.replace(/"/gu, '""')}"`)).join(delimiter)).join('\n') + '\n'
}

function requiredJsonValue(inputs: JsonObject, name: string): JsonValue {
  const v = inputs[name]; if (v === undefined) throw new ValidationError(name, 'is required', v); return v
}

function queryJson(data: JsonValue, query: string): JsonValue {
  const parts: string[] = []
  for (const segment of query.split('.')) {
    if (!segment) throw new ValidationError('query', 'must not contain empty path segments', query)
    const match = /^([^\[\]]+)((?:\[\d+\])*)$/u.exec(segment)
    if (!match) throw new ValidationError('query', 'must use dot keys and numeric brackets only', query)
    if (match[1]) parts.push(match[1])
    for (const idx of (match[2] ?? '').matchAll(/\[(\d+)\]/gu)) {
      if (idx[1] === undefined) throw new ValidationError('query', 'contains an invalid array index', query)
      parts.push(idx[1])
    }
  }
  let cur = data
  for (const part of parts) {
    if (Array.isArray(cur)) {
      const idx = Number(part)
      if (!Number.isInteger(idx) || idx < 0 || cur[idx] === undefined) throw new ValidationError('query', 'does not resolve at array index ' + part, query)
      cur = cur[idx]
      continue
    }
    if (!isJsonObject(cur) || !Object.hasOwn(cur, part)) throw new ValidationError('query', 'does not resolve at key ' + part, query)
    cur = cur[part] as JsonValue
  }
  return cur
}

function csvDelimiter(value: string): string {
  if (codePointLength(value) !== 1 || value === '\n' || value === '\r' || value === '"') throw new ValidationError('delimiter', 'must be one non-newline, non-quote character', value)
  return value
}
function optionalMaxRows(inputs: JsonObject): number | undefined {
  if (inputs.max_rows === undefined) return undefined
  const v = optionalInteger(inputs, 'max_rows', 0)
  if (v < 0) throw new ValidationError('max_rows', 'must be zero or greater', v)
  return v === 0 ? undefined : v
}
function optionalHeaders(inputs: JsonObject): string[] | undefined {
  const v = inputs.headers; if (v === undefined) return undefined
  if (!Array.isArray(v) || v.some(i => typeof i !== 'string' || !i)) throw new ValidationError('headers', 'must be an array of non-empty strings', v)
  return v as string[]
}
function requiredRows(inputs: JsonObject, name: string): JsonObject[] {
  const v = inputs[name]; if (!Array.isArray(v) || v.some(r => !isJsonObject(r))) throw new ValidationError(name, 'must be an array of JSON objects', v); return v as JsonObject[]
}
function collectHeaders(rows: JsonObject[]): string[] { const h = new Set<string>(); for (const r of rows) for (const k of Object.keys(r)) h.add(k); return [...h] }

function regex(source: string, caseSensitive: boolean): RegExp {
  try { return new RegExp(source, caseSensitive ? 'gu' : 'giu') }
  catch (error) { throw new ValidationError('pattern', 'must be a valid JavaScript regular expression: ' + errorMessage(error), source) }
}
function requireRegexSubject(text: string): void {
  if (text.length > MAX_REGEX_SUBJECT_CHARACTERS) throw new ValidationError('text', `is ${text.length} characters, exceeding the ${MAX_REGEX_SUBJECT_CHARACTERS}-character regular-expression subject limit`)
}
function codePointLength(text: string): number { let n = 0; for (const _ of text) n += 1; return n }
function countItems(values: readonly string[]): Map<string, number> { const c = new Map<string, number>(); for (const v of values) c.set(v, (c.get(v) ?? 0) + 1); return c }
const topPairs = (counts: Map<string, number>, limit: number): JsonValue[] =>
  [...counts.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).slice(0, limit).map(([v, c]) => [v, c])

function bufferEncoding(value: string): BufferEncoding {
  if (value === 'utf-8' || value === 'utf8') return 'utf8'
  if (value === 'utf16le' || value === 'latin1' || value === 'ascii') return value
  throw new ValidationError('encoding', 'must be utf-8, utf8, utf16le, latin1, or ascii', value)
}

function decodeData(data: JsonValue, fromFormat: string, encoding: BufferEncoding): JsonValue {
  if (fromFormat === 'json') {
    if (typeof data !== 'string') return data
    try { return JSON.parse(data) as JsonValue } catch (error) { throw new ValidationError('data', 'must contain valid JSON: ' + errorMessage(error), data) }
  }
  if (fromFormat === 'text' || fromFormat === 'raw') return data
  if (fromFormat === 'base64') { if (typeof data !== 'string') throw new ValidationError('data', 'must be a Base64 string', data); return Buffer.from(data, 'base64').toString(encoding) }
  if (fromFormat === 'hex') {
    if (typeof data !== 'string' || data.length % 2 !== 0 || !/^[0-9a-f]*$/iu.test(data)) throw new ValidationError('data', 'must be an even-length hexadecimal string', data)
    return Buffer.from(data, 'hex').toString(encoding)
  }
  throw new ValidationError('from_format', 'must be json, text, raw, base64, or hex', fromFormat)
}

interface DateFormatBundle { readonly parts: Intl.DateTimeFormat; readonly monthLong: Intl.DateTimeFormat; readonly monthShort: Intl.DateTimeFormat; readonly weekdayShort: Intl.DateTimeFormat }
const tzCache = new Map<string, DateFormatBundle>()

function getDateFormatters(timezone: string): DateFormatBundle {
  const cached = tzCache.get(timezone)
  if (cached) return cached
  try {
    const bundle: DateFormatBundle = {
      parts: new Intl.DateTimeFormat('en-US', { day: '2-digit', hour: '2-digit', hourCycle: 'h23', minute: '2-digit', month: '2-digit', second: '2-digit', timeZone: timezone, weekday: 'long', year: 'numeric' }),
      monthLong: new Intl.DateTimeFormat('en-US', { month: 'long', timeZone: timezone }),
      monthShort: new Intl.DateTimeFormat('en-US', { month: 'short', timeZone: timezone }),
      weekdayShort: new Intl.DateTimeFormat('en-US', { weekday: 'short', timeZone: timezone }),
    }
    if (tzCache.size >= MAX_TZ_CACHE) { const oldest = tzCache.keys().next().value; if (oldest !== undefined) tzCache.delete(oldest) }
    tzCache.set(timezone, bundle)
    return bundle
  } catch (error) { throw new ValidationError('timezone', 'must be a valid IANA timezone: ' + errorMessage(error), timezone) }
}

const DATE_PARSE_TOKENS: Readonly<Record<string, string>> = { '%Y': '(?<year>\\d{4})', '%m': '(?<month>\\d{1,2})', '%d': '(?<day>\\d{1,2})', '%H': '(?<hour>\\d{1,2})', '%M': '(?<minute>\\d{1,2})', '%S': '(?<second>\\d{1,2})' }

function parseDate(value: string, format?: string): Date {
  if (format !== undefined) {
    const pieces: string[] = []
    for (let i = 0; i < format.length; i += 1) {
      const tok = format.slice(i, i + 2)
      if (Object.hasOwn(DATE_PARSE_TOKENS, tok)) { pieces.push(DATE_PARSE_TOKENS[tok]!); i += 1 }
      else pieces.push((format[i] ?? '').replace(/[.*+?^$()|[\]\\]/gu, '\\$&'))
    }
    const g = new RegExp('^' + pieces.join('') + '$', 'u').exec(value)?.groups
    if (!g?.year || !g.month || !g.day) throw new ValidationError('date_string', 'does not match fmt', value)
    return checkedLocalDate(Number(g.year), Number(g.month), Number(g.day), Number(g.hour ?? 0), Number(g.minute ?? 0), Number(g.second ?? 0), value)
  }
  const iso = /^(\d{4})([-/])(\d{2})\2(\d{2})$/u.exec(value)
  if (iso) return checkedLocalDate(Number(iso[1]), Number(iso[3]), Number(iso[4]), 0, 0, 0, value)
  const eu = /^(\d{2})\/(\d{2})\/(\d{4})$/u.exec(value)
  if (eu) return checkedLocalDate(Number(eu[3]), Number(eu[2]), Number(eu[1]), 0, 0, 0, value)
  const parsed = new Date(value)
  if (Number.isNaN(parsed.getTime())) throw new ValidationError('date_string', 'could not be parsed as a date', value)
  return parsed
}

function checkedLocalDate(year: number, month: number, day: number, hour: number, minute: number, second: number, original: string): Date {
  const d = new Date(year, month - 1, day, hour, minute, second)
  if (d.getFullYear() !== year || d.getMonth() !== month - 1 || d.getDate() !== day || d.getHours() !== hour || d.getMinutes() !== minute || d.getSeconds() !== second) {
    throw new ValidationError('date_string', 'contains an invalid calendar date', original)
  }
  return d
}

interface ParsedDateParts { year: number; month: number; day: number; hour: number; minute: number; second: number; weekday: string }
function extractDateParts(date: Date, bundle: DateFormatBundle): ParsedDateParts {
  const p: Record<string, string> = {}
  for (const part of bundle.parts.formatToParts(date)) p[part.type] = part.value
  return { day: Number(p.day), hour: Number(p.hour), minute: Number(p.minute), month: Number(p.month), second: Number(p.second), weekday: p.weekday ?? '', year: Number(p.year) }
}
const dateComponents = (date: Date, bundle: DateFormatBundle): JsonObject => ({ ...extractDateParts(date, bundle) })
const pad2 = (v: number): string => String(v).padStart(2, '0')

function defaultDateFormats(date: Date, bundle: DateFormatBundle): JsonObject {
  const { year, month, day, hour, minute, second } = extractDateParts(date, bundle)
  const dateText = `${year}-${pad2(month)}-${pad2(day)}`, timeText = `${pad2(hour)}:${pad2(minute)}:${pad2(second)}`
  return {
    date: dateText, datetime: `${dateText} ${timeText}`,
    human: `${bundle.monthLong.format(date)} ${pad2(day)}, ${year} at ${hour % 12 || 12}:${pad2(minute)} ${hour < 12 ? 'AM' : 'PM'}`,
    iso: date.toISOString(), short: `${bundle.monthShort.format(date)} ${pad2(day)}, ${year}`,
    time: timeText, timestamp: date.getTime() / 1_000, us: `${pad2(month)}/${pad2(day)}/${year}`, eu: `${pad2(day)}/${pad2(month)}/${year}`,
  }
}

function strftime(date: Date, format: string, bundle: DateFormatBundle): string {
  const p = extractDateParts(date, bundle)
  const map: Record<string, string> = {
    '%Y': String(p.year), '%y': pad2(p.year % 100), '%m': pad2(p.month), '%d': pad2(p.day),
    '%H': pad2(p.hour), '%I': pad2(p.hour % 12 || 12), '%M': pad2(p.minute), '%S': pad2(p.second),
    '%p': p.hour < 12 ? 'AM' : 'PM', '%B': bundle.monthLong.format(date), '%b': bundle.monthShort.format(date),
    '%A': p.weekday, '%a': bundle.weekdayShort.format(date), '%%': '%',
  }
  return format.replace(/%[%YymdHIMSpBbaA]/gu, tok => map[tok] ?? tok)
}

async function resolveReadableFile(paths: WorkspacePathResolver, filePath: string): Promise<string> {
  const target = await paths.resolve(filePath)
  try {
    const info = await stat(target)
    if (!info.isFile()) throw new ValidationError('file_path', 'must refer to an existing regular file', filePath)
    if (info.size > MAX_DATA_FILE_BYTES) throw new ValidationError('file_path', `is ${info.size} bytes, exceeding the ${MAX_DATA_FILE_BYTES}-byte whole-file data limit`, filePath)
    return target
  } catch (error) {
    if (error instanceof ValidationError) throw error
    throw new ValidationError('file_path', 'must refer to an existing regular file', filePath)
  }
}

async function writeWorkspaceFile(paths: WorkspacePathResolver, filePath: string, payload: string, overwrite: boolean): Promise<string> {
  const target = await paths.resolve(filePath)
  if (!overwrite) {
    let exists = false
    try { await stat(target); exists = true } catch (e) { if (!isMissingFileError(e)) throw e }
    if (exists) throw new ValidationError('file_path', 'already exists; pass overwrite=true to replace it', filePath)
  }
  await mkdir(dirname(target), { recursive: true })
  const relativePath = (await paths.relative(target)).replaceAll('\\', '/')
  const checked = await paths.recheck(target)
  if (overwrite) await Bun.write(checked, payload)
  else {
    try { await writeFile(checked, payload, { flag: 'wx' }) }
    catch (error) {
      if (isAlreadyExistsError(error)) throw new ValidationError('file_path', 'already exists; pass overwrite=true to replace it', filePath)
      throw error
    }
  }
  return relativePath
}
