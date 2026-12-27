// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { extname, join } from 'node:path'

import { ValidationError } from '../core/errors.js'
import { isRecord } from '../core/parse.js'
import type { ToolRegistry } from '../executors/toolRegistry.js'
import { isJsonObject, type JsonObject, type ToolDefinition } from '../types/toolCalls.js'
import { optionalBoolean, optionalString, requiredString } from './inputs.js'
import { assertWritable, readInputFile, writeOfficeFile, type OfficeToolOptions } from './office/files.js'
import { DEFAULT_OSASCRIPT_PATH, osascriptError, runPdfCommand, type PdfCommandRunner } from './pdfRender.js'
import { sArr, sBool, sInt, sObj, sRec, sStr, toolDef } from './schemaKit.js'

export interface PdfEditOptions extends OfficeToolOptions {
  readonly platform: NodeJS.Platform; readonly osascriptPath?: string; readonly runner?: PdfCommandRunner; readonly timeoutMs?: number; readonly tempRoot?: string
}
const MAX_PDF_BYTES = 300_000_000, MAX_SOURCES = 100, TIMEOUT_MS = 120_000

export const PDF_EDITOR_DEFINITION: ToolDefinition = toolDef(
  'PdfEditor',
  'Work on existing PDFs: join files, keep, drop, reorder or turn pages, fill in a form, and set or remove a password. It builds one new PDF from the pages you name, so one source with pages splits a file and several sources join them. ReadFile lists a form\'s fields; pass their names in fields. The words on a page cannot be changed: write a new PDF with PdfWriter for that. Never install PDF libraries. Refuses an existing file unless overwrite=true.',
  {
    output_path: sStr('Where to save the new PDF.'),
    sources: sArr(sObj({
      path: sStr('A PDF to take pages from.'), pages: sStr('Pages in the order wanted, such as "1-3, 7" or "4-". Default: all.'),
      rotate: sInt('Turn these pages by 90, 180 or 270 degrees clockwise.'), password: sStr('Password that opens this file.'),
    }, ['path']), 'Files in order.'),
    fields: sRec('Form answers by field name. true and false tick and clear a box; a choice takes the name of its option.'),
    lock_form: sBool('Make the filled form plain, so its answers can no longer be changed.', { default: false }),
    set_password: sStr('Password a reader needs to open the new file.'), overwrite: sBool('Allow replacing an existing file.', { default: false }),
  },
  ['output_path', 'sources'],
)
const CAPS = Object.freeze({ concurrencySafe: false, defer: true, destructive: true, interruptBehavior: 'cancel', openWorld: false, readOnly: false } as const)

export function registerPdfEditTools(registry: ToolRegistry, options: PdfEditOptions): void {
  registry.register(PDF_EDITOR_DEFINITION, (inputs, _context, signal) => editPdf(inputs, options, signal), 'default', CAPS)
}

/**
 * PDFKit through the system osascript. The job arrives in a private file, so no password shows in the process list.
 * A single whole file is changed as it is, which keeps its bookmarks. Anything else is built page by page, and so is a
 * file with a password, because PDFKit would otherwise put that password back.
 */
export const PDF_EDIT_JXA = `ObjC.import('Quartz')
function text(value) { return value.isNil() ? '' : String(ObjC.unwrap(value)) }
function widgets(doc) {
  var out = [], n = Number(doc.pageCount)
  for (var i = 0; i < n; i++) {
    var list = doc.pageAtIndex(i).annotations
    for (var j = 0; j < Number(list.count); j++) { var a = list.objectAtIndex(j); if (text(a.type) === 'Widget') out.push({ a: a, name: text(a.fieldName), kind: text(a.widgetFieldType) }) }
  }
  return out
}
function run(argv) {
  var job = JSON.parse(text($.NSString.stringWithContentsOfFileEncodingError(argv[0], 4, null))), docs = job.sources.map(function (s) {
    var doc = $.PDFDocument.alloc.initWithURL($.NSURL.fileURLWithPath(s.file))
    if (doc.isNil()) throw new Error(s.name + ' is damaged or is not a PDF')
    if (doc.isLocked && !(s.password && doc.unlockWithPassword(s.password))) throw new Error(s.name + (s.password ? ' does not open with that password' : ' needs a password to open'))
    return doc
  })
  var out = docs[0], whole = docs.length === 1 && !job.sources[0].pages && !docs[0].isEncrypted
  if (!whole) { out = $.PDFDocument.alloc.init; if (!docs[0].documentAttributes.isNil()) out.documentAttributes = docs[0].documentAttributes }
  job.sources.forEach(function (s, d) {
    var doc = docs[d], count = Number(doc.pageCount), order = []
    ;(s.pages || [[1, 0]]).forEach(function (part) {
      var from = part[0], to = part[1] || count
      if (from > count || to > count) throw new Error(s.name + ' has ' + count + ' page' + (count === 1 ? '' : 's') + ', so page ' + Math.max(from, to) + ' is not there')
      for (var p = from; from <= to ? p <= to : p >= to; from <= to ? p++ : p--) order.push(p)
    })
    order.forEach(function (p) {
      var page = whole ? doc.pageAtIndex(p - 1) : doc.pageAtIndex(p - 1).copy
      if (s.rotate) page.rotation = (Number(page.rotation) + s.rotate) % 360
      if (!whole) out.insertPageAtIndex(page, Number(out.pageCount))
    })
  })
  var fields = widgets(out), names = fields.map(function (f) { return f.name }).filter(function (n, i, all) { return n && all.indexOf(n) === i })
  Object.keys(job.fields).forEach(function (wanted) {
    var value = job.fields[wanted], mine = fields.filter(function (f) { return f.name === wanted })
    if (!mine.length) mine = fields.filter(function (f) { return f.name.split('.').pop().toLowerCase() === wanted.toLowerCase() })
    if (!mine.length) throw new Error(names.length ? 'there is no field called ' + wanted + '; the fields are ' + names.slice(0, 60).join(', ') : 'this PDF has no form fields to fill')
    mine.forEach(function (f) {
      if (f.kind !== '/Btn') { f.a.widgetStringValue = $(String(value)); return }
      var option = text(f.a.buttonWidgetStateString)
      f.a.buttonWidgetState = value === true || (typeof value === 'string' && option.toLowerCase() === value.toLowerCase()) ? 1 : 0
    })
    if (typeof value === 'string' && mine.every(function (f) { return f.kind === '/Btn' && Number(f.a.buttonWidgetState) !== 1 })) throw new Error(wanted + ' takes true, false or one of: ' + mine.map(function (f) { return text(f.a.buttonWidgetStateString) }).join(', '))
  })
  var options = $.NSMutableDictionary.alloc.init
  if (job.password) { options.setObjectForKey($(job.password), $.PDFDocumentUserPasswordOption); options.setObjectForKey($(job.password), $.PDFDocumentOwnerPasswordOption) }
  if (job.lock) options.setObjectForKey($(true), $('PDFDocumentBurnInAnnotationsOption'))
  if (!out.writeToFileWithOptions(job.output, options)) throw new Error('macOS could not write the PDF')
  var made = $.PDFDocument.alloc.initWithURL($.NSURL.fileURLWithPath(job.output))
  if (made.isNil()) throw new Error('the new PDF could not be opened again')
  if (made.isLocked) made.unlockWithPassword(job.password)
  var answers = {}
  widgets(made).forEach(function (f) { if (f.name) { if (f.kind !== '/Btn') answers[f.name] = text(f.a.widgetStringValue); else if (Number(f.a.buttonWidgetState) === 1) answers[f.name] = text(f.a.buttonWidgetStateString) || true; else if (!(f.name in answers)) answers[f.name] = false } })
  return JSON.stringify({ pages: Number(made.pageCount), fields: answers })
}`

/** "1-3, 7, 9-" as pairs; an open end is 0. */
export function parsePages(text: string, field: string): [number, number][] {
  return text.split(',').map(part => part.trim()).filter(Boolean).map(part => {
    const m = /^(\d+)(?:\s*[-–]\s*(\d+)?)?$/u.exec(part), from = Number(m?.[1]), to = m?.[2] === undefined ? (part === m?.[1] ? from : 0) : Number(m[2])
    if (!m || from < 1 || (m[2] !== undefined && to < 1)) throw new ValidationError(field, 'must be page numbers such as "1-3, 7"', text)
    return [from, to]
  })
}

export async function editPdf(inputs: JsonObject, options: PdfEditOptions, signal?: AbortSignal): Promise<JsonObject> {
  if (options.platform !== 'darwin') throw new Error(`PdfEditor works only on macOS, and this host is ${options.platform}. Tell the user which step could not be done here`)
  const output = requiredString(inputs, 'output_path'), overwrite = optionalBoolean(inputs, 'overwrite', false), raw = inputs['sources'], fields = inputs['fields'] ?? {}, password = optionalString(inputs, 'set_password')
  if (extname(output).toLowerCase() !== '.pdf') throw new ValidationError('output_path', 'must end in .pdf', output)
  if (!Array.isArray(raw) || !raw.length || raw.length > MAX_SOURCES) throw new ValidationError('sources', `must be a list of 1 to ${MAX_SOURCES} files`)
  if (!isJsonObject(fields) || Object.values(fields).some(v => v !== null && typeof v === 'object')) throw new ValidationError('fields', 'must be an object of field names and answers', fields)
  const wanted = raw.map((entry, i) => {
    const field = `sources[${i}]`, source: JsonObject = typeof entry === 'string' ? { path: entry } : isJsonObject(entry) ? entry : {}
    const pages = optionalString(source, 'pages')?.trim(), rotate = source['rotate'] ?? 0, open = optionalString(source, 'password')
    if (typeof rotate !== 'number' || rotate % 90 !== 0) throw new ValidationError(`${field}.rotate`, 'must be 90, 180 or 270', rotate)
    return { path: requiredString(source, 'path'), rotate: ((rotate % 360) + 360) % 360, ...(pages && pages.toLowerCase() !== 'all' ? { pages: parsePages(pages, `${field}.pages`) } : {}), ...(open ? { password: open } : {}) }
  })
  await assertWritable(output, 'output_path', overwrite, options)
  const scratch = await mkdtemp(join(options.tempRoot ?? tmpdir(), 'xerxes-pdf-'))
  try {
    // Work on private copies, so a file that changes meanwhile, or is also the output, cannot spoil the result.
    const sources = await Promise.all(wanted.map(async ({ path, ...rest }, i) => {
      const file = join(scratch, `${i}.pdf`)
      await writeFile(file, await readInputFile(path, `sources[${i}].path`, MAX_PDF_BYTES, options), { mode: 0o600 })
      return { ...rest, name: path, file }
    }))
    const made = join(scratch, 'made.pdf'), job = join(scratch, 'job.json'), timeoutMs = options.timeoutMs ?? TIMEOUT_MS
    await writeFile(job, JSON.stringify({ sources, output: made, fields, lock: optionalBoolean(inputs, 'lock_form', false), ...(password ? { password } : {}) }), { mode: 0o600 })
    const result = await (options.runner ?? runPdfCommand)([options.osascriptPath ?? DEFAULT_OSASCRIPT_PATH, '-l', 'JavaScript', '-e', PDF_EDIT_JXA, job], { timeoutMs, ...(signal === undefined ? {} : { signal }) })
    if (result.timedOut) throw new Error(`the PDF took longer than ${Math.round(timeoutMs / 1000)} seconds; try fewer pages at a time`)
    if (result.code !== 0) throw new Error(osascriptError(result.stderr) || 'macOS could not change the PDF')
    const reply: unknown = JSON.parse(result.stdout.trim().split('\n').at(-1) ?? '')
    if (!isRecord(reply) || typeof reply.pages !== 'number') throw new Error('macOS gave no answer about the new PDF')
    const bytes = new Uint8Array(await readFile(made))
    await writeOfficeFile(output, 'output_path', bytes, overwrite, options)
    return { success: true, file_path: output, pages: reply.pages, bytes: bytes.byteLength, protected: Boolean(password), ...(Object.keys(fields).length && isJsonObject(reply.fields as JsonObject) ? { fields: reply.fields as JsonObject } : {}) }
  } finally { await rm(scratch, { recursive: true, force: true }) }
}
