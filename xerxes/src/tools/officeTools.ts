// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { basename, extname } from 'node:path'

import { ValidationError } from '../core/errors.js'
import type { ToolRegistry } from '../executors/toolRegistry.js'
import { UnsupportedOfficeZipError } from '../skills/powerpoint/errors.js'
import { isJsonObject, type JsonObject, type JsonValue, type ToolDefinition } from '../types/toolCalls.js'
import { optionalBoolean, optionalString, requiredString, requiredText } from './inputs.js'
import { blockImages, documentBlocks, inlineText, type Block } from './office/blocks.js'
import { CHART_KINDS, type ChartKind, type ChartSpec } from './office/chart.js'
import { buildDocx, WORD_PAGES, type DocxOptions } from './office/docx.js'
import { docxLength } from './office/docxPages.js'
import { EDIT_ACTIONS, editOffice, type OfficeEdit, type OfficeKind } from './office/edit.js'
import { assertWritable, loadPictures, MAX_OFFICE_BYTES, readInputFile, writeOfficeFile, type OfficeToolOptions } from './office/files.js'
import type { CellValue } from './office/formula.js'
import { hexColor } from './office/package.js'
import { buildDeck, type SlideContent, type SlideSpec } from './office/pptx.js'
import { buildXlsx, FORMAT_NAMES } from './office/xlsx.js'
import { readDocumentSource } from './pdfTools.js'
import { sArr, sBool, sEnum, sInt, sObj, sRec, sStr, toolDef } from './schemaKit.js'

export type { OfficeToolOptions } from './office/files.js'

const DEFAULT_FONT = 'Arial', DEFAULT_ACCENT = '1F4E79', MAX_SLIDES = 150, MAX_COLUMNS = 4, MAX_STATS = 6, MAX_EDITS = 200, MAX_POINTS = 2000, MAX_LISTED = 20

export const DOCX_WRITER_DEFINITION: ToolDefinition = toolDef(
  'DocxWriter',
  'Make a Word document (.docx) from Markdown or HTML: real headings, numbered lists, tables, pictures, links, headers, footers and page numbers. Use it whenever a Word file is wanted, on any computer: never install Word libraries. Give exactly one of markdown (simplest), html, or source_path (an existing .md, .html or .txt file). In Markdown, a line with only \\pagebreak starts a new page. To change an existing Word file, use OfficeEditor instead. On a Mac the result says about how many pages it takes; go by that, and do not make it again in another format or open it in an app to count them. Refuses an existing file unless overwrite=true.',
  {
    path: sStr('Workspace-relative output path ending in .docx.'),
    markdown: sStr('The document as Markdown.'), html: sStr('The document as simple HTML. Page styling is not carried over.'),
    source_path: sStr('An existing .md, .html or .txt file. Its picture paths are read from its folder.'),
    title: sStr('Title shown at the top. Leave it out when the text starts with its own "# " title.'), subtitle: sStr('Line under the title, such as a date or author.'),
    author: sStr('Name stored as the author.'), header: sStr('Text at the top of every page.'), footer: sStr('Text at the foot of every page.'),
    page_numbers: sBool('Print "Page 1 of 3" at the foot.', { default: true }),
    page_size: sEnum(Object.keys(WORD_PAGES), undefined, { default: 'letter' }), orientation: sEnum(['portrait', 'landscape'], undefined, { default: 'portrait' }),
    font: sStr(`Font for the whole document. Default: ${DEFAULT_FONT}.`), accent_color: sStr('Colour of headings, such as "#1F4E79".'),
    overwrite: sBool('Allow replacing an existing file.', { default: false }),
  },
  ['path'],
)

const CHART_SCHEMA = sObj({
  type: sEnum(CHART_KINDS), categories: sArr(sStr()), series: sArr(sObj({ name: sStr(), values: sArr({ type: ['number', 'null'] }) }, ['name', 'values'])),
  title: sStr(), format: sStr(`Number format: ${Object.keys(FORMAT_NAMES).slice(0, 6).join(', ')}, or an Excel code such as "$0.0\\"M\\"".`),
}, ['type', 'categories', 'series'], { description: 'A real chart, editable in PowerPoint.' })
const CONTENT_SCHEMA = {
  text: sStr('Short paragraph.'), bullets: sArr(sStr(), 'Points. Start one with two spaces to nest it.'), chart: CHART_SCHEMA,
  table: sObj({ columns: sArr(sStr()), rows: sArr(sArr({ type: ['string', 'number', 'null'] })) }, ['columns', 'rows']),
  stats: sArr(sObj({ value: sStr('The figure, such as "38%".'), label: sStr() }, ['value', 'label']), `Up to ${MAX_STATS} large figures.`),
  quote: sObj({ text: sStr(), by: sStr() }, ['text']), image: sStr('Path of a PNG, JPEG or GIF.'), caption: sStr('Words under the image.'),
}

export const SLIDES_WRITER_DEFINITION: ToolDefinition = toolDef(
  'SlidesWriter',
  'Make a PowerPoint deck (.pptx) with real, editable text, charts, tables, pictures and speaker notes. Use it whenever slides or a presentation file are wanted: never install PowerPoint libraries. Describe what is on each slide and the layout is done for you: words sit beside a chart, table or picture. Say the point of a slide in its title ("Renewals drove the growth"), keep to about five short points, and put the detail in notes. **bold**, *italic* and [links](https://…) work in text. The reply warns about slides holding too much: fix those and write again. To use a company look, pass template_path; to add slides to a deck, pass append_to. Refuses an existing file unless overwrite=true.',
  {
    path: sStr('Workspace-relative output path ending in .pptx.'),
    slides: sArr(sObj({
      layout: sEnum(['title', 'section', 'content'], 'title is the opening slide, section a divider. Default: title for a first slide with no content, else content.'),
      title: sStr(), subtitle: sStr(), ...CONTENT_SCHEMA,
      columns: sArr(sObj({ heading: sStr(), ...CONTENT_SCHEMA }), `2 to ${MAX_COLUMNS} side-by-side blocks, for comparisons.`),
      notes: sStr('What to say on this slide.'), source: sStr('Where the figures come from, in small print.'),
    }, ['title']), 'Slides in order.'),
    template_path: sStr('A .pptx or .potx whose colours, fonts and layouts to use. Its own slides are left out.'), append_to: sStr('An existing .pptx to keep and add these slides to.'),
    title: sStr('Deck title stored in the file.'), author: sStr('Name stored as the author.'), footer: sStr('Small text at the foot of each content slide.'), slide_numbers: sBool(undefined, { default: true }),
    font: sStr(`Font. Default: ${DEFAULT_FONT}.`), accent_color: sStr('Main colour, such as "#1F4E79". Not used with a template.'), overwrite: sBool('Allow replacing an existing file.', { default: false }),
  },
  ['path', 'slides'],
)

export const OFFICE_EDITOR_DEFINITION: ToolDefinition = toolDef(
  'OfficeEditor',
  'Change an existing .docx, .pptx or .xlsx and keep everything else about it: styles, headers, pictures, formulas. Word: replace, comment and insert_after, and with track_changes=true each change is a real redline the other side can accept or reject. PowerPoint: replace, delete_slides, order_slides. Excel: replace (text cells), set_cells and append_rows; formulas are worked out again and new errors are reported. Read the file first and copy `find` exactly, from within one paragraph or cell. Nothing is written unless every edit applies.',
  {
    path: sStr('The file to change.'), output_path: sStr('Where to save the result: a new name, or the same path with overwrite=true.'),
    edits: sArr(sObj({
      action: sEnum(['replace', 'comment', 'insert_after', 'set_cells', 'append_rows', 'delete_slides', 'order_slides']),
      find: sStr('replace, comment, insert_after: the exact words to act on.'), replace: sStr('replace: the new words; "" deletes them.'), all: sBool('replace: change every place, not just one.'),
      comment: sStr('comment, or with replace: the note to attach (Word).'), text: sStr('insert_after: new paragraphs, one per line, in the same style.'),
      sheet: sStr('Excel sheet name. Default: the first.'), cells: sRec('set_cells: such as {"B2": 1200, "C2": "=B2*1.2", "D2": null}. Looks are kept.'),
      rows: sArr(sArr({ type: ['string', 'number', 'boolean', 'null'] }), 'append_rows: rows to add below the data, above any totals. null copies the formula from the row above.'),
      slides: sArr(sInt(), 'delete_slides: slide numbers to remove. order_slides: slide numbers in their new order; the rest follow.'),
    }, ['action'])),
    track_changes: sBool('Word: record changes as tracked changes. Use it for contracts and other people\'s documents.', { default: false }), author: sStr('Word: name on changes and comments. Default: Xerxes.'),
    overwrite: sBool('Allow replacing an existing file.', { default: false }),
  },
  ['path', 'output_path', 'edits'],
)

export const OFFICE_TOOL_DEFINITIONS: readonly ToolDefinition[] = [DOCX_WRITER_DEFINITION, SLIDES_WRITER_DEFINITION, OFFICE_EDITOR_DEFINITION]
export const OFFICE_GUIDANCE = 'For Word files call DocxWriter, for PowerPoint SlidesWriter, and to change an existing Word, PowerPoint or Excel file OfficeEditor. Do not install Office packages (python-docx, python-pptx, openpyxl) or build these files by hand.'
const CAPS = Object.freeze({ concurrencySafe: false, defer: true, destructive: true, interruptBehavior: 'block', openWorld: false, readOnly: false } as const)

/** Register DocxWriter, SlidesWriter and OfficeEditor. They need nothing installed and work on every system. */
export function registerOfficeTools(registry: ToolRegistry, options: OfficeToolOptions): void {
  registry.register(DOCX_WRITER_DEFINITION, (inputs, _context, signal) => writeDocx(inputs, options, signal), 'default', CAPS, OFFICE_GUIDANCE)
  registry.register(SLIDES_WRITER_DEFINITION, inputs => writeSlides(inputs, options), 'default', CAPS)
  registry.register(OFFICE_EDITOR_DEFINITION, inputs => editFile(inputs, options), 'default', CAPS)
}

function outputPath(inputs: JsonObject, key: string, extensions: readonly string[]): string {
  const path = requiredString(inputs, key)
  if (!extensions.includes(extname(path).toLowerCase())) throw new ValidationError(key, `must end in ${extensions.join(' or ')}`, path)
  return path
}
function accentOf(inputs: JsonObject): string {
  const raw = optionalString(inputs, 'accent_color'), color = raw === undefined || !raw.trim() ? DEFAULT_ACCENT : hexColor(raw)
  if (color === undefined) throw new ValidationError('accent_color', 'must be a colour such as "#1F4E79"', raw)
  return color
}
const choice = <T extends string>(inputs: JsonObject, key: string, values: readonly T[], fallback: T): T => {
  const raw = (optionalString(inputs, key) ?? fallback).toLowerCase() as T
  if (!values.includes(raw)) throw new ValidationError(key, `must be one of ${values.join(', ')}`, raw)
  return raw
}
const listed = (warnings: readonly string[]): { readonly warnings?: string[] } => warnings.length ? { warnings: warnings.slice(0, MAX_LISTED) } : {}

async function writeDocx(inputs: JsonObject, options: OfficeToolOptions, signal?: AbortSignal): Promise<JsonObject> {
  const path = outputPath(inputs, 'path', ['.docx']), overwrite = optionalBoolean(inputs, 'overwrite', false)
  await assertWritable(path, 'path', overwrite, options)
  const source = await readDocumentSource(inputs, options), blocks: Block[] = source.kind === 'text'
    ? source.text.split(/\r?\n\s*\n/u).filter(p => p.trim()).map(p => ({ kind: 'paragraph', inlines: p.trim().split(/\r?\n/u).flatMap((line, i) => i ? [{ text: '', lineBreak: true }, { text: line }] : [{ text: line }]) }))
    : documentBlocks(source.text, source.kind)
  if (!blocks.length) throw new ValidationError('markdown', 'has nothing to put on a page')
  const { pictures, warnings } = await loadPictures(blockImages(blocks), source.baseDir, options)
  const opening = blocks[0]!, ownTitle = opening.kind === 'heading' && opening.level === 1 ? inlineText(opening.inlines) : undefined, given = optionalString(inputs, 'title')?.trim()
  const subtitle = optionalString(inputs, 'subtitle')?.trim(), header = optionalString(inputs, 'header')?.trim(), footer = optionalString(inputs, 'footer')?.trim(), title = given || ownTitle || basename(path, extname(path))
  // A document that opens with its own "# " title gets the title style once, not a second title above it.
  const repeats = ownTitle !== undefined && (!given || given.toLowerCase() === ownTitle.toLowerCase())
  const body = repeats ? blocks.slice(1) : blocks, look: DocxOptions = {
    title, author: optionalString(inputs, 'author')?.trim() ?? '', showTitle: Boolean(given) || repeats, pageNumbers: optionalBoolean(inputs, 'page_numbers', true),
    pageSize: choice(inputs, 'page_size', Object.keys(WORD_PAGES) as DocxOptions['pageSize'][], 'letter'), landscape: choice(inputs, 'orientation', ['portrait', 'landscape'], 'portrait') === 'landscape', margin: 1440,
    font: optionalString(inputs, 'font')?.trim() || DEFAULT_FONT, accent: accentOf(inputs), now: options.now?.() ?? new Date(),
    ...(subtitle ? { subtitle } : {}), ...(header ? { header } : {}), ...(footer ? { footer } : {}),
  }, bytes = buildDocx(body, pictures, look)
  await writeOfficeFile(path, 'path', bytes, overwrite, options)
  const length = await docxLength(body, pictures, look, options.length, signal)
  return { success: true, file_path: path, title, ...(length ? { about_pages: length.pages, last_page_used: `${Math.round(length.lastPage * 100)}%` } : {}), bytes: bytes.byteLength, images: pictures.size, ...listed(warnings) }
}

function parseChart(value: JsonValue, field: string): ChartSpec {
  if (!isJsonObject(value)) throw new ValidationError(field, 'must be an object with type, categories and series', value)
  const type = requiredString(value, 'type'), categories = value['categories'], series = value['series'], title = optionalString(value, 'title'), format = optionalString(value, 'format')
  if (!CHART_KINDS.includes(type as ChartKind)) throw new ValidationError(`${field}.type`, `must be one of ${CHART_KINDS.join(', ')}`, type)
  if (!Array.isArray(categories) || !categories.length || categories.length > MAX_POINTS) throw new ValidationError(`${field}.categories`, 'must be a list of labels', categories)
  if (!Array.isArray(series) || !series.length || series.length > 12) throw new ValidationError(`${field}.series`, 'must be a list of 1 to 12 series', series)
  return {
    kind: type as ChartKind, categories: categories.map(c => String(c ?? '')), ...(title ? { title } : {}), ...(format ? { format: FORMAT_NAMES[format.toLowerCase()] ?? format } : {}),
    series: series.map((s, i) => {
      const values = isJsonObject(s) ? s['values'] : undefined
      if (!isJsonObject(s) || !Array.isArray(values)) throw new ValidationError(`${field}.series[${i}]`, 'must have a name and values', s)
      if (values.length !== categories.length) throw new ValidationError(`${field}.series[${i}].values`, `has ${values.length} values for ${categories.length} categories`)
      return { name: optionalString(s, 'name') ?? `Series ${i + 1}`, values: values.map((v, n) => { if (v === null) return null; if (typeof v !== 'number' || !Number.isFinite(v)) throw new ValidationError(`${field}.series[${i}].values[${n}]`, 'must be a number', v); return v }) }
    }),
  }
}

function strings(value: JsonValue | undefined, field: string): string[] | undefined {
  if (value === undefined || value === null) return undefined
  if (typeof value === 'string') return value.split('\n').filter(l => l.trim())
  if (!Array.isArray(value) || value.some(v => typeof v !== 'string')) throw new ValidationError(field, 'must be a list of text', value)
  return value as string[]
}

function parseContent(value: JsonObject, field: string): SlideContent {
  const text = optionalString(value, 'text'), heading = optionalString(value, 'heading'), image = optionalString(value, 'image'), caption = optionalString(value, 'caption'), bullets = strings(value['bullets'], `${field}.bullets`), chart = value['chart'], table = value['table'], stats = value['stats'], quote = value['quote']
  const parsedTable = (): SlideContent['table'] => {
    if (!isJsonObject(table!) || !Array.isArray(table['columns']) || !Array.isArray(table['rows'])) throw new ValidationError(`${field}.table`, 'must have columns and rows', table)
    return { columns: table['columns'].map(c => String(c ?? '')), rows: table['rows'].map((r, i) => { if (!Array.isArray(r)) throw new ValidationError(`${field}.table.rows[${i}]`, 'must be a list of cells', r); return r.map(c => typeof c === 'number' ? c.toLocaleString('en-US', { maximumFractionDigits: 4 }) : String(c ?? '')) }) }
  }
  const parsedStats = (): SlideContent['stats'] => {
    if (!Array.isArray(stats) || stats.length > MAX_STATS) throw new ValidationError(`${field}.stats`, `must be a list of at most ${MAX_STATS} figures`)
    return stats.map((s, i) => { if (!isJsonObject(s)) throw new ValidationError(`${field}.stats[${i}]`, 'must have a value and a label', s); return { value: String(s['value'] ?? ''), label: String(s['label'] ?? '') } })
  }
  const by = quote && isJsonObject(quote) ? optionalString(quote, 'by') : undefined
  return {
    ...(heading ? { heading } : {}), ...(text ? { text } : {}), ...(bullets?.length ? { bullets } : {}), ...(image ? { image } : {}), ...(caption ? { caption } : {}),
    ...(chart ? { chart: parseChart(chart, `${field}.chart`) } : {}), ...(table ? { table: parsedTable()! } : {}), ...(stats ? { stats: parsedStats()! } : {}),
    ...(quote ? { quote: isJsonObject(quote) ? { text: requiredString(quote, 'text'), ...(by ? { by } : {}) } : { text: String(quote) } } : {}),
  }
}

function parseSlides(inputs: JsonObject, append: boolean): SlideSpec[] {
  const raw = inputs['slides']
  if (!Array.isArray(raw) || !raw.length || raw.length > MAX_SLIDES) throw new ValidationError('slides', `must be a list of 1 to ${MAX_SLIDES} slides`)
  return raw.map((entry, i): SlideSpec => {
    const field = `slides[${i}]`
    if (!isJsonObject(entry)) throw new ValidationError(field, 'must be an object with a title', entry)
    const content = parseContent(entry, field), columns = entry['columns'], subtitle = optionalString(entry, 'subtitle'), notes = optionalString(entry, 'notes'), source = optionalString(entry, 'source')
    if (columns !== undefined && columns !== null && (!Array.isArray(columns) || columns.length > MAX_COLUMNS)) throw new ValidationError(`${field}.columns`, `must be a list of at most ${MAX_COLUMNS} blocks`)
    const blocks = (columns as JsonValue[] | null | undefined)?.map((c, n) => { if (!isJsonObject(c)) throw new ValidationError(`${field}.columns[${n}]`, 'must be an object', c); return parseContent(c, `${field}.columns[${n}]`) })
    const bare = !blocks?.length && Object.keys(content).every(k => k === 'text'), layout = choice(entry, 'layout', ['title', 'section', 'content'], i === 0 && bare && !append ? 'title' : 'content')
    if (layout !== 'content' && !bare) throw new ValidationError(`${field}.layout`, `"${layout}" holds only a title and a subtitle; use "content" for this slide`, layout)
    return { ...content, layout, title: requiredText(entry, 'title'), ...(subtitle ? { subtitle } : {}), ...(blocks?.length ? { columns: blocks } : {}), ...(notes ? { notes } : {}), ...(source ? { source } : {}) }
  })
}

async function writeSlides(inputs: JsonObject, options: OfficeToolOptions): Promise<JsonObject> {
  const path = outputPath(inputs, 'path', ['.pptx']), overwrite = optionalBoolean(inputs, 'overwrite', false), template = optionalString(inputs, 'template_path'), append = optionalString(inputs, 'append_to')
  if (template && append) throw new ValidationError('template_path', 'cannot be used with append_to; new slides already take the look of the deck they join', template)
  const slides = parseSlides(inputs, Boolean(append))
  await assertWritable(path, 'path', overwrite, options)
  const { pictures, warnings } = await loadPictures(slides.flatMap(s => [s, ...(s.columns ?? [])]).flatMap(c => c.image ? [c.image] : []), undefined, options)
  const base = template || append, look = base ? await readInputFile(base, template ? 'template_path' : 'append_to', MAX_OFFICE_BYTES, options) : undefined
  const footer = optionalString(inputs, 'footer')?.trim(), title = optionalString(inputs, 'title')?.trim() || slides[0]!.title
  const deck = opened(base ?? path, template ? 'template_path' : 'append_to', () => buildDeck(slides, pictures, {
    title, author: optionalString(inputs, 'author')?.trim() ?? '', slideNumbers: optionalBoolean(inputs, 'slide_numbers', true), font: optionalString(inputs, 'font')?.trim() || DEFAULT_FONT, accent: accentOf(inputs),
    now: options.now?.() ?? new Date(), workbook: rows => buildXlsx([{ name: 'Data', rows }]).bytes, ...(footer ? { footer } : {}), ...(look ? { template: look, append: Boolean(append) } : {}),
  }))
  await writeOfficeFile(path, 'path', deck.bytes, overwrite, options)
  return { success: true, file_path: path, slides: slides.length, bytes: deck.bytes.byteLength, ...listed([...warnings, ...deck.warnings]) }
}

/** A damaged or password-protected file should say so, not show a reader's internals. */
function opened<T>(path: string, field: string, work: () => T): T {
  try { return work() }
  catch (error) { if (error instanceof UnsupportedOfficeZipError) throw new ValidationError(field, 'cannot be opened; it may be damaged, protected by a password, or an old .doc, .ppt or .xls file', path); throw error }
}

function parseEdits(inputs: JsonObject): OfficeEdit[] {
  const raw = inputs['edits']
  if (!Array.isArray(raw) || !raw.length || raw.length > MAX_EDITS) throw new ValidationError('edits', `must be a list of 1 to ${MAX_EDITS} changes`)
  return raw.map((entry, i): OfficeEdit => {
    const field = `edits[${i}]`
    if (!isJsonObject(entry)) throw new ValidationError(field, 'must be an object with an action', entry)
    const action = requiredString(entry, 'action'), sheet = optionalString(entry, 'sheet'), comment = optionalString(entry, 'comment'), scalar = (v: JsonValue, at: string): CellValue => { if (v !== null && typeof v === 'object') throw new ValidationError(at, 'must be text, a number, true, false or null', v); return v }
    switch (action) {
      case 'replace': return { action, find: requiredString(entry, 'find'), replace: requiredText(entry, 'replace'), all: optionalBoolean(entry, 'all', false), ...(comment ? { comment } : {}) }
      case 'comment': return { action, find: requiredString(entry, 'find'), comment: requiredString(entry, 'comment') }
      case 'insert_after': return { action, find: requiredString(entry, 'find'), text: requiredString(entry, 'text') }
      case 'set_cells': {
        const cells = entry['cells']
        if (!isJsonObject(cells!) || !Object.keys(cells).length) throw new ValidationError(`${field}.cells`, 'must be an object such as {"B2": 1200}', cells)
        return { action, cells: Object.fromEntries(Object.entries(cells).map(([k, v]) => [k, scalar(v!, `${field}.cells.${k}`)])), ...(sheet ? { sheet } : {}) }
      }
      case 'append_rows': {
        const rows = entry['rows']
        if (!Array.isArray(rows) || !rows.length || rows.some(r => !Array.isArray(r))) throw new ValidationError(`${field}.rows`, 'must be a list of rows', rows)
        return { action, rows: rows.map((r, n) => (r as JsonValue[]).map(v => scalar(v, `${field}.rows[${n}]`))), ...(sheet ? { sheet } : {}) }
      }
      case 'delete_slides': case 'order_slides': {
        const slides = entry['slides']
        if (!Array.isArray(slides) || slides.some(n => typeof n !== 'number')) throw new ValidationError(`${field}.slides`, 'must be a list of slide numbers', slides)
        return { action, slides: slides as number[] }
      }
      default: throw new ValidationError(`${field}.action`, `must be one of ${[...new Set(Object.values(EDIT_ACTIONS).flat())].join(', ')}`, action)
    }
  })
}

async function editFile(inputs: JsonObject, options: OfficeToolOptions): Promise<JsonObject> {
  const path = requiredString(inputs, 'path'), kind = extname(path).slice(1).toLowerCase(), overwrite = optionalBoolean(inputs, 'overwrite', false)
  if (!Object.hasOwn(EDIT_ACTIONS, kind)) throw new ValidationError('path', 'must be a .docx, .pptx or .xlsx file', path)
  const output = outputPath(inputs, 'output_path', [`.${kind}`]), edits = parseEdits(inputs), track = optionalBoolean(inputs, 'track_changes', false)
  if (track && kind !== 'docx') throw new ValidationError('track_changes', 'works only on Word files', path)
  await assertWritable(output, 'output_path', overwrite, options)
  const bytes = await readInputFile(path, 'path', MAX_OFFICE_BYTES, options)
  const done = opened(path, 'path', () => editOffice(kind as OfficeKind, bytes, edits, { track, author: optionalString(inputs, 'author')?.trim() || 'Xerxes', now: options.now?.() ?? new Date() }))
  await writeOfficeFile(output, 'output_path', done.bytes, overwrite, options)
  return {
    success: true, file_path: output, source: path, tracked: track, edits: done.results.map(r => ({ ...r })), bytes: done.bytes.byteLength,
    ...(done.problems.length ? { formula_problems: done.problems.slice(0, MAX_LISTED).map(p => ({ ...p })), formula_problem_count: done.problems.length } : {}),
  }
}
