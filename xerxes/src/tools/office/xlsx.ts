// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { CHART_TYPE, chartFrame, chartXml, type ChartKind } from './chart.js'
import { decodeXmlEntities } from '../../skills/powerpoint/xml.js'
import { calculate, columnName, columnNumber, dateOf, dateSerial, parseFormula, UnknownFormulaError, type CellValue, type FormulaSheet } from './formula.js'
import { addCoreProperties, OoxmlPackage, REL_NS, tint, xmlText } from './package.js'

export interface WorkbookChart { readonly kind: ChartKind; readonly data: string; readonly at: string; readonly title?: string; readonly format?: string }
export interface WorkbookSheet {
  readonly name: string; readonly rows: readonly (readonly CellValue[])[]
  /** The row holding column names, counted from 1. 0 is none; leave it out to have it recognised. */
  readonly headerRow?: number
  /** Ranges such as B2:B9 or C:C, each with a format name or an Excel format code. */
  readonly formats?: Readonly<Record<string, string>>
  /** Ranges in bold with a line above, for totals. */
  readonly totals?: readonly string[]
  /** Ranges holding assumptions a person may change, shown in blue as finance teams expect. */
  readonly inputs?: readonly string[]
  readonly widths?: Readonly<Record<string, number>>; readonly charts?: readonly WorkbookChart[]
}
export interface WorkbookOptions { readonly formulas?: boolean; readonly styled?: boolean; readonly now?: Date; readonly title?: string }
export interface WorkbookResult { readonly bytes: Uint8Array; readonly formulas: number; readonly problems: { readonly cell: string; readonly formula: string; readonly problem: string }[]; readonly warnings: string[] }

const MAIN_NS = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main', TYPE = 'application/vnd.openxmlformats-officedocument.spreadsheetml', BOOK = 'xl/workbook.xml'
const ACCENT = '1F4E79', SERIES = [ACCENT, 'E08A3C', '3F9C8E', 'A8425A', '8C7AB8', '7C8794']
export const FORMAT_NAMES: Readonly<Record<string, string>> = {
  integer: '#,##0', number: '#,##0.00', currency: '$#,##0', currency_cents: '$#,##0.00', percent: '0.0%', multiple: '0.0"x"', date: 'yyyy-mm-dd', text: '@',
}
/** Functions that reach other computers or programs. A formula using one is kept as plain text. */
const REACHES_OUT = /\b(?:WEBSERVICE|FILTERXML|RTD|CALL|REGISTER(?:\.ID)?|EXEC|IMAGE|SQL\.REQUEST|IMPORT(?:DATA|XML|HTML|FEED|RANGE)|STOCKHISTORY|CUBE\w+)\s*\(/iu
/** Newer functions carry a prefix inside the file; without it Excel shows #NAME?. */
const PREFIXED = /\b(CONCAT|TEXTJOIN|IFS|SWITCH|MAXIFS|MINIFS|XLOOKUP|XMATCH|IFNA|XOR|DAYS|NUMBERVALUE|LET|LAMBDA|UNIQUE|RANDARRAY|SEQUENCE|SORTBY|STDEV\.[SP]|VAR\.[SP]|RANK\.(?:EQ|AVG)|PERCENTILE\.(?:INC|EXC)|QUARTILE\.(?:INC|EXC)|CEILING\.MATH|FLOOR\.MATH|FORECAST\.LINEAR|NETWORKDAYS\.INTL)(?=\s*\()/giu
export const storedFormula = (formula: string): string => formula.replace(/^\s*=/u, '').split(/("(?:[^"]|"")*")/u).map((part, i) => i % 2 ? part : part.replace(PREFIXED, m => `_xlfn.${m.toUpperCase()}`).replace(/\b(FILTER|SORT)(?=\s*\()/giu, m => `_xlfn._xlws.${m.toUpperCase()}`)).join('')

/** The formula a cell some rows and columns away gets when this one is copied there. */
export const shiftFormula = (formula: string, rows: number, columns: number): string => formula.split(/("(?:[^"]|"")*"|'(?:[^']|'')+'!)/u).map((part, i) => i % 2 ? part
  : part.replace(/(?<![\p{L}\p{N}_.])(\$?)([A-Z]{1,3})(\$?)([1-9]\d*)(?![\p{L}\p{N}_(!])/gu, (_, fixColumn: string, letters: string, fixRow: string, row: string) => {
    const c = columnNumber(letters) - 1 + (fixColumn ? 0 : columns), r = Number(row) + (fixRow ? 0 : rows)
    return c < 0 || r < 1 ? '#REF!' : `${fixColumn}${columnName(c)}${fixRow}${r}`
  })).join('')

/** The fifteen digits a spreadsheet shows, without the noise binary arithmetic leaves after them. */
export const tidy = (value: number): number => Number(value.toPrecision(15))

/** The looks, by number, that show a cell's number as a date or a time. */
export function dateLooks(styles: string): ReadonlySet<number> {
  const custom = new Map([...styles.matchAll(/<(?:\w+:)?numFmt\b([^>]*)>/gu)].map(m => [Number(/\bnumFmtId="(\d+)"/u.exec(m[1]!)?.[1]), decodeXmlEntities(/\bformatCode="([^"]*)"/u.exec(m[1]!)?.[1] ?? '')] as const))
  const looks = /<(?:\w+:)?cellXfs\b[^>]*>([\s\S]*?)<\/(?:\w+:)?cellXfs>/u.exec(styles)?.[1] ?? '', out = new Set<number>()
  let i = 0
  for (const m of looks.matchAll(/<(?:\w+:)?xf\b([^>]*)>/gu)) {
    const id = Number(/\bnumFmtId="(\d+)"/u.exec(m[1]!)?.[1] ?? 0), code = custom.get(id)
    if (code === undefined ? (id >= 14 && id <= 22) || (id >= 27 && id <= 36) || (id >= 45 && id <= 47) || (id >= 50 && id <= 58) : isDateFormat(code)) out.add(i)
    i += 1
  }
  return out
}
/** A date as people and scripts write it: 2027-01-15, with the time when there is one. */
export function dateText(serial: number): string {
  const minutes = Math.round((serial - Math.floor(serial)) * 1440), day = Math.floor(serial) + (minutes === 1440 ? 1 : 0), time = minutes % 1440
  const clock = `${String(Math.floor(time / 60)).padStart(2, '0')}:${String(time % 60).padStart(2, '0')}`
  return day < 1 ? clock : dateOf(day).toISOString().slice(0, 10) + (time ? ` ${clock}` : '')
}

/**
 * The same formula after rows were put in below row `last`: what moved down is followed, and a range that ended on
 * that row takes the new ones in. `row` is where the formula stands, 0 when it is on another sheet or in a chart.
 */
export const makeRoom = (formula: string, move: { readonly sheet: string; readonly last: number; readonly added: number }, here: boolean, row: number): string => formula.split(/("(?:[^"]|"")*")/u).map((part, i) => i % 2 ? part
  : part.replace(/(?:('(?:[^']|'')+'|(?<![\p{L}\p{N}_.])[\p{L}_][\p{L}\p{N}_.]*)!)?(?<![\p{L}\p{N}_.])(\$?[A-Z]{1,3}\$?)([1-9]\d*)(?::(\$?[A-Z]{1,3}\$?)([1-9]\d*))?(?![\p{L}\p{N}_(!])/gu, (whole, name: string | undefined, c1: string, r1: string, c2: string | undefined, r2: string | undefined) => {
    const sheet = name?.replace(/^'|'$/gu, '').replaceAll("''", "'")
    if (sheet === undefined ? !here : sheet.toLowerCase() !== move.sheet.toLowerCase()) return whole
    const { last, added } = move, down = (r: number): number => r > last ? r + added : r, a = Number(r1), prefix = name === undefined ? '' : `${name}!`
    if (c2 === undefined) return `${prefix}${c1}${down(a)}`
    const b = Number(r2), own = here && row > 0 && row <= last, grows = b === last && (own ? a < b && b !== row : a < b || (here && row > last))
    return `${prefix}${c1}${down(a)}:${c2}${grows ? b + added : down(b)}`
  })).join('')

interface Area { readonly r1: number; readonly c1: number; readonly r2: number; readonly c2: number }
/** Read a range such as B2, B2:D9, C:C or 4:4. */
export function parseArea(text: string, rows: number, columns: number): Area | undefined {
  const m = /^([A-Z]{1,3})?([1-9]\d*)?(?::([A-Z]{1,3})?([1-9]\d*)?)?$/iu.exec(text.replaceAll('$', '').trim())
  if (!m || (!m[1] && !m[2])) return undefined
  const c1 = m[1] ? columnNumber(m[1]) - 1 : 0, r1 = m[2] ? Number(m[2]) - 1 : 0
  const c2 = m[3] ? columnNumber(m[3]) - 1 : m[1] ? c1 : columns - 1, r2 = m[4] ? Number(m[4]) - 1 : m[2] && (m[1] || !text.includes(':')) ? r1 : rows - 1
  return { r1: Math.min(r1, r2), c1: Math.min(c1, c2), r2: Math.max(r1, r2), c2: Math.max(c1, c2) }
}
const inside = (areas: readonly Area[], r: number, c: number): boolean => areas.some(a => r >= a.r1 && r <= a.r2 && c >= a.c1 && c <= a.c2)

/** Cell looks, each combination stored once. */
class Styles {
  private readonly formats = new Map<string, number>(); private readonly looks = new Map<string, number>([['', 0]])
  private readonly cells: string[] = ['<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>']
  look(kind: { readonly header?: boolean; readonly title?: boolean; readonly total?: boolean; readonly input?: boolean; readonly wrap?: boolean; readonly right?: boolean; readonly format?: string }): number {
    const code = kind.format === 'General' ? undefined : kind.format, key = [kind.header, kind.total, kind.input, kind.wrap, kind.right, kind.title].map(v => v ? '1' : '').join(',') + (code ?? '')
    if (key === ',,,,,') return 0
    const known = this.looks.get(key)
    if (known !== undefined) return known
    if (code !== undefined && !this.formats.has(code)) this.formats.set(code, 164 + this.formats.size)
    const font = kind.header ? 2 : kind.title ? 1 : kind.total ? (kind.input ? 4 : 1) : kind.input ? 3 : 0, fill = kind.header ? 2 : 0, border = kind.header ? 2 : kind.total ? 1 : 0, format = code === undefined ? 0 : this.formats.get(code)!
    const align = kind.wrap || kind.header || kind.right ? `<alignment${kind.right ? ' horizontal="right"' : ''}${kind.header ? ' vertical="center"' : kind.wrap ? ' vertical="top"' : ''}${kind.wrap || kind.header ? ' wrapText="1"' : ''}/>` : ''
    this.cells.push(`<xf numFmtId="${format}" fontId="${font}" fillId="${fill}" borderId="${border}" xfId="0"${format ? ' applyNumberFormat="1"' : ''}${font ? ' applyFont="1"' : ''}${fill ? ' applyFill="1"' : ''}${border ? ' applyBorder="1"' : ''}${align ? ` applyAlignment="1">${align}</xf>` : '/>'}`)
    this.looks.set(key, this.cells.length - 1)
    return this.cells.length - 1
  }
  xml(): string {
    const font = (more: string, color = ''): string => `<font>${more}<sz val="11"/>${color ? `<color rgb="FF${color}"/>` : ''}<name val="Calibri"/></font>`, edge = (side: string, style: string, color: string): string => `<${side} style="${style}"><color rgb="FF${color}"/></${side}>`
    return `<styleSheet xmlns="${MAIN_NS}">${this.formats.size ? `<numFmts count="${this.formats.size}">${[...this.formats].map(([code, id]) => `<numFmt numFmtId="${id}" formatCode="${xmlText(code)}"/>`).join('')}</numFmts>` : ''}<fonts count="5">${font('')}${font('<b/>')}${font('<b/>', ACCENT)}${font('', '0000FF')}${font('<b/>', '0000FF')}</fonts><fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FF${tint(ACCENT, 0.88)}"/><bgColor indexed="64"/></patternFill></fill></fills><borders count="3"><border><left/><right/><top/><bottom/><diagonal/></border><border><left/><right/>${edge('top', 'thin', '7F7F7F')}<bottom/><diagonal/></border><border><left/><right/><top/>${edge('bottom', 'thin', ACCENT)}<diagonal/></border></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="${this.cells.length}">${this.cells.join('')}</cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>`
  }
}

const isFormula = (cell: CellValue): cell is string => typeof cell === 'string' && cell.startsWith('=') && cell.length > 1
const isDateFormat = (code: string): boolean => /[ymd]/iu.test(code.replace(/"[^"]*"|\[[^\]]*\]/gu, '')) && !/[0#]/u.test(code.replace(/"[^"]*"/gu, ''))

function findHeader(sheet: WorkbookSheet): number {
  if (sheet.headerRow !== undefined) return sheet.headerRow - 1
  const row = sheet.rows[0]
  return row && sheet.rows.length > 1 && row.length > 1 && typeof row[0] === 'string' && row.every(c => typeof c === 'string' ? c.trim() !== '' && !c.startsWith('=') : typeof c === 'number' && Number.isInteger(c) && c >= 1900 && c <= 2100) ? 0 : -1
}

/** Build a workbook. Formulas are worked out as it is written, so previews and other readers see results, not blanks. */
export function buildXlsx(sheets: readonly WorkbookSheet[], options: WorkbookOptions = {}): WorkbookResult {
  const pkg = new OoxmlPackage(), styles = new Styles(), shared: string[] = [], sharedIndex = new Map<string, number>(), warnings: string[] = [], problems: WorkbookResult['problems'] = []
  let sharedRefs = 0, formulas = 0, recalculate = false
  const intern = (v: string): number => { sharedRefs += 1; const hit = sharedIndex.get(v); if (hit !== undefined) return hit; sharedIndex.set(v, shared.length); shared.push(v); return shared.length - 1 }
  const width = (s: WorkbookSheet): number => s.rows.reduce((w, r) => Math.max(w, r.length), 0)

  // Formats first: a date typed as text in a date column becomes a real date before anything is worked out.
  const plans = sheets.map(sheet => {
    const columns = width(sheet), area = (t: string): Area[] => { const a = parseArea(t, sheet.rows.length, columns); if (!a) warnings.push(`${sheet.name}: "${t}" is not a range such as B2:B9`); return a ? [a] : [] }
    const formats = Object.entries(sheet.formats ?? {}).flatMap(([range, name]) => area(range).map(a => ({ a, code: FORMAT_NAMES[name.toLowerCase()] ?? name })))
    const formatAt = (r: number, c: number): string | undefined => formats.findLast(f => inside([f.a], r, c))?.code
    const rows = sheet.rows.map((row, r) => row.map((cell, c) => { if (typeof cell !== 'string') return cell; const code = formats.length ? formatAt(r, c) : undefined; return code !== undefined && isDateFormat(code) ? dateSerial(cell) ?? cell : cell }))
    return { sheet, columns, rows, formatAt, header: options.styled ? findHeader(sheet) : -1, totals: (sheet.totals ?? []).flatMap(area), inputs: (sheet.inputs ?? []).flatMap(area) }
  })
  const model: FormulaSheet[] = plans.map(p => ({ name: p.sheet.name, rows: p.rows.length, columns: p.columns, cell: (r, c) => p.rows[r]?.[c] ?? null }))
  const result = calculate(model, options.now ?? new Date())
  const shownAt = (p: (typeof plans)[number], r: number, c: number): CellValue => { const v = p.rows[r]?.[c] ?? null; return options.formulas && isFormula(v) ? result(p.sheet.name, r, c).value ?? null : v }

  plans.forEach((plan, si) => {
    const { sheet, rows, columns } = plan, part = `xl/worksheets/sheet${si + 1}.xml`, rowXml: string[] = [], widths = Array.from({ length: columns }, () => 0)
    rows.forEach((row, r) => {
      const cells: string[] = [], header = r === plan.header
      row.forEach((cell, c) => {
        const total = plan.totals.length > 0 && inside(plan.totals, r, c)
        if (cell === null && !total) return
        const ref = `${columnName(c)}${r + 1}`, long = typeof cell === 'string' && !cell.startsWith('=') && (cell.length > 60 || cell.includes('\n'))
        const format = plan.formatAt(r, c), style = styles.look({ header, total, title: r < plan.header && row.filter(v => v !== null && v !== '').length === 1, input: !header && plan.inputs.length > 0 && inside(plan.inputs, r, c), wrap: Boolean(options.styled) && long, right: header && rows.slice(r + 1, r + 12).some((_, i) => typeof shownAt(plan, r + 1 + i, c) === 'number'), ...(format === undefined || header ? {} : { format }) })
        const s = style ? ` s="${style}"` : ''
        let shown: CellValue = cell, xml: string | undefined
        if (options.formulas && isFormula(cell)) {
          const refused = refusedFormula(cell)
          if (refused === undefined) {
            const { value, error, unknown } = result(sheet.name, r, c), f = `<f>${xmlText(storedFormula(cell))}</f>`
            formulas += 1; shown = value ?? null
            if (error !== undefined) problems.push({ cell: `${sheet.name}!${ref}`, formula: cell, problem: error })
            if (unknown !== undefined) { recalculate = true; if (unknown === 'refers to itself') problems.push({ cell: `${sheet.name}!${ref}`, formula: cell, problem: unknown }); else warnings.push(`${sheet.name}!${ref} ${unknown}; Excel works it out when the file is opened`) }
            xml = error !== undefined ? `<c r="${ref}"${s} t="e">${f}<v>${error}</v></c>` : typeof value === 'string' ? `<c r="${ref}"${s} t="str">${f}<v>${xmlText(value)}</v></c>` : typeof value === 'boolean' ? `<c r="${ref}"${s} t="b">${f}<v>${value ? 1 : 0}</v></c>` : `<c r="${ref}"${s}>${f}${typeof value === 'number' ? `<v>${tidy(value)}</v>` : ''}</c>`
          } else problems.push({ cell: `${sheet.name}!${ref}`, formula: cell, problem: refused })
        }
        xml ??= cell === null ? `<c r="${ref}"${s}/>` : typeof cell === 'string' ? `<c r="${ref}"${s} t="s"><v>${intern(cell)}</v></c>` : typeof cell === 'boolean' ? `<c r="${ref}"${s} t="b"><v>${cell ? 1 : 0}</v></c>` : `<c r="${ref}"${s}><v>${String(cell)}</v></c>`
        cells.push(xml)
        // A title above the table may run over its neighbours; it should not widen the first column.
        if (!(typeof cell === 'string' && row.filter(v => v !== null && v !== '').length === 1)) widths[c] = Math.max(widths[c]!, shownLength(shown, format) * (header || total ? 1.12 : 1))
      })
      if (cells.length) rowXml.push(`<row r="${r + 1}">${cells.join('')}</row>`)
    })
    const drawing = sheet.charts?.length ? addCharts(pkg, plan, part, warnings, (r, c) => shownAt(plan, r, c)) : ''
    const wide = columns && options.styled ? `<cols>${widths.map((w, c) => `<col min="${c + 1}" max="${c + 1}" width="${sheet.widths?.[columnName(c)] ?? Math.round(Math.max(9, Math.min(60, w + 2.5)) * 10) / 10}" customWidth="1"/>`).join('')}</cols>` : ''
    const freeze = plan.header >= 0 && rows.length > plan.header + 1 ? `<pane ySplit="${plan.header + 1}" topLeftCell="A${plan.header + 2}" activePane="bottomLeft" state="frozen"/><selection pane="bottomLeft"/>` : ''
    const view = options.styled ? `<sheetViews><sheetView${si === 0 ? ' tabSelected="1"' : ''} workbookViewId="0">${freeze}</sheetView></sheetViews>` : ''
    pkg.xml(part, `<worksheet xmlns="${MAIN_NS}" xmlns:r="${REL_NS}">${options.styled ? '<sheetPr><pageSetUpPr fitToPage="1"/></sheetPr>' : ''}${columns ? `<dimension ref="A1:${columnName(columns - 1)}${rows.length}"/>` : ''}${view}${wide}<sheetData>${rowXml.join('')}</sheetData>${options.styled ? `<pageMargins left="0.5" right="0.5" top="0.6" bottom="0.6" header="0.3" footer="0.3"/><pageSetup orientation="${columns > 6 ? 'landscape' : 'portrait'}" fitToHeight="0"/>` : ''}${drawing}</worksheet>`, `${TYPE}.worksheet+xml`)
    pkg.relate(BOOK, 'worksheet', part)
  })

  pkg.xml('xl/sharedStrings.xml', `<sst xmlns="${MAIN_NS}" count="${sharedRefs}" uniqueCount="${shared.length}">${shared.map(v => `<si><t${v !== v.trim() || v.includes('\n') ? ' xml:space="preserve"' : ''}>${xmlText(v)}</t></si>`).join('')}</sst>`, `${TYPE}.sharedStrings+xml`)
  pkg.xml('xl/styles.xml', styles.xml(), `${TYPE}.styles+xml`)
  pkg.relate(BOOK, 'styles', 'xl/styles.xml')
  pkg.relate(BOOK, 'sharedStrings', 'xl/sharedStrings.xml')
  pkg.xml(BOOK, `<workbook xmlns="${MAIN_NS}" xmlns:r="${REL_NS}">${options.styled ? '<bookViews><workbookView/></bookViews>' : ''}<sheets>${sheets.map((s, i) => `<sheet name="${xmlText(s.name)}" sheetId="${i + 1}" r:id="${pkg.relate(BOOK, 'worksheet', `xl/worksheets/sheet${i + 1}.xml`)}"/>`).join('')}</sheets>${formulas ? `<calcPr calcId="191029"${recalculate ? ' fullCalcOnLoad="1"' : ''}/>` : ''}</workbook>`, `${TYPE}.sheet.main+xml`)
  pkg.relate('', 'officeDocument', BOOK)
  if (options.title) addCoreProperties(pkg, options.title, '', options.now ?? new Date())
  return { bytes: pkg.bytes(), formulas, problems, warnings }
}

/** Why a formula may not go into a file: it reaches other computers or programs, or it is not a formula. */
export const refusedFormula = (formula: string): string | undefined => REACHES_OUT.test(formula) ? 'reaches outside the workbook, so it was stored as text' : unreadable(formula)
function unreadable(formula: string): string | undefined {
  try { parseFormula(formula); return undefined }
  catch (error) { if (error instanceof UnknownFormulaError) return `${error.message}, so it was stored as text`; throw error }
}

function shownLength(value: CellValue, format: string | undefined): number {
  if (value === null) return 0
  if (typeof value === 'number') {
    if (format && isDateFormat(format)) return 11
    const decimals = /\.(0+)/u.exec(format ?? '')?.[1]?.length ?? (format ? 0 : Math.min(4, (String(value).split('.')[1] ?? '').length)), whole = Math.trunc(Math.abs(value) * (format?.includes('%') ? 100 : 1)).toLocaleString('en-US').length
    return whole + (decimals ? decimals + 1 : 0) + (value < 0 ? 2 : 0) + (format && /[$€£%x]/u.test(format) ? 1 : 0)
  }
  return typeof value === 'boolean' ? 5 : Math.max(...value.split('\n').map(line => line.length))
}

function addCharts(pkg: OoxmlPackage, plan: { readonly sheet: WorkbookSheet; readonly rows: readonly (readonly CellValue[])[]; readonly columns: number }, part: string, warnings: string[], shown: (r: number, c: number) => CellValue): string {
  const drawing = pkg.freshName('xl/drawings/drawing', '.xml'), anchors: string[] = [], quoted = `'${plan.sheet.name.replaceAll("'", "''")}'`
  for (const spec of plan.sheet.charts ?? []) {
    const area = parseArea(spec.data, plan.rows.length, plan.columns), spot = parseArea(spec.at, MAX_AT, MAX_AT)
    if (!area || !spot || area.c2 <= area.c1 || area.r2 <= area.r1) { warnings.push(`${plan.sheet.name}: the chart was left out; its data must be a range with names in the first row and column, such as A1:C9`); continue }
    const text = (r: number, c: number): string => { const v = shown(r, c); return v === null ? '' : String(v) }, at = (r: number, c: number): string => `$${columnName(c)}$${r + 1}`
    const rows = Array.from({ length: area.r2 - area.r1 }, (_, i) => area.r1 + 1 + i), columns = Array.from({ length: area.c2 - area.c1 }, (_, i) => area.c1 + 1 + i), chart = pkg.freshName('xl/charts/chart', '.xml'), n = anchors.length + 1
    pkg.xml(chart, chartXml({
      kind: spec.kind, categories: rows.map(r => text(r, area.c1)), series: columns.map(c => ({ name: text(area.r1, c), values: rows.map(r => { const v = shown(r, c); return typeof v === 'number' ? v : null }) })),
      ...(spec.title === undefined ? {} : { title: spec.title }), ...(spec.format === undefined ? {} : { format: FORMAT_NAMES[spec.format.toLowerCase()] ?? spec.format }),
    }, { categories: `${quoted}!${at(area.r1 + 1, area.c1)}:${at(area.r2, area.c1)}`, name: i => `${quoted}!${at(area.r1, columns[i]!)}`, values: i => `${quoted}!${at(area.r1 + 1, columns[i]!)}:${at(area.r2, columns[i]!)}` },
      { fill: i => `<a:srgbClr val="${SERIES[i % SERIES.length]}"/>`, ink: '<a:srgbClr val="404040"/>', line: '<a:srgbClr val="D9D9D9"/>', size: 900 }), CHART_TYPE)
    anchors.push(`<xdr:oneCellAnchor><xdr:from><xdr:col>${spot.c1}</xdr:col><xdr:colOff>0</xdr:colOff><xdr:row>${spot.r1}</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:from><xdr:ext cx="5486400" cy="2926080"/><xdr:graphicFrame macro=""><xdr:nvGraphicFramePr><xdr:cNvPr id="${n + 1}" name="Chart ${n}" descr="${xmlText(spec.title ?? `Chart ${n}`)}"/><xdr:cNvGraphicFramePr/></xdr:nvGraphicFramePr><xdr:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/></xdr:xfrm>${chartFrame(pkg.relate(drawing, 'chart', chart))}</xdr:graphicFrame><xdr:clientData/></xdr:oneCellAnchor>`)
  }
  if (!anchors.length) return ''
  pkg.xml(drawing, `<xdr:wsDr xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">${anchors.join('')}</xdr:wsDr>`, 'application/vnd.openxmlformats-officedocument.drawing+xml')
  return `<drawing r:id="${pkg.relate(part, 'drawing', drawing)}"/>`
}
const MAX_AT = 10_000
