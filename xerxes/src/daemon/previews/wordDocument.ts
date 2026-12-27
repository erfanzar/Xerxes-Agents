// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { relationshipTargetPartName } from '../../skills/powerpoint/package.js'
import { decodeXmlEntities, parseOoxmlRelationships } from '../../skills/powerpoint/xml.js'
import type { OfficeZipReader } from '../../skills/powerpoint/zip.js'
import { capCell, DOCUMENT_LIMITS, PREVIEW_PART_LIMIT, type DocumentLimits } from './limits.js'
import { childElement, childElements, descend, ownText, parseXmlTree, type XmlNode } from './xmlTree.js'

export interface DocumentRun { readonly text: string; readonly bold?: true; readonly italic?: true; readonly underline?: true }
export type DocumentBlock =
  | { readonly type: 'heading'; readonly level: number; readonly text: string }
  | { readonly type: 'paragraph'; readonly runs: DocumentRun[] }
  | { readonly type: 'list_item'; readonly ordered: boolean; readonly level: number; readonly marker: string; readonly runs: DocumentRun[] }
  | { readonly type: 'table'; readonly rows: string[][] }
export interface DocumentPreview { readonly blocks: DocumentBlock[]; readonly truncated: boolean }
export class DocumentFormatError extends Error {
  constructor(message: string) { super(message); this.name = 'DocumentFormatError' }
}

interface Style {
  readonly name: string; readonly basedOn?: string; readonly outline?: number
  readonly numbering?: { readonly id: string; readonly level?: number }; readonly bold?: boolean; readonly italic?: boolean
}
interface Level { readonly format: string; readonly text?: string; readonly start: number }
interface Numbering {
  readonly levels: ReadonlyMap<string, ReadonlyMap<number, Level>>
  readonly instances: ReadonlyMap<string, { readonly abstract: string; readonly starts: ReadonlyMap<number, number> }>
}

const UTF8 = new TextDecoder(), OFF = new Set(['0', 'false', 'off', 'none']), BULLETS = ['•', '◦', '▪']
const ROMAN: readonly [number, string][] = [[1000, 'm'], [900, 'cm'], [500, 'd'], [400, 'cd'], [100, 'c'], [90, 'xc'], [50, 'l'], [40, 'xl'], [10, 'x'], [9, 'ix'], [5, 'v'], [4, 'iv'], [1, 'i']]
const RUN_CONTAINERS = new Set(['hyperlink', 'ins', 'smartTag', 'customXml', 'fldSimple', 'bdo', 'dir', 'moveTo', 'sdtContent', 'sdt'])

const val = (n: XmlNode | undefined) => n?.attributes.val
const childVal = (n: XmlNode | undefined, name: string) => val(childElement(n, name))
const toggle = (n: XmlNode | undefined, name: string) => { const c = childElement(n, name); return c ? val(c) === undefined || !OFF.has(val(c)!.toLowerCase()) : undefined }
const toInt = (v: string | undefined) => { const n = v === undefined ? Number.NaN : Number.parseInt(v, 10); return Number.isFinite(n) ? n : undefined }
const plain = (runs: readonly DocumentRun[]) => runs.map(r => r.text).join('')
const readTree = (zip: OfficeZipReader, part: string | undefined, limit: number) => {
  const bytes = part === undefined ? undefined : zip.read(part, limit)
  return bytes === undefined ? undefined : parseXmlTree(UTF8.decode(bytes))
}

function partsByType(zip: OfficeZipReader, part: string, limit: number): Map<string, string> {
  const slash = part.lastIndexOf('/'), rels = `${part.slice(0, slash + 1)}_rels/${part.slice(slash + 1)}.rels`
  const bytes = zip.read(rels, limit), out = new Map<string, string>()
  if (bytes === undefined) return out
  for (const rel of parseOoxmlRelationships(UTF8.decode(bytes))) {
    if (rel.targetMode?.toLowerCase() === 'external') continue
    const type = rel.type.slice(rel.type.lastIndexOf('/') + 1)
    try { if (!out.has(type)) out.set(type, relationshipTargetPartName(rels, decodeXmlEntities(rel.target))) } catch { /* ignore external */ }
  }
  return out
}

function readStyles(tree: XmlNode | undefined): Map<string, Style> {
  const styles = new Map<string, Style>()
  for (const s of childElements(childElement(tree, 'styles'), 'style')) {
    const id = s.attributes.styleId
    if (!id) continue
    const pPr = childElement(s, 'pPr'), numPr = childElement(pPr, 'numPr'), rPr = childElement(s, 'rPr')
    const numId = childVal(numPr, 'numId'), basedOn = childVal(s, 'basedOn'), outline = toInt(childVal(pPr, 'outlineLvl'))
    const level = toInt(childVal(numPr, 'ilvl')), bold = toggle(rPr, 'b'), italic = toggle(rPr, 'i')
    styles.set(id, {
      name: (childVal(s, 'name') ?? id).toLowerCase(),
      ...(basedOn ? { basedOn } : {}), ...(outline === undefined ? {} : { outline }),
      ...(numId ? { numbering: { id: numId, ...(level === undefined ? {} : { level }) } } : {}),
      ...(bold === undefined ? {} : { bold }), ...(italic === undefined ? {} : { italic }),
    })
  }
  return styles
}

function readNumbering(tree: XmlNode | undefined): Numbering {
  const root = childElement(tree, 'numbering'), levels = new Map<string, Map<number, Level>>()
  const instances = new Map<string, { abstract: string; starts: Map<number, number> }>()
  for (const abs of childElements(root, 'abstractNum')) {
    const id = abs.attributes.abstractNumId
    if (id === undefined) continue
    const byLevel = new Map<number, Level>()
    for (const lvl of childElements(abs, 'lvl')) {
      const idx = toInt(lvl.attributes.ilvl), text = childVal(lvl, 'lvlText')
      if (idx !== undefined) byLevel.set(idx, { format: childVal(lvl, 'numFmt') ?? 'decimal', start: toInt(childVal(lvl, 'start')) ?? 1, ...(text === undefined ? {} : { text }) })
    }
    levels.set(id, byLevel)
  }
  for (const num of childElements(root, 'num')) {
    const id = num.attributes.numId, abstract = childVal(num, 'abstractNumId')
    if (id === undefined || abstract === undefined) continue
    const starts = new Map<number, number>()
    for (const ov of childElements(num, 'lvlOverride')) {
      const idx = toInt(ov.attributes.ilvl), start = toInt(childVal(ov, 'startOverride'))
      if (idx !== undefined && start !== undefined) starts.set(idx, start)
    }
    instances.set(id, { abstract, starts })
  }
  return { levels, instances }
}

function* styleChain(styles: ReadonlyMap<string, Style>, id: string | undefined): Generator<[string, Style | undefined]> {
  const seen = new Set<string>()
  for (let cur = id; cur && !seen.has(cur) && seen.size < 16; cur = styles.get(cur)?.basedOn) { seen.add(cur); yield [cur, styles.get(cur)] }
}

function headingLevel(styles: ReadonlyMap<string, Style>, styleId: string | undefined, direct: number | undefined): number | undefined {
  if (direct !== undefined) return direct >= 0 && direct < 6 ? direct + 1 : undefined
  for (const [id, style] of styleChain(styles, styleId)) {
    const name = style?.name ?? id.toLowerCase(), named = /^heading\s*([1-9])$/.exec(name)?.[1]
    if (named) return Math.min(6, Number(named))
    if (name === 'title') return 1
    if (style?.outline !== undefined) return style.outline >= 0 && style.outline < 6 ? style.outline + 1 : undefined
  }
  return undefined
}

function formatCounter(value: number, format: string): string {
  if (format === 'lowerLetter' || format === 'upperLetter') {
    const i = Math.max(1, value) - 1, s = String.fromCharCode(97 + (i % 26)).repeat(Math.floor(i / 26) + 1)
    return format === 'upperLetter' ? s.toUpperCase() : s
  }
  if (format === 'lowerRoman' || format === 'upperRoman') {
    let out = '', rest = Math.max(1, Math.min(3999, value))
    for (const [amount, chars] of ROMAN) while (rest >= amount) { out += chars; rest -= amount }
    return format === 'upperRoman' ? out.toUpperCase() : out
  }
  return format === 'decimalZero' ? String(value).padStart(2, '0') : String(value)
}

function createListMarkers(numbering: Numbering) {
  const counters = new Map<string, number[]>()
  return (numId: string, level: number): { ordered: boolean; marker: string } => {
    const inst = numbering.instances.get(numId), lvls = inst ? numbering.levels.get(inst.abstract) : undefined
    const def = (i: number): Level => lvls?.get(i) ?? { format: i === 0 ? 'decimal' : 'bullet', start: 1 }
    const start = (i: number): number => inst?.starts.get(i) ?? def(i).start
    const own = def(level)
    if (own.format === 'bullet' || own.format === 'none') return { ordered: false, marker: own.format === 'none' ? '' : BULLETS[level % BULLETS.length]! }
    const values = counters.get(numId) ?? []
    for (let i = 0; i < level; i += 1) values[i] ??= start(i)
    values[level] = values[level] === undefined ? start(level) : values[level]! + 1
    values.length = level + 1
    counters.set(numId, values)
    const marker = (own.text ?? `%${level + 1}.`).replace(/%([1-9])/g, (_, d: string) => formatCounter(values[Number(d) - 1] ?? start(Number(d) - 1), def(Number(d) - 1).format))
    return { ordered: true, marker }
  }
}

function* contentOf(node: XmlNode): Generator<XmlNode> {
  for (const child of childElements(node)) {
    if (child.name === 'sdt') { const c = childElement(child, 'sdtContent'); if (c) yield* contentOf(c) }
    else if (child.name === 'customXml' || child.name === 'smartTag') yield* contentOf(child)
    else yield child
  }
}

function paragraphRuns(paragraph: XmlNode, styles: ReadonlyMap<string, Style>): DocumentRun[] {
  const runs: DocumentRun[] = []
  const visit = (node: XmlNode): void => {
    for (const child of childElements(node)) {
      if (child.name === 'r') {
        const rPr = childElement(child, 'rPr')
        if (toggle(rPr, 'vanish') === true) continue
        let text = ''
        for (const c of childElements(child)) {
          text += c.name === 't' ? ownText(c) : c.name === 'tab' || c.name === 'ptab' ? '\t' : c.name === 'br' || c.name === 'cr' ? '\n' : c.name === 'noBreakHyphen' ? '-' : ''
        }
        if (!text) continue
        let bold = toggle(rPr, 'b'), italic = toggle(rPr, 'i')
        for (const [, s] of styleChain(styles, childVal(rPr, 'rStyle'))) { bold ??= s?.bold; italic ??= s?.italic }
        const u = childElement(rPr, 'u')
        const run: DocumentRun = { text, ...(bold === true ? { bold: true } : {}), ...(italic === true ? { italic: true } : {}), ...(u !== undefined && val(u) !== 'none' ? { underline: true } : {}) }
        const last = runs.at(-1)
        if (last && last.bold === run.bold && last.italic === run.italic && last.underline === run.underline) runs[runs.length - 1] = { ...last, text: last.text + text }
        else runs.push(run)
      } else if (RUN_CONTAINERS.has(child.name)) visit(child)
    }
  }
  visit(paragraph)
  return runs
}

function tableRows(table: XmlNode, styles: ReadonlyMap<string, Style>, maxRows: number, maxColumns: number): string[][] {
  const rows: string[][] = []
  for (const row of contentOf(table)) {
    if (row.name !== 'tr') continue
    if (rows.length >= maxRows) break
    const cells: string[] = []
    for (const cell of contentOf(row)) {
      if (cell.name !== 'tc') continue
      const lines = [...contentOf(cell)].flatMap(c =>
        c.name === 'p' ? [plain(paragraphRuns(c, styles))] : c.name === 'tbl' ? [tableRows(c, styles, 50, 20).map(r => r.join(' | ')).join('\n')] : [],
      )
      cells.push(lines.join('\n').replace(/\n{3,}/g, '\n\n').trim())
      for (let extra = 1, span = toInt(val(descend(cell, 'tcPr', 'gridSpan'))) ?? 1; extra < Math.min(span, maxColumns); extra += 1) cells.push('')
    }
    rows.push(cells.slice(0, maxColumns))
  }
  const width = Math.max(0, ...rows.map(r => r.length))
  return rows.map(r => r.length < width ? [...r, ...Array<string>(width - r.length).fill('')] : r)
}

function paragraphBlock(paragraph: XmlNode, styles: ReadonlyMap<string, Style>, listMarker: ReturnType<typeof createListMarkers>): DocumentBlock | undefined {
  const pPr = childElement(paragraph, 'pPr'), styleId = childVal(pPr, 'pStyle')
  const runs = paragraphRuns(paragraph, styles), text = plain(runs)
  if (!text.trim()) return undefined
  const level = headingLevel(styles, styleId, toInt(childVal(pPr, 'outlineLvl')))
  if (level !== undefined) return { type: 'heading', level, text: text.replace(/\s+/g, ' ').trim() }
  const numPr = childElement(pPr, 'numPr')
  let numId = childVal(numPr, 'numId'), listLevel = toInt(childVal(numPr, 'ilvl'))
  if (numId === undefined) for (const [, s] of styleChain(styles, styleId)) if (s?.numbering) { numId = s.numbering.id; listLevel ??= s.numbering.level; break }
  if (numId !== undefined && numId !== '0') {
    const depth = Math.max(0, Math.min(8, listLevel ?? 0))
    return { type: 'list_item', ...listMarker(numId, depth), level: depth, runs }
  }
  return { type: 'paragraph', runs }
}

const blockChars = (b: DocumentBlock): number =>
  b.type === 'heading' ? b.text.length : b.type === 'table' ? b.rows.reduce((s, r) => s + r.reduce((w, c) => w + c.length, 0), 0) : plain(b.runs).length

/** The space, in points, this document leaves after a paragraph that does not say otherwise. */
export function defaultSpaceAfter(zip: OfficeZipReader, partLimit = PREVIEW_PART_LIMIT): number {
  const part = partsByType(zip, partsByType(zip, '', partLimit).get('officeDocument') ?? 'word/document.xml', partLimit).get('styles')
  const styles = childElement(readTree(zip, part, partLimit), 'styles')
  const normal = childElements(styles, 'style').find(s => s.attributes.default === '1' && s.attributes.type === 'paragraph')
  const after = descend(normal, 'pPr', 'spacing')?.attributes.after ?? descend(styles, 'docDefaults', 'pPrDefault', 'pPr', 'spacing')?.attributes.after
  return Math.max(0, Math.min(72, (toInt(after) ?? 0) / 20))
}

export function readWordDocument(zip: OfficeZipReader, limits: DocumentLimits = DOCUMENT_LIMITS, partLimit = PREVIEW_PART_LIMIT): DocumentPreview {
  const documentPart = partsByType(zip, '', partLimit).get('officeDocument') ?? 'word/document.xml'
  const body = descend(readTree(zip, documentPart, partLimit), 'document', 'body')
  if (!body) throw new DocumentFormatError('The document part is missing, so this is not a Word document')
  const related = partsByType(zip, documentPart, partLimit)
  const styles = readStyles(readTree(zip, related.get('styles'), partLimit))
  const listMarker = createListMarkers(readNumbering(readTree(zip, related.get('numbering'), partLimit)))
  const blocks: DocumentBlock[] = []
  let budget = limits.maxChars, truncated = false
  for (const node of contentOf(body)) {
    let block: DocumentBlock | undefined
    if (node.name === 'p') block = paragraphBlock(node, styles, listMarker)
    else if (node.name === 'tbl') {
      const rows = tableRows(node, styles, limits.maxTableRows + 1, limits.maxTableColumns + 1)
      if (rows.length > limits.maxTableRows || rows.some(r => r.length > limits.maxTableColumns)) truncated = true
      const cut = rows.slice(0, limits.maxTableRows).map(r => r.slice(0, limits.maxTableColumns).map(c => capCell(c, 2000)))
      if (cut.length) block = { type: 'table', rows: cut }
    }
    if (!block) continue
    const chars = blockChars(block)
    if (blocks.length >= limits.maxBlocks || budget - chars < 0) { truncated = true; break }
    budget -= chars; blocks.push(block)
  }
  return { blocks, truncated }
}
