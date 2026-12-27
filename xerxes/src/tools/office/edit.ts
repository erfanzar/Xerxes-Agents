// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../../core/errors.js'
import { decodeXmlEntities, xmlLocalName } from '../../skills/powerpoint/xml.js'
import {
  directOoxmlElements, directOoxmlText, findOoxmlElements, getOoxmlAttribute, parseOoxmlTree, replaceDirectOoxmlText, serializeOoxmlNode, serializeOoxmlTree, setOoxmlAttribute,
  type OoxmlTreeDocument, type OoxmlTreeElement, type OoxmlTreeNode,
} from '../../skills/powerpoint/xmlTree.js'
import { calculate, columnName, columnNumber, dateSerial, type CellValue, type FormulaSheet } from './formula.js'
import { textRun, WORD_NS } from './docx.js'
import { OoxmlPackage, xmlText } from './package.js'
import { dateLooks, makeRoom, refusedFormula, shiftFormula, storedFormula, tidy } from './xlsx.js'

export type OfficeEdit =
  | { readonly action: 'replace'; readonly find: string; readonly replace: string; readonly all: boolean; readonly comment?: string }
  | { readonly action: 'comment'; readonly find: string; readonly comment: string }
  | { readonly action: 'insert_after'; readonly find: string; readonly text: string }
  | { readonly action: 'set_cells'; readonly sheet?: string; readonly cells: Readonly<Record<string, CellValue>> }
  | { readonly action: 'append_rows'; readonly sheet?: string; readonly rows: readonly (readonly CellValue[])[] }
  | { readonly action: 'delete_slides' | 'order_slides'; readonly slides: readonly number[] }
export interface EditOptions { readonly track: boolean; readonly author: string; readonly now: Date }
export interface EditOutcome { readonly bytes: Uint8Array; readonly results: { readonly action: string; readonly changed: number }[]; readonly problems: { readonly cell: string; readonly formula: string; readonly problem: string }[] }
export type OfficeKind = 'docx' | 'pptx' | 'xlsx'
export const EDIT_ACTIONS: Readonly<Record<OfficeKind, readonly OfficeEdit['action'][]>> = {
  docx: ['replace', 'comment', 'insert_after'], pptx: ['replace', 'delete_slides', 'order_slides'], xlsx: ['replace', 'set_cells', 'append_rows'],
}

export function editOffice(kind: OfficeKind, bytes: Uint8Array, edits: readonly OfficeEdit[], options: EditOptions): EditOutcome {
  const pkg = OoxmlPackage.open(bytes)
  edits.forEach((edit, i) => { if (!EDIT_ACTIONS[kind].includes(edit.action)) throw new ValidationError(`edits[${i}].action`, `does not work on a .${kind} file; use ${EDIT_ACTIONS[kind].join(', ')}`, edit.action) })
  if (kind === 'docx') return editWord(pkg, edits, options)
  if (kind === 'pptx') return editSlides(pkg, edits)
  return editSheets(pkg, edits, options)
}

// ── Words, wherever they sit ────────────────────────────────────────────────────────────────────────────────────────

/** One stretch of a paragraph: the letters of a text element, or a tab or line break that counts as one. */
interface Piece { readonly node: OoxmlTreeElement; readonly run: OoxmlTreeElement; readonly parent: OoxmlTreeElement; readonly start: number; readonly text: string; readonly fixed: boolean }
const FIXED: Readonly<Record<string, string>> = { tab: '\t', br: '\n', cr: '\n', noBreakHyphen: '-' }
const HIDDEN = new Set(['del', 'moveFrom', 'pPr', 'rPr', 'instrText', 'delText', 'rPh', 'txbxContent'])

function piecesOf(paragraph: OoxmlTreeElement): Piece[] {
  const out: Piece[] = []
  let at = 0
  const visit = (parent: OoxmlTreeElement, run: OoxmlTreeElement, holder: OoxmlTreeElement): void => {
    for (const child of parent.children) {
      if (child.kind !== 'element') continue
      const name = xmlLocalName(child.name)
      if (HIDDEN.has(name) || name === 'p') continue
      const fixed = FIXED[name], text = name === 't' ? decodeXmlEntities(directOoxmlText(child)) : fixed
      if (text !== undefined) { out.push({ node: child, run: parent, parent: holder, start: at, text, fixed: name !== 't' }); at += text.length }
      else visit(child, child, parent)
    }
  }
  visit(paragraph, paragraph, paragraph)
  return out
}
const wordsOf = (pieces: readonly Piece[]): string => pieces.map(p => p.text).join('')
/** Same length as the original, so positions carry over: curly quotes, odd spaces and long dashes read as their plain forms. */
const plain = (text: string): string => text.replace(/[\u2018\u2019\u201b]/gu, "'").replace(/[\u201c\u201d\u201f]/gu, '"').replace(/[\u00a0\u2007\u202f\n\t]/gu, ' ').replace(/[\u2010-\u2015]/gu, '-')

function setText(node: OoxmlTreeElement, text: string): void {
  replaceDirectOoxmlText(node, xmlText(text))
  if (text !== text.trim() && node.name !== 'a:t') setOoxmlAttribute(node, 'xml:space', 'preserve')
}

function occurrences(text: string, find: string): number[] {
  const hay = plain(text), needle = plain(find), out: number[] = []
  for (let at = hay.indexOf(needle); at >= 0; at = hay.indexOf(needle, at + needle.length)) out.push(at)
  return out
}

interface Match { readonly paragraph: OoxmlTreeElement; readonly start: number }
/** Find where an edit applies. Text that is missing, or in several places, is refused with a hint rather than guessed at. */
function locate(paragraphs: readonly OoxmlTreeElement[], find: string, all: boolean, field: string): Match[] {
  const found: Match[] = [], wanted = plain(find).trim().toLowerCase()
  // The longer the shared beginning, the better the hint.
  let near: string | undefined, shared = 5
  for (const paragraph of paragraphs) {
    const words = wordsOf(piecesOf(paragraph))
    for (const at of occurrences(words, find)) found.push({ paragraph, start: at })
    const read = plain(words).toLowerCase()
    for (const n of [24, 16, 10, 6]) { const at = n > shared && n <= wanted.length ? read.indexOf(wanted.slice(0, n)) : -1; if (at >= 0) { shared = n; near = words.slice(at, at + Math.max(120, find.length + 20)); break } }
  }
  if (!found.length) throw new ValidationError(field, near === undefined ? 'was not found; copy the words exactly from the file, within one paragraph or cell' : `was not found exactly; the closest text is: ${near}`, find.slice(0, 200))
  if (found.length > 1 && !all) throw new ValidationError(field, `is in ${found.length} places; give more of the text around it, or pass all=true`, find.slice(0, 200))
  // Later places first, so a change does not move the ones still to come.
  return found.reverse()
}

function replacePlain(paragraph: OoxmlTreeElement, start: number, end: number, replacement: string): void {
  let rest: string | undefined = replacement
  for (const piece of piecesOf(paragraph)) {
    const stop = piece.start + piece.text.length
    if (stop <= start || piece.start >= end) continue
    if (piece.fixed) { piece.run.children = piece.run.children.filter(c => c !== piece.node); continue }
    setText(piece.node, piece.text.slice(0, Math.max(0, start - piece.start)) + (rest ?? '') + piece.text.slice(Math.max(0, end - piece.start)))
    rest = undefined
  }
  if (rest) throw new ValidationError('replace', 'cannot put text where the file only has a tab or line break', replacement)
}

class Part {
  private readonly tree: OoxmlTreeDocument; readonly paragraphs: OoxmlTreeElement[]; changed = false
  constructor(private readonly pkg: OoxmlPackage, readonly name: string, unit: string) { this.tree = parseOoxmlTree(pkg.text(name) ?? ''); this.paragraphs = findOoxmlElements(this.tree, unit) }
  get root(): OoxmlTreeDocument { return this.tree }
  save(): void { if (this.changed) this.pkg.xml(this.name, serializeOoxmlTree(this.tree)) }
}

// ── Word ────────────────────────────────────────────────────────────────────────────────────────────────────────────

const fragment = (xml: string): OoxmlTreeNode[] => { const root = parseOoxmlTree(`<x>${xml}</x>`).children[0]; return root?.kind === 'element' ? root.children : [] }
const insertBeside = (parent: OoxmlTreeElement, beside: OoxmlTreeNode, nodes: readonly OoxmlTreeNode[], after: boolean): void => { const i = parent.children.indexOf(beside); parent.children.splice(i < 0 ? parent.children.length : i + (after ? 1 : 0), 0, ...nodes); parent.selfClosing = false }

/** Cut runs so that the letters from start to end are whole runs of their own, and return those runs with their parents. */
function isolate(paragraph: OoxmlTreeElement, start: number, end: number): { readonly run: OoxmlTreeElement; readonly parent: OoxmlTreeElement }[] {
  for (const at of [start, end]) {
    const pieces = piecesOf(paragraph), i = pieces.findIndex(p => p.start < at && at < p.start + p.text.length || (p.start === at && at > 0 && pieces.some(q => q.run === p.run && q.start < at)))
    if (i < 0) continue
    const { node, run, parent, text, start: from } = pieces[i]!, cut = at - from, index = run.children.indexOf(node), properties = directOoxmlElements(run, 'rPr')[0]
    const second: OoxmlTreeElement = { ...run, attributes: run.attributes.map(a => ({ ...a })), children: [...(properties ? fragment(serializeOoxmlNode(properties)) : [])] }
    if (cut > 0) { const tail: OoxmlTreeElement = { ...node, attributes: node.attributes.map(a => ({ ...a })), children: [] }; setText(tail, text.slice(cut)); setText(node, text.slice(0, cut)); second.children.push(tail) }
    second.children.push(...run.children.splice(cut > 0 ? index + 1 : index))
    insertBeside(parent, run, [second], true)
  }
  const seen = new Set<OoxmlTreeElement>(), out: { run: OoxmlTreeElement; parent: OoxmlTreeElement }[] = []
  for (const p of piecesOf(paragraph)) if (p.start >= start && p.start + p.text.length <= end && p.text && !seen.has(p.run)) { seen.add(p.run); out.push({ run: p.run, parent: p.parent }) }
  return out
}

/** Keep the words both versions share at either end, so a redline shows only what really changed. */
function trimShared(before: string, after: string): readonly [number, number] {
  let head = 0, tail = 0
  while (head < before.length && head < after.length && before[head] === after[head]) head += 1
  while (head > 0 && !(/\s/u.test(before[head - 1]!) || ((head === before.length || /[\s.,;:)]/u.test(before[head]!)) && (head === after.length || /[\s.,;:)]/u.test(after[head]!))))) head -= 1
  while (tail < before.length - head && tail < after.length - head && before[before.length - 1 - tail] === after[after.length - 1 - tail]) tail += 1
  while (tail > 0 && !(/[\s.,;:]/u.test(before[before.length - tail]!) || ((tail === before.length || /\s/u.test(before[before.length - tail - 1]!)) && (tail === after.length || /\s/u.test(after[after.length - tail - 1]!))))) tail -= 1
  return [head, tail]
}

function editWord(pkg: OoxmlPackage, edits: readonly OfficeEdit[], options: EditOptions): EditOutcome {
  const document = pkg.target('', 'officeDocument') ?? 'word/document.xml'
  if (!pkg.has(document)) throw new ValidationError('path', 'is not a Word file')
  const beside = pkg.relationsOf(document).filter(r => /\/(?:header|footer|footnotes|endnotes)$/u.test(r.type) && pkg.has(r.target)).map(r => r.target)
  const main = new Part(pkg, document, 'p'), parts = [main, ...beside.map(name => new Part(pkg, name, 'p'))], results: EditOutcome['results'] = [], comments: string[] = []
  const commentsPart = pkg.target(document, 'comments') ?? 'word/comments.xml', stamp = options.now.toISOString().replace(/\.\d{3}Z$/u, 'Z')
  let id = Math.max(0, ...parts.flatMap(p => [...(pkg.text(p.name) ?? '').matchAll(/<w:(?:ins|del|moveFrom|moveTo|rPrChange|pPrChange)\b[^>]*\bw:id="(\d+)"/gu)].map(m => Number(m[1])))) + 1
  let commentId = Math.max(-1, ...[...(pkg.text(commentsPart) ?? '').matchAll(/<w:comment\b[^>]*\bw:id="(\d+)"/gu)].map(m => Number(m[1]))) + 1
  const mark = (): string => `w:id="${id++}" w:author="${xmlText(options.author)}" w:date="${stamp}"`
  const propertiesOf = (run: OoxmlTreeElement | undefined): string => { const p = run && directOoxmlElements(run, 'rPr')[0]; return p ? p.children.map(serializeOoxmlNode).join('') : '' }

  const annotate = (from: { node: OoxmlTreeNode; parent: OoxmlTreeElement }, to: { node: OoxmlTreeNode; parent: OoxmlTreeElement }, comment: string): void => {
    const n = commentId++, initials = options.author.split(/\s+/u).map(w => w[0] ?? '').join('').slice(0, 3)
    comments.push(`<w:comment w:id="${n}" w:author="${xmlText(options.author)}" w:date="${stamp}" w:initials="${xmlText(initials)}">${comment.split('\n').map(line => `<w:p>${textRun('', line)}</w:p>`).join('')}</w:comment>`)
    insertBeside(to.parent, to.node, fragment(`<w:commentRangeEnd w:id="${n}"/><w:r><w:commentReference w:id="${n}"/></w:r>`), true)
    insertBeside(from.parent, from.node, fragment(`<w:commentRangeStart w:id="${n}"/>`), false)
  }

  const swap = (part: Part, match: Match, find: string, replacement: string, comment: string | undefined): void => {
    const pieces = piecesOf(match.paragraph), whole = wordsOf(pieces), end = match.start + find.length
    const ownParent = !replacement && !whole.slice(0, match.start).trim() && !whole.slice(end).trim() ? parentOf(part.root, match.paragraph) : undefined
    if (!options.track && comment === undefined) {
      if (ownParent && xmlLocalName(ownParent.name) === 'body' && !findOoxmlElements(match.paragraph, 'sectPr').length) { ownParent.children = ownParent.children.filter(c => c !== match.paragraph); return }
      replacePlain(match.paragraph, match.start, end, replacement)
      return
    }
    const [head, tail] = options.track ? trimShared(whole.slice(match.start, end), replacement) : [0, 0], from = match.start + head, to = end - tail, added = replacement.slice(head, replacement.length - tail)
    const old = isolate(match.paragraph, from, to), near = old[0] ?? isolate(match.paragraph, match.start, from).at(-1) ?? isolate(match.paragraph, to, end)[0]
    if (!near) throw new ValidationError('find', 'has no text that can be changed', find)
    const atStart = !old.length && from === match.start, properties = propertiesOf(near.run), fresh = added ? fragment(options.track ? `<w:ins ${mark()}>${textRun(properties, added)}</w:ins>` : textRun(properties, added)) : []
    let first: { node: OoxmlTreeNode; parent: OoxmlTreeElement } = { node: near.run, parent: near.parent }, last = first
    if (options.track) for (const [i, { run, parent }] of old.entries()) {
      const box = fragment(`<w:del ${mark()}></w:del>`)[0] as OoxmlTreeElement
      insertBeside(parent, run, [box], false)
      parent.children = parent.children.filter(c => c !== run)
      for (const t of directOoxmlElements(run, 't')) { t.name = t.name.replace(/t$/u, 'delText'); setOoxmlAttribute(t, 'xml:space', 'preserve') }
      box.children = [run]; box.selfClosing = false
      last = { node: box, parent }
      if (i === 0) first = last
    }
    const anchor = old.length && options.track ? last : { node: (old.at(-1) ?? near).run, parent: (old.at(-1) ?? near).parent }
    if (fresh.length) { insertBeside(anchor.parent, anchor.node, fresh, !atStart); last = { node: fresh[0]!, parent: anchor.parent }; if (!old.length || !options.track) first = last }
    if (!options.track) for (const { run, parent } of old) parent.children = parent.children.filter(c => c !== run)
    if (comment !== undefined && (fresh.length || options.track)) annotate(first, last, comment)
    if (ownParent) markParagraph(match.paragraph, `<w:del ${mark()}/>`)
  }

  edits.forEach((edit, i) => {
    if (edit.action !== 'replace' && edit.action !== 'comment' && edit.action !== 'insert_after') return
    // The body comes first; headers and notes are searched only when it has no match.
    const field = `edits[${i}].find`, has = (p: Part): boolean => p.paragraphs.some(x => occurrences(wordsOf(piecesOf(x)), edit.find).length > 0), all = edit.action === 'replace' && edit.all
    const chosen = all ? parts.filter(has) : [parts.find(has) ?? main]
    let changed = 0
    for (const part of chosen.length ? chosen : [main]) {
      const matches = locate(part.paragraphs, edit.find, all, field)
      if (edit.action !== 'replace' && part !== main && edit.action === 'comment') throw new ValidationError(field, 'is in a header, footer or note, where Word does not allow comments', edit.find)
      for (const [n, match] of matches.entries()) {
        if (edit.action === 'replace') swap(part, match, edit.find, edit.replace, part === main && n === matches.length - 1 ? edit.comment : undefined)
        else if (edit.action === 'comment') {
          const runs = isolate(match.paragraph, match.start, match.start + edit.find.length), a = runs[0], b = runs.at(-1)
          if (a && b) annotate({ node: a.run, parent: a.parent }, { node: b.run, parent: b.parent }, edit.comment)
        } else {
          const parent = parentOf(part.root, match.paragraph), shape = directOoxmlElements(match.paragraph, 'pPr')[0], properties = propertiesOf(piecesOf(match.paragraph)[0]?.run)
          const kept = shape ? shape.children.filter(c => c.kind !== 'element' || !['sectPr', 'rPr', 'pPrChange'].includes(xmlLocalName(c.name))).map(serializeOoxmlNode).join('') : ''
          const made = edit.text.split(/\n+/u).filter(l => l.trim()).flatMap(line => fragment(`<w:p><w:pPr>${kept}${options.track ? `<w:rPr><w:ins ${mark()}/></w:rPr>` : ''}</w:pPr>${options.track ? `<w:ins ${mark()}>${textRun(properties, line)}</w:ins>` : textRun(properties, line)}</w:p>`))
          if (parent) insertBeside(parent, match.paragraph, made, true)
          part.paragraphs.splice(part.paragraphs.indexOf(match.paragraph) + 1, 0, ...made.filter((m): m is OoxmlTreeElement => m.kind === 'element'))
        }
        part.changed = true; changed += 1
      }
    }
    results.push({ action: edit.action, changed })
  })

  if (comments.length) {
    const old = pkg.text(commentsPart), type = 'application/vnd.openxmlformats-officedocument.wordprocessingml.comments+xml'
    pkg.xml(commentsPart, old && /<\/w:comments>\s*$/u.test(old) ? old.replace(/<\/w:comments>\s*$/u, () => `${comments.join('')}</w:comments>`) : `<w:comments xmlns:w="${WORD_NS}">${comments.join('')}</w:comments>`, type)
    pkg.relate(document, 'comments', commentsPart)
  }
  for (const part of parts) part.save()
  return { bytes: pkg.bytes(), results, problems: [] }
}

function markParagraph(paragraph: OoxmlTreeElement, xml: string): void {
  let shape = directOoxmlElements(paragraph, 'pPr')[0]
  if (!shape) { shape = fragment('<w:pPr></w:pPr>')[0] as OoxmlTreeElement; paragraph.children.unshift(shape) }
  let marks = directOoxmlElements(shape, 'rPr')[0]
  if (!marks) {
    marks = fragment('<w:rPr></w:rPr>')[0] as OoxmlTreeElement
    const late = shape.children.findIndex(c => c.kind === 'element' && ['sectPr', 'pPrChange'].includes(xmlLocalName(c.name)))
    shape.children.splice(late < 0 ? shape.children.length : late, 0, marks)
  }
  marks.children.unshift(...fragment(xml)); marks.selfClosing = false; shape.selfClosing = false
}

function parentOf(root: OoxmlTreeDocument | OoxmlTreeElement, wanted: OoxmlTreeElement): OoxmlTreeElement | undefined {
  for (const child of root.children) {
    if (child.kind !== 'element') continue
    if (child.children.includes(wanted)) return child
    const deeper = parentOf(child, wanted)
    if (deeper) return deeper
  }
  return undefined
}

// ── PowerPoint ──────────────────────────────────────────────────────────────────────────────────────────────────────

function editSlides(pkg: OoxmlPackage, edits: readonly OfficeEdit[]): EditOutcome {
  const main = pkg.target('', 'officeDocument') ?? 'ppt/presentation.xml', results: EditOutcome['results'] = []
  if (!pkg.has(main) || !/<p:presentation\b/u.test(pkg.text(main)!)) throw new ValidationError('path', 'is not a PowerPoint file')
  const LIST = /<p:sldIdLst\b[^>]*>([\s\S]*?)<\/p:sldIdLst>/u, entries = (): string[] => LIST.exec(pkg.text(main)!)?.[1]?.match(/<p:sldId\b(?:[^>]*\/>|[\s\S]*?<\/p:sldId>)/gu) ?? []
  const partOf = (entry: string): string | undefined => { const id = /\sr:id="([^"]+)"/u.exec(entry)?.[1]; return pkg.relationsOf(main).find(r => r.id === id)?.target }
  edits.forEach((edit, i) => {
    const field = `edits[${i}]`
    if (edit.action === 'replace') {
      const parts = entries().map(partOf).filter((p): p is string => p !== undefined).flatMap(p => [p, ...pkg.relationsOf(p).filter(r => r.type.endsWith('/notesSlide')).map(r => r.target)]).filter(p => pkg.has(p)).map(p => new Part(pkg, p, 'p'))
      const owner = new Map(parts.flatMap(part => part.paragraphs.map(p => [p, part] as const))), matches = locate([...owner.keys()], edit.find, edit.all, `${field}.find`)
      for (const m of matches) { replacePlain(m.paragraph, m.start, m.start + edit.find.length, edit.replace); owner.get(m.paragraph)!.changed = true }
      for (const part of parts) part.save()
      results.push({ action: edit.action, changed: matches.length })
      return
    }
    if (edit.action !== 'delete_slides' && edit.action !== 'order_slides') return
    const all = entries(), bad = edit.slides.find(n => !Number.isInteger(n) || n < 1 || n > all.length)
    if (bad !== undefined || !edit.slides.length) throw new ValidationError(`${field}.slides`, `must be slide numbers from 1 to ${all.length}`, bad ?? null)
    const chosen = new Set(edit.slides)
    if (edit.action === 'delete_slides' && chosen.size === all.length) throw new ValidationError(`${field}.slides`, 'would leave no slides', edit.slides.join(', '))
    const next = edit.action === 'delete_slides' ? all.filter((_, n) => !chosen.has(n + 1)) : [...[...chosen].map(n => all[n - 1]!), ...all.filter((_, n) => !chosen.has(n + 1))]
    if (edit.action === 'delete_slides') {
      const gone = all.filter((_, n) => chosen.has(n + 1)).map(partOf).filter((p): p is string => p !== undefined)
      for (const part of gone) { for (const r of pkg.relationsOf(part)) if (!r.external && r.type.endsWith('/notesSlide')) pkg.remove(r.target); pkg.remove(part) }
      pkg.setRelations(main, pkg.relationsOf(main).filter(r => !gone.includes(r.target)))
    }
    // Section lists name slides by id, and PowerPoint offers to repair a file whose list names one that is gone.
    pkg.xml(main, pkg.text(main)!.replace(LIST, m => m.replace(/>[\s\S]*</u, () => `>${next.join('')}<`)).replace(/<p:ext\b[^>]*>\s*<p14:sectionLst\b[\s\S]*?<\/p14:sectionLst>\s*<\/p:ext>/u, '').replace(/<p:extLst>\s*<\/p:extLst>/u, ''))
    results.push({ action: edit.action, changed: chosen.size })
  })
  return { bytes: pkg.bytes(), results, problems: [] }
}

// ── Excel ───────────────────────────────────────────────────────────────────────────────────────────────────────────

interface SheetPart { readonly name: string; readonly part: Part; readonly data: OoxmlTreeElement }
const cellAt = (ref: string): [number, number] | undefined => { const m = /^([A-Z]{1,3})([1-9]\d*)$/iu.exec(ref.replaceAll('$', '')); return m ? [Number(m[2]) - 1, columnNumber(m[1]!) - 1] : undefined }
const childText = (cell: OoxmlTreeElement, name: string): string | undefined => { const n = directOoxmlElements(cell, name)[0]; return n && decodeXmlEntities(directOoxmlText(n)) }

function editSheets(pkg: OoxmlPackage, edits: readonly OfficeEdit[], options: EditOptions): EditOutcome {
  const book = pkg.target('', 'officeDocument') ?? 'xl/workbook.xml', workbook = pkg.text(book), results: EditOutcome['results'] = []
  if (workbook === undefined || !/<(?:\w+:)?workbook\b/u.test(workbook)) throw new ValidationError('path', 'is not an Excel workbook')
  const strings = pkg.target(book, 'sharedStrings'), shared = strings && pkg.has(strings) ? new Part(pkg, strings, 'si') : undefined
  const sheets = [...workbook.matchAll(/<(?:\w+:)?sheet\b([^>]*)>/gu)].flatMap((m): SheetPart[] => {
    const name = /\sname="([^"]*)"/u.exec(m[1]!)?.[1], id = /\sr:id="([^"]+)"/u.exec(m[1]!)?.[1], target = pkg.relationsOf(book).find(r => r.id === id)?.target
    if (name === undefined || !target || !pkg.has(target)) return []
    const part = new Part(pkg, target, 'is'), data = findOoxmlElements(part.root, 'sheetData')[0]
    return data ? [{ name: decodeXmlEntities(name), part, data }] : []
  })
  const sheetFor = (wanted: string | undefined, field: string): SheetPart => {
    const sheet = wanted === undefined ? sheets[0] : sheets.find(s => s.name === wanted) ?? sheets.find(s => s.name.toLowerCase() === wanted.toLowerCase())
    if (!sheet) throw new ValidationError(field, `was not found; the sheets are ${sheets.map(s => s.name).join(', ')}`, wanted ?? null)
    return sheet
  }
  const looks = pkg.target(book, 'styles'), dates = dateLooks(looks ? pkg.text(looks) ?? '' : ''), early = /<(?:\w+:)?workbookPr\b[^>]*\sdate1904="(?:1|true)"/u.test(workbook) ? 1462 : 0
  let bookXml = workbook
  const before = new Set(work(sheets, shared, options.now).problems.map(p => p.cell))
  edits.forEach((edit, i) => {
    const field = `edits[${i}]`
    if (edit.action === 'replace') {
      const parts = [...(shared ? [shared] : []), ...sheets.map(s => s.part)], owner = new Map(parts.flatMap(part => part.paragraphs.map(p => [p, part] as const)))
      const matches = locate([...owner.keys()], edit.find, edit.all, `${field}.find`)
      for (const m of matches) { replacePlain(m.paragraph, m.start, m.start + edit.find.length, edit.replace); owner.get(m.paragraph)!.changed = true }
      results.push({ action: edit.action, changed: matches.length })
    } else if (edit.action === 'set_cells') {
      const sheet = sheetFor(edit.sheet, `${field}.sheet`)
      unshare(sheet)
      for (const [ref, value] of Object.entries(edit.cells)) { const at = cellAt(ref); if (!at) throw new ValidationError(`${field}.cells`, 'must name single cells such as B2', ref); setCell(sheet, at[0], at[1], value, `${field}.cells.${ref}`, dates, early) }
      sheet.part.changed = true
      results.push({ action: edit.action, changed: Object.keys(edit.cells).length })
    } else if (edit.action === 'append_rows') {
      const sheet = sheetFor(edit.sheet, `${field}.sheet`)
      unshare(sheet)
      const last = lastDataRow(sheet), added = edit.rows.length, end = Math.max(0, ...filledRows(sheet).map(rowNumber))
      if (last < end) {
        openRows(pkg, sheets, sheet, last, added)
        bookXml = bookXml.replace(/(<definedName\b[^>]*>)([^<]*)(<\/definedName>)/gu, (_, open: string, text: string, close: string) => `${open}${xmlText(makeRoom(decodeXmlEntities(text), { sheet: sheet.name, last, added }, false, 0))}${close}`)
      }
      const pattern = new Map((directOoxmlElements(sheet.data, 'row').filter(r => rowNumber(r) === last).flatMap(r => directOoxmlElements(r, 'c'))).map(c => [cellAt(getOoxmlAttribute(c, 'r') ?? '')?.[1] ?? -1, c])), width = Math.max(...[...pattern.keys()].map(c => c + 1), ...edit.rows.map(r => r.length))
      edit.rows.forEach((row, n) => {
        for (let c = 0; c < width; c++) {
          const model = pattern.get(c), copied = model && childText(model, 'f'), value = row[c] ?? (copied ? `=${shiftFormula(copied, n + 1, 0)}` : null), look = model && getOoxmlAttribute(model, 's')
          if (value !== null || look !== undefined) setCell(sheet, last + n, c, value, `${field}.rows[${n}]`, dates, early, look)
        }
      })
      if (last === end) growTables(pkg, sheet.part.name, last, added)
      sheet.part.changed = true
      results.push({ action: edit.action, changed: edit.rows.length })
    }
  })
  const { problems, results: values } = work(sheets, shared, options.now)
  for (const sheet of sheets) for (const cell of findOoxmlElements(sheet.data, 'c')) {
    const formula = directOoxmlElements(cell, 'f')[0], ref = getOoxmlAttribute(cell, 'r') ?? '', at = cellAt(ref), result = formula && at ? values(sheet.name, at[0], at[1]) : undefined
    // What cannot be worked out here keeps its last result until Excel opens the file.
    if (!result || result.unknown !== undefined) continue
    const found = result.error ?? result.value ?? 0, value = typeof found === 'number' ? tidy(found) : found, type = result.error !== undefined ? 'e' : typeof value === 'string' ? 'str' : typeof value === 'boolean' ? 'b' : undefined
    cell.children = [...cell.children.filter(c => c.kind !== 'element' || !['v', 'is'].includes(xmlLocalName(c.name))), ...fragment(`<v>${xmlText(typeof value === 'boolean' ? (value ? '1' : '0') : String(value))}</v>`)]
    cell.attributes = [...cell.attributes.filter(a => a.name !== 't'), ...(type ? [{ name: 't', value: type }] : [])]; cell.selfClosing = false
    sheet.part.changed = true
  }
  shared?.save()
  for (const sheet of sheets) sheet.part.save()
  // Excel keeps its own list of formula cells; without it, it makes a new one.
  const chain = pkg.target(book, 'calcChain')
  if (chain) { pkg.remove(chain); pkg.setRelations(book, pkg.relationsOf(book).filter(r => r.target !== chain)) }
  pkg.xml(book, recalculateOnOpen(bookXml))
  return { bytes: pkg.bytes(), results, problems: problems.filter(p => !before.has(p.cell)) }
}

function recalculateOnOpen(workbook: string): string {
  if (/<calcPr\b/u.test(workbook)) return workbook.replace(/<calcPr\b([^>]*?)(\/?)>/u, (_, attributes: string, close: string) => `<calcPr${attributes.replace(/\sfullCalcOnLoad="[^"]*"/u, '')} fullCalcOnLoad="1"${close}>`)
  const next = /<(?:oleSize|customWorkbookViews|pivotCaches|smartTagPr|smartTagTypes|webPublishing|fileRecoveryPr|webPublishObjects|extLst)\b|<\/workbook>/u
  return workbook.replace(next, m => `<calcPr fullCalcOnLoad="1"/>${m}`)
}

function setCell(sheet: SheetPart, r: number, c: number, given: CellValue, field: string, dates: ReadonlySet<number>, early: number, look?: string): void {
  const rows = directOoxmlElements(sheet.data, 'row'), prefix = /^(\w+:)?/u.exec(sheet.data.name)?.[0] ?? ''
  let row = rows.find(x => Number(getOoxmlAttribute(x, 'r')) === r + 1)
  if (!row) {
    row = { kind: 'element', name: `${prefix}row`, attributes: [{ name: 'r', value: String(r + 1) }], children: [], selfClosing: false }
    const next = rows.find(x => Number(getOoxmlAttribute(x, 'r')) > r + 1)
    if (next) insertBeside(sheet.data, next, [row], false); else sheet.data.children.push(row)
    sheet.data.selfClosing = false
  }
  row.attributes = row.attributes.filter(a => a.name !== 'spans')
  const cells = directOoxmlElements(row, 'c'), column = (x: OoxmlTreeElement): number => cellAt(getOoxmlAttribute(x, 'r') ?? '')?.[1] ?? -1
  let cell = cells.find(x => column(x) === c)
  if (!cell) {
    cell = { kind: 'element', name: `${prefix}c`, attributes: [{ name: 'r', value: `${columnName(c)}${r + 1}` }, ...(look === undefined ? [] : [{ name: 's', value: look }])], children: [], selfClosing: false }
    const next = cells.find(x => column(x) > c)
    if (next) insertBeside(row, next, [cell], false); else row.children.push(cell)
    row.selfClosing = false
  }
  cell.attributes = cell.attributes.filter(a => a.name !== 't')
  const formula = typeof given === 'string' && given.startsWith('=') && given.length > 1, refused = formula ? refusedFormula(String(given)) : undefined
  if (refused !== undefined) throw new ValidationError(field, `holds a formula that ${refused.replace(', so it was stored as text', '')}`, given)
  // A date typed as 2027-03-01 into a cell that shows dates becomes a real date.
  const day = typeof given === 'string' && dates.has(Number(getOoxmlAttribute(cell, 's') ?? 0)) ? dateSerial(given) : undefined, value = day === undefined ? given : day - early
  if (typeof value === 'string' && !formula) cell.attributes.push({ name: 't', value: 'inlineStr' })
  if (typeof value === 'boolean') cell.attributes.push({ name: 't', value: 'b' })
  cell.children = value === null ? [] : fragment(formula ? `<${prefix}f>${xmlText(storedFormula(String(value)))}</${prefix}f>` : typeof value === 'string' ? `<${prefix}is><${prefix}t${value === value.trim() ? '' : ' xml:space="preserve"'}>${xmlText(value)}</${prefix}t></${prefix}is>` : `<${prefix}v>${typeof value === 'boolean' ? (value ? 1 : 0) : value}</${prefix}v>`)
  cell.selfClosing = value === null
}

const rowNumber = (row: OoxmlTreeElement): number => Number(getOoxmlAttribute(row, 'r'))
const filledRows = (sheet: SheetPart): OoxmlTreeElement[] => directOoxmlElements(sheet.data, 'row').filter(r => directOoxmlElements(r, 'c').some(c => directOoxmlElements(c, 'v').length || directOoxmlElements(c, 'is').length || directOoxmlElements(c, 'f').length))

/** Where new rows belong: under the last row, or above the totals when the sheet ends with some. */
function lastDataRow(sheet: SheetPart): number {
  const rows = filledRows(sheet), end = rows.length ? rowNumber(rows.at(-1)!) : 0
  for (const row of rows.filter(r => rowNumber(r) > end - 8)) {
    const r = rowNumber(row)
    for (const cell of directOoxmlElements(row, 'c')) for (const m of (childText(cell, 'f') ?? '').matchAll(/(?<![!\p{L}\p{N}_])\$?([A-Z]{1,3})\$?(\d+):\$?([A-Z]{1,3})\$?(\d+)(?![\p{L}\p{N}_(])/gu)) {
      const from = Number(m[2]), to = Number(m[4])
      if (m[1] === m[3] && from <= to && to < r && r - to <= 3 && !rows.some(x => rowNumber(x) > to && rowNumber(x) < r)) return to
    }
  }
  return end
}

/** Put empty rows below `last`, and let every formula, merged area, rule and chart follow. */
function openRows(pkg: OoxmlPackage, sheets: readonly SheetPart[], sheet: SheetPart, last: number, added: number): void {
  const move = { sheet: sheet.name, last, added }, follow = (text: string, here: boolean, row = 0): string => makeRoom(text, move, here, row)
  for (const other of sheets) {
    const here = other === sheet
    for (const cell of findOoxmlElements(other.data, 'c')) for (const f of directOoxmlElements(cell, 'f')) {
      const old = decodeXmlEntities(directOoxmlText(f)), next = follow(old, here, cellAt(getOoxmlAttribute(cell, 'r') ?? '')![0] + 1)
      if (next !== old) { replaceDirectOoxmlText(f, xmlText(next)); other.part.changed = true }
    }
    for (const tag of ['formula', 'formula1', 'formula2']) for (const f of findOoxmlElements(other.part.root, tag)) {
      const old = decodeXmlEntities(directOoxmlText(f)), next = follow(old, here, last + 1)
      if (next !== old) { replaceDirectOoxmlText(f, xmlText(next)); other.part.changed = true }
    }
  }
  for (const row of directOoxmlElements(sheet.data, 'row')) {
    const r = rowNumber(row)
    if (r <= last) continue
    setOoxmlAttribute(row, 'r', String(r + added))
    for (const cell of directOoxmlElements(row, 'c')) {
      setOoxmlAttribute(cell, 'r', (getOoxmlAttribute(cell, 'r') ?? '').replace(/\d+$/u, String(r + added)))
      for (const f of directOoxmlElements(cell, 'f')) { const ref = getOoxmlAttribute(f, 'ref'); if (ref) setOoxmlAttribute(f, 'ref', follow(ref, true, last + 1)) }
    }
  }
  for (const [tag, key] of [['mergeCell', 'ref'], ['conditionalFormatting', 'sqref'], ['dataValidation', 'sqref'], ['hyperlink', 'ref'], ['autoFilter', 'ref'], ['dimension', 'ref']] as const) for (const node of findOoxmlElements(sheet.part.root, tag)) {
    const ref = getOoxmlAttribute(node, key)
    // Merged cells above stay as they are; the rest covers the new rows as well.
    if (ref && (tag !== 'mergeCell' || Number(/\d+/u.exec(ref)?.[0]) > last)) setOoxmlAttribute(node, key, ref.split(' ').map(r => follow(r, true)).join(' '))
  }
  for (const name of pkg.names()) if (/^xl\/charts\/[^/]+\.xml$/u.test(name)) {
    const xml = pkg.text(name)!, next = xml.replace(/(<c:f>)([^<]*)(<\/c:f>)/gu, (_, open: string, text: string, close: string) => `${open}${xmlText(follow(decodeXmlEntities(text), false))}${close}`)
    if (next !== xml) pkg.xml(name, next)
  }
  growTables(pkg, sheet.part.name, last, added)
}

/** Formulas copied down a column are stored once, on the first cell. Give each cell its own, so any of them can change. */
function unshare(sheet: SheetPart): void {
  const masters = new Map<string, { readonly r: number; readonly c: number; readonly text: string }>()
  for (const cell of findOoxmlElements(sheet.data, 'c')) {
    const f = directOoxmlElements(cell, 'f')[0], at = cellAt(getOoxmlAttribute(cell, 'r') ?? ''), group = f && getOoxmlAttribute(f, 't') === 'shared' ? getOoxmlAttribute(f, 'si') : undefined
    if (!f || !at || group === undefined) continue
    const text = decodeXmlEntities(directOoxmlText(f)), master = masters.get(group)
    if (text) masters.set(group, { r: at[0], c: at[1], text }); else if (!master) continue
    f.attributes = f.attributes.filter(a => !['t', 'si', 'ref'].includes(a.name))
    if (!text) { f.selfClosing = false; replaceDirectOoxmlText(f, xmlText(shiftFormula(master!.text, at[0] - master!.r, at[1] - master!.c))) }
  }
}

/** A table that ends on the last row grows with it, so its filters and totals still cover everything. */
function growTables(pkg: OoxmlPackage, sheet: string, lastRow: number, added: number): void {
  for (const r of pkg.relationsOf(sheet).filter(x => x.type.endsWith('/table') && pkg.has(x.target))) {
    const xml = pkg.text(r.target)!, end = /<table\b[^>]*\sref="[A-Z]+\d+:[A-Z]+(\d+)"/u.exec(xml)?.[1]
    if (Number(end) !== lastRow || /\stotalsRowCount="[1-9]/u.test(xml)) continue
    pkg.xml(r.target, xml.replace(/(\sref="[A-Z]+\d+:[A-Z]+)(\d+)"/gu, (whole, head: string, row: string) => Number(row) === lastRow ? `${head}${lastRow + added}"` : whole))
  }
}

/** Read every sheet and work its formulas out. Formulas copied down a column are stored once, so the copies are rebuilt here. */
function work(sheets: readonly SheetPart[], shared: Part | undefined, now: Date): { readonly results: ReturnType<typeof calculate>; readonly problems: EditOutcome['problems'] } {
  const strings = shared?.paragraphs.map(p => wordsOf(piecesOf(p))) ?? [], formulas: { sheet: string; r: number; c: number; text: string }[] = []
  const model = sheets.map((sheet): FormulaSheet => {
    const cells = new Map<string, CellValue>(), masters = new Map<string, { r: number; c: number; text: string }>()
    let rows = 0, columns = 0
    for (const cell of findOoxmlElements(sheet.data, 'c')) {
      const at = cellAt(getOoxmlAttribute(cell, 'r') ?? '')
      if (!at) continue
      const [r, c] = at, f = directOoxmlElements(cell, 'f')[0], type = getOoxmlAttribute(cell, 't'), raw = childText(cell, 'v'), inline = directOoxmlElements(cell, 'is')[0]
      let value: CellValue = inline ? wordsOf(piecesOf(inline)) : raw === undefined ? null : type === 's' ? strings[Number(raw)] ?? null : type === 'b' ? raw === '1' : type === 'str' || type === 'e' || raw.trim() === '' || Number.isNaN(Number(raw)) ? raw : Number(raw)
      if (f) {
        let text = decodeXmlEntities(directOoxmlText(f)).replace(/_xlfn\.(?:_xlws\.)?/gu, '')
        const group = getOoxmlAttribute(f, 't') === 'shared' ? getOoxmlAttribute(f, 'si') : undefined
        if (group !== undefined) { if (text) masters.set(group, { r, c, text }); else { const m = masters.get(group); if (m) text = shiftFormula(m.text, r - m.r, c - m.c) } }
        if (text && getOoxmlAttribute(f, 't') !== 'array' && getOoxmlAttribute(f, 't') !== 'dataTable') { value = `=${text}`; formulas.push({ sheet: sheet.name, r, c, text: value }) }
      }
      cells.set(`${r},${c}`, value); rows = Math.max(rows, r + 1); columns = Math.max(columns, c + 1)
    }
    return { name: sheet.name, rows, columns, cell: (r, c) => cells.get(`${r},${c}`) ?? null }
  })
  const results = calculate(model, now)
  return { results, problems: formulas.flatMap(({ sheet, r, c, text }) => { const x = results(sheet, r, c), problem = x.error ?? (x.unknown === 'refers to itself' ? x.unknown : undefined); return problem === undefined ? [] : [{ cell: `${sheet}!${columnName(c)}${r + 1}`, formula: text, problem }] }) }
}
