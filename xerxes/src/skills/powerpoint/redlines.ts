// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { AmbiguousTrackedChangeAuthorError, OfficePackagePartNotFoundError } from './errors.js'
import type { OfficePackagePort } from './package.js'
import { xmlLocalName } from './xml.js'
import {
  directOoxmlElements, directOoxmlText, getOoxmlAttribute, nextOoxmlElementIndex,
  onlyIgnorableOoxmlNodesBetween, parseOoxmlTree, removeOoxmlAttributes, removeOoxmlElements,
  replaceDirectOoxmlText, serializeOoxmlNode, serializeOoxmlTree, setOoxmlAttribute,
  visitOoxmlElements, type OoxmlTreeElement,
} from './xmlTree.js'
import { openOfficeZip } from './zip.js'

const WORD_PART = 'word/document.xml', DEC = new TextDecoder()

export interface RedlineSimplificationResult { readonly count: number; readonly message: string }
export interface RedlineXmlResult extends RedlineSimplificationResult { readonly xml: string }

export function mergeDocumentRunsXml(xml: string): RedlineXmlResult {
  const doc = parseOoxmlTree(xml)
  removeOoxmlElements(doc, 'proofErr')
  let count = 0
  visitOoxmlElements(doc, el => { if (xmlLocalName(el.name) === 'r') removeOoxmlAttributes(el, n => n.toLowerCase().includes('rsid')) })
  visitOoxmlElements(doc, el => { if (el.children.some(c => c.kind === 'element' && xmlLocalName(c.name) === 'r')) count += mergeRunsInContainer(el) })
  return { count, message: `Merged ${count} runs`, xml: serializeOoxmlTree(doc) }
}

export const mergeDocumentRuns = (pkg: OfficePackagePort): Promise<RedlineSimplificationResult> => transformWord(pkg, mergeDocumentRunsXml)

export function simplifyDocumentRedlinesXml(xml: string): RedlineXmlResult {
  const doc = parseOoxmlTree(xml)
  let count = 0
  visitOoxmlElements(doc, el => {
    const local = xmlLocalName(el.name)
    if (local === 'p' || local === 'tc') count += mergeTrackedChanges(el, 'ins') + mergeTrackedChanges(el, 'del')
  })
  return { count, message: `Simplified ${count} tracked changes`, xml: serializeOoxmlTree(doc) }
}

export const simplifyDocumentRedlines = (pkg: OfficePackagePort): Promise<RedlineSimplificationResult> => transformWord(pkg, simplifyDocumentRedlinesXml)

export function getTrackedChangeAuthorsXml(xml: string): ReadonlyMap<string, number> {
  const authors = new Map<string, number>()
  visitOoxmlElements(parseOoxmlTree(xml), el => {
    const local = xmlLocalName(el.name)
    if (local !== 'ins' && local !== 'del') return
    const author = getOoxmlAttribute(el, 'w:author')
    if (author) authors.set(author, (authors.get(author) ?? 0) + 1)
  })
  return authors
}

export const getTrackedChangeAuthors = async (pkg: OfficePackagePort): Promise<ReadonlyMap<string, number>> =>
  await pkg.hasPart(WORD_PART) ? getTrackedChangeAuthorsXml(await pkg.readText(WORD_PART)) : new Map()

export async function inferTrackedChangeAuthor(pkg: OfficePackagePort, originalDocx: Uint8Array, defaultAuthor = 'Claude'): Promise<string> {
  if (typeof defaultAuthor !== 'string' || !defaultAuthor.trim()) throw new TypeError('defaultAuthor must be non-empty')
  const modified = await getTrackedChangeAuthors(pkg)
  if (!modified.size) return defaultAuthor
  const originalXml = openOfficeZip(originalDocx).read(WORD_PART)
  const original = originalXml === undefined ? new Map<string, number>() : getTrackedChangeAuthorsXml(DEC.decode(originalXml))
  const added = [...modified.entries()].filter(([a, n]) => n > (original.get(a) ?? 0)).map(([a]) => a)
  if (added.length <= 1) return added[0] ?? defaultAuthor
  throw new AmbiguousTrackedChangeAuthorError(`Multiple authors added new changes: ${added.join(', ')}. Cannot infer which author to validate.`)
}

async function transformWord(pkg: OfficePackagePort, fn: (xml: string) => RedlineXmlResult): Promise<RedlineSimplificationResult> {
  if (!await pkg.hasPart(WORD_PART)) throw new OfficePackagePartNotFoundError(WORD_PART)
  const result = fn(await pkg.readText(WORD_PART))
  await pkg.writeText(WORD_PART, result.xml)
  return { count: result.count, message: result.message }
}

function mergeRunsInContainer(container: OoxmlTreeElement): number {
  let count = 0
  for (let i = 0; i < container.children.length; i += 1) {
    const run = container.children[i]
    if (run?.kind !== 'element' || xmlLocalName(run.name) !== 'r') continue
    const leftPr = directOoxmlElements(run, 'rPr')[0], leftPrXml = leftPr === undefined ? undefined : serializeOoxmlNode(leftPr)
    for (;;) {
      const nextIdx = nextOoxmlElementIndex(container.children, i), next = nextIdx === undefined ? undefined : container.children[nextIdx]
      if (nextIdx === undefined || next?.kind !== 'element' || xmlLocalName(next.name) !== 'r') break
      const rightPr = directOoxmlElements(next, 'rPr')[0]
      if ((leftPrXml === undefined) !== (rightPr === undefined) || (rightPr !== undefined && serializeOoxmlNode(rightPr) !== leftPrXml)) break
      for (const c of next.children) if (c.kind === 'element' && xmlLocalName(c.name) !== 'rPr') run.children.push(c)
      run.selfClosing = false; container.children.splice(nextIdx, 1); count += 1
    }
    consolidateRunText(run)
  }
  return count
}

function consolidateRunText(run: OoxmlTreeElement): void {
  const tIdx: number[] = []
  for (let i = 0; i < run.children.length; i += 1) if (run.children[i]?.kind === 'element' && xmlLocalName((run.children[i] as OoxmlTreeElement).name) === 't') tIdx.push(i)
  for (let k = tIdx.length - 1; k > 0; k -= 1) {
    const curIdx = tIdx[k]!, prevIdx = tIdx[k - 1]!, cur = run.children[curIdx], prev = run.children[prevIdx]
    if (cur?.kind !== 'element' || prev?.kind !== 'element' || !onlyIgnorableOoxmlNodesBetween(run.children, prevIdx, curIdx)) continue
    const merged = directOoxmlText(prev) + directOoxmlText(cur)
    replaceDirectOoxmlText(prev, merged)
    if (merged.startsWith(' ') || merged.endsWith(' ')) setOoxmlAttribute(prev, 'xml:space', 'preserve')
    else removeOoxmlAttributes(prev, n => n === 'xml:space')
    run.children.splice(curIdx, 1)
  }
}

function mergeTrackedChanges(container: OoxmlTreeElement, kind: 'del' | 'ins'): number {
  let count = 0
  for (let i = 0; i < container.children.length; i += 1) {
    const cur = container.children[i]
    if (cur?.kind !== 'element' || xmlLocalName(cur.name) !== kind) continue
    const author = getOoxmlAttribute(cur, 'w:author')
    for (;;) {
      const nextIdx = nextOoxmlElementIndex(container.children, i), next = nextIdx === undefined ? undefined : container.children[nextIdx]
      if (nextIdx === undefined || next?.kind !== 'element' || xmlLocalName(next.name) !== kind || getOoxmlAttribute(next, 'w:author') !== author) break
      cur.children.push(...next.children); cur.selfClosing = false; container.children.splice(nextIdx, 1); count += 1
    }
  }
  return count
}
