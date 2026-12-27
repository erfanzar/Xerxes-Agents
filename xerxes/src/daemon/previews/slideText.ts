// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** A presentation's words, slide by slide: what a preview shows where the slides themselves cannot be drawn. */

import { relationshipTargetPartName } from '../../skills/powerpoint/package.js'
import { decodeXmlEntities, parseOoxmlRelationships } from '../../skills/powerpoint/xml.js'
import type { OfficeZipReader } from '../../skills/powerpoint/zip.js'
import { capCell, DOCUMENT_LIMITS, PREVIEW_PART_LIMIT } from './limits.js'
import { DocumentFormatError, type DocumentBlock, type DocumentPreview } from './wordDocument.js'
import { childElement, childElements, descend, ownText, parseXmlTree, type XmlNode } from './xmlTree.js'

const UTF8 = new TextDecoder(), PRESENTATION = 'ppt/presentation.xml', RELS = 'ppt/_rels/presentation.xml.rels', MAX_SLIDES = 300

function slideParts(zip: OfficeZipReader): string[] {
  const deck = zip.read(PRESENTATION, PREVIEW_PART_LIMIT), rels = zip.read(RELS, PREVIEW_PART_LIMIT)
  if (!deck || !rels) throw new DocumentFormatError('The slide list is missing, so this is not a presentation')
  const targets = new Map<string, string>()
  for (const rel of parseOoxmlRelationships(UTF8.decode(rels))) {
    if (rel.type.endsWith('/slide') && rel.targetMode?.toLowerCase() !== 'external') targets.set(rel.id, relationshipTargetPartName(RELS, decodeXmlEntities(rel.target)))
  }
  return [...UTF8.decode(deck).matchAll(/<(?:\w+:)?sldId\b[^>]*?\s\w+:id="([^"]+)"/g)].flatMap(m => targets.get(m[1]!) ?? [])
}

function paragraphText(paragraph: XmlNode): string {
  return childElements(paragraph).map(n => n.name === 'br' ? '\n' : n.name === 'r' || n.name === 'fld' ? ownText(childElement(n, 't')) : '').join('').trim()
}
const bodyLines = (body: XmlNode | undefined): string[] => childElements(body, 'p').map(paragraphText).filter(Boolean)

function shapesOf(tree: XmlNode | undefined): XmlNode[] {
  return childElements(tree).flatMap(n => n.name === 'grpSp' ? shapesOf(n) : n.name === 'sp' || n.name === 'graphicFrame' ? [n] : [])
}

export function readSlideText(zip: OfficeZipReader): DocumentPreview {
  const parts = slideParts(zip), blocks: DocumentBlock[] = []
  let budget = DOCUMENT_LIMITS.maxChars, truncated = parts.length > MAX_SLIDES
  for (const [index, part] of parts.slice(0, MAX_SLIDES).entries()) {
    const bytes = zip.read(part, PREVIEW_PART_LIMIT)
    if (!bytes) continue
    let title = ''
    const rest: DocumentBlock[] = []
    for (const shape of shapesOf(descend(parseXmlTree(UTF8.decode(bytes)), 'sld', 'cSld', 'spTree'))) {
      const table = descend(shape, 'graphic', 'graphicData', 'tbl')
      if (table) {
        const rows = childElements(table, 'tr').slice(0, DOCUMENT_LIMITS.maxTableRows).map(r => childElements(r, 'tc').slice(0, DOCUMENT_LIMITS.maxTableColumns).map(c => capCell(bodyLines(childElement(c, 'txBody')).join('\n'), 2_000)))
        if (rows.length) rest.push({ type: 'table', rows })
        continue
      }
      const lines = bodyLines(childElement(shape, 'txBody')), role = descend(shape, 'nvSpPr', 'nvPr', 'ph')?.attributes.type
      if (!title && lines.length && (role === 'title' || role === 'ctrTitle')) title = lines.join(' ')
      else if (role !== 'sldNum' && role !== 'dt' && role !== 'ftr') for (const text of lines) rest.push({ type: 'paragraph', runs: [{ text }] })
    }
    const heading: DocumentBlock = { type: 'heading', level: 2, text: `${index + 1}. ${title || 'Slide'}` }
    budget -= JSON.stringify(rest).length
    if (budget < 0 || blocks.length + rest.length >= DOCUMENT_LIMITS.maxBlocks) { truncated = true; break }
    blocks.push(heading, ...rest)
  }
  return { blocks, truncated }
}
