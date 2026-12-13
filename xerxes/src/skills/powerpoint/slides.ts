// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { OfficePackageError, OfficePackagePartNotFoundError } from './errors.js'
import { officePartBasename, type OfficePackagePort } from './package.js'
import { appendXmlChild, appendXmlChildByLocalName, escapeXmlAttribute, expandEmptyXmlElement, removeOoxmlRelationships } from './xml.js'

const CONTENT_TYPES_PART = '[Content_Types].xml', PRESENTATION_PART = 'ppt/presentation.xml', PRESENTATION_RELS_PART = 'ppt/_rels/presentation.xml.rels'
const SLIDE_CT = 'application/vnd.openxmlformats-officedocument.presentationml.slide+xml'
const LAYOUT_REL = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout'
const SLIDE_REL = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide'
const SLIDE_PART_RE = /^ppt\/slides\/slide(\d+)\.xml$/, REL_ID_RE = /\bId\s*=\s*["']rId(\d+)["']/gi
const SLD_ID_RE = /<(?:[A-Za-z_][\w.-]*:)?sldId\b[^>]*\bid\s*=\s*["'](\d+)["']/gi
const BLANK_SLIDE_XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'

export type SlideSourceKind = 'layout' | 'slide'
export interface SlideSource { readonly fileName: string; readonly kind: SlideSourceKind }
export interface SlideAddition { readonly presentationEntry: string; readonly relationshipId: string; readonly slideFileName: string; readonly slideId: number; readonly source: SlideSource }

export function parseSlideSource(source: string): SlideSource {
  const fileName = requiredXmlFileName(source, 'source')
  return { fileName, kind: fileName.startsWith('slideLayout') ? 'layout' : 'slide' }
}

export async function getNextSlideNumber(pkg: OfficePackagePort): Promise<number> {
  let max = -1
  for (const part of await pkg.listParts()) {
    const raw = SLIDE_PART_RE.exec(part)?.[1]
    if (raw !== undefined) { const n = Number(raw); if (Number.isSafeInteger(n) && n >= 0 && n > max) max = n }
  }
  return max < 0 ? 1 : max + 1
}

export async function createSlideFromLayout(pkg: OfficePackagePort, layoutFile: string): Promise<SlideAddition> {
  const fileName = requiredXmlFileName(layoutFile, 'layoutFile'), part = `ppt/slideLayouts/${fileName}`
  if (!await pkg.hasPart(part)) throw new OfficePackagePartNotFoundError(part)
  return addSlideParts(pkg, { fileName, kind: 'layout' })
}

export async function duplicateSlide(pkg: OfficePackagePort, source: string): Promise<SlideAddition> {
  const fileName = requiredXmlFileName(source, 'source'), part = `ppt/slides/${fileName}`
  if (!await pkg.hasPart(part)) throw new OfficePackagePartNotFoundError(part)
  return addSlideParts(pkg, { fileName, kind: 'slide' })
}

export function addSlide(pkg: OfficePackagePort, source: string): Promise<SlideAddition> {
  const p = parseSlideSource(source)
  return p.kind === 'layout' ? createSlideFromLayout(pkg, p.fileName) : duplicateSlide(pkg, p.fileName)
}

async function addSlideParts(pkg: OfficePackagePort, source: SlideSource): Promise<SlideAddition> {
  const slideFileName = `slide${await getNextSlideNumber(pkg)}.xml`
  const slidePart = `ppt/slides/${slideFileName}`, slideRelsPart = `ppt/slides/_rels/${slideFileName}.rels`
  const [contentTypes, presentation, presentationRels] = await Promise.all([
    reqTextPart(pkg, CONTENT_TYPES_PART), reqTextPart(pkg, PRESENTATION_PART), reqTextPart(pkg, PRESENTATION_RELS_PART),
  ])
  const relationshipId = `rId${maxNumericMatch(presentationRels, REL_ID_RE, 0) + 1}`
  const slideId = maxNumericMatch(presentation, SLD_ID_RE, 255) + 1
  const presentationEntry = `<p:sldId id="${slideId}" r:id="${relationshipId}"/>`
  const partName = `/ppt/slides/${slideFileName}`, target = `slides/${slideFileName}`
  const updatedCT = new RegExp(`\\bPartName\\s*=\\s*(["'])${escapeRegExp(partName)}\\1`, 'i').test(contentTypes)
    ? contentTypes : appendXmlChild(contentTypes, 'Types', `  <Override PartName="${partName}" ContentType="${SLIDE_CT}"/>\n`)
  if (new RegExp(`\\bTarget\\s*=\\s*(["'])${escapeRegExp(target)}\\1`, 'i').test(presentationRels)) {
    throw new OfficePackageError(`Presentation relationship already targets ${target}`)
  }
  const updatedRels = appendXmlChild(presentationRels, 'Relationships', `  <Relationship Id="${relationshipId}" Type="${SLIDE_REL}" Target="${target}"/>\n`)
  const updatedPres = appendPresentationSlide(presentation, presentationEntry)
  if (source.kind === 'layout') {
    await pkg.writeText(slidePart, BLANK_SLIDE_XML)
    await pkg.writeText(slideRelsPart, `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="${LAYOUT_REL}" Target="../slideLayouts/${escapeXmlAttribute(source.fileName)}"/></Relationships>`)
  } else {
    await pkg.writeBytes(slidePart, await pkg.readBytes(`ppt/slides/${source.fileName}`))
    const srcRels = `ppt/slides/_rels/${source.fileName}.rels`
    if (await pkg.hasPart(srcRels)) await pkg.writeText(slideRelsPart, removeOoxmlRelationships(await pkg.readText(srcRels), r => r.type.includes('notesSlide')))
  }
  await Promise.all([pkg.writeText(CONTENT_TYPES_PART, updatedCT), pkg.writeText(PRESENTATION_PART, updatedPres), pkg.writeText(PRESENTATION_RELS_PART, updatedRels)])
  return { presentationEntry, relationshipId, slideFileName, slideId, source }
}

function appendPresentationSlide(presentation: string, entry: string): string {
  const expanded = expandEmptyXmlElement(presentation, 'p:sldIdLst', entry)
  if (expanded !== undefined) return expanded
  try { return appendXmlChild(presentation, 'p:sldIdLst', entry) } catch (error) {
    if (!(error instanceof OfficePackageError)) throw error
    return appendXmlChildByLocalName(presentation, 'presentation', `<p:sldIdLst>${entry}</p:sldIdLst>`)
  }
}

function maxNumericMatch(text: string, re: RegExp, initial: number): number {
  let max = -1
  for (const m of text.matchAll(re)) { const n = Number(m[1]); if (Number.isSafeInteger(n) && n >= 0 && n > max) max = n }
  return max < 0 ? initial : max
}

async function reqTextPart(pkg: OfficePackagePort, partName: string): Promise<string> {
  if (!await pkg.hasPart(partName)) throw new OfficePackagePartNotFoundError(partName)
  return pkg.readText(partName)
}

function requiredXmlFileName(value: string, name: string): string {
  if (typeof value !== 'string' || !value.trim()) throw new TypeError(`${name} must be a non-empty XML filename`)
  const trimmed = value.trim()
  if (trimmed !== officePartBasename(trimmed) || !trimmed.endsWith('.xml')) throw new OfficePackageError(`${name} must be a simple .xml filename`)
  return trimmed
}

const escapeRegExp = (value: string): string => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
