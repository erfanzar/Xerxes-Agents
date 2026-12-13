// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { OfficePackageError } from './errors.js'
import { joinOfficePartName, officePartBasename, relationshipTargetPartName, type OfficePackagePort } from './package.js'
import { parseOoxmlRelationships, parseXmlAttributes, removeOoxmlRelationships } from './xml.js'

const CONTENT_TYPES_PART = '[Content_Types].xml', PRESENTATION_PART = 'ppt/presentation.xml', PRESENTATION_RELS_PART = 'ppt/_rels/presentation.xml.rels'
const RESOURCE_DIRS = new Set(['media', 'embeddings', 'charts', 'diagrams', 'tags', 'drawings', 'ink'])
const SLIDE_PART_RE = /^ppt\/slides\/slide\d+\.xml$/, SLIDE_RELS_RE = /^ppt\/slides\/_rels\/[^/]+\.rels$/
const CHILD_RELS_RE = /^ppt\/(charts|diagrams|drawings)\/_rels\/([^/]+)\.rels$/, THEME_RE = /^ppt\/theme\/theme[^/]*\.xml$/
const NOTE_RE = /^ppt\/notesSlides\/[^/]+\.xml$/, NOTE_RELS_RE = /^ppt\/notesSlides\/_rels\/[^/]+\.rels$/
const SLD_RID_RE = /<(?:[A-Za-z_][\w.-]*:)?sldId\b[^>]*\br:id\s*=\s*["']([^"']+)["']/gi
const OVERRIDE_RE = /\s*<Override\b([\s\S]*?)(?:\/\s*>|>\s*<\/Override\s*>)\s*/gi

export async function getSlidesInSlideIdList(pkg: OfficePackagePort): Promise<ReadonlySet<string>> {
  if (!await pkg.hasPart(PRESENTATION_PART) || !await pkg.hasPart(PRESENTATION_RELS_PART)) return new Set()
  const [presentation, rels] = await Promise.all([pkg.readText(PRESENTATION_PART), pkg.readText(PRESENTATION_RELS_PART)])
  const byId = new Map<string, string>()
  for (const r of parseOoxmlRelationships(rels)) if (r.type.toLowerCase().includes('slide') && r.target.startsWith('slides/')) byId.set(r.id, r.target.slice(7))
  const out = new Set<string>()
  for (const m of presentation.matchAll(SLD_RID_RE)) { const s = m[1] === undefined ? undefined : byId.get(m[1]); if (s !== undefined) out.add(s) }
  return out
}

export async function removeOrphanedSlides(pkg: OfficePackagePort): Promise<string[]> {
  const referenced = await getSlidesInSlideIdList(pkg), removed: string[] = []
  for (const part of await pkg.listParts()) {
    if (!SLIDE_PART_RE.test(part)) continue
    const fileName = officePartBasename(part)
    if (referenced.has(fileName)) continue
    await pkg.deletePart(part); removed.push(part)
    const relPart = `ppt/slides/_rels/${fileName}.rels`
    if (await pkg.hasPart(relPart)) { await pkg.deletePart(relPart); removed.push(relPart) }
  }
  if (removed.length && await pkg.hasPart(PRESENTATION_RELS_PART)) {
    const xml = await pkg.readText(PRESENTATION_RELS_PART)
    const cleaned = removeOoxmlRelationships(xml, r => r.target.startsWith('slides/') && !referenced.has(r.target.slice(7)))
    if (cleaned !== xml) await pkg.writeText(PRESENTATION_RELS_PART, cleaned)
  }
  return removed
}

export async function removeTrashDirectory(pkg: OfficePackagePort): Promise<string[]> {
  const removed = (await pkg.listParts()).filter(p => p.startsWith('[trash]/'))
  await Promise.all(removed.map(p => pkg.deletePart(p)))
  return removed
}

export const getSlideReferencedFiles = (pkg: OfficePackagePort): Promise<ReadonlySet<string>> => collectReferences(pkg, p => SLIDE_RELS_RE.test(p))
export const getReferencedFiles = (pkg: OfficePackagePort): Promise<ReadonlySet<string>> => collectReferences(pkg, p => p.endsWith('.rels'))

export async function removeOrphanedRelationshipFiles(pkg: OfficePackagePort): Promise<string[]> {
  const slideReferenced = await getSlideReferencedFiles(pkg), removed: string[] = []
  for (const part of await pkg.listParts()) {
    const m = CHILD_RELS_RE.exec(part)
    if (m === null) continue
    const resourcePart = `ppt/${m[1]}/${m[2] ?? ''}`
    if (await pkg.hasPart(resourcePart) && slideReferenced.has(resourcePart)) continue
    await pkg.deletePart(part); removed.push(part)
  }
  return removed
}

export async function removeOrphanedFiles(pkg: OfficePackagePort, referenced: ReadonlySet<string>): Promise<string[]> {
  const removed: string[] = [], noteRels: string[] = []
  for (const part of await pkg.listParts()) {
    if (!part.startsWith('ppt/')) continue
    const rest = part.slice(4), slash = rest.indexOf('/')
    if (slash > 0 && RESOURCE_DIRS.has(rest.slice(0, slash)) && !rest.includes('/', slash + 1)) {
      if (!referenced.has(part)) { await pkg.deletePart(part); removed.push(part) }
    } else if (THEME_RE.test(part)) {
      if (!referenced.has(part)) {
        await pkg.deletePart(part); removed.push(part)
        const relPart = `ppt/theme/_rels/${officePartBasename(part)}.rels`
        if (await pkg.hasPart(relPart)) { await pkg.deletePart(relPart); removed.push(relPart) }
      }
    } else if (NOTE_RE.test(part)) { if (!referenced.has(part)) { await pkg.deletePart(part); removed.push(part) } }
    else if (NOTE_RELS_RE.test(part)) noteRels.push(part)
  }
  for (const relPart of noteRels) {
    if (!await pkg.hasPart(`ppt/notesSlides/${officePartBasename(relPart).slice(0, -5)}`)) { await pkg.deletePart(relPart); removed.push(relPart) }
  }
  return removed
}

export async function updateContentTypes(pkg: OfficePackagePort, removedFiles: readonly string[]): Promise<void> {
  if (!removedFiles.length || !await pkg.hasPart(CONTENT_TYPES_PART)) return
  const removed = new Set(removedFiles), xml = await pkg.readText(CONTENT_TYPES_PART)
  const cleaned = xml.replace(OVERRIDE_RE, (whole, raw: string) => {
    const p = parseXmlAttributes(raw).PartName
    return p !== undefined && removed.has(p.replace(/^\/+/, '')) ? '\n' : whole
  })
  if (cleaned !== xml) await pkg.writeText(CONTENT_TYPES_PART, cleaned)
}

export async function cleanUnusedFiles(pkg: OfficePackagePort): Promise<string[]> {
  const removed = [...await removeOrphanedSlides(pkg), ...await removeTrashDirectory(pkg)]
  const maxPasses = (await pkg.listParts()).length + 1
  for (let pass = 0; pass < maxPasses; pass += 1) {
    const rels = await removeOrphanedRelationshipFiles(pkg), resources = await removeOrphanedFiles(pkg, await getReferencedFiles(pkg))
    if (!rels.length && !resources.length) break
    removed.push(...rels, ...resources)
    if (pass === maxPasses - 1) throw new OfficePackageError('Office cleanup did not reach a fixed point')
  }
  if (removed.length) await updateContentTypes(pkg, removed)
  return removed
}

export const resolveRelationshipTarget = (relationshipPart: string, target: string): string =>
  joinOfficePartName(relationshipPart.slice(0, relationshipPart.lastIndexOf('/_rels/')), target)

async function collectReferences(pkg: OfficePackagePort, match: (part: string) => boolean): Promise<ReadonlySet<string>> {
  const refs = new Set<string>()
  for (const relPart of (await pkg.listParts()).filter(match)) {
    for (const rel of parseOoxmlRelationships(await pkg.readText(relPart))) {
      if (rel.targetMode?.toLowerCase() === 'external') continue
      try { refs.add(relationshipTargetPartName(relPart, rel.target)) } catch (e) { if (!(e instanceof OfficePackageError)) throw e }
    }
  }
  return refs
}
