// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { joinOfficePartName, officePartBasename, officePartDirectory } from '../../skills/powerpoint/package.js'
import { decodeXmlEntities, parseOoxmlRelationships, parseXmlAttributes } from '../../skills/powerpoint/xml.js'
import { createOfficeZip, openOfficeZip } from '../../skills/powerpoint/zip.js'

export const XML_HEADER = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
export const REL_NS = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
export const DRAWING_NS = 'http://schemas.openxmlformats.org/drawingml/2006/main'
const PACKAGE_REL_NS = 'http://schemas.openxmlformats.org/package/2006/relationships', TYPES_PART = '[Content_Types].xml'
const TYPES_NS = 'http://schemas.openxmlformats.org/package/2006/content-types'
const INVALID_XML = /[\u0000-\u0008\u000B\u000C\u000E-\u001F\uFFFE\uFFFF]|[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/gu
const ENC = new TextEncoder(), DEC = new TextDecoder(), MAX_PART_BYTES = 200_000_000, MAX_OPEN_BYTES = 500_000_000

export interface PartRelation { readonly id: string; readonly type: string; readonly target: string; readonly external: boolean }

/** Text for an XML text node or attribute. Characters XML cannot hold are dropped. */
export const xmlText = (value: string): string =>
  value.replace(INVALID_XML, '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;')

/**
 * An Office file in memory. Opening one keeps every part byte for byte; only the content-type list and relationship
 * lists are written again, with their original ids.
 */
export class OoxmlPackage {
  private readonly parts = new Map<string, Uint8Array>()
  private readonly defaults = new Map<string, string>([['rels', 'application/vnd.openxmlformats-package.relationships+xml'], ['xml', 'application/xml']])
  private readonly overrides = new Map<string, string>()
  private readonly relations = new Map<string, PartRelation[]>()

  static open(bytes: Uint8Array): OoxmlPackage {
    const pkg = new OoxmlPackage(), zip = openOfficeZip(bytes)
    let total = 0
    for (const name of zip.names) {
      const data = zip.read(name, MAX_PART_BYTES)!
      if ((total += data.byteLength) > MAX_OPEN_BYTES) throw new Error('the file is too large to open once unpacked')
      if (name === TYPES_PART) {
        const xml = DEC.decode(data)
        for (const m of xml.matchAll(/<(?:\w+:)?(Default|Override)\b([^>]*)>/gu)) {
          const a = parseXmlAttributes(m[2] ?? ''), type = a['ContentType']
          if (type === undefined) continue
          if (m[1] === 'Default' && a['Extension']) pkg.defaults.set(a['Extension'].toLowerCase(), type)
          else if (a['PartName']) pkg.overrides.set(decodeXmlEntities(a['PartName']).replace(/^\//u, ''), type)
        }
      } else if (/(?:^|\/)_rels\/[^/]*\.rels$/u.test(name)) {
        const folder = officePartDirectory(name).replace(/(?:^|\/)_rels$/u, ''), base = officePartBasename(name).slice(0, -'.rels'.length)
        pkg.relations.set(folder ? `${folder}/${base}` : base, parseOoxmlRelationships(DEC.decode(data)).map(r => {
          const external = r.targetMode === 'External', target = decodeXmlEntities(r.target)
          return { id: r.id, type: r.type, external, target: external ? target : joinOfficePartName(folder, target) }
        }))
      } else pkg.parts.set(name, data)
    }
    return pkg
  }

  names(): string[] { return [...this.parts.keys()] }
  has(name: string): boolean { return this.parts.has(name) }
  text(name: string): string | undefined { const data = this.parts.get(name); return data && DEC.decode(data) }
  data(name: string): Uint8Array | undefined { return this.parts.get(name) }
  contentType(name: string): string | undefined { return this.overrides.get(name) }

  /** Write an XML part. `type` is its content type; leave it out to keep the one it has. */
  xml(name: string, body: string, type?: string): void {
    this.parts.set(name, ENC.encode(body.startsWith('<?xml') ? body : XML_HEADER + body))
    if (type !== undefined) this.overrides.set(name, type)
  }
  binary(name: string, data: Uint8Array, type: string): void {
    this.parts.set(name, data)
    this.defaults.set(name.slice(name.lastIndexOf('.') + 1).toLowerCase(), type)
  }

  /** Relations of a part; '' is the package itself. Targets are part names, or addresses when external. */
  relationsOf(source: string): readonly PartRelation[] { return this.relations.get(source) ?? [] }
  setRelations(source: string, relations: readonly PartRelation[]): void { this.relations.set(source, [...relations]) }
  relate(source: string, kind: string, target: string, external = false): string {
    const type = kind.includes('/') ? kind : `${REL_NS}/${kind}`, list = this.relations.get(source) ?? []
    const same = list.find(r => r.type === type && r.target === target && r.external === external)
    if (same) return same.id
    const id = `rId${list.reduce((max, r) => Math.max(max, Number(/^rId(\d+)$/u.exec(r.id)?.[1] ?? 0)), 0) + 1}`
    this.relations.set(source, [...list, { id, type, target, external }])
    return id
  }
  target(source: string, kind: string): string | undefined { return this.relationsOf(source).find(r => !r.external && r.type.endsWith(`/${kind}`))?.target }

  remove(name: string): void { this.parts.delete(name); this.overrides.delete(name); this.relations.delete(name) }
  /** First unused name such as ppt/slides/slide4.xml. */
  freshName(prefix: string, suffix: string): string {
    let n = 1
    while (this.parts.has(`${prefix}${n}${suffix}`)) n += 1
    return `${prefix}${n}${suffix}`
  }

  bytes(): Uint8Array {
    const entries = [...this.parts].map(([name, data]) => ({ name, data }))
    const add = (name: string, xml: string): void => { entries.push({ name, data: ENC.encode(XML_HEADER + xml) }) }
    for (const [source, list] of this.relations) {
      if (!list.length || (source !== '' && !this.parts.has(source))) continue
      const folder = source ? officePartDirectory(source) : '', base = source ? officePartBasename(source) : ''
      add(`${folder ? `${folder}/` : ''}_rels/${base}.rels`, `<Relationships xmlns="${PACKAGE_REL_NS}">${list.map(r =>
        `<Relationship Id="${xmlText(r.id)}" Type="${xmlText(r.type)}" Target="${xmlText(r.external ? r.target : relativeTarget(folder, r.target))}"${r.external ? ' TargetMode="External"' : ''}/>`).join('')}</Relationships>`)
    }
    add(TYPES_PART, `<Types xmlns="${TYPES_NS}">${[...this.defaults].map(([ext, type]) => `<Default Extension="${xmlText(ext)}" ContentType="${xmlText(type)}"/>`).join('')}${
      [...this.overrides].filter(([name]) => this.parts.has(name)).map(([name, type]) => `<Override PartName="/${xmlText(name)}" ContentType="${xmlText(type)}"/>`).join('')}</Types>`)
    return createOfficeZip(entries)
  }
}

function relativeTarget(folder: string, target: string): string {
  const from = folder ? folder.split('/') : [], to = target.split('/')
  let shared = 0
  while (shared < from.length && shared < to.length - 1 && from[shared] === to[shared]) shared += 1
  return [...from.slice(shared).map(() => '..'), ...to.slice(shared)].join('/')
}

/** Title, author and dates that Word, Excel and PowerPoint show under File > Info. */
export function addCoreProperties(pkg: OoxmlPackage, title: string, author: string, now: Date): void {
  const stamp = now.toISOString().replace(/\.\d{3}Z$/u, 'Z')
  pkg.xml('docProps/core.xml', `<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:title>${xmlText(title)}</dc:title>${author ? `<dc:creator>${xmlText(author)}</dc:creator>` : ''}<dcterms:created xsi:type="dcterms:W3CDTF">${stamp}</dcterms:created><dcterms:modified xsi:type="dcterms:W3CDTF">${stamp}</dcterms:modified></cp:coreProperties>`,
    'application/vnd.openxmlformats-package.core-properties+xml')
  pkg.relate('', 'http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties', 'docProps/core.xml')
}

export interface PictureInfo { readonly bytes: Uint8Array; readonly extension: 'png' | 'jpeg' | 'gif'; readonly width: number; readonly height: number }
export const PICTURE_TYPES: Readonly<Record<PictureInfo['extension'], string>> = { png: 'image/png', jpeg: 'image/jpeg', gif: 'image/gif' }

/** Format and pixel size read from the file itself, so a wrong extension cannot make a broken document. */
export function pictureInfo(bytes: Uint8Array): PictureInfo | undefined {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const sized = (extension: PictureInfo['extension'], width: number, height: number): PictureInfo | undefined => width > 0 && height > 0 ? { bytes, extension, width, height } : undefined
  if (bytes.length > 24 && view.getUint32(0) === 0x89504e47) return sized('png', view.getUint32(16), view.getUint32(20))
  if (bytes.length > 10 && view.getUint32(0) === 0x47494638) return sized('gif', view.getUint16(6, true), view.getUint16(8, true))
  if (bytes.length < 4 || view.getUint16(0) !== 0xffd8) return undefined
  for (let at = 2; at + 9 < bytes.length;) {
    if (bytes[at] !== 0xff) return undefined
    const marker = bytes[at + 1]!
    if (marker === 0xff) { at += 1; continue }
    if (marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc) return sized('jpeg', view.getUint16(at + 7), view.getUint16(at + 5))
    at += 2 + view.getUint16(at + 2)
  }
  return undefined
}

/** A six-digit colour such as 1F4E79 from "#1f4e79" or "1f4e79"; undefined when it is not one. */
export const hexColor = (value: string): string | undefined => /^#?([0-9a-f]{6})$/iu.exec(value.trim())?.[1]?.toUpperCase()
/** Mix a colour with white (amount above 0) or black (below 0); 1 is all white, -1 all black. */
export function tint(color: string, amount: number): string {
  const end = amount > 0 ? 255 : 0, share = Math.abs(amount)
  return [0, 2, 4].map(i => Math.round(Number.parseInt(color.slice(i, i + 2), 16) * (1 - share) + end * share).toString(16).padStart(2, '0')).join('').toUpperCase()
}
