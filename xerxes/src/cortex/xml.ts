// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export interface XmlElement { readonly attributes: Readonly<Record<string, string>>; readonly inner: string; readonly name: string }
interface XmlTag { readonly attributes: Readonly<Record<string, string>>; readonly closing: boolean; readonly end: number; readonly name: string; readonly selfClosing: boolean; readonly start: number }

const NAME_PATTERN = /^[A-Za-z_][A-Za-z0-9_.:-]*$/
const FORBIDDEN_XML = /<\s*[!?]/
const ENTITY_PATTERN = /&(amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);/g
const NAMED_ENTITIES: Readonly<Record<string, string>> = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'" }

/** Extract the first complete named root element from a model response. */
export function parseXmlRoot(source: string, expectedName: string): XmlElement {
  if (!source.trim()) throw new Error('XML response is empty')
  if (FORBIDDEN_XML.test(source)) throw new Error('XML declarations, DTDs, entities, and processing instructions are not allowed')
  const rootName = expectedName.toLowerCase()
  const start = new RegExp(`<${rootName.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}(?=[\\s/>])`, 'i').exec(source)?.index ?? -1
  if (start < 0) throw new Error(`XML response does not contain a <${expectedName}> root`)
  const opening = readTag(source, start)
  if (opening.closing || opening.selfClosing || opening.name !== rootName) throw new Error(`Expected a non-empty <${expectedName}> root element`)
  const close = findClosingTag(source, opening, `<${expectedName}> root element`)
  return { name: opening.name, attributes: opening.attributes, inner: source.slice(opening.end, close.start) }
}

/** Return direct child elements in source order. Text between elements must be whitespace only. */
export function directXmlChildren(source: string): XmlElement[] {
  const children: XmlElement[] = []
  let cursor = 0
  while (cursor < source.length) {
    const next = source.indexOf('<', cursor)
    if (next < 0) {
      if (source.slice(cursor).trim()) throw new Error('Unexpected text between XML elements')
      break
    }
    if (source.slice(cursor, next).trim()) throw new Error('Unexpected text between XML elements')
    const opening = readTag(source, next)
    if (opening.closing) throw new Error(`Unexpected closing </${opening.name}> tag`)
    if (opening.selfClosing) {
      children.push({ name: opening.name, attributes: opening.attributes, inner: '' })
      cursor = opening.end
      continue
    }
    const close = findClosingTag(source, opening, `<${opening.name}> element`)
    children.push({ name: opening.name, attributes: opening.attributes, inner: source.slice(opening.end, close.start) })
    cursor = close.end
  }
  return children
}

export const xmlChild = (children: readonly XmlElement[], name: string): XmlElement | undefined =>
  children.find(c => c.name === name.toLowerCase())

export function xmlText(element: XmlElement | undefined, fallback = ''): string {
  if (!element) return fallback
  if (element.inner.includes('<')) throw new Error(`<${element.name}> cannot contain nested markup`)
  return decodeEntities(element.inner).trim()
}

export function xmlIdentifiers(element: XmlElement | undefined): string[] {
  const text = xmlText(element)
  return text ? [...new Set(text.split(/[\s,]+/).map(v => v.trim()).filter(Boolean))] : []
}

export function xmlBoolean(element: XmlElement | undefined, fallback = false): boolean {
  const v = xmlText(element).toLowerCase()
  if (!v) return fallback
  if (v === 'true' || v === '1' || v === 'yes') return true
  if (v === 'false' || v === '0' || v === 'no') return false
  throw new Error(`Invalid XML boolean value: ${v}`)
}

function findClosingTag(source: string, opening: XmlTag, label: string): XmlTag {
  let depth = 1, scan = opening.end
  while (depth > 0) {
    const next = source.indexOf('<', scan)
    if (next < 0) throw new Error(`Unclosed ${label}`)
    const tag = readTag(source, next)
    if (tag.name === opening.name) depth += tag.closing ? -1 : tag.selfClosing ? 0 : 1
    if (depth === 0) return tag
    scan = tag.end
  }
  throw new Error(`Unclosed ${label}`)
}

function readTag(source: string, start: number): XmlTag {
  if (source[start] !== '<') throw new Error('Expected an XML tag')
  const first = source[start + 1]
  if (!first || first === '!' || first === '?') throw new Error('Unsupported XML declaration or markup')
  let quote: '"' | "'" | undefined, end = start + 1
  for (; end < source.length; end += 1) {
    const c = source[end]
    if (!c) break
    if (quote) { if (c === quote) quote = undefined }
    else if (c === '"' || c === "'") quote = c
    else if (c === '>') break
  }
  if (end >= source.length || source[end] !== '>') throw new Error('Unterminated XML tag')
  if (quote) throw new Error('Unterminated XML attribute quote')
  let content = source.slice(start + 1, end).trim()
  const closing = content.startsWith('/')
  if (closing) content = content.slice(1).trim()
  const selfClosing = !closing && content.endsWith('/')
  if (selfClosing) content = content.slice(0, -1).trim()
  const space = content.search(/\s/)
  const rawName = space < 0 ? content : content.slice(0, space)
  const attrSource = space < 0 ? '' : content.slice(space).trim()
  if (!NAME_PATTERN.test(rawName)) throw new Error(`Invalid XML tag name: ${rawName}`)
  if (closing && attrSource) throw new Error(`Closing </${rawName}> tag cannot have attributes`)
  return { name: rawName.toLowerCase(), attributes: closing ? {} : parseAttributes(attrSource), closing, selfClosing, start, end: end + 1 }
}

function parseAttributes(source: string): Readonly<Record<string, string>> {
  if (!source) return {}
  const values: Record<string, string> = {}
  let i = 0
  const skipWs = (): void => { while (/\s/.test(source[i] ?? '')) i += 1 }
  while (i < source.length) {
    skipWs()
    if (i >= source.length) break
    const m = /^[A-Za-z_][A-Za-z0-9_.:-]*/.exec(source.slice(i))
    if (!m) throw new Error('Invalid XML attribute name')
    const name = m[0]
    i += name.length
    skipWs()
    if (source[i] !== '=') throw new Error(`Attribute ${name} must use a quoted value`)
    i += 1
    skipWs()
    const quote = source[i]
    if (quote !== '"' && quote !== "'") throw new Error(`Attribute ${name} must use a quoted value`)
    const end = source.indexOf(quote, i + 1)
    if (end < 0) throw new Error(`Unterminated value for attribute ${name}`)
    if (Object.hasOwn(values, name)) throw new Error(`Duplicate XML attribute: ${name}`)
    values[name] = decodeEntities(source.slice(i + 1, end))
    i = end + 1
  }
  return values
}

function decodeEntities(source: string): string {
  if (source.replace(ENTITY_PATTERN, '').includes('&')) throw new Error('Only predefined XML entities are allowed')
  return source.replace(ENTITY_PATTERN, (_whole, entity: string) => {
    const named = NAMED_ENTITIES[entity]
    if (named !== undefined) return named
    const code = entity.startsWith('#x') ? Number.parseInt(entity.slice(2), 16) : Number.parseInt(entity.slice(1), 10)
    if (!Number.isSafeInteger(code) || code < 0 || code > 0x10ffff) throw new Error(`Invalid numeric XML entity: &${entity};`)
    return String.fromCodePoint(code)
  })
}
