// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { OfficePackageError } from './errors.js'

export interface OoxmlRelationship { readonly id: string; readonly target: string; readonly targetMode?: string; readonly type: string }

const NAMED_ENTITIES: Readonly<Record<string, string>> = { lt: '<', gt: '>', amp: '&', quot: '"', apos: "'" }
const ENTITY_RE = /&(#x[0-9a-fA-F]+|#\d+|lt|gt|amp|quot|apos);/gu
const ATTR_RE = /([A-Za-z_][\w:.-]*)\s*=\s*(["'])([\s\S]*?)\2/g
const REL_RE = /<Relationship\b([\s\S]*?)(?:\/\s*>|>\s*<\/Relationship\s*>)/gi
const REL_REMOVE_RE = /\s*<Relationship\b([\s\S]*?)(?:\/\s*>|>\s*<\/Relationship\s*>)\s*/gi
const CLOSE_TAG_RE = /^<\/\s*([A-Za-z_][\w:.-]*)\s*>$/
const OPEN_TAG_RE = /^<\s*([A-Za-z_][\w:.-]*)([\s\S]*?)>$/
const SELF_CLOSE_RE = /\/\s*$/
const SPECIAL_TOKS: readonly (readonly [string, string, string])[] = [
  ['<!--', '-->', 'comment'], ['<![CDATA[', ']]>', 'CDATA section'], ['<?', '?>', 'processing instruction'],
]

export const xmlLocalName = (name: string): string => { const i = name.lastIndexOf(':'); return i < 0 ? name : name.slice(i + 1) }

export function decodeXmlEntities(value: string): string {
  if (!value.includes('&')) return value
  return value.replace(ENTITY_RE, (whole, entity: string) => {
    const named = NAMED_ENTITIES[entity]
    if (named !== undefined) return named
    const code = entity[1] === 'x' ? Number.parseInt(entity.slice(2), 16) : Number.parseInt(entity.slice(1), 10)
    return Number.isSafeInteger(code) && code > 0 && code <= 0x10ffff && (code < 0xd800 || code > 0xdfff) ? String.fromCodePoint(code) : whole
  })
}

export const escapeXmlAttribute = (value: string): string =>
  value.replaceAll('&', '&amp;').replaceAll('"', '&quot;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')

export function parseXmlAttributes(source: string): Readonly<Record<string, string>> {
  const attributes: Record<string, string> = {}
  for (const m of source.matchAll(ATTR_RE)) if (m[1] !== undefined && m[3] !== undefined) attributes[m[1]] = m[3]
  return attributes
}

function parseRel(rawAttributes: string): OoxmlRelationship | undefined {
  const a = parseXmlAttributes(rawAttributes)
  if (!a.Id || !a.Target || !a.Type) return undefined
  return { id: a.Id, target: a.Target, type: a.Type, ...(a.TargetMode === undefined ? {} : { targetMode: a.TargetMode }) }
}

export function parseOoxmlRelationships(xml: string): readonly OoxmlRelationship[] {
  const out: OoxmlRelationship[] = []
  for (const m of xml.matchAll(REL_RE)) { const r = parseRel(m[1] ?? ''); if (r !== undefined) out.push(r) }
  return out
}

export function removeOoxmlRelationships(xml: string, predicate: (relationship: OoxmlRelationship) => boolean): string {
  return xml.replace(REL_REMOVE_RE, (whole, raw: string) => {
    const r = parseRel(raw)
    return r !== undefined && predicate(r) ? '\n' : whole
  })
}

export const appendXmlChild = (xml: string, qualifiedName: string, child: string): string =>
  appendBeforeLastClose(xml, new RegExp(`</${escapeRegExp(qualifiedName)}\\s*>`, 'gi'), child, `Expected closing XML tag </${qualifiedName}> was not found`)

export const appendXmlChildByLocalName = (xml: string, localName: string, child: string): string =>
  appendBeforeLastClose(xml, new RegExp(`</(?:[A-Za-z_][\\w.-]*:)?${escapeRegExp(localName)}\\s*>`, 'gi'), child, `Expected closing XML tag for ${localName} was not found`)

export function expandEmptyXmlElement(xml: string, qualifiedName: string, child: string): string | undefined {
  const m = new RegExp(`<${escapeRegExp(qualifiedName)}\\b([^>]*)/\\s*>`, 'i').exec(xml)
  return m === null ? undefined : `${xml.slice(0, m.index)}<${qualifiedName}${m[1] ?? ''}>${child}</${qualifiedName}>${xml.slice(m.index + m[0].length)}`
}

export function tokenizeOoxmlXml(xml: string): readonly string[] {
  const tokens: string[] = []
  let cursor = 0
  while (cursor < xml.length) {
    if (xml[cursor] !== '<') {
      const next = xml.indexOf('<', cursor), end = next < 0 ? xml.length : next
      tokens.push(xml.slice(cursor, end)); cursor = end; continue
    }
    let matchedSpecial = false
    for (const [open, close, label] of SPECIAL_TOKS) {
      if (!xml.startsWith(open, cursor)) continue
      const end = xml.indexOf(close, cursor + open.length)
      if (end < 0) throw new OfficePackageError(`Malformed XML: unclosed ${label}`)
      tokens.push(xml.slice(cursor, end + close.length)); cursor = end + close.length; matchedSpecial = true; break
    }
    if (matchedSpecial) continue
    if (xml.startsWith('<!', cursor)) throw new OfficePackageError('OOXML DTD declarations are not allowed')
    let quote: '"' | "'" | undefined, end = -1
    for (let i = cursor + 1; i < xml.length; i += 1) {
      const ch = xml[i]
      if (quote !== undefined) { if (ch === quote) quote = undefined; continue }
      if (ch === '"' || ch === "'") { quote = ch; continue }
      if (ch === '<') throw new OfficePackageError(`Malformed XML tag: ${xml.slice(cursor, cursor + 80)}`)
      if (ch === '>') { end = i; break }
    }
    if (end < 0) throw new OfficePackageError(`Malformed XML: unclosed tag ${xml.slice(cursor, cursor + 80)}`)
    tokens.push(xml.slice(cursor, end + 1)); cursor = end + 1
  }
  return tokens
}

export function condenseOoxmlXml(xml: string): string {
  const tokens = tokenizeOoxmlXml(xml)
  if (tokens.length === 0) throw new OfficePackageError('XML payload could not be tokenized')
  const stack: string[] = [], output: string[] = []
  for (const token of tokens) {
    if (token.startsWith('<!--')) continue
    if (token.startsWith('<![CDATA[') || token.startsWith('<?')) { output.push(token); continue }
    if (token.startsWith('</')) {
      const name = CLOSE_TAG_RE.exec(token)?.[1]
      if (name === undefined) throw new OfficePackageError(`Malformed XML close tag: ${token.slice(0, 80)}`)
      const expected = stack.pop()
      if (expected !== name) throw new OfficePackageError(`Malformed XML nesting: expected </${expected ?? ''}> but received </${name}>`)
      output.push(token); continue
    }
    if (token.startsWith('<')) {
      const m = OPEN_TAG_RE.exec(token)
      if (m?.[1] === undefined) throw new OfficePackageError(`Malformed XML tag: ${token.slice(0, 80)}`)
      if (!SELF_CLOSE_RE.test(m[2] ?? '')) stack.push(m[1])
      output.push(token); continue
    }
    if (!token.trim() && xmlLocalName(stack.at(-1) ?? '') !== 't') continue
    output.push(token)
  }
  if (stack.length) throw new OfficePackageError(`Malformed XML: unclosed <${stack.at(-1) ?? ''}>`)
  return output.join('')
}

function appendBeforeLastClose(xml: string, re: RegExp, child: string, missingMsg: string): string {
  let last: RegExpExecArray | undefined
  for (const m of xml.matchAll(re)) last = m
  if (last === undefined || last.index === undefined) throw new OfficePackageError(missingMsg)
  return `${xml.slice(0, last.index)}${child}${xml.slice(last.index)}`
}

const escapeRegExp = (value: string): string => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
