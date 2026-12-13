// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { decodeXmlEntities, xmlLocalName } from '../../skills/powerpoint/xml.js'

export interface XmlNode {
  readonly name: string; readonly attributes: Readonly<Record<string, string>>; readonly children: readonly (XmlNode | string)[]
}
type MutableNode = { name: string; attributes: Record<string, string>; children: (MutableNode | string)[] }

export class XmlTooComplexError extends Error {
  constructor(readonly limit: number) { super(`The document has more than ${limit} XML elements`); this.name = 'XmlTooComplexError' }
}

const ATTRIBUTE_RE = /([^\s=/>]+)\s*=\s*(?:"([^"]*)"|'([^']*)')/g
const SKIP_MARKERS: readonly [string, string, boolean][] = [['<!--', '-->', false], ['<![CDATA[', ']]>', true], ['<?', '?>', false]]

export function parseXmlTree(source: string, maxElements = 2_000_000): XmlNode {
  const root: MutableNode = { name: '#document', attributes: {}, children: [] }, stack: MutableNode[] = [root]
  let elements = 0, cursor = 0
  const pushText = (v: string): void => { if (v) stack[stack.length - 1]!.children.push(v) }
  outer: while (cursor < source.length) {
    const open = source.indexOf('<', cursor)
    if (open < 0) { pushText(decodeXmlEntities(source.slice(cursor))); break }
    if (open > cursor) pushText(decodeXmlEntities(source.slice(cursor, open)))
    for (const [prefix, suffix, emit] of SKIP_MARKERS) {
      if (!source.startsWith(prefix, open)) continue
      const end = source.indexOf(suffix, open + prefix.length)
      if (emit) pushText(source.slice(open + prefix.length, end < 0 ? source.length : end))
      cursor = end < 0 ? source.length : end + suffix.length
      continue outer
    }
    if (source.startsWith('<!', open)) {
      let depth = 0, i = open + 2
      for (; i < source.length; i += 1) {
        if (source[i] === '[') depth += 1
        else if (source[i] === ']') depth = Math.max(0, depth - 1)
        else if (source[i] === '>' && depth === 0) { i += 1; break }
      }
      cursor = i; continue
    }
    let quote = '', end = -1
    for (let i = open + 1; i < source.length; i += 1) {
      const ch = source[i]!
      if (quote) { if (ch === quote) quote = '' }
      else if (ch === '"' || ch === "'") quote = ch
      else if (ch === '>') { end = i; break }
    }
    if (end < 0) break
    const body = source.slice(open + 1, end)
    cursor = end + 1
    if (body.startsWith('/')) {
      const name = xmlLocalName(body.slice(1).trim()), at = stack.findLastIndex(n => n.name === name)
      if (at > 0) stack.length = at
      continue
    }
    const selfClosing = body.endsWith('/'), inner = selfClosing ? body.slice(0, -1) : body
    const nameEnd = inner.search(/[\s/]|$/), name = xmlLocalName(inner.slice(0, nameEnd))
    if (!name) continue
    if (++elements > maxElements) throw new XmlTooComplexError(maxElements)
    const attributes: Record<string, string> = {}
    for (const m of inner.slice(nameEnd).matchAll(ATTRIBUTE_RE)) {
      const q = m[1]!
      if (q === 'xmlns' || q.startsWith('xmlns:')) continue
      const local = xmlLocalName(q)
      if (!(local in attributes)) attributes[local] = decodeXmlEntities(m[2] ?? m[3] ?? '')
    }
    const node: MutableNode = { name, attributes, children: [] }
    stack[stack.length - 1]!.children.push(node)
    if (!selfClosing) stack.push(node)
  }
  return root
}

export const childElements = (node: XmlNode | undefined, name?: string): XmlNode[] =>
  node ? node.children.filter((c): c is XmlNode => typeof c !== 'string' && (name === undefined || c.name === name)) : []
export const childElement = (node: XmlNode | undefined, name: string): XmlNode | undefined =>
  node?.children.find((c): c is XmlNode => typeof c !== 'string' && c.name === name)
export const descend = (node: XmlNode | undefined, ...names: string[]): XmlNode | undefined =>
  names.reduce<XmlNode | undefined>((cur, name) => childElement(cur, name), node)
export const ownText = (node: XmlNode | undefined): string =>
  node ? node.children.filter((c): c is string => typeof c === 'string').join('') : ''
