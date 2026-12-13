// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { OfficePackageError } from './errors.js'
import { parseXmlAttributes, tokenizeOoxmlXml, xmlLocalName } from './xml.js'

export interface OoxmlTreeAttribute { name: string; value: string }
export interface OoxmlTreeElement { attributes: OoxmlTreeAttribute[]; children: OoxmlTreeNode[]; kind: 'element'; name: string; selfClosing: boolean }
export interface OoxmlTreeText { kind: 'text'; value: string }
export interface OoxmlTreeRaw { kind: 'raw'; value: string }
export type OoxmlTreeNode = OoxmlTreeElement | OoxmlTreeRaw | OoxmlTreeText
export interface OoxmlTreeDocument { children: OoxmlTreeNode[] }

const CLOSE_TAG_RE = /^<\/\s*([A-Za-z_][\w:.-]*)\s*>$/
const OPEN_TAG_RE = /^<\s*([A-Za-z_][\w:.-]*)([\s\S]*?)>$/
const SELF_CLOSE_RE = /\/\s*$/

export function parseOoxmlTree(xml: string): OoxmlTreeDocument {
  const tokens = tokenizeOoxmlXml(xml)
  if (tokens.length === 0) throw new OfficePackageError('XML payload could not be tokenized')
  const document: OoxmlTreeDocument = { children: [] }
  const stack: OoxmlTreeElement[] = []
  for (const token of tokens) {
    const children = stack.at(-1)?.children ?? document.children
    if (token.startsWith('<!--') || token.startsWith('<![CDATA[') || token.startsWith('<?')) { children.push({ kind: 'raw', value: token }); continue }
    if (token.startsWith('</')) {
      const name = CLOSE_TAG_RE.exec(token)?.[1], open = stack.pop()
      if (name === undefined || open === undefined || open.name !== name) throw new OfficePackageError(`Malformed XML close tag: ${token.slice(0, 80)}`)
      continue
    }
    if (token.startsWith('<')) {
      const m = OPEN_TAG_RE.exec(token)
      if (m === null) throw new OfficePackageError(`Malformed XML open tag: ${token.slice(0, 80)}`)
      const raw = m[2] ?? '', selfClosing = SELF_CLOSE_RE.test(raw)
      const attrs = Object.entries(parseXmlAttributes(selfClosing ? raw.replace(SELF_CLOSE_RE, '') : raw)).map(([name, value]) => ({ name, value }))
      const el: OoxmlTreeElement = { attributes: attrs, children: [], kind: 'element', name: m[1] ?? '', selfClosing }
      children.push(el)
      if (!selfClosing) stack.push(el)
      continue
    }
    children.push({ kind: 'text', value: token })
  }
  if (stack.length) throw new OfficePackageError(`Malformed XML: unclosed <${stack.at(-1)?.name ?? ''}>`)
  return document
}

export function serializeOoxmlTree(document: OoxmlTreeDocument): string {
  const out: string[] = []
  for (const child of document.children) writeNode(child, out)
  return out.join('')
}

export function serializeOoxmlNode(node: OoxmlTreeNode): string {
  const out: string[] = []
  writeNode(node, out)
  return out.join('')
}

function writeNode(node: OoxmlTreeNode, out: string[]): void {
  if (node.kind !== 'element') { out.push(node.value); return }
  out.push('<', node.name)
  for (const a of node.attributes) out.push(' ', a.name, '="', a.value.replaceAll('"', '&quot;').replaceAll('<', '&lt;'), '"')
  if (node.selfClosing && !node.children.length) { out.push('/>'); return }
  out.push('>')
  for (const child of node.children) writeNode(child, out)
  out.push('</', node.name, '>')
}

export function findOoxmlElements(document: OoxmlTreeDocument | OoxmlTreeElement, localName: string): OoxmlTreeElement[] {
  const matches: OoxmlTreeElement[] = []
  visitOoxmlElements(document, el => { if (xmlLocalName(el.name) === localName) matches.push(el) })
  return matches
}

export function visitOoxmlElements(document: OoxmlTreeDocument | OoxmlTreeElement, visitor: (element: OoxmlTreeElement) => void): void {
  for (const child of document.children) { if (child.kind === 'element') { visitor(child); visitOoxmlElements(child, visitor) } }
}

export const directOoxmlElements = (element: OoxmlTreeElement, localName: string): OoxmlTreeElement[] =>
  element.children.filter((c): c is OoxmlTreeElement => c.kind === 'element' && xmlLocalName(c.name) === localName)

export function getOoxmlAttribute(element: OoxmlTreeElement, name: string): string | undefined {
  const exact = element.attributes.find(a => a.name === name)
  if (exact !== undefined) return exact.value
  const local = xmlLocalName(name)
  return element.attributes.find(a => xmlLocalName(a.name) === local)?.value
}

export function setOoxmlAttribute(element: OoxmlTreeElement, name: string, value: string): void {
  const existing = element.attributes.find(a => a.name === name)
  if (existing !== undefined) existing.value = value
  else element.attributes.push({ name, value })
}

export const removeOoxmlAttributes = (element: OoxmlTreeElement, predicate: (name: string) => boolean): void => {
  element.attributes = element.attributes.filter(a => !predicate(a.name))
}

export const directOoxmlText = (element: OoxmlTreeElement): string =>
  element.children.filter((c): c is OoxmlTreeText => c.kind === 'text').map(c => c.value).join('')

export const replaceDirectOoxmlText = (element: OoxmlTreeElement, value: string): void => {
  element.children = [{ kind: 'text', value }]
  element.selfClosing = false
}

const isIgnorable = (node: OoxmlTreeNode): boolean =>
  (node.kind === 'text' && !node.value.trim()) || (node.kind === 'raw' && node.value.startsWith('<!--'))

export function onlyIgnorableOoxmlNodesBetween(nodes: readonly OoxmlTreeNode[], left: number, right: number): boolean {
  for (let i = left + 1; i < right; i += 1) { const n = nodes[i]; if (n !== undefined && !isIgnorable(n)) return false }
  return true
}

export function nextOoxmlElementIndex(nodes: readonly OoxmlTreeNode[], current: number): number | undefined {
  for (let i = current + 1; i < nodes.length; i += 1) {
    const n = nodes[i]
    if (n === undefined || isIgnorable(n)) continue
    return n.kind === 'element' ? i : undefined
  }
  return undefined
}

export function removeOoxmlElements(document: OoxmlTreeDocument | OoxmlTreeElement, localName: string): void {
  document.children = document.children.filter(n => n.kind !== 'element' || xmlLocalName(n.name) !== localName)
  for (const child of document.children) if (child.kind === 'element') removeOoxmlElements(child, localName)
}
