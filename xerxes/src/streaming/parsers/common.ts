// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isJsonObject, type JsonObject, type JsonValue } from '../../types/toolCalls.js'
import type { ParsedToolCall } from './types.js'

const TAGGED_PARAM_RE = /<parameter=([A-Za-z0-9_.-]+)>\s*([\s\S]*?)\s*<\/parameter>/gi

export function assertParserText(text: string): void {
  if (typeof text !== 'string') throw new TypeError('tool-call parser text must be a string')
}

export function parseToolCallBlocks(text: string, openTag: string, closeTag: string): ParsedToolCall[] {
  assertParserText(text)
  if (!openTag || !closeTag) return []
  return parseTaggedJsonObjects(text, openTag, closeTag, p => {
    const name = p.name || p.function || p.tool
    if (!name) return undefined
    const args = p.arguments || p.input || p.parameters || {}
    return { name: String(name), arguments: isJsonObject(args) ? args : {}, rawId: '' }
  })
}

export const parseXmlToolCalls = (text: string): ParsedToolCall[] => parseToolCallBlocks(text, '<tool_call>', '</tool_call>')

export function parseLlamaToolCalls(text: string): ParsedToolCall[] {
  assertParserText(text)
  return [
    ...parseTaggedJsonObjects(text, '<|python_tag|>', '<|eom_id|>', p => {
      if (!p.name) return undefined
      const args = p.parameters || p.arguments || {}
      return { name: String(p.name), arguments: isJsonObject(args) ? args : {}, rawId: '' }
    }),
    ...parseLlamaFunctionCalls(text),
  ]
}

export function decodeJsonCompositeAt(text: string, start: number): { readonly end: number; readonly value: JsonValue } | undefined {
  const end = findJsonCompositeEnd(text, start)
  if (end === undefined) return undefined
  try { return { end, value: JSON.parse(text.slice(start, end)) as JsonValue } } catch { return undefined }
}

export function skipWhitespace(text: string, start: number): number {
  let pos = start
  while (pos < text.length && (text[pos] ?? '').trim() === '') pos += 1
  return pos
}

export const stringFromJson = (value: JsonValue | undefined): string => (value === undefined ? '' : String(value))

function parseTaggedJsonObjects(
  text: string,
  openTag: string,
  closeTag: string,
  normalize: (payload: JsonObject) => ParsedToolCall | undefined,
): ParsedToolCall[] {
  const calls: ParsedToolCall[] = []
  for (let pos = 0; pos < text.length;) {
    const opening = text.indexOf(openTag, pos)
    if (opening < 0) break
    const payloadStart = skipWhitespace(text, opening + openTag.length)
    const decoded = text[payloadStart] === '{' ? decodeJsonCompositeAt(text, payloadStart) : undefined
    if (!decoded || !isJsonObject(decoded.value)) { pos = opening + openTag.length; continue }
    const closing = skipWhitespace(text, decoded.end)
    if (!text.startsWith(closeTag, closing)) { pos = opening + openTag.length; continue }
    const call = normalize(decoded.value)
    if (call) calls.push(call)
    pos = closing + closeTag.length
  }
  return calls
}

function parseLlamaFunctionCalls(text: string): ParsedToolCall[] {
  const calls: ParsedToolCall[] = []
  const openTag = '<function='
  const closeTag = '</function>'
  for (let pos = 0; pos < text.length;) {
    const opening = text.indexOf(openTag, pos)
    if (opening < 0) break
    const nameStart = opening + openTag.length
    const nameEnd = text.indexOf('>', nameStart)
    if (nameEnd < 0) { pos = nameStart; continue }
    const payloadStart = skipWhitespace(text, nameEnd + 1)
    if (text[payloadStart] === '{') {
      const decoded = decodeJsonCompositeAt(text, payloadStart)
      const closing = decoded && isJsonObject(decoded.value) ? skipWhitespace(text, decoded.end) : -1
      if (closing < 0 || !text.startsWith(closeTag, closing) || !decoded || !isJsonObject(decoded.value)) { pos = nameStart; continue }
      calls.push({ name: text.slice(nameStart, nameEnd).trim(), arguments: decoded.value, rawId: '' })
      pos = closing + closeTag.length
      continue
    }
    const closing = text.indexOf(closeTag, payloadStart)
    if (closing < 0) { pos = nameEnd + 1; continue }
    const args = parseTaggedParameters(text.slice(payloadStart, closing))
    if (!args) { pos = nameEnd + 1; continue }
    calls.push({ name: text.slice(nameStart, nameEnd).trim(), arguments: args, rawId: '' })
    pos = closing + closeTag.length
  }
  return calls
}

function parseTaggedParameters(body: string): JsonObject | undefined {
  const args: JsonObject = {}
  let found = false
  for (const m of body.matchAll(TAGGED_PARAM_RE)) {
    const name = m[1]
    const raw = m[2]?.trim() ?? ''
    if (!name || !raw) continue
    const shouldDecode = /^['"{\[-]|^(?:true|false|null|\d+)$/.test(raw)
    if (shouldDecode) {
      try { args[name] = JSON.parse(raw) as JsonValue } catch { args[name] = raw }
    } else {
      args[name] = raw
    }
    found = true
  }
  return found ? args : undefined
}

function findJsonCompositeEnd(text: string, start: number): number | undefined {
  const opening = text[start]
  if (opening !== '{' && opening !== '[') return undefined
  const closers: string[] = [opening === '{' ? '}' : ']']
  let escaped = false
  let inString = false
  for (let i = start + 1; i < text.length; i += 1) {
    const ch = text[i] ?? ''
    if (inString) {
      if (escaped) escaped = false
      else if (ch === '\\') escaped = true
      else if (ch === '"') inString = false
      continue
    }
    if (ch === '"') inString = true
    else if (ch === '{') closers.push('}')
    else if (ch === '[') closers.push(']')
    else if (ch === '}' || ch === ']') {
      if (closers.pop() !== ch) return undefined
      if (!closers.length) return i + 1
    }
  }
  return undefined
}
