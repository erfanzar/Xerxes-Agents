// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { JsonObject } from '../types/toolCalls.js'

const VALID_JSON_ESCAPES = new Set(['"', '\\', '/', 'b', 'f', 'n', 'r', 't', 'u'])
const CONTROL_ESCAPES: Readonly<Record<string, string>> = {
  '\b': '\\b', '\f': '\\f', '\n': '\\n', '\r': '\\r', '\t': '\\t',
}

/** Escape raw control characters and invalid backslashes inside JSON string literals. */
export function repairJson(json: string): string {
  let out = '', inString = false
  for (let i = 0; i < json.length; i += 1) {
    const ch = json[i]!
    if (!inString) { out += ch; if (ch === '"') inString = true; continue }
    if (ch === '"') { out += ch; inString = false; continue }
    if (ch === '\\') {
      const next = json[i + 1]
      if (next === undefined) { out += '\\\\'; continue }
      if (next === 'u' && /^[0-9a-fA-F]{4}$/.test(json.slice(i + 2, i + 6))) {
        out += `\\u${json.slice(i + 2, i + 6)}`; i += 5; continue
      }
      if (VALID_JSON_ESCAPES.has(next)) { out += `\\${next}`; i += 1; continue }
      out += '\\\\'; continue
    }
    const cp = ch.codePointAt(0)
    out += cp !== undefined && cp <= 0x1f ? (CONTROL_ESCAPES[ch] ?? `\\u${cp.toString(16).padStart(4, '0')}`) : ch
  }
  return out
}

export function parseJsonWithRepair<T>(json: string): T {
  try { return JSON.parse(json) as T } catch (error) {
    const repaired = repairJson(json)
    if (repaired !== json) return JSON.parse(repaired) as T
    throw error
  }
}

function parsePartialJson(input: string): unknown {
  const s = input.trim(), len = s.length
  if (!len) throw new Error('empty')
  let idx = 0
  const skip = () => { while (idx < len && ' \n\r\t'.includes(s[idx]!)) idx += 1 }
  const parseStr = (): string => {
    const start = idx; let esc = false; idx += 1
    while (idx < len && (s[idx] !== '"' || (esc && s[idx - 1] === '\\'))) { esc = s[idx] === '\\' ? !esc : false; idx += 1 }
    if (s[idx] === '"') return JSON.parse(s.slice(start, ++idx - Number(esc))) as string
    try { return JSON.parse(`${s.slice(start, idx - Number(esc))}"`) as string }
    catch { return JSON.parse(`${s.slice(start, s.lastIndexOf('\\'))}"`) as string }
  }
  const parseObj = (): Record<string, unknown> => {
    idx += 1; skip()
    const obj: Record<string, unknown> = {}
    try {
      while (s[idx] !== '}') {
        skip(); if (idx >= len) return obj
        const key = parseStr(); skip(); idx += 1
        try { obj[key] = parseAny() } catch { return obj }
        skip(); if (s[idx] === ',') idx += 1
      }
    } catch { return obj }
    idx += 1
    return obj
  }
  const parseArr = (): unknown[] => {
    idx += 1
    const arr: unknown[] = []
    try {
      while (s[idx] !== ']') { arr.push(parseAny()); skip(); if (s[idx] === ',') idx += 1 }
    } catch { return arr }
    idx += 1
    return arr
  }
  const parseNum = (): number => {
    const start = idx
    if (idx === 0) {
      if (s === '-') throw new Error('partial')
      try { return JSON.parse(s) as number } catch { return JSON.parse(s.slice(0, s.lastIndexOf('e'))) as number }
    }
    if (s[idx] === '-') idx += 1
    while (idx < len && !',]}'.includes(s[idx]!)) idx += 1
    const slice = s.slice(start, idx)
    if (slice === '-') throw new Error('partial')
    try { return JSON.parse(slice) as number } catch { return JSON.parse(s.slice(start, s.lastIndexOf('e'))) as number }
  }
  const matchLit = (lit: string, minLen = 1): boolean =>
    s.slice(idx, idx + lit.length) === lit || (len - idx >= minLen && len - idx < lit.length && lit.startsWith(s.slice(idx)))
  const parseAny = (): unknown => {
    skip(); if (idx >= len) throw new Error('eof')
    const ch = s[idx]
    if (ch === '"') return parseStr()
    if (ch === '{') return parseObj()
    if (ch === '[') return parseArr()
    if (matchLit('null')) { idx += 4; return null }
    if (matchLit('true')) { idx += 4; return true }
    if (matchLit('false')) { idx += 5; return false }
    if (matchLit('Infinity')) { idx += 8; return Infinity }
    if (matchLit('-Infinity', 2)) { idx += 9; return -Infinity }
    if (matchLit('NaN')) { idx += 3; return NaN }
    return parseNum()
  }
  return parseAny()
}

/** Final (call-end) tool-argument parse: `error` is present only when the text could not be read as a JSON object. */
export interface ToolArgumentsParse {
  /** Best-effort salvaged object (may be partial or `{}`); never run a call whose `error` is set. */
  readonly arguments: JsonObject
  /** Why parsing failed, plus an excerpt of what was received (at most 120 chars). */
  readonly error?: string
}

const ARGUMENT_EXCERPT_CHARS = 120
const isPlainObject = (v: unknown): v is JsonObject => typeof v === 'object' && v !== null && !Array.isArray(v)
const describeJsonValue = (v: unknown): string => v === null ? 'null' : Array.isArray(v) ? 'an array' : `a ${typeof v}`

/** Excerpt of raw argument text for error messages (collapsed whitespace, at most 120 chars). */
export function toolArgumentsExcerpt(raw: string): string {
  const flat = raw.replace(/\s+/g, ' ').trim()
  return flat.length <= ARGUMENT_EXCERPT_CHARS ? flat : `${flat.slice(0, ARGUMENT_EXCERPT_CHARS - 1)}…`
}

/**
 * Strict counterpart of `parseStreamingJson` for the FINAL argument text of a
 * completed tool call. Empty/whitespace text is a valid empty object. Text that
 * parses (after control-character/escape repair) to an object is accepted. Text
 * that only the partial-JSON salvager can read, or that decodes to a non-object,
 * yields `error` so the caller can answer the call instead of running it with
 * silently dropped arguments.
 */
export function parseToolArgumentsStrict(raw: string | undefined): ToolArgumentsParse {
  if (!raw || !raw.trim()) return { arguments: {} }
  let parsed: unknown, reason: string
  try { parsed = parseJsonWithRepair<unknown>(raw) } catch (error) {
    reason = `invalid JSON: ${error instanceof Error ? error.message : String(error)}`
    const salvaged = parseStreamingJson<unknown>(raw)
    return { arguments: isPlainObject(salvaged) ? salvaged : {}, error: `${reason}. Received: ${toolArgumentsExcerpt(raw)}` }
  }
  if (isPlainObject(parsed)) return { arguments: parsed }
  reason = `decoded to ${describeJsonValue(parsed)}, not a JSON object`
  return { arguments: {}, error: `${reason}. Received: ${toolArgumentsExcerpt(raw)}` }
}

/**
 * Final tool arguments from either raw text (strict parse) or an already-decoded
 * value. Non-object decoded values are reported as errors, never thrown.
 */
export function finalToolArguments(raw: unknown): ToolArgumentsParse {
  if (raw === undefined || raw === null || typeof raw === 'string') return parseToolArgumentsStrict(raw ?? undefined)
  if (isPlainObject(raw)) return { arguments: raw }
  return { arguments: {}, error: `decoded to ${describeJsonValue(raw)}, not a JSON object. Received: ${toolArgumentsExcerpt(JSON.stringify(raw) ?? String(raw))}` }
}

/** Spread helper: `{ argumentsError }` only when the parse failed (exactOptionalPropertyTypes-safe). */
export const argumentsErrorField = (parse: ToolArgumentsParse): { readonly argumentsError?: string } =>
  parse.error === undefined ? {} : { argumentsError: parse.error }

/** Zero-dependency drop-in replacement for `@earendil-works/pi-ai`'s `parseStreamingJson`. */
export function parseStreamingJson<T = Record<string, unknown>>(partialJson: string | undefined): T {
  if (!partialJson || !partialJson.trim()) return {} as T
  try { return parseJsonWithRepair<T>(partialJson) } catch {
    try { return (parsePartialJson(partialJson) ?? {}) as T } catch {
      try { return (parsePartialJson(repairJson(partialJson)) ?? {}) as T } catch { return {} as T }
    }
  }
}
