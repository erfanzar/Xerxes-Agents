// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isJsonObject, type JsonObject } from '../types/toolCalls.js'

export const ASSISTANT_TOOL_CALLS_MARKER = 'ASSISTANT_TOOL_CALLS'

/** `error` is set when the arguments could not be parsed; such a call must be answered with the error, never run with `input`. */
export interface MarkerToolCall { readonly id: string; readonly input: JsonObject; readonly name: string; readonly error?: string }
export interface MarkerExtraction { readonly text: string; readonly toolCalls: readonly MarkerToolCall[] }

const INVOKE_RE = /<invoke\s+name=(["'])(.*?)\1[^>]*>([\s\S]*?)<\/invoke>/gi
const PARAM_RE = /<parameter\s+name=(["'])(.*?)\1[^>]*>([\s\S]*?)<\/parameter>/gi
// Harness-authority tags a tool result could forge: system reminders and the turn-context envelope.
const SYS_REMINDER_TAG_RE = /<\s*(\/?)\s*(system-reminder|turn-context)\b([^>]*)>/gi
const MAX_ARGUMENT_EXCERPT_CHARS = 120

export function extractAssistantToolCallMarkers(text: string, idPrefix = 'call_marker'): MarkerExtraction {
  const calls: MarkerToolCall[] = []
  const spans: Array<readonly [number, number]> = []
  for (let searchFrom = 0; ;) {
    const markerStart = text.indexOf(ASSISTANT_TOOL_CALLS_MARKER, searchFrom)
    if (markerStart < 0) break
    let cursor = markerStart + ASSISTANT_TOOL_CALLS_MARKER.length
    while (/\s/.test(text[cursor] ?? '')) cursor += 1
    if (text[cursor] === ':') cursor += 1
    while (/\s/.test(text[cursor] ?? '')) cursor += 1
    const decoded = decodeJsonPrefix(text, cursor)
    if (!decoded) { searchFrom = cursor; continue }
    const items = Array.isArray(decoded.value) ? decoded.value : [decoded.value]
    let added = 0
    for (let i = 0; i < items.length; i += 1) {
      const call = normalizeMarkerCall(items[i], `${idPrefix}_${calls.length}`)
      if (call) { calls.push(call); added += 1 }
    }
    if (added) spans.push([markerStart, decoded.end])
    searchFrom = decoded.end
  }
  for (const match of text.matchAll(INVOKE_RE)) {
    const name = (match[2] ?? '').trim()
    if (!name || match.index === undefined) continue
    const input: JsonObject = {}
    for (const p of (match[3] ?? '').matchAll(PARAM_RE)) {
      const key = (p[2] ?? '').trim()
      if (key) input[key] = decodeParameterValue(p[3] ?? '')
    }
    calls.push({ id: `${idPrefix}_${calls.length}`, name, input })
    spans.push([match.index, match.index + match[0].length])
  }
  return { text: stripProviderToolContext(removeSpans(text, spans)).trim(), toolCalls: calls }
}

export function stripAssistantToolCallMarkers(text: string): string {
  const cleaned = extractAssistantToolCallMarkers(text).text
  return cleaned === text.trim() ? text : cleaned
}

export function neutralizeSystemReminders(text: string): string {
  if (!/system-reminder|turn-context/i.test(text)) return text
  return text.replace(SYS_REMINDER_TAG_RE, (_m, closing: string, tag: string, attrs: string) =>
    `[${closing}untrusted-${tag.toLowerCase()}${attrs.replace(/\/\s*$/, '').trimEnd()}]`)
}

function normalizeMarkerCall(value: unknown, fallbackId: string): MarkerToolCall | undefined {
  if (!isJsonObject(value)) return undefined
  const fn = isJsonObject(value.function) ? value.function : undefined
  const name = str(fn?.name) || str(value.name) || str(value.tool_name)
  if (!name) return undefined
  const id = str(value.id) || str(value.tool_call_id) || fallbackId
  const raw = fn?.arguments ?? value.input ?? value.arguments
  if (raw === undefined || raw === null || isJsonObject(raw)) return { id, name, input: raw ?? {} }
  if (typeof raw === 'string') {
    if (raw.trim() === '') return { id, name, input: {} }
    let parsed: unknown
    try { parsed = JSON.parse(raw) } catch (error) {
      return { id, name, input: {}, error: argumentError(name, error instanceof Error ? error.message : String(error), raw) }
    }
    if (isJsonObject(parsed)) return { id, name, input: parsed }
    return { id, name, input: {}, error: argumentError(name, 'arguments must be a JSON object', raw) }
  }
  return { id, name, input: {}, error: argumentError(name, 'arguments must be a JSON object', JSON.stringify(raw)) }
}

function argumentError(name: string, reason: string, raw: string): string {
  const flat = raw.replace(/\s+/gu, ' ').trim()
  const excerpt = flat.length > MAX_ARGUMENT_EXCERPT_CHARS ? `${flat.slice(0, MAX_ARGUMENT_EXCERPT_CHARS)}…` : flat
  return `Arguments for tool ${name} could not be parsed (${reason}). Received: ${excerpt}. The call was not run; re-issue it with the arguments as one valid JSON object.`
}

function decodeParameterValue(value: string): JsonObject[string] {
  const cleaned = value
    .replaceAll('&quot;', '"').replaceAll('&apos;', "'").replaceAll('&#39;', "'")
    .replaceAll('&lt;', '<').replaceAll('&gt;', '>').replaceAll('&amp;', '&').trim()
  if (!cleaned) return ''
  try {
    const parsed: unknown = JSON.parse(cleaned)
    return isJsonValue(parsed) ? parsed : cleaned
  } catch {
    return cleaned
  }
}

function stripProviderToolContext(text: string): string {
  let clean = text
    .replace(/[ \t]*<system-reminder\b[^>]*>[\s\S]*?<\/system-reminder>[ \t]*(?:\n)?/gi, '')
    .replace(/^TOOL_CALL_ID:\s*[^\n]*(?:\n|$)/gim, '')
  const spans: Array<readonly [number, number]> = []
  for (const m of clean.matchAll(/^TOOL:[ \t]*/gim)) {
    if (m.index === undefined) continue
    const decoded = decodeJsonPrefix(clean, m.index + m[0].length)
    if (decoded) spans.push([m.index, decoded.end])
  }
  clean = removeSpans(clean, spans)
  return clean.replace(/^TOOL:\s*(?:\{|\[|None\b|True\b|False\b|"|')[^\n]*(?:\n|$)/gim, '').trim()
}

function removeSpans(text: string, spans: readonly (readonly [number, number])[]): string {
  if (!spans.length) return text
  let clean = text
  for (const [start, end] of [...spans].sort((a, b) => b[0] - a[0])) {
    const before = clean.slice(0, start).trimEnd()
    const after = clean.slice(end).trimStart()
    clean = before && after ? `${before}\n${after}` : before || after
  }
  return clean
}

function decodeJsonPrefix(text: string, start: number): { readonly end: number; readonly value: unknown } | undefined {
  const first = text[start]
  if (first !== '{' && first !== '[') return undefined
  let quote = ''
  let escaped = false
  const stack: string[] = []
  for (let i = start; i < text.length; i += 1) {
    const ch = text[i] ?? ''
    if (quote) {
      if (escaped) escaped = false
      else if (ch === '\\') escaped = true
      else if (ch === quote) quote = ''
      continue
    }
    if (ch === '"' || ch === "'") { quote = ch; continue }
    if (ch === '{') stack.push('}')
    else if (ch === '[') stack.push(']')
    else if (ch === '}' || ch === ']') {
      if (stack.pop() !== ch) return undefined
      if (!stack.length) {
        try { return { end: i + 1, value: JSON.parse(text.slice(start, i + 1)) as unknown } } catch { return undefined }
      }
    }
  }
  return undefined
}

const str = (v: unknown): string => typeof v === 'string' ? v : ''
function isJsonValue(value: unknown): value is JsonObject[string] {
  if (value === null || typeof value === 'boolean' || typeof value === 'number' || typeof value === 'string') return true
  if (Array.isArray(value)) return value.every(isJsonValue)
  return isJsonObject(value) && Object.values(value).every(isJsonValue)
}
