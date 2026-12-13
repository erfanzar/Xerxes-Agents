// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isJsonObject, type JsonObject, type JsonSchema, type JsonValue, type ToolCall } from '../types/toolCalls.js'

const PLAIN_WORD = /^[A-Za-z0-9_@%+,./:=-]+$/
const INTEGER_LITERAL = /^-?\d+$/
const NUMBER_LITERAL = /^-?\d+(\.\d+)?$/
const CODE_FENCE_PATTERN = /^```(?:json|jsonc)?\s*\r?\n?([\s\S]*?)\r?\n?```$/i

const UNAMBIGUOUS_PARAMETER_ALIASES: Readonly<Record<string, readonly string[]>> = Object.freeze({
  cmd: ['command'],
  command: ['cmd'],
  cwd: ['workdir', 'working_directory'],
  file_path: ['path', 'filepath'],
  path: ['file_path', 'filepath'],
  workdir: ['cwd', 'working_directory'],
})

export function repairToolCall(call: ToolCall, schema?: JsonSchema): ToolCall {
  let repaired = schema ? repairDeclaredArguments(call.function.arguments, schema) : call.function.arguments
  if (call.function.name === 'exec_command') repaired = repairExecCommandInputs(repaired)
  return repaired === call.function.arguments ? call : { ...call, function: { ...call.function, arguments: repaired } }
}

export function repairDeclaredArguments(inputs: JsonObject, schema: JsonSchema | undefined): JsonObject {
  if (!schema || !isRecord(schema.properties)) return inputs
  const properties = schema.properties
  let next: JsonObject | undefined

  for (const [canonical, aliases] of Object.entries(UNAMBIGUOUS_PARAMETER_ALIASES)) {
    if (!Object.hasOwn(properties, canonical) || Object.hasOwn(inputs, canonical)) continue
    const present = aliases.filter(a => Object.hasOwn(inputs, a) && inputs[a] !== undefined && !Object.hasOwn(properties, a))
    if (present.length !== 1) continue
    const alias = present[0]!
    next ??= { ...inputs }
    next[canonical] = next[alias]!
    delete next[alias]
  }

  const current = next ?? inputs
  for (const [key, rawValue] of Object.entries(current)) {
    const property = Object.hasOwn(properties, key) ? properties[key] : undefined
    if (!isRecord(property) || typeof property.type !== 'string') continue
    const coerced = coerceDeclaredValue(rawValue, property.type)
    if (!Object.is(coerced, rawValue)) { next ??= { ...current }; next[key] = coerced }
  }
  return next ?? inputs
}

export function repairExecCommandInputs(inputs: JsonObject): JsonObject {
  let next = inputs
  if (typeof next.args === 'string') {
    const parsed = parseRepairableJsonContainer(next.args, 'array')
    if (isStringArray(parsed)) next = { ...next, args: [...parsed] }
  }
  const command = next.cmd
  if (typeof command !== 'string') return next
  const words = command.trim().split(/\s+/).filter(Boolean)
  if (!words.length || !words.every(w => PLAIN_WORD.test(w)) || words[0]!.includes('=')) return next
  if (words.length === 1) return words[0] === command ? next : { ...next, cmd: words[0]! }
  const existing = next.args
  if (existing !== undefined && !isStringArray(existing)) return next
  return { ...next, cmd: words[0]!, args: [...words.slice(1), ...(existing ?? [])] }
}

export function parseRepairableJsonContainer(text: string, expectedType: 'array' | 'object'): JsonValue | undefined {
  const trimmed = text.trim()
  const unfenced = CODE_FENCE_PATTERN.exec(trimmed)?.[1]?.trim() ?? trimmed
  const open = expectedType === 'array' ? '[' : '{'
  const close = expectedType === 'array' ? ']' : '}'
  if (!unfenced.startsWith(open) || !unfenced.endsWith(close)) return undefined
  const parsed = tryParseJsonValue(unfenced) ?? tryParseJsonValue(stripTrailingJsonCommas(unfenced))
  if (parsed === undefined) return undefined
  return expectedType === 'array' ? (Array.isArray(parsed) ? parsed : undefined) : (isJsonObject(parsed) ? parsed : undefined)
}

function coerceDeclaredValue(value: JsonValue, expectedType: string): JsonValue {
  if (typeof value !== 'string') return value
  if (expectedType === 'boolean') return value === 'true' ? true : value === 'false' ? false : value
  if (expectedType === 'integer' && INTEGER_LITERAL.test(value)) { const n = Number(value); return Number.isSafeInteger(n) ? n : value }
  if (expectedType === 'number' && NUMBER_LITERAL.test(value)) { const n = Number(value); return Number.isFinite(n) ? n : value }
  if (expectedType === 'array' || expectedType === 'object') return parseRepairableJsonContainer(value, expectedType) ?? value
  return value
}

function stripTrailingJsonCommas(text: string): string {
  let result = ''
  let inString = false
  let escaped = false
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i]!
    if (inString) {
      result += ch
      if (escaped) escaped = false
      else if (ch === '\\') escaped = true
      else if (ch === '"') inString = false
      continue
    }
    if (ch === '"') { inString = true; result += ch; continue }
    if (ch === ',') {
      let j = i + 1
      while (j < text.length && /\s/.test(text[j]!)) j += 1
      if (text[j] === ']' || text[j] === '}') continue
    }
    result += ch
  }
  return result
}

function tryParseJsonValue(text: string): JsonValue | undefined {
  try { const parsed: unknown = JSON.parse(text); return isJsonValue(parsed) ? parsed : undefined } catch { return undefined }
}

function isJsonValue(value: unknown): value is JsonValue {
  if (value === null || typeof value === 'boolean' || typeof value === 'number' || typeof value === 'string') return true
  if (Array.isArray(value)) return value.every(isJsonValue)
  return isJsonObject(value) && Object.values(value).every(isJsonValue)
}

const isRecord = (v: unknown): v is Readonly<Record<string, unknown>> => typeof v === 'object' && v !== null && !Array.isArray(v)
const isStringArray = (v: unknown): v is readonly string[] => Array.isArray(v) && v.every((x: JsonValue) => typeof x === 'string')
