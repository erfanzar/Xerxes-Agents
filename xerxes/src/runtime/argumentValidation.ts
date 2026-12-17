// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord, stringArray } from '../core/parse.js'
import type { JsonObject, JsonSchema } from '../types/toolCalls.js'

export interface ToolArgumentValidationResult {
  readonly coerced: JsonObject | undefined; readonly error: string
  readonly missing: readonly string[]; readonly ok: boolean; readonly toolName: string
}

const INTEGER_LITERAL = /^-?\d+$/
const NUMBER_LITERAL = /^-?\d+(\.\d+)?$/
const MAX_QUOTED_PARAMETERS = 12

export function validateToolArguments(
  toolName: string,
  argumentsValue: unknown,
  schema: JsonSchema | undefined,
): ToolArgumentValidationResult {
  const name = toolName.trim()
  if (!name) throw new TypeError('toolName must be non-empty')
  let payload = argumentsValue
  if (typeof argumentsValue === 'string') {
    try { payload = JSON.parse(argumentsValue) as unknown } catch {
      return invalid(name, `arguments are not valid JSON: ${argumentsValue.slice(0, 200)}`)
    }
  }
  if (!schema || !Object.keys(schema).length) return valid(name, isRecord(payload) ? payload : undefined)
  if (!isRecord(payload)) return invalid(name, `expected arguments to be an object, got ${typeName(payload)}`)

  const required = stringArray(schema.required)
  const properties = isRecord(schema.properties) ? schema.properties : {}
  const missing = required.filter(k => !(k in payload))
  if (missing.length) {
    return { ok: false, toolName: name, coerced: undefined, missing, error: `missing required parameter(s): ${missing.join(', ')}. ${expectedParameters(properties, required)}` }
  }

  let repaired: Record<string, unknown> | undefined
  const requiredSet = new Set(required)
  for (const [key, rawValue] of Object.entries(payload)) {
    const prop = properties[key]
    if (!isRecord(prop)) {
      if (schema.additionalProperties === false) return invalid(name, `unknown parameter '${key}'. ${acceptedParameters(properties)}`)
      continue
    }
    // Models often send `null` for an optional parameter they mean to omit.
    // Treat that as absent unless the schema explicitly accepts null.
    if (rawValue === null) {
      // An explicitly nullable field (OpenAPI `nullable`, a null type or enum member) accepts null as written.
      if (acceptsNull(prop)) continue
      if (!requiredSet.has(key)) {
        repaired ??= { ...payload }
        delete repaired[key]
        continue
      }
    }
    const expectedType = typeof prop.type === 'string' ? prop.type : undefined
    const value = expectedType === undefined ? rawValue : coerceDeclared(rawValue, expectedType)
    if (!Object.is(value, rawValue)) { repaired ??= { ...payload }; repaired[key] = value }
    if (expectedType && !matchesType(value, expectedType)) return invalid(name, `parameter '${key}' expected ${expectedType}, got ${typeName(value)}`)
    const enumVals = Array.isArray(prop.enum) ? prop.enum : undefined
    if (enumVals && !enumVals.some(c => jsonEqual(c, value))) {
      return invalid(name, `parameter '${key}' must be ${formatEnumReq(enumVals)}, got ${formatVal(value)}`)
    }
    if (expectedType === 'array' && Array.isArray(value)) {
      const elemErr = arrayElementError(key, value, prop.items)
      if (elemErr) return invalid(name, elemErr)
    }
  }
  return valid(name, repaired ?? payload)
}

function arrayElementError(key: string, values: readonly unknown[], items: unknown): string | undefined {
  if (!isRecord(items)) return undefined
  const expected = typeof items.type === 'string' ? items.type : undefined
  const allowed = Array.isArray(items.enum) ? items.enum : undefined
  const itemReq = stringArray(items.required)
  const itemProps = isRecord(items.properties) ? items.properties : {}
  for (let i = 0; i < values.length; i += 1) {
    const el = values[i], at = `parameter '${key}[${i}]'`
    if (expected && !matchesType(el, expected)) return `${at} expected ${expected}, got ${typeName(el)}`
    if (allowed && !allowed.some(c => jsonEqual(c, el))) return `${at} must be ${formatEnumReq(allowed)}, got ${formatVal(el)}`
    if (!itemReq.length || !isRecord(el)) continue
    const missing = itemReq.filter(f => !(f in el))
    if (missing.length) return `${at} is missing required field(s): ${missing.join(', ')}. ${expectedParameters(itemProps, itemReq)}`
  }
  return undefined
}

export function coerceDeclared(value: unknown, expectedType: string): unknown {
  if (typeof value !== 'string') return value
  if (expectedType === 'boolean') return value === 'true' ? true : value === 'false' ? false : value
  if (expectedType === 'integer' && INTEGER_LITERAL.test(value)) { const n = Number(value); return Number.isSafeInteger(n) ? n : value }
  if (expectedType === 'number' && NUMBER_LITERAL.test(value)) { const n = Number(value); return Number.isFinite(n) ? n : value }
  if (expectedType === 'array' || expectedType === 'object') {
    const text = value.trim()
    if (!text.startsWith(expectedType === 'array' ? '[' : '{')) return value
    try {
      const parsed = JSON.parse(text) as unknown
      if (expectedType === 'array' ? Array.isArray(parsed) : isRecord(parsed)) return parsed
    } catch { /* fall through */ }
  }
  return value
}

const valid = (toolName: string, coerced: Record<string, unknown> | undefined): ToolArgumentValidationResult => ({ ok: true, toolName, coerced: coerced as JsonObject | undefined, error: '', missing: [] })
const invalid = (toolName: string, error: string): ToolArgumentValidationResult => ({ ok: false, toolName, coerced: undefined, error, missing: [] })

function expectedParameters(properties: Record<string, unknown>, required: readonly string[]): string {
  const names = Object.keys(properties)
  if (!names.length) return 'This tool declares no parameters.'
  const reqSet = new Set(required)
  const shown = names.slice(0, MAX_QUOTED_PARAMETERS).map(k => {
    const prop = properties[k]
    const t = isRecord(prop) && typeof prop.type === 'string' ? prop.type : 'any'
    return `${k} (${t}${reqSet.has(k) ? ', required' : ''})`
  })
  const rest = names.length - shown.length
  return `Expected parameters: ${shown.join(', ')}${rest > 0 ? `, and ${rest} more` : ''}.`
}

function acceptedParameters(properties: Record<string, unknown>): string {
  const names = Object.keys(properties)
  if (!names.length) return 'This tool accepts no parameters.'
  const shown = names.slice(0, MAX_QUOTED_PARAMETERS)
  const rest = names.length - shown.length
  return `Accepted parameters: ${shown.join(', ')}${rest > 0 ? `, and ${rest} more` : ''}.`
}

function acceptsNull(prop: Record<string, unknown>): boolean {
  if (prop.type === 'null' || prop.nullable === true) return true
  if (Array.isArray(prop.type) && prop.type.includes('null')) return true
  if (Array.isArray(prop.enum) && prop.enum.includes(null)) return true
  for (const key of ['anyOf', 'oneOf'] as const) {
    const options = prop[key]
    if (Array.isArray(options) && options.some(o => isRecord(o) && acceptsNull(o))) return true
  }
  return false
}

function matchesType(v: unknown, expected: string): boolean {
  switch (expected) {
    case 'string': return typeof v === 'string'
    case 'integer': return typeof v === 'number' && Number.isInteger(v)
    case 'number': return typeof v === 'number' && Number.isFinite(v)
    case 'boolean': return typeof v === 'boolean'
    case 'array': return Array.isArray(v)
    case 'object': return isRecord(v)
    case 'null': return v === null
    default: return true
  }
}

const typeName = (v: unknown): string => (v === null ? 'null' : Array.isArray(v) ? 'array' : typeof v)
const formatVal = (v: unknown): string => { try { return JSON.stringify(v) } catch { return String(v) } }

function formatEnumReq(values: readonly unknown[]): string {
  if (values.every((v): v is string => typeof v === 'string')) {
    if (!values.length) return 'one of []'
    if (values.length === 1) return values[0]!
    if (values.length === 2) return `${values[0]} or ${values[1]}`
    return `${values.slice(0, -1).join(', ')}, or ${values.at(-1)}`
  }
  return `one of [${values.map(formatVal).join(', ')}]`
}

const jsonEqual = (l: unknown, r: unknown): boolean => Object.is(l, r) || stableJson(l) === stableJson(r)

function stableJson(v: unknown): string {
  if (v === null) return 'null'
  if (typeof v === 'string') return JSON.stringify(v)
  if (typeof v === 'boolean') return v ? 'true' : 'false'
  if (typeof v === 'number') return Number.isFinite(v) ? JSON.stringify(v) : JSON.stringify(String(v))
  if (Array.isArray(v)) return `[${v.map(stableJson).join(',')}]`
  if (isRecord(v)) return `{${Object.keys(v).sort().map(k => `${JSON.stringify(k)}:${stableJson(v[k])}`).join(',')}}`
  return JSON.stringify(String(v))
}
