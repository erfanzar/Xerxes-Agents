// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { JsonObject, JsonSchema, JsonValue, ToolDefinition } from '../types/toolCalls.js'
import { isPlainRecord } from './parse.js'

export type MutableRecord = Record<string, unknown>
export type FunctionParameterType = 'array' | 'boolean' | 'integer' | 'null' | 'number' | 'object' | 'string'

export interface FunctionParameter {
  readonly defaultValue?: unknown
  readonly description?: string
  readonly items?: FunctionParameterType
  readonly name: string
  readonly required?: boolean
  readonly type?: FunctionParameterType | readonly FunctionParameterType[]
}

export interface CallableSchema {
  readonly description?: string
  readonly inputSchema?: JsonSchema
  readonly name?: string
  readonly parameters?: JsonSchema
}

export interface FunctionToJsonOptions {
  readonly description?: string
  readonly name?: string
  readonly parameters?: readonly FunctionParameter[]
}

export interface DebugOutput {
  now(): Date
  write(line: string): void
}

const CALLABLE_SCHEMAS = new WeakMap<Function, CallableSchema>()
const FUNCTION_PARAMETER_TYPES = new Set<FunctionParameterType>(['array', 'boolean', 'integer', 'null', 'number', 'object', 'string'])
const UNSAFE_MERGE_KEYS = new Set(['__proto__', 'constructor', 'prototype'])

const assertPlainRecord: (value: unknown, field: string) => asserts value is Record<string, unknown> = (value, field) => {
  if (!isPlainRecord(value)) throw new TypeError(`${field} must be a plain object`)
}
const requireFunction: (value: unknown, field: string) => asserts value is Function = (value, field) => {
  if (typeof value !== 'function') throw new TypeError(`${field} must be a function`)
}
const defineOwnField = (target: MutableRecord, key: string, value: unknown): void => {
  Object.defineProperty(target, key, { configurable: true, enumerable: true, value, writable: true })
}
const optionalText = (value: unknown, field: string): string | undefined => {
  if (value === undefined) return undefined
  if (typeof value !== 'string') throw new TypeError(`${field} must be a string`)
  return value.trim() || undefined
}

export const runAsync = <T>(operation: T | PromiseLike<T>): Promise<T> => Promise.resolve(operation)

export function formatDebugLine(args: readonly unknown[], timestamp: Date): string {
  if (!(timestamp instanceof Date) || Number.isNaN(timestamp.valueOf())) throw new TypeError('timestamp must be a valid Date')
  const pad = (n: number, w = 2) => String(n).padStart(w, '0')
  const date = `${pad(timestamp.getFullYear(), 4)}-${pad(timestamp.getMonth() + 1)}-${pad(timestamp.getDate())}`
  const time = `${pad(timestamp.getHours())}:${pad(timestamp.getMinutes())}:${pad(timestamp.getSeconds())}`
  return `\u001b[97m[\u001b[90m${date} ${time}\u001b[97m]\u001b[90m ${args.map(String).join(' ')}\u001b[0m`
}

export function debugPrint(debug: boolean, output: DebugOutput, ...args: readonly unknown[]): void {
  if (!debug) return
  if (!output || typeof output.now !== 'function' || typeof output.write !== 'function') {
    throw new TypeError('debug output must provide now() and write() functions')
  }
  output.write(formatDebugLine(args, output.now()))
}

export function mergeFields(target: MutableRecord, source: Readonly<Record<string, unknown>>): void {
  assertPlainRecord(target, 'target')
  assertPlainRecord(source, 'source')
  for (const [key, value] of Object.entries(source)) {
    if (UNSAFE_MERGE_KEYS.has(key)) continue
    if (typeof value === 'string') {
      if (typeof target[key] !== 'string') throw new TypeError(`target.${key} must be a string before it can be merged`)
      target[key] = (target[key] as string) + value
    } else if (isPlainRecord(value)) {
      if (!isPlainRecord(target[key])) throw new TypeError(`target.${key} must be a record before it can be merged`)
      mergeFields(target[key] as MutableRecord, value)
    }
  }
}

export function mergeChunk(finalResponse: MutableRecord, delta: Readonly<Record<string, unknown>>): void {
  assertPlainRecord(finalResponse, 'finalResponse')
  assertPlainRecord(delta, 'delta')
  const fields: MutableRecord = {}
  for (const [k, v] of Object.entries(delta)) if (k !== 'role' && k !== 'tool_calls') defineOwnField(fields, k, v)
  mergeFields(finalResponse, fields)
  const toolCalls = delta.tool_calls
  if (!Array.isArray(toolCalls) || !toolCalls.length) return
  const toolCall = toolCalls[0]
  if (!isPlainRecord(toolCall)) throw new TypeError('delta.tool_calls[0] must be a record')
  const idx = toolCall.index
  if (typeof idx !== 'number' || !Number.isInteger(idx) || idx < 0) throw new TypeError('delta.tool_calls[0].index must be a non-negative integer')
  if (!Array.isArray(finalResponse.tool_calls)) throw new TypeError('finalResponse.tool_calls must be an array')
  const targetCall = finalResponse.tool_calls[idx]
  if (!isPlainRecord(targetCall)) throw new TypeError(`finalResponse.tool_calls[${idx}] must be a record`)
  const toolFields: MutableRecord = {}
  for (const [k, v] of Object.entries(toolCall)) if (k !== 'index') defineOwnField(toolFields, k, v)
  mergeFields(targetCall, toolFields)
}

export function estimateTokens(text: string, charsPerToken = 4): number {
  if (typeof text !== 'string') throw new TypeError('text must be a string')
  if (!Number.isFinite(charsPerToken) || charsPerToken <= 0) throw new RangeError('charsPerToken must be a positive finite number')
  return text ? Math.max(1, Math.trunc(text.length / charsPerToken)) : 0
}

export function estimateMessagesTokens(messages: readonly Readonly<Record<string, unknown>>[]): number {
  let total = 0
  for (const message of messages) {
    assertPlainRecord(message, 'message')
    if (message.content) total += estimateTokens(String(message.content))
    total += 4
  }
  return total
}

export function defineCallableSchema<T extends Function>(func: T, schema: CallableSchema): T {
  requireFunction(func, 'func')
  assertStrictObject(schema, ['description', 'inputSchema', 'name', 'parameters'])
  const description = optionalText(schema.description, 'schema.description')
  const name = optionalText(schema.name, 'schema.name')
  CALLABLE_SCHEMAS.set(func, Object.freeze({
    ...(description === undefined ? {} : { description }),
    ...(name === undefined ? {} : { name }),
    ...(schema.inputSchema === undefined ? {} : { inputSchema: freezeJsonSchema(schema.inputSchema, 'schema.inputSchema') }),
    ...(schema.parameters === undefined ? {} : { parameters: freezeJsonSchema(schema.parameters, 'schema.parameters') }),
  }))
  return func
}

export function getCallablePublicName(func: Function): string {
  requireFunction(func, 'func')
  return CALLABLE_SCHEMAS.get(func)?.name ?? (func.name || String(func))
}

export function functionToJson(func: Function, options: FunctionToJsonOptions = {}): ToolDefinition {
  requireFunction(func, 'func')
  assertStrictObject(options as unknown, ['description', 'name', 'parameters'])
  const cs = CALLABLE_SCHEMAS.get(func)
  const name = cs?.name ?? optionalText(options.name, 'options.name') ?? getCallablePublicName(func)
  const descs = [cs?.description, optionalText(options.description, 'options.description')].filter((v): v is string => v !== undefined)
  const description = descs.filter((v, i) => i === 0 || v !== descs[i - 1]).join('\n\n')
  const parameters = cs?.parameters ?? cs?.inputSchema ?? parameterSchema(options.parameters ?? [])
  return Object.freeze({ type: 'function', function: Object.freeze({ name, description, parameters }) })
}

export const toJsonValue = (value: unknown): JsonValue => copyJsonValue(value, new Set<object>())

export function safeJsonStringify(value: unknown): string {
  const serialized = JSON.stringify(toJsonValue(value))
  if (serialized === undefined) throw new TypeError('value is not JSON-serializable')
  return serialized
}

export function assertStrictObject(value: unknown, allowedFields: readonly string[]): asserts value is Record<string, unknown> {
  assertPlainRecord(value, 'value')
  const allowed = new Set<string>()
  for (const field of allowedFields) {
    const norm = optionalText(field, 'allowed field')
    if (norm === undefined) throw new TypeError('allowed field must be non-empty')
    allowed.add(norm)
  }
  for (const key of Object.keys(value)) if (!allowed.has(key)) throw new TypeError(`Unexpected field: ${key}`)
}

const requireParamType = (value: unknown, field: string): FunctionParameterType => {
  if (typeof value !== 'string' || !FUNCTION_PARAMETER_TYPES.has(value as FunctionParameterType)) {
    throw new TypeError(`${field} must be a supported JSON schema type`)
  }
  return value as FunctionParameterType
}

function parameterSchema(parameters: readonly FunctionParameter[]): JsonSchema {
  if (!Array.isArray(parameters)) throw new TypeError('options.parameters must be an array')
  const properties: JsonObject = {}, required: string[] = [], names = new Set<string>()
  for (const p of parameters) {
    assertStrictObject(p as unknown, ['defaultValue', 'description', 'items', 'name', 'required', 'type'])
    const name = optionalText(p.name, 'parameter.name')
    if (name === undefined) throw new TypeError('parameter.name must be non-empty')
    if (name === 'context_variables') continue
    if (names.has(name)) throw new TypeError(`Duplicate parameter name: ${name}`)
    names.add(name)
    const type: JsonValue = p.type === undefined ? 'string'
      : Array.isArray(p.type)
        ? (p.type.length ? { type: 'union', types: p.type.map((t: unknown) => requireParamType(t, 'parameter union type')) } : (() => { throw new TypeError('parameter type union must not be empty') })())
        : requireParamType(p.type, 'parameter type')
    const prop: JsonObject = { type }
    if (p.items !== undefined) {
      if (p.type !== 'array') throw new TypeError(`parameter ${name} items require type array`)
      prop.items = { type: requireParamType(p.items, `parameter ${name} items`) }
    }
    const desc = optionalText(p.description, `parameter ${name} description`)
    if (desc !== undefined) prop.description = desc
    const hasDefault = Object.hasOwn(p, 'defaultValue')
    if (hasDefault) {
      try { prop.default = toJsonValue(p.defaultValue) } catch (e) { if (e instanceof TypeError) prop.default = String(p.defaultValue); else throw e }
    }
    if (p.required !== undefined && typeof p.required !== 'boolean') throw new TypeError(`parameter ${name} required must be a boolean`)
    if (p.required ?? !hasDefault) required.push(name)
    properties[name] = deepFreezeJson(toJsonValue(prop))
  }
  return freezeJsonSchema({ type: 'object', properties, required }, 'parameters')
}

function freezeJsonSchema(value: unknown, field: string): JsonSchema {
  const json = toJsonValue(value)
  if (!isPlainRecord(json)) throw new TypeError(`${field} must be a JSON object`)
  return deepFreezeJson(json) as JsonSchema
}

function copyJsonValue(value: unknown, ancestors: Set<object>): JsonValue {
  if (value === null || typeof value === 'boolean' || typeof value === 'string') return value
  if (typeof value === 'number') { if (!Number.isFinite(value)) throw new TypeError('numbers must be finite JSON values'); return value }
  if (Array.isArray(value)) {
    if (ancestors.has(value)) throw new TypeError('circular JSON values are not supported')
    ancestors.add(value)
    const copied = value.map(item => copyJsonValue(item, ancestors))
    ancestors.delete(value)
    return copied
  }
  if (isPlainRecord(value)) {
    if (ancestors.has(value)) throw new TypeError('circular JSON values are not supported')
    ancestors.add(value)
    const copied: JsonObject = {}
    for (const [k, v] of Object.entries(value)) defineOwnField(copied, k, copyJsonValue(v, ancestors))
    ancestors.delete(value)
    return copied
  }
  throw new TypeError('value must be JSON-serializable')
}

function deepFreezeJson(value: JsonValue): JsonValue {
  if (Array.isArray(value)) { for (const item of value) deepFreezeJson(item); return Object.freeze(value) as unknown as JsonValue }
  if (isPlainRecord(value)) { for (const item of Object.values(value)) deepFreezeJson(item); return Object.freeze(value) as JsonValue }
  return value
}
