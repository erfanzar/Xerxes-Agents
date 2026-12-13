// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { ValidationError } from '../core/errors.js'

export const DEFAULT_TOOL_CALL_ID_LENGTH = 16
export const DEFAULT_TOOL_CALL_ID_PREFIX = 'call_'
export const SHA256_HEX_LENGTH = 64

export interface ToolCallIdOptions { readonly length?: number; readonly prefix?: string }

export function canonicalizeToolCallArguments(value: unknown): string {
  try { return serializeValue(value, new WeakSet<object>()) } catch { return taggedValue('unserializable') }
}

export function deterministicToolCallId(name: string, arguments_: unknown, options: ToolCallIdOptions = {}): string {
  if (typeof name !== 'string') throw new ValidationError('toolName', 'must be a string', name)
  if (options === null || typeof options !== 'object' || Array.isArray(options)) {
    throw new ValidationError('toolCallIdOptions', 'must be an options object', options)
  }
  const prefix = options.prefix ?? DEFAULT_TOOL_CALL_ID_PREFIX
  if (typeof prefix !== 'string') throw new ValidationError('prefix', 'must be a string', prefix)
  const length = options.length ?? DEFAULT_TOOL_CALL_ID_LENGTH
  if (!Number.isSafeInteger(length) || length < 1 || length > SHA256_HEX_LENGTH) {
    throw new ValidationError('length', `must be an integer from 1 to ${SHA256_HEX_LENGTH}`, length)
  }
  const digest = createHash('sha256').update(`${name}|${canonicalizeToolCallArguments(arguments_)}`, 'utf8').digest('hex')
  return prefix + digest.slice(0, length)
}

function serializeValue(value: unknown, ancestors: WeakSet<object>): string {
  if (value === null) return 'null'
  if (typeof value === 'string') return JSON.stringify(value)
  if (typeof value === 'boolean') return value ? 'true' : 'false'
  if (typeof value === 'number') return Number.isFinite(value) ? JSON.stringify(value) : taggedValue('number', String(value))
  if (typeof value === 'undefined') return taggedValue('undefined')
  if (typeof value === 'bigint') return taggedValue('bigint', value.toString())
  if (typeof value === 'symbol') return taggedValue('symbol', value.description ?? '')
  if (typeof value === 'function') {
    let fnName = 'anonymous'
    try { fnName = value.name || 'anonymous' } catch { /* ignore */ }
    return taggedValue('function', fnName)
  }
  if (ancestors.has(value)) return taggedValue('circular')
  ancestors.add(value)
  try {
    if (Array.isArray(value)) {
      const items: string[] = []
      for (let i = 0; i < value.length; i += 1) {
        const desc = Object.getOwnPropertyDescriptor(value, String(i))
        items.push(desc === undefined ? 'null' : 'value' in desc ? serializeValue(desc.value, ancestors) : taggedValue('accessor'))
      }
      return `[${items.join(', ')}]`
    }
    if (value instanceof Date) return Number.isNaN(value.getTime()) ? taggedValue('invalid_date') : taggedValue('date', value.toISOString())
    if (value instanceof Map) {
      const entries = [...value.entries()]
        .map(([k, v]) => [serializeValue(k, ancestors), serializeValue(v, ancestors)] as const)
        .sort(([lk, lv], [rk, rv]) => compareText(lk, rk) || compareText(lv, rv))
      return `{"$xerxes_type": "map", "entries": [${entries.map(([k, v]) => `[${k}, ${v}]`).join(', ')}]}`
    }
    if (value instanceof Set) {
      const entries = [...value].map(e => serializeValue(e, ancestors)).sort(compareText)
      return `{"$xerxes_type": "set", "values": [${entries.join(', ')}]}`
    }
    const proto = Object.getPrototypeOf(value)
    if (proto !== Object.prototype && proto !== null) {
      let desc = 'unserializable'
      try { desc = String(value) } catch { /* ignore */ }
      return taggedValue('object', desc)
    }
    const entries: string[] = []
    for (const key of Object.keys(value).sort(compareText)) {
      const desc = Object.getOwnPropertyDescriptor(value, key)
      const ser = desc === undefined ? taggedValue('missing') : 'value' in desc ? serializeValue(desc.value, ancestors) : taggedValue('accessor')
      entries.push(`${JSON.stringify(key)}: ${ser}`)
    }
    return `{${entries.join(', ')}}`
  } finally {
    ancestors.delete(value)
  }
}

const taggedValue = (type: string, value?: string): string =>
  value === undefined ? `{"$xerxes_type": ${JSON.stringify(type)}}` : `{"$xerxes_type": ${JSON.stringify(type)}, "value": ${JSON.stringify(value)}}`
const compareText = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0)
