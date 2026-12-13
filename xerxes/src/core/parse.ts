// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value)

export const isPlainRecord = (value: unknown): value is Record<string, unknown> => {
  if (!isRecord(value)) return false
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

export const asRecord = (value: unknown): Record<string, unknown> | undefined => (isRecord(value) ? value : undefined)
export const errorMessage = (error: unknown): string => (error instanceof Error ? error.message : String(error))
export const stringValue = (value: unknown, fallback = ''): string => (typeof value === 'string' ? value : fallback)
export const optionalString = (value: unknown): string | undefined => (typeof value === 'string' ? value.trim() || undefined : undefined)

export function requiredText(value: unknown, field: string): string {
  const text = optionalString(value)
  if (text === undefined) throw new TypeError(`${field} must be a non-empty string`)
  return text
}

export function optionalText(value: unknown, field: string): string | undefined {
  if (value === undefined || value === null) return undefined
  if (typeof value !== 'string') throw new TypeError(`${field} must be a string`)
  return value.trim() || undefined
}

export const numberValue = (value: unknown, fallback = 0): number => (typeof value === 'number' && Number.isFinite(value) ? value : fallback)
export const finiteNumber = (value: unknown): number | undefined => (typeof value === 'number' && Number.isFinite(value) ? value : undefined)
export const integerValue = (value: unknown, fallback = 0): number => (typeof value === 'number' && Number.isSafeInteger(value) ? value : fallback)

export function positiveInteger(value: unknown, field: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value <= 0) throw new RangeError(`${field} must be a positive integer`)
  return value
}

export function nonNegativeInteger(value: unknown, field: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) throw new RangeError(`${field} must be a non-negative integer`)
  return value
}

export function boundedInteger(value: unknown, fallback: number, field: string, min: number, max: number): number {
  if (value === undefined) return fallback
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < min || value > max) {
    throw new RangeError(`${field} must be an integer between ${min} and ${max}`)
  }
  return value
}

export const booleanValue = (value: unknown, fallback = false): boolean => (typeof value === 'boolean' ? value : fallback)
export const stringArray = (value: unknown): string[] => (Array.isArray(value) ? value.filter((i): i is string => typeof i === 'string') : [])

function sortKeys(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(sortKeys)
  if (isRecord(value)) {
    const out: Record<string, unknown> = {}
    for (const k of Object.keys(value).sort()) out[k] = sortKeys(value[k])
    return out
  }
  return value
}

export const stableJson = (value: unknown): string => { try { return JSON.stringify(sortKeys(value)) ?? String(value) } catch { return String(value) } }

export function freezeValue<T>(value: T, seen = new WeakSet<object>()): T {
  if (typeof value !== 'object' || value === null || seen.has(value)) return value
  seen.add(value)
  for (const item of Array.isArray(value) ? value : Object.values(value as Record<string, unknown>)) freezeValue(item, seen)
  return Object.freeze(value)
}
