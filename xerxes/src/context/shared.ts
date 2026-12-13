// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value)

export function sortValue(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(sortValue)
  if (value && typeof value === 'object') {
    return Object.fromEntries(
      Object.entries(value as Record<string, unknown>)
        .sort(([a], [b]) => a.localeCompare(b))
        .map(([k, v]) => [k, sortValue(v)]),
    )
  }
  return value
}

export function stableLocaleJson(value: unknown): string {
  try { return JSON.stringify(sortValue(value)) ?? String(value) } catch { return String(value) }
}

export function stableJson(value: unknown, onError?: (value: unknown) => string): string {
  try {
    return JSON.stringify(value, (_k, item: unknown) => {
      if (typeof item === 'bigint') return item.toString()
      if (!isRecord(item)) return item
      return Object.fromEntries(Object.keys(item).sort().map(k => [k, item[k]]))
    }) ?? String(value)
  } catch {
    return onError ? onError(value) : String(value)
  }
}

export function positiveInt(value: number, label: string, Err: typeof RangeError | typeof TypeError = RangeError): number {
  if (!(Err === TypeError ? Number.isInteger(value) : Number.isSafeInteger(value)) || value < 1) {
    throw new Err(`${label} must be a positive integer`)
  }
  return value
}

export function nonNegInt(value: number, label: string, Err: typeof RangeError | typeof TypeError = TypeError): number {
  if (!(Err === TypeError ? Number.isInteger(value) : Number.isSafeInteger(value)) || value < 0) {
    throw new Err(`${label} must be a non-negative integer`)
  }
  return value
}

export function nonNegFinite(value: number, label: string): number {
  if (!Number.isFinite(value) || value < 0) throw new RangeError(`${label} must be a non-negative finite number`)
  return value
}

export function nonEmptyStr(value: string, label: string): string {
  if (typeof value !== 'string' || !value.trim()) throw new TypeError(`${label} must be a non-empty string`)
  return value
}

export const clamp = (value: number, lower: number, upper: number): number => Math.max(lower, Math.min(upper, value))

export function firstText(...values: readonly unknown[]): string {
  for (const v of values) if (typeof v === 'string' && v.length > 0) return v
  return ''
}

export function firstNonEmpty(...values: readonly unknown[]): string | undefined {
  for (const v of values) if (typeof v === 'string' && v.trim().length > 0) return v.trim()
  return undefined
}

export const hasFailureFlag = (r: Record<string, unknown>): boolean =>
  r.is_error === true || r.isError === true || r.ok === false || r.status === 'error' || r.status === 'failed'

export function lruGet<K, V>(cache: Map<K, V>, key: K, promoteAt = 1): V | undefined {
  const hit = cache.get(key)
  if (hit === undefined && !cache.has(key)) return undefined
  if (cache.size >= promoteAt && cache.size > 1) { cache.delete(key); cache.set(key, hit as V) }
  return hit
}

export function lruSet<K, V>(cache: Map<K, V>, key: K, value: V, limit: number): void {
  cache.delete(key)
  cache.set(key, value)
  if (cache.size > limit) {
    const oldest = cache.keys().next().value
    if (oldest !== undefined) cache.delete(oldest)
  }
}
