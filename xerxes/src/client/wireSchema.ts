// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Browser-pure wire schema & object-shaping helpers (`types: []` safe). */

export function isPlainObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

export function rec(value: unknown): Readonly<Record<string, unknown>> {
  return isPlainObject(value) ? value : {}
}

export function arr(value: unknown): readonly unknown[] {
  return Array.isArray(value) ? value : []
}

export function str(value: unknown): string | undefined {
  return typeof value === 'string' && value.length > 0 ? value : undefined
}

export function trimStr(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined
  const trimmed = value.trim()
  return trimmed.length > 0 ? trimmed : undefined
}

export function strOr(value: unknown, fallback = ''): string {
  return trimStr(value) ?? fallback
}

export function num(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined
}

export function nonNegNum(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : undefined
}

export function intNum(value: unknown, min = 0): number | undefined {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= min ? value : undefined
}

export function bool(value: unknown): boolean | undefined {
  return typeof value === 'boolean' ? value : undefined
}

export function oneOf<T extends string>(value: unknown, allowed: ReadonlySet<string>, fallback: T): T {
  return typeof value === 'string' && allowed.has(value) ? (value as T) : fallback
}

export function oneOfOrUndefined<T extends string>(value: unknown, allowed: ReadonlySet<string>): T | undefined {
  return typeof value === 'string' && allowed.has(value) ? (value as T) : undefined
}

export function clip(text: string, max: number): string {
  if (text.length <= max) return text
  return `${text.slice(0, Math.max(0, max - 1))}…`
}

/** An ISO timestamp from an ISO string or Unix epoch (ms/s), or `fallback` when invalid. */
export function isoOr(value: unknown, fallback: string): string {
  if (typeof value === 'string' && value.trim() !== '' && Number.isFinite(Date.parse(value))) return value
  if (typeof value === 'number' && Number.isFinite(value) && value > 0) {
    const parsed = new Date(value > 1e11 ? value : value * 1000)
    if (Number.isFinite(parsed.getTime())) return parsed.toISOString()
  }
  return fallback
}

/** Strict ISO timestamp string or explicit `null`; anything else is `undefined`. */
export function isoOrNull(value: unknown): string | null | undefined {
  if (value === null) return null
  return typeof value === 'string' && value.length > 0 && Number.isFinite(Date.parse(value)) ? value : undefined
}

/** Omit `undefined` keys to satisfy `exactOptionalPropertyTypes` without verbose conditional spreads. */
export function compactObj<T extends Record<string, unknown>>(obj: T): { [K in keyof T]?: Exclude<T[K], undefined> } {
  const out: Record<string, unknown> = {}
  for (const [key, value] of Object.entries(obj)) {
    if (value !== undefined) out[key] = value
  }
  return out as { [K in keyof T]?: Exclude<T[K], undefined> }
}

/** Map an unknown array-like value, keeping only non-undefined parsed items. */
export function mapFiltered<T>(value: unknown, parse: (item: unknown, index: number) => T | undefined, limit?: number): T[] {
  const list = arr(value)
  const cap = limit === undefined ? list.length : Math.min(list.length, limit)
  const out: T[] = []
  for (let i = 0; i < cap; i += 1) {
    const parsed = parse(list[i], i)
    if (parsed !== undefined) out.push(parsed)
  }
  return out
}

/** Deduplicate items by key, keeping the first occurrence. */
export function dedupeBy<T>(items: readonly T[], keyOf: (item: T) => string): T[] {
  const seen = new Set<string>()
  const out: T[] = []
  for (const item of items) {
    const k = keyOf(item)
    if (!seen.has(k)) {
      seen.add(k)
      out.push(item)
    }
  }
  return out
}
