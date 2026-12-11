// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../hub/protocol.js'

/** Tolerant readers for untrusted Hub payloads. Browser-safe. */

export function rec(value: unknown): Readonly<Record<string, unknown>> {
  return isRecord(value) ? value : {}
}

export function arr(value: unknown): readonly unknown[] {
  return Array.isArray(value) ? value : []
}

export function str(value: unknown): string | undefined {
  return typeof value === 'string' && value.length > 0 ? value : undefined
}

export function num(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined
}

export function clip(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text
}

/** An ISO timestamp from an ISO string or Unix epoch (ms/s), or the fallback when invalid. */
export function isoOr(value: unknown, fallback: string): string {
  if (typeof value === 'string' && value.trim() !== '' && Number.isFinite(Date.parse(value))) return value
  if (typeof value === 'number' && Number.isFinite(value) && value > 0) {
    const ms = value > 1e11 ? value : value * 1000
    const parsed = new Date(ms)
    if (Number.isFinite(parsed.getTime())) return parsed.toISOString()
  }
  return fallback
}
