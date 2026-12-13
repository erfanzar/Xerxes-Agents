// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Parses complete or truncated leading JSON workflow-agent outputs into structured fields. */

import { isPlainObject } from '../../client/wireSchema.js'

export interface AgentResult { readonly fields: Readonly<Record<string, unknown>>; readonly complete: boolean }

const MAX_REPAIRS = 32

export function agentResult(raw: string): AgentResult | null {
  const text = raw.trim()
  if (!text.startsWith('{')) return null
  const scan = scanJson(text)
  if (scan.end !== undefined) {
    const whole = objectOf(text.slice(0, scan.end + 1))
    return whole ? { fields: whole, complete: true } : null
  }
  let excerpt = text.replace(/…$/, '')
  const commas = scanJson(excerpt).commas
  for (let i = 0; i < MAX_REPAIRS && excerpt.length > 1; i++) {
    const closed = objectOf(closeJson(excerpt))
    if (closed) return { fields: closed, complete: false }
    const comma = commas.pop()
    if (comma === undefined || comma <= 0) return null
    excerpt = excerpt.slice(0, comma)
  }
  return null
}

function scanJson(text: string): { end?: number; commas: number[] } {
  const commas: number[] = []
  let depth = 0, inStr = false, esc = false
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]
    if (inStr) { if (esc) esc = false; else if (ch === '\\') esc = true; else if (ch === '"') inStr = false; continue }
    if (ch === '"') inStr = true
    else if (ch === ',') commas.push(i)
    else if (ch === '{' || ch === '[') depth++
    else if (ch === '}' || ch === ']') { if (--depth === 0) return { end: i, commas } }
  }
  return { commas }
}

function objectOf(text: string): Record<string, unknown> | null {
  try { const v: unknown = JSON.parse(text); return isPlainObject(v) && Object.keys(v).length > 0 ? v : null }
  catch { return null }
}

function closeJson(text: string): string {
  const closers: string[] = []
  let inStr = false, esc = false
  for (const ch of text) {
    if (inStr) { if (esc) esc = false; else if (ch === '\\') esc = true; else if (ch === '"') inStr = false; continue }
    if (ch === '"') inStr = true
    else if (ch === '{') closers.push('}')
    else if (ch === '[') closers.push(']')
    else if (ch === '}' || ch === ']') closers.pop()
  }
  let closed = esc ? text.slice(0, -1) : text
  if (inStr) closed += '"'
  return closed.replace(/[,:]\s*$/, '') + closers.reverse().join('')
}

export function resultLabel(key: string): string {
  const w = key.replace(/([a-z0-9])([A-Z])/g, '$1 $2').replace(/[_-]+/g, ' ').trim().toLowerCase()
  return w ? w[0]!.toUpperCase() + w.slice(1) : key
}
