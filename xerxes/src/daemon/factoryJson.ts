// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'

const parse = (text: string): unknown => { try { return JSON.parse(text) } catch { return undefined } }

/** The JSON object in a worker's answer. Models add a sentence before it or a code fence
 * around it. Take the last complete object, never a fragment and never a repaired one. */
export function factoryJson(text: string): Record<string, unknown> | undefined {
  const whole = parse(text.trim().replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, ''))
  if (isRecord(whole)) return whole
  if (whole !== undefined) return
  let found: Record<string, unknown> | undefined
  // An answer holds a few objects at most. Do not rescan a wall of open braces.
  for (let start = text.indexOf('{'), tries = 0; start !== -1 && tries < 200; tries++) {
    const end = objectEnd(text, start)
    const value = end === undefined ? undefined : parse(text.slice(start, end))
    if (isRecord(value)) found = value
    // Skip a parsed object whole, so nothing nested inside it can be taken for the answer.
    start = text.indexOf('{', isRecord(value) && end !== undefined ? end : start + 1)
  }
  return found
}

function objectEnd(text: string, start: number): number | undefined {
  let depth = 0, quoted = false
  for (let i = start; i < text.length; i++) {
    const char = text[i]
    if (quoted) {
      if (char === '\\') i++
      else if (char === '"') quoted = false
    } else if (char === '"') quoted = true
    else if (char === '{') depth++
    else if (char === '}' && --depth === 0) return i + 1
  }
  return undefined
}
