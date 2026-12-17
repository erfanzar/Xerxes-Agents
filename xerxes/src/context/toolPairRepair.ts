// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from './shared.js'

const COMPACTION_UNAVAILABLE_RESULT = '[Tool result unavailable after context compaction]'

/**
 * Make every assistant tool call be followed directly by exactly one result.
 * A real result separated from its call by other messages (for example a system message merged back in
 * after compaction) is moved up next to its call instead of being replaced by a placeholder and dropped.
 * Only results with no matching open call (orphans, duplicates) are removed; only calls with no result
 * anywhere before the next assistant turn get the unavailable placeholder.
 */
export function repairToolMessageSequence<T extends Record<string, unknown>>(messages: readonly T[]): T[] {
  const output: T[] = []
  const consumed = new Set<number>()
  let pending = new Map<string, string>()
  const toolId = (m: T): string => (m.role === 'tool' && typeof m.tool_call_id === 'string' ? m.tool_call_id : '')
  /** Pull later results for still-open calls up to here, scanning until the next assistant turn. */
  const pullForward = (from: number) => {
    for (let j = from; j < messages.length && pending.size; j += 1) {
      const later = messages[j]!
      if (later.role === 'assistant') break
      const id = toolId(later)
      if (!consumed.has(j) && id && pending.has(id)) { output.push(later); pending.delete(id); consumed.add(j) }
    }
  }
  const flush = () => {
    for (const [toolCallId, name] of pending) {
      output.push({ role: 'tool', tool_call_id: toolCallId, name, content: COMPACTION_UNAVAILABLE_RESULT, is_error: true } as unknown as T)
    }
    pending.clear()
  }
  for (let i = 0; i < messages.length; i += 1) {
    if (consumed.has(i)) continue
    const m = messages[i]!
    if (m.role === 'assistant') {
      flush(); output.push(m); pending = new Map<string, string>()
      if (Array.isArray(m.tool_calls)) {
        for (const c of m.tool_calls) {
          if (!isRecord(c) || typeof c.id !== 'string' || !c.id) continue
          pending.set(c.id, typeof c.name === 'string' && c.name ? c.name : (isRecord(c.function) && typeof c.function.name === 'string' ? c.function.name : ''))
        }
      }
      continue
    }
    if (m.role === 'tool') {
      const id = toolId(m)
      if (id && pending.has(id)) { output.push(m); pending.delete(id) }
      continue
    }
    if (pending.size) pullForward(i + 1)
    flush(); output.push(m)
  }
  flush()
  return output
}
