// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from './shared.js'

const COMPACTION_UNAVAILABLE_RESULT = '[Tool result unavailable after context compaction]'

export function repairToolMessageSequence<T extends Record<string, unknown>>(messages: readonly T[]): T[] {
  const output: T[] = []
  let pending = new Map<string, string>()
  const flush = () => {
    for (const [toolCallId, name] of pending) {
      output.push({ role: 'tool', tool_call_id: toolCallId, name, content: COMPACTION_UNAVAILABLE_RESULT, is_error: true } as unknown as T)
    }
    pending.clear()
  }
  for (const m of messages) {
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
      const id = typeof m.tool_call_id === 'string' ? m.tool_call_id : ''
      if (id && pending.has(id)) { output.push(m); pending.delete(id) }
      continue
    }
    flush(); output.push(m)
  }
  flush()
  return output
}
