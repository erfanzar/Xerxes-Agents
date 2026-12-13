// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export interface DraftPosition { cursor: number; value: string }

const between = (s: string, pre: string, suf: string): string | null =>
  s.startsWith(pre) && s.endsWith(suf) && s.length >= pre.length + suf.length ? s.slice(pre.length, s.length - suf.length) : null

/** Preserve edits made while an async clipboard paste read was in flight. */
export function rebasePasteResult(captured: DraftPosition, resolved: DraftPosition, current: DraftPosition): DraftPosition {
  if (current.value === captured.value) return resolved
  const cursor = Math.max(0, Math.min(captured.cursor, captured.value.length))
  const prefix = captured.value.slice(0, cursor), suffix = captured.value.slice(cursor)
  const inserted = between(resolved.value, prefix, suffix)
  if (inserted === null) return resolved
  const middle = between(current.value, prefix, suffix)
  if (middle !== null) {
    return {
      cursor: current.cursor >= prefix.length ? current.cursor + inserted.length : current.cursor,
      value: `${prefix}${inserted}${middle}${suffix}`
    }
  }
  const liveCursor = Math.max(0, Math.min(current.cursor, current.value.length))
  return { cursor: liveCursor + inserted.length, value: `${current.value.slice(0, liveCursor)}${inserted}${current.value.slice(liveCursor)}` }
}
