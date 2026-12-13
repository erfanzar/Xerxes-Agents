// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Strip code, URLs and markdown into concise speakable sentences bounded by `maxChars`. */
export function prepareSpeech(text: string, maxChars: number): readonly string[] {
  const cleaned = text
    .replace(/```[\s\S]*?```/g, ' ').replace(/`([^`]*)`/g, '$1').replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/https?:\/\/\S+/g, ' ').replace(/^[#>\-*\s]+/gm, '').replace(/[*_~]+/g, '').replace(/\s+/g, ' ').trim()
  if (!cleaned) return []
  const out: string[] = []
  let used = 0
  for (const s of cleaned.split(/(?<=[.!?])\s+/)) {
    if (!s) continue
    if (used + s.length > maxChars) {
      if (out.length === 0) out.push(s.slice(0, maxChars))
      break
    }
    out.push(s)
    used += s.length + 1
  }
  return out
}
