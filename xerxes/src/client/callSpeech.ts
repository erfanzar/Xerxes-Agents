// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Browser-safe copy of hub/voice/speech.prepareSpeech. */
export function prepareCallSpeech(text: string, maxChars = 4000, sentenceChars = 240, firstChars = sentenceChars): readonly string[] {
  const cleaned = text
    .replace(/```[\s\S]*?```/g, ' ').replace(/`([^`]*)`/g, '$1').replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/https?:\/\/\S+/g, ' ').replace(/^[#>\-*\s]+/gm, '').replace(/[*_~]+/g, '').replace(/\s+/g, ' ').trim().slice(0, maxChars)
  if (!cleaned) return []
  const out: string[] = []
  for (let s of cleaned.split(/(?<=[.!?])\s+/u)) {
    for (let limit = out.length === 0 ? firstChars : sentenceChars; s.length > limit; limit = sentenceChars) {
      const comma = out.length === 0 ? s.lastIndexOf(', ', limit) : -1
      const space = s.lastIndexOf(' ', limit)
      const end = comma > limit / 3 ? comma + 1 : space > limit / 2 ? space : limit
      out.push(s.slice(0, end))
      s = s.slice(end).trim()
    }
    if (s) out.push(s)
  }
  return out
}
