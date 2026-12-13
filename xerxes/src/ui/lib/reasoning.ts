// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
const TAGS = ['think', 'reasoning', 'thinking', 'thought', 'REASONING_SCRATCHPAD'] as const
const TAG_RES = TAGS.map(tag => ({
  paired: new RegExp(`<${tag}>([\\s\\S]*?)</${tag}>\\s*`, 'gi'),
  unclosed: new RegExp(`^\\s*<${tag}>([\\s\\S]*)$`, 'i'),
}))

export interface SplitReasoning { reasoning: string; text: string }

export function splitReasoning(input: string): SplitReasoning {
  let text = input
  const reasoning: string[] = []
  const capture = (_m: string, inner: string) => { const t = inner.trim(); if (t) reasoning.push(t); return '' }
  for (const { paired, unclosed } of TAG_RES) {
    text = text.replace(paired, capture).replace(unclosed, capture)
  }
  return { reasoning: reasoning.join('\n\n').trim(), text: text.trim() }
}

export const hasReasoningTag = (input: string) => TAGS.some(tag => input.includes(`<${tag}>`))
