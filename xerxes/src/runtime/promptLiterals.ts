// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

const FENCE = /^[ \t]*(`{3,}|~{3,})/

export function maskPromptLiterals(text: string): string {
  const out = [...text]
  let fence: string | undefined, start = 0
  for (const value of text.split('\n')) {
    const marker = FENCE.exec(value)?.[1]
    if (fence !== undefined) {
      blank(out, start, start + value.length)
      if (marker && marker[0] === fence[0] && marker.length >= fence.length) fence = undefined
    } else if (marker) {
      fence = marker
      blank(out, start, start + value.length)
    } else {
      maskInlineSpans(out, start, value)
    }
    start += value.length + 1
  }
  return out.join('')
}

export const matchesOutsideLiterals = (text: string, pattern: RegExp): boolean => pattern.test(maskPromptLiterals(text))

function maskInlineSpans(out: string[], base: number, line: string): void {
  for (let i = 0; i < line.length; ) {
    const ch = line[i]
    if (ch === '\\') { i += 2; continue }
    if ((ch !== '`' && ch !== '"' && ch !== "'") || (ch === "'" && i > 0 && /\w/.test(line[i - 1] ?? ''))) { i += 1; continue }
    let close = -1
    for (let j = i + 1; j < line.length; j += 1) {
      if (line[j] === '\\') { j += 1; continue }
      if (line[j] === ch) { close = j; break }
    }
    blank(out, base + i + 1, base + (close === -1 ? line.length : close))
    i = close === -1 ? line.length : close + 1
  }
}

function blank(out: string[], start: number, end: number): void {
  for (let i = start; i < end && i < out.length; i += 1) if (out[i] !== '\n') out[i] = ' '
}
