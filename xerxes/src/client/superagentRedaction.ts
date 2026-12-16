// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { DEFAULT_REDACTION_RULES, REDACTED } from '../security/redact.js'
import { PROFILE_TOKEN, noteContentProblem } from './personalizationRecall.js'

export const MEMORY_ENTRY_BYTES = 4096
const encoder = new TextEncoder()
const email = DEFAULT_REDACTION_RULES.find(r => r.name === 'email')!.pattern
const tokens = new RegExp(PROFILE_TOKEN.source, 'gi')
const pem = /-----BEGIN [^-\n]*PRIVATE KEY-----[\s\S]*?(?:-----END [^-\n]*PRIVATE KEY-----|$)|-----END [^-\n]*PRIVATE KEY-----/gi

// Match a complete field, separator and value. The plural in max_tokens,
// input_tokens, etc. refers to counts, not a credential field.
const field = /(?:\b|_)(password|passwd|passcode|passphrase|api[ _-]?key|token|credential|pin|one[ -]time (?:code|password)|otp|secret|private[ _-]key|recovery (?:phrase|code)|seed phrase|cookie|authorization|bearer(?:[ \t]+token)?)\b/gi
// Prefer the nearest explicit assignment, allowing up to five words such as
// "for the server". Neither punctuation nor newlines can join two clauses.
const qualifier = /(?:[ \t]+[\p{L}\p{N}_'-]+){1,5}?(?=[ \t]*[:=]|[ \t]+(?:is|was)[ \t]+)/iuy
const disclosure = /(["']?[ \t]*[:=]\s*(?:(?:bearer|basic)\s+)?|[ \t]+(?:is|was)[ \t]+|\s+)("[^"\n]*(?:"|$)|'[^'\n]*(?:'|$)|\x60[^\x60\n]*(?:\x60|$)|\S+)/imy

// Dialling prefixes, explicit phone labels or recognizable groupings are
// stronger evidence than the sum of all digits across unrelated numbers.
const phones = /(?<![\w+])(?:\+\d{1,3}(?:[ .-]?\(?\d{1,4}\)?){1,6}|\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}|0\d{1,3}[ -]?\d{6,8}|[2-9]\d{9})(?!\w)/g
const labelledPhone = /\b(?:phone|mobile|tel|call|text|whatsapp|contact)(?:\s+(?:me|number|at|is))*\s*[:=]?\s*(\d{7,15})\b/gi

type Mode = 'live' | 'stored' | 'archive'
type Span = { start: number; end: number; omit?: boolean }

function credentialSpans(text: string, mode: Mode, spans: Span[]): void {
  for (const match of text.matchAll(field)) {
    const afterName = match.index + match[0].length
    disclosure.lastIndex = afterName
    const assignment = disclosure.exec(text)
    if (!assignment) continue
    const name = match[1]!.toLowerCase()
    addValue(name, match.index, assignment)
    // A later assignment must not hide a preceding bare value (e.g.
    // "password hunter2 token=abc123"). Check both independently.
    if (assignment[1]!.trim()) continue
    qualifier.lastIndex = afterName
    if (!qualifier.test(text)) continue
    disclosure.lastIndex = qualifier.lastIndex
    const qualified = disclosure.exec(text)
    if (qualified) addValue(name, match.index, qualified)
  }

  function addValue(name: string, index: number, assignment: RegExpExecArray): void {
    const separator = assignment[1]!, raw = assignment[2]!
    const start = assignment.index + separator.length
    const quoted = /^["'\x60]/.test(raw)
    const value = quoted ? raw : raw.replace(/[.,;:!?]+$/, '')
    if (!value || value === REDACTED) return
    if (name === 'pin' && !/^\d+$/.test(quoted ? value.slice(1, -1) : value)) return
    const assigned = /[:=]/.test(separator)
    const explicit = assigned || /\b(?:is|was)\b/i.test(separator)
    const mixed = /[a-z]/i.test(value) && /[\d_+~=/!@#$%^*]/.test(value)
    const code = name === 'pin' || /^(?:otp|passcode|password|passwd|one[ -]time)/.test(name) && /^\d{3,}$/.test(value)
    const header = (assigned && (name === 'authorization' || /\b(?:bearer|basic)\s+$/i.test(separator))) ||
      name === 'bearer' && /^[a-z0-9._~+/-]{8,}=*$/i.test(value) &&
      !text.slice(text.lastIndexOf('\n', index) + 1, index).trim() && /^(?:[ \t]*\n|[ \t]*$)/.test(text.slice(start + raw.length))
    const end = start + value.length
    if (quoted || mixed || code || header || (assigned && /^[A-Z]{8,}$/.test(value))) {
      spans.push({ start, end })
      return
    }
    // Ordinary words are never edited in live conversation. For storage,
    // a plain-word disclosure is ambiguous enough to withhold. Do not turn
    // negations, contractions or references to a field into assignments.
    if (mode === 'live' || (!explicit && !/^[-.\p{L}\p{N}]+$/u.test(value)) ||
      (!assigned && /^(?:not|never|no|that|a|an|the|to|still|also|without)$/i.test(value))) return
    const terse = /^(?:password|passwd|passcode|passphrase|bearer)$/.test(name) &&
      !/^(?:resets?|fields?|inputs?|managers?|polic(?:y|ies)|pages?|hashing|tokens?|settings?|requirements?)$/i.test(value) &&
      /^(?:[.!?,;]|$|\s+(?:and|but|then)\b)/i.test(text.slice(end))
    if (explicit || terse) spans.push({ start, end, omit: mode === 'archive' })
  }
}

function contactSpans(text: string, spans: Span[]): void {
  for (const match of text.matchAll(email)) spans.push({ start: match.index, end: match.index + match[0].length })
  for (const match of text.matchAll(phones)) {
    const digits = match[0].replace(/\D/g, '')
    if (digits.length < 9 || digits.length > 15) continue
    if (/^\d{10}$/.test(match[0]) && /\b(?:unix|epoch|timestamp|time)\s*[:=]?\s*$/i.test(text.slice(0, match.index))) continue
    spans.push({ start: match.index, end: match.index + match[0].length })
  }
  for (const match of text.matchAll(labelledPhone)) {
    const end = match.index + match[0].length
    spans.push({ start: end - match[1]!.length, end })
  }
}

// Scan normalized characters but splice only the identified ranges into the
// original. Smart punctuation and other unrelated owner wording stay intact.
function filtered(raw: string, mode: Mode): string {
  const clean = (s: string) => s.normalize('NFKC').replace(/\p{Cf}/gu, '').replace(/[“”]/g, '"').replace(/[‘’]/g, "'")
  // Normalize each code point independently so the offset map uses exactly
  // the same transformation, even when a combining mark follows a letter.
  const text = raw.replace(/[^\x00-\x7f]/gu, clean), spans: Span[] = []
  for (const pattern of [pem, tokens]) {
    for (const m of text.matchAll(pattern)) spans.push({ start: m.index, end: m.index + m[0].length })
  }
  credentialSpans(text, mode, spans)
  if (mode !== 'live') contactSpans(text, spans)
  if (!spans.length) return raw

  // Expand uncertain disclosures to their sentence for archive ingestion
  // and lookup. Never index a value that was removed from the excerpt.
  const sorted = spans.sort((a, b) => a.start - b.start)
  if (sorted.some(span => span.omit)) {
    let start = 0, i = 0
    for (const boundary of text.matchAll(/\n+|(?<=[.!?;])\s+|$/g)) {
      const end = boundary.index + boundary[0].length
      for (; i < sorted.length && sorted[i]!.start < end; i++) {
        const span = sorted[i]!
        if (span.omit) { span.start = start; span.end = end }
      }
      start = end
    }
    sorted.sort((a, b) => a.start - b.start || Number(!!b.omit) - Number(!!a.omit))
  }
  const offsets: number[] = []
  if (text !== raw) {
    let cursor = 0
    for (const char of raw) {
      for (let i = 0, n = clean(char).length; i < n; i++) offsets.push(cursor)
      cursor += char.length
    }
    offsets.push(raw.length)
  }
  let out = '', cursor = 0
  for (const span of sorted) {
    const start = offsets[span.start] ?? span.start, end = offsets[span.end] ?? span.end
    if (start >= cursor) out += raw.slice(cursor, start) + (span.omit ? '' : REDACTED)
    cursor = Math.max(cursor, end)
  }
  const result = out + raw.slice(cursor)
  return mode === 'archive' ? result.trim() : result
}

export const maskMemory = (raw: string, stored = false): string => filtered(raw, stored ? 'stored' : 'live')
export const archiveMemory = (raw: string): string => filtered(raw, 'archive')
export const sensitiveMemory = (text: string): boolean => maskMemory(text, true) !== text

export function memoryTextProblem(text: string): string | undefined {
  if (!text.trim()) return 'Enter a memory.'
  if (encoder.encode(text.trim()).length > MEMORY_ENTRY_BYTES) return 'Keep memories to 4,096 UTF-8 bytes or fewer.'
  return noteContentProblem(text, sensitiveMemory)
}
