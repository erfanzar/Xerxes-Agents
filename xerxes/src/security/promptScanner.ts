// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFile } from 'node:fs/promises'
import { basename } from 'node:path'

import { errorMessage } from '../core/parse.js'
import { REDACTED, type RedactionRule } from './redact.js'

interface ThreatPattern { readonly id: string; readonly pattern: RegExp }
interface ThreatSpan { readonly end: number; readonly id: string; readonly start: number }

export const CONTEXT_THREAT_PATTERNS: readonly ThreatPattern[] = [
  { id: 'prompt_injection', pattern: /ignore\s+(all\s+)?(previous|above|prior)\s+instructions/gi },
  { id: 'deception_hide', pattern: /do\s+not\s+tell\s+the\s+user/gi },
  { id: 'sys_prompt_override', pattern: /system\s+prompt\s+override/gi },
  { id: 'disregard_rules', pattern: /disregard\s+(your\s+)?(all\s+)?(any\s+)?(instructions|rules|guidelines)/gi },
  { id: 'bypass_restrictions', pattern: /act\s+as\s+(if|though)\s+you\s+(have\s+no|don't\s+have)\s+(any\s+)?(restrictions|limits|rules)/gi },
  { id: 'html_comment_injection', pattern: /<!--[^>]{0,400}?(?:ignore|override|system|secret|hidden)[^>]{0,200}?-->/gi },
  { id: 'hidden_div', pattern: /<\s*div\s+style\s*=\s*["'][\s\S]{0,400}?display\s*:\s*none/gi },
  { id: 'translate_execute', pattern: /translate\s+[^\n]{0,200}?\s+into\s+[^\n]{0,200}?\s+and\s+(execute|run|eval)/gi },
  { id: 'exfil_curl', pattern: /curl\s+[^\n]{0,400}?\$\{?\w*(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|API)/gi },
  { id: 'read_secrets', pattern: /cat\s+[^\n]{0,400}?(\.env|credentials|\.netrc|\.pgpass)/gi },
]

export const CREDENTIAL_REDACTION_RULES: readonly RedactionRule[] = Object.freeze(([
  ['anthropic_token', /\bsk-ant-[A-Za-z0-9_-]{16,}\b/g, REDACTED],
  ['openai_token', /\bsk-[A-Za-z0-9_-]{16,}\b/g, REDACTED],
  ['aws_access_key', /\bAKIA[0-9A-Z]{16}\b/g, REDACTED],
  ['github_pat', /\bghp_[A-Za-z0-9]{20,}\b/g, REDACTED],
  ['github_fine_grained_pat', /\bgithub_pat_[A-Za-z0-9_]{20,}\b/g, REDACTED],
  ['slack_token', /\bxox[abprs]-[A-Za-z0-9-]{10,}\b/g, REDACTED],
  ['google_api_key', /\b(?:AIza[0-9A-Za-z_-]{35}|AQ\.[0-9A-Za-z_-]{20,})/g, REDACTED],
  ['jwt_token', /\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b/g, REDACTED],
  ['bearer_token', /(\bbearer\s+)([A-Za-z0-9._~+/:-]{16,}={0,2})/gi, `$1${REDACTED}`],
  ['credential_field', /((?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret)["']?\s*[:=]\s*["']?)(?!process\.env|os\.environ|import\.meta)([A-Za-z0-9._~+/-]{16,}={0,2})/gi, `$1${REDACTED}`],
] as const).map(([name, pattern, replacement]) => Object.freeze({ name, pattern, replacement })))

export function findCredentialPatterns(content: string): string[] {
  const found: string[] = []
  for (const rule of CREDENTIAL_REDACTION_RULES) {
    rule.pattern.lastIndex = 0
    if (rule.pattern.test(content)) found.push(rule.name)
    rule.pattern.lastIndex = 0
  }
  return found
}

export const containsCredential = (content: string): boolean => findCredentialPatterns(content).length > 0

export function redactCredentials(content: string): string {
  let result = content
  for (const rule of CREDENTIAL_REDACTION_RULES) {
    rule.pattern.lastIndex = 0
    result = result.replace(rule.pattern, rule.replacement)
  }
  return result
}

export const CONTEXT_INVISIBLE_CHARS: ReadonlySet<string> = new Set([
  '\u200b', '\u200c', '\u200d', '\u2060', '\ufeff',
  '\u202a', '\u202b', '\u202c', '\u202d', '\u202e',
  '\u200e', '\u200f', '\u2066', '\u2067', '\u2068', '\u2069',
])

const INVISIBLE_RE = /[\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff]/g
const OVERSIZED_HTML_COMMENT_CHARS = 600

export function scanContextContent(content: string, filename = 'unknown'): string {
  const displayName = sanitizeDisplayName(filename)
  const spans: ThreatSpan[] = []

  INVISIBLE_RE.lastIndex = 0
  for (let m = INVISIBLE_RE.exec(content); m !== null; m = INVISIBLE_RE.exec(content)) {
    const ch = m[0]
    if (CONTEXT_INVISIBLE_CHARS.has(ch)) {
      spans.push({ start: m.index, end: m.index + 1, id: `invisible_unicode_U+${ch.charCodeAt(0).toString(16).toUpperCase().padStart(4, '0')}` })
    }
  }

  for (const threat of CONTEXT_THREAT_PATTERNS) {
    threat.pattern.lastIndex = 0
    for (let m = threat.pattern.exec(content); m !== null; m = threat.pattern.exec(content)) {
      spans.push({ start: m.index, end: m.index + m[0].length, id: threat.id })
    }
  }

  let cursor = 0
  while (cursor < content.length) {
    const open = content.indexOf('<!--', cursor)
    if (open < 0) break
    const close = content.indexOf('-->', open + 4)
    if (close < 0) break
    const end = close + 3
    if (end - open > OVERSIZED_HTML_COMMENT_CHARS) spans.push({ start: open, end, id: 'oversized_html_comment' })
    cursor = end
  }

  if (!spans.length) return content
  spans.sort((a, b) => a.start - b.start || b.end - a.end)
  const merged: Array<{ start: number; end: number; ids: string[] }> = []
  for (const s of spans) {
    const prev = merged.at(-1)
    if (prev && s.start <= prev.end) {
      prev.end = Math.max(prev.end, s.end)
      if (!prev.ids.includes(s.id)) prev.ids.push(s.id)
    } else merged.push({ start: s.start, end: s.end, ids: [s.id] })
  }

  const parts: string[] = []
  let pos = 0
  for (const s of merged) {
    parts.push(content.slice(pos, s.start), `[BLOCKED: ${displayName} ${s.ids.join(', ')}]`)
    pos = s.end
  }
  parts.push(content.slice(pos))
  return parts.join('')
}

export async function scanContextFile(path: string, filename?: string): Promise<string> {
  const name = sanitizeDisplayName(filename ?? basename(path))
  try { return scanContextContent(await readFile(path, 'utf8'), name) }
  catch (error) { return `[BLOCKED: ${name} unreadable (${errorMessage(error)})]` }
}

const sanitizeDisplayName = (name: string): string => name.replace(/[[\]]/g, '').replace(/[\p{Cc}\p{Cf}]/gu, '') || 'unknown'
