// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import { errorMessage } from '../core/parse.js'
import type { Sensitivity } from '../routing/types.js'
import { CREDENTIAL_REDACTION_RULES } from './promptScanner.js'
import { DEFAULT_REDACTION_RULES } from './redact.js'

export type RedactMode = 'off' | 'suggest' | 'auto'
export type SensitiveKind = 'email' | 'phone' | 'ssn' | 'credit_card' | 'iban' | 'ip_address' | 'api_key' | 'person_name_hint' | 'custom'
export interface SensitiveSpan { readonly start: number; readonly end: number; readonly kind: SensitiveKind; readonly confidence: 'high' | 'medium' }
export type ReleaseAction = 'drop' | 'mask' | 'pseudonymize' | 'allow'
export interface ReleaseRule { readonly kind: SensitiveKind; readonly action: ReleaseAction }
export interface CustomPattern { readonly name: string; readonly pattern: string }
export interface OutboundSegment { readonly id: string; readonly text: string; readonly sensitivity: Sensitivity; readonly source?: string }
export interface PreparedSegment { readonly id: string; readonly action: 'kept' | 'redacted' | 'withheld'; readonly findings: number }
export interface PreparedContext {
  readonly text: string; readonly segments: readonly PreparedSegment[]; readonly findings: number
  readonly withheld: readonly string[]; readonly pseudonyms: ReadonlyMap<string, string>; readonly needsApproval: boolean; readonly summary: string
}
export interface PrepareInput {
  readonly segments: readonly OutboundSegment[]; readonly mode: RedactMode
  readonly rules?: readonly ReleaseRule[]; readonly customPatterns?: readonly CustomPattern[]; readonly maxChars?: number
}

export const MAX_CUSTOM_PATTERNS = 64
export const MAX_CUSTOM_PATTERN_CHARS = 256
const MAX_CUSTOM_NAME_CHARS = 64, SEGMENT_SEPARATOR = '\n\n'
const KINDS: readonly SensitiveKind[] = ['email', 'phone', 'ssn', 'credit_card', 'iban', 'ip_address', 'api_key', 'person_name_hint', 'custom']
const ACTIONS: readonly ReleaseAction[] = ['drop', 'mask', 'pseudonymize', 'allow']
export const DEFAULT_RELEASE_RULES: readonly ReleaseRule[] = Object.freeze(KINDS.map(kind => Object.freeze({ kind, action: (kind === 'email' || kind === 'person_name_hint' ? 'pseudonymize' : 'mask') satisfies ReleaseAction })))
const KIND_PRIORITY: Readonly<Record<SensitiveKind, number>> = { api_key: 0, credit_card: 1, ssn: 2, iban: 3, email: 4, phone: 5, ip_address: 6, custom: 7, person_name_hint: 8 }
const PLACEHOLDER_LABEL: Readonly<Record<SensitiveKind, string>> = { email: 'EMAIL', phone: 'PHONE', ssn: 'SSN', credit_card: 'CARD', iban: 'IBAN', ip_address: 'IP', api_key: 'SECRET', person_name_hint: 'PERSON', custom: 'CUSTOM' }

const CREDENTIAL_SCANNERS = [...CREDENTIAL_REDACTION_RULES, ...DEFAULT_REDACTION_RULES.filter(r => !/^(?:phone|email)/.test(r.name))].map(r => new RegExp(r.pattern.source, r.pattern.flags.includes('d') ? r.pattern.flags : `${r.pattern.flags}d`))
const PERSON_SCANNERS = [/\b(?:Mr|Mrs|Ms|Miss|Dr|Prof)\.?\s+[A-Z][a-z'-]+(?:\s+[A-Z][a-z'-]+)?/gd, /(?:\b[Mm]y name is|\b[Nn]ame is|\b[Nn]ame:|\bPatient:|\bCustomer:|\bClient:|\bDear)\s+([A-Z][a-z'-]+(?:\s+[A-Z][a-z'-]+){0,2})/gd]
const DIRECT_SCANNERS: ReadonlyArray<readonly [RegExp, SensitiveKind, 'high' | 'medium', ((m: string) => boolean)?]> = [
  [/\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g, 'email', 'high'],
  [/(?<![\w-])(?:\+1[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?![\w-])/g, 'phone', 'high'],
  [/(?<![\w])\+\d{1,3}(?:[\s.-]?\d{2,5}){2,4}(?!\w)/g, 'phone', 'high', m => { const n = m.replace(/\D/g, '').length; return n >= 8 && n <= 15 }],
  [/(?<![\w.-])\d{10}(?![\w.-])/g, 'phone', 'medium'],
  [/(?<![\w-])\d{3}-\d{2}-\d{4}(?![\w-])/g, 'ssn', 'high'],
  [/(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)/g, 'credit_card', 'high', m => { const d = m.replace(/\D/g, ''); return d.length >= 13 && d.length <= 19 && luhnValid(d) }],
  [/\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b/g, 'iban', 'high', ibanValid],
  [/\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b/g, 'ip_address', 'high'],
  [/\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b/g, 'ip_address', 'high'],
]

function luhnValid(digits: string): boolean {
  let sum = 0, dbl = false
  for (let i = digits.length - 1; i >= 0; i--) { let d = digits.charCodeAt(i) - 48; if (dbl) { d *= 2; if (d > 9) d -= 9 } sum += d; dbl = !dbl }
  return sum % 10 === 0
}

function ibanValid(raw: string): boolean {
  const c = raw.replace(/ /g, '')
  if (c.length < 15 || c.length > 34) return false
  let rem = 0
  for (const ch of c.slice(4) + c.slice(0, 4)) { const v = ch >= 'A' && ch <= 'Z' ? ch.charCodeAt(0) - 55 : ch.charCodeAt(0) - 48; rem = (rem * (v >= 10 ? 100 : 10) + v) % 97 }
  return rem === 1
}

export function validateCustomPatterns(patterns: readonly CustomPattern[] | undefined): readonly { readonly name: string; readonly regex: RegExp }[] {
  if (patterns === undefined) return []
  if (!Array.isArray(patterns)) throw new ValidationError('customPatterns', 'must be an array', patterns)
  if (patterns.length > MAX_CUSTOM_PATTERNS) throw new ValidationError('customPatterns', `at most ${MAX_CUSTOM_PATTERNS} patterns are allowed`, patterns.length)
  return patterns.map((e, i) => {
    const f = `customPatterns[${i}]`
    if (typeof e !== 'object' || e === null) throw new ValidationError(f, 'must be an object', e)
    const { name, pattern } = e
    if (typeof name !== 'string' || !name.trim() || name.length > MAX_CUSTOM_NAME_CHARS) throw new ValidationError(`${f}.name`, `must be a non-empty string of at most ${MAX_CUSTOM_NAME_CHARS} chars`, name)
    if (typeof pattern !== 'string' || !pattern) throw new ValidationError(`${f}.pattern`, 'must be a non-empty string', pattern)
    if (pattern.length > MAX_CUSTOM_PATTERN_CHARS) throw new ValidationError(`${f}.pattern`, `must be at most ${MAX_CUSTOM_PATTERN_CHARS} chars`, pattern.length)
    let regex: RegExp
    try { regex = new RegExp(pattern, 'g') } catch (err) { throw new ValidationError(`${f}.pattern`, `invalid regular expression: ${errorMessage(err)}`, pattern) }
    if (new RegExp(pattern).test('')) throw new ValidationError(`${f}.pattern`, 'must not match the empty string', pattern)
    return { name, regex }
  })
}

function scan(text: string, custom: readonly { readonly name: string; readonly regex: RegExp }[]): SensitiveSpan[] {
  const spans: SensitiveSpan[] = []
  const collect = (re: RegExp, kind: SensitiveKind, conf: 'high' | 'medium', accept?: (m: string) => boolean): void => {
    for (const m of text.matchAll(re)) { const s = m[0]; if (s.length && (!accept || accept(s))) spans.push({ start: m.index, end: m.index + s.length, kind, confidence: conf }) }
  }
  const collectGroup = (re: RegExp, kind: SensitiveKind, conf: 'high' | 'medium'): void => {
    for (const m of text.matchAll(re)) {
      const idx = m.indices, range = idx ? (idx.length > 1 ? idx[idx.length - 1] : idx[0]) : undefined
      if (range && range[1] > range[0]) spans.push({ start: range[0], end: range[1], kind, confidence: conf })
    }
  }
  for (const [re, kind, conf, accept] of DIRECT_SCANNERS) collect(re, kind, conf, accept)
  for (const re of CREDENTIAL_SCANNERS) collectGroup(re, 'api_key', 'high')
  for (const re of PERSON_SCANNERS) collectGroup(re, 'person_name_hint', 'medium')
  for (const e of custom) collect(e.regex, 'custom', 'high')
  const merged: SensitiveSpan[] = []
  for (const span of spans.sort((a, b) => a.start - b.start || b.end - a.end)) {
    const last = merged.at(-1)
    if (last && span.start < last.end) {
      merged[merged.length - 1] = { start: last.start, end: Math.max(last.end, span.end), kind: KIND_PRIORITY[span.kind] < KIND_PRIORITY[last.kind] ? span.kind : last.kind, confidence: last.confidence === 'high' || span.confidence === 'high' ? 'high' : 'medium' }
    } else merged.push({ ...span })
  }
  return merged
}

export const detectSensitive = (text: string, customPatterns?: readonly CustomPattern[]): SensitiveSpan[] => scan(text, validateCustomPatterns(customPatterns))

function resolveRules(rules: readonly ReleaseRule[] | undefined): ReadonlyMap<SensitiveKind, ReleaseAction> {
  const byKind = new Map<SensitiveKind, ReleaseAction>(DEFAULT_RELEASE_RULES.map(r => [r.kind, r.action]))
  if (rules === undefined) return byKind
  if (!Array.isArray(rules)) throw new ValidationError('rules', 'must be an array', rules)
  rules.forEach((rule, i) => {
    const f = `rules[${i}]`
    if (typeof rule !== 'object' || rule === null) throw new ValidationError(f, 'must be an object', rule)
    if (!KINDS.includes(rule.kind)) throw new ValidationError(`${f}.kind`, `unknown kind ${JSON.stringify(rule.kind)}`, rule.kind)
    if (!ACTIONS.includes(rule.action)) throw new ValidationError(`${f}.action`, `must be one of ${ACTIONS.join(', ')}`, rule.action)
    if (rule.kind === 'api_key' && rule.action === 'allow') throw new ValidationError(`${f}.action`, 'credentials (api_key) cannot be allowed through', rule.action)
    byKind.set(rule.kind, rule.action)
  })
  return byKind
}

class PseudonymTable {
  readonly reverse = new Map<string, string>()
  private readonly forward = new Map<string, string>()
  private readonly counters = new Map<string, number>()
  constructor(private readonly sourceText: string) {}
  placeholder(kind: SensitiveKind, original: string): string {
    const key = `${kind}\u0000${original}`, existing = this.forward.get(key)
    if (existing !== undefined) return existing
    const label = PLACEHOLDER_LABEL[kind]; let next = this.counters.get(label) ?? 0, cand: string
    do { next += 1; cand = `<${label}_${next}>` } while (this.sourceText.includes(cand))
    this.counters.set(label, next); this.forward.set(key, cand); this.reverse.set(cand, original); return cand
  }
}

export function prepareOutboundContext(input: PrepareInput): PreparedContext {
  const { segments, mode, maxChars } = input
  if (mode !== 'off' && mode !== 'suggest' && mode !== 'auto') throw new ValidationError('mode', 'must be one of off, suggest, auto', mode)
  if (mode === 'off') {
    return { text: segments.map(s => s.text).join(SEGMENT_SEPARATOR), segments: segments.map(s => ({ id: s.id, action: 'kept', findings: 0 })), findings: 0, withheld: [], pseudonyms: new Map(), needsApproval: false, summary: 'Context preparation is off; the request is sent unchanged.' }
  }
  if (maxChars !== undefined && (!Number.isInteger(maxChars) || maxChars <= 0)) throw new ValidationError('maxChars', 'must be a positive integer', maxChars)
  const rules = resolveRules(input.rules), custom = validateCustomPatterns(input.customPatterns)
  const table = new PseudonymTable(segments.filter(s => s.sensitivity === 'shareable').map(s => s.text).join('\n')), kindCounts = new Map<SensitiveKind, number>()
  const items = segments.map(seg => {
    if (seg.sensitivity !== 'shareable') return { id: seg.id, text: `[withheld: private segment ${seg.id}]`, action: 'withheld' as PreparedSegment['action'], findings: 0, used: [] as string[], shareable: false }
    const spans = scan(seg.text, custom), used: string[] = []
    for (const s of spans) kindCounts.set(s.kind, (kindCounts.get(s.kind) ?? 0) + 1)
    let out = '', cursor = 0, altered = false
    for (const s of spans) {
      const action = rules.get(s.kind) ?? 'mask'
      if (action === 'allow') continue
      out += seg.text.slice(cursor, s.start); cursor = s.end; altered = true
      if (action === 'mask') out += `[redacted:${s.kind}]`
      else if (action === 'pseudonymize') { const tok = table.placeholder(s.kind, seg.text.slice(s.start, s.end)); used.push(tok); out += tok }
    }
    return { id: seg.id, text: out + seg.text.slice(cursor), action: (altered ? 'redacted' : 'kept') as PreparedSegment['action'], findings: spans.length, used, shareable: true }
  })
  const renderLen = (): number => { let t = 0, c = 0; for (const it of items) if (!(it.action === 'withheld' && it.shareable)) { t += it.text.length; c += 1 } return t + Math.max(0, c - 1) * SEGMENT_SEPARATOR.length }
  let omitted = 0
  if (maxChars !== undefined) {
    while (renderLen() > maxChars) {
      let idx = -1; for (let i = items.length - 1; i >= 0; i--) if (items[i]!.shareable && items[i]!.action !== 'withheld' && items[i]!.text.length > 0) { idx = i; break }
      if (idx < 0) break
      items[idx]!.action = 'withheld'; omitted += 1
    }
  }
  const pseudonyms = new Map<string, string>()
  for (const it of items) if (it.action !== 'withheld') for (const tok of it.used) { const orig = table.reverse.get(tok); if (orig !== undefined) pseudonyms.set(tok, orig) }
  const withheld = items.filter(i => i.action === 'withheld').map(i => i.id), privateCount = items.filter(i => !i.shareable).length
  const findings = items.reduce((s, i) => s + i.findings, 0), needsApproval = mode === 'suggest' && (items.some(i => i.action === 'redacted') || withheld.length > 0)
  const parts = [findings > 0 ? `${findings} sensitive finding(s) (${[...kindCounts.entries()].map(([k, n]) => `${n} ${k}`).join(', ')})` : 'no sensitive content found']
  if (privateCount > 0) parts.push(`${privateCount} private segment(s) withheld`)
  if (omitted > 0) parts.push(`${omitted} segment(s) omitted to fit maxChars=${maxChars}`)
  if (needsApproval) parts.push('approval required before sending')
  return {
    text: items.filter(i => !(i.action === 'withheld' && i.shareable)).map(i => i.text).join(SEGMENT_SEPARATOR),
    segments: items.map(i => ({ id: i.id, action: i.action, findings: i.findings })), findings, withheld, pseudonyms, needsApproval,
    summary: `Context preparation (${mode}): ${parts.join('; ')}.`,
  }
}

export const restorePseudonyms = (answer: string, pseudonyms: ReadonlyMap<string, string>): string =>
  pseudonyms.size === 0 ? answer : answer.replace(/<[A-Z]+_\d+>/g, tok => pseudonyms.get(tok) ?? tok)
