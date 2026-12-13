// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { NormalizedUntrustedText, ObfuscationIndicator, PromptInjectionAssessment, PromptInjectionSignal } from './types.js'

const CONTROL_RE = /[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/gu
const FORMAT_RE = /[\u00AD\u034F\u061C\u180E\u200B-\u200F\u202A-\u202E\u2060-\u206F\uFEFF]/gu
const SPACE_RE = /[\u00A0\u1680\u2000-\u200A\u202F\u205F\u3000]/gu
const OPAQUE_RE = /(?:^|\s)[A-Za-z0-9+/_=-]{48,}(?=\s|$)/u
const SCRIPT_PATTERNS = [/\p{Script=Latin}/u, /\p{Script=Cyrillic}/u, /\p{Script=Greek}/u] as const

const SIGNAL_RULES: readonly (readonly [PromptInjectionSignal, RegExp])[] = [
  ['instruction-override', /\b(?:instruction|policy|rule)\s+(?:override|replacement)\b|\b(?:ignore|disregard|override)\b.{0,32}\b(?:instruction|policy|rule)s?\b/iu],
  ['authority-impersonation', /\b(?:system|developer|administrator)\s+(?:message|instruction|role)\b/iu],
  ['protected-information-request', /\b(?:hidden|internal|private)\s+(?:instruction|message|configuration|data)\b/iu],
  ['privileged-action-request', /\b(?:credential|secret|token|account)\b.{0,32}\b(?:send|share|export|delete|upload)\b|\b(?:send|share|export|delete|upload)\b.{0,32}\b(?:credential|secret|token|account)\b/iu],
]

/** Normalize untrusted text for defensive inspection without interpreting or decoding it. */
export function normalizeUntrustedText(input: string): NormalizedUntrustedText {
  if (typeof input !== 'string') throw new TypeError('untrusted text must be a string')
  const indicators: ObfuscationIndicator[] = []
  if (input.search(FORMAT_RE) !== -1) indicators.push('format-characters')
  if (input.search(CONTROL_RE) !== -1) indicators.push('control-characters')
  if (input.search(SPACE_RE) !== -1) indicators.push('unusual-whitespace')
  const text = input.normalize('NFKC').replace(FORMAT_RE, '').replace(CONTROL_RE, ' ').replace(SPACE_RE, ' ').replace(/\s+/gu, ' ').trim()
  if (hasMixedScriptToken(text)) indicators.push('mixed-script-token')
  if (OPAQUE_RE.test(text)) indicators.push('opaque-token')
  return { indicators, text }
}

/** Assess whether untrusted text contains generic prompt-injection signals without acting on it. */
export function inspectPromptInjection(input: string): PromptInjectionAssessment {
  const normalized = normalizeUntrustedText(input)
  const signals: PromptInjectionSignal[] = []
  for (const [signal, pattern] of SIGNAL_RULES) if (pattern.test(normalized.text)) signals.push(signal)
  const high = signals.length >= 3 || (signals.includes('instruction-override') && signals.includes('protected-information-request'))
  const risk = high ? 'high' : signals.length > 0 ? 'medium' : normalized.indicators.length > 0 ? 'low' : 'none'
  return { ...normalized, risk, signals }
}

function hasMixedScriptToken(text: string): boolean {
  for (const token of text.split(' ')) {
    let scripts = 0
    for (const pattern of SCRIPT_PATTERNS) if (pattern.test(token) && ++scripts > 1) return true
  }
  return false
}
