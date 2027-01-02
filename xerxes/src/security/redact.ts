// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const REDACTED = '[redacted]'

export interface RedactionRule { readonly name: string; readonly pattern: RegExp; readonly replacement: string }

const rule = (name: string, pattern: RegExp, replacement = REDACTED): RedactionRule => Object.freeze({ name, pattern, replacement })

export const DEFAULT_REDACTION_RULES: readonly RedactionRule[] = Object.freeze([
  rule('api_key_field', /(api[_-]?key)([\s:="']+)([A-Za-z0-9._~+/-]{8,}={0,2})/gi, `$1$2${REDACTED}`),
  rule('openai_token', /\bsk-[A-Za-z0-9_-]{16,}\b/g),
  rule('anthropic_token', /\bsk-ant-[A-Za-z0-9_-]{16,}\b/g),
  rule('bearer_header', /(authorization:\s*bearer)(\s+)([A-Za-z0-9._~+/:-]+={0,2})/gi, `$1$2${REDACTED}`),
  rule('password_field', /(password)([\s:="']+)(\S+)/gi, `$1$2${REDACTED}`),
  rule('jwt_token', /\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b/g),
  rule('phone_us', /\b(?:\+1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b/g),
  rule('phone_international', /\+\d{1,3}[\s.-]?\d{4,14}\b/g),
  rule('email', /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g),
  rule('aws_access_key', /\bAKIA[0-9A-Z]{16}\b/g),
  rule('github_pat', /\bghp_[A-Za-z0-9]{20,}\b/g),
  rule('google_api_key', /\b(?:AIza[0-9A-Za-z_-]{35}|AQ\.[0-9A-Za-z_-]{20,})/g),
])

export const SENSITIVE_FIELD_NAMES = new Set<string>([
  'api_key', 'api-key', 'apikey', 'x_api_key', 'x-api-key', 'token', 'access_token', 'refresh_token',
  'auth_token', 'x_auth_token', 'x-auth-token', 'password', 'secret', 'client_secret', 'private_key',
  'private-key', 'authorization', 'proxy-authorization', 'cookie', 'set-cookie',
])

const isSensitiveKey = (key: string): boolean => {
  const lower = key.toLowerCase()
  return SENSITIVE_FIELD_NAMES.has(lower) || SENSITIVE_FIELD_NAMES.has(lower.replaceAll('-', '_'))
}

export function redactString(text: string, rules: readonly RedactionRule[] = DEFAULT_REDACTION_RULES): string {
  let out = String(text)
  for (const r of rules) out = out.replace(r.pattern, r.replacement)
  return out
}

export const redactPayload = (value: unknown, rules: readonly RedactionRule[] = DEFAULT_REDACTION_RULES): unknown =>
  redactValue(value, rules, new WeakSet<object>())

function redactValue(value: unknown, rules: readonly RedactionRule[], seen: WeakSet<object>): unknown {
  if (typeof value === 'string') return redactString(value, rules)
  if (value === null || typeof value !== 'object') return value
  if (seen.has(value)) return '[Circular]'
  seen.add(value)
  try {
    if (Array.isArray(value)) return value.map(item => redactValue(item, rules, seen))
    if (value instanceof Error) return { name: value.name, message: redactString(value.message, rules) }
    const out: Record<string, unknown> = {}
    for (const [k, v] of Object.entries(value)) out[k] = isSensitiveKey(k) ? REDACTED : redactValue(v, rules, seen)
    return out
  } finally { seen.delete(value) }
}
