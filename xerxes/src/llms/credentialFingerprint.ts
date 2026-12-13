// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

const CREDENTIAL_HEADERS = new Set(['authorization', 'x-api-key', 'api-key', 'x-goog-api-key', 'chatgpt-account-id', 'openai-organization', 'openai-project'])

export function credentialFingerprint(headers: Readonly<Record<string, string | undefined>>): string | undefined {
  const parts = Object.entries(headers)
    .filter(([k, v]) => v && CREDENTIAL_HEADERS.has(k.toLowerCase()))
    .map(([k, v]) => `${k.toLowerCase()}=${v}`)
    .sort()
  if (!parts.length) return undefined
  return new Bun.CryptoHasher('sha256').update(parts.join('\n')).digest('hex').slice(0, 24)
}
