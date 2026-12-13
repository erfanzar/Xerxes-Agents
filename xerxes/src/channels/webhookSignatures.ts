// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Buffer } from 'node:buffer'
import { timingSafeEqual } from 'node:crypto'

import type { WebhookHeaders } from './webhooks.js'

/** Read a webhook header case-insensitively. */
export function webhookHeaderValue(headers: WebhookHeaders, name: string): string | undefined {
  const lower = name.toLowerCase()
  for (const [headerName, value] of Object.entries(headers)) {
    if (headerName.toLowerCase() === lower) return typeof value === 'string' && value.length ? value : undefined
  }
  return undefined
}

/** Constant-time UTF-8 string comparison for signature verification. */
export function constantTimeEqualStrings(left: string, right: string): boolean {
  const a = Buffer.from(left, 'utf8')
  const b = Buffer.from(right, 'utf8')
  return a.byteLength === b.byteLength && timingSafeEqual(a, b)
}
