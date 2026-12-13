// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'

import { HubProtocolError } from './protocol.js'

export interface HubCursor {
  readonly streamId: string
  readonly sequence: number
  readonly scopeKey: string
}

const PREFIX = 'hc1.'
const SCOPE_KEY_CACHE_MAX = 256
const SAFE_CURSOR_FIELD = /^[A-Za-z0-9_.:-]+$/u
const scopeKeyCache = new Map<string, string>()

export interface CursorScope {
  readonly workspaceIds: readonly string[]
  readonly sessionIds?: readonly string[]
}

export function cursorScopeKey(scope: CursorScope): string {
  if (scope.workspaceIds.length === 1 && scope.sessionIds === undefined) {
    const only = scope.workspaceIds[0]!
    const cached = scopeKeyCache.get(only)
    if (cached !== undefined) return cached
    const key = createHash('sha256').update(JSON.stringify([[only], []])).digest('hex').slice(0, 16)
    if (scopeKeyCache.size >= SCOPE_KEY_CACHE_MAX) scopeKeyCache.delete(scopeKeyCache.keys().next().value!)
    scopeKeyCache.set(only, key)
    return key
  }
  const workspaces = [...new Set(scope.workspaceIds)].sort()
  const sessions = scope.sessionIds === undefined
    ? []
    : scope.sessionIds.length === 0
      ? 'empty'
      : [...new Set(scope.sessionIds)].sort()
  return createHash('sha256').update(JSON.stringify([workspaces, sessions])).digest('hex').slice(0, 16)
}

export function encodeCursor(cursor: HubCursor): string {
  if (!Number.isSafeInteger(cursor.sequence) || cursor.sequence < 0) {
    throw new RangeError(`cursor sequence must be a non-negative safe integer, got ${cursor.sequence}`)
  }
  const body = SAFE_CURSOR_FIELD.test(cursor.streamId) && SAFE_CURSOR_FIELD.test(cursor.scopeKey)
    ? `{"s":"${cursor.streamId}","n":${cursor.sequence},"k":"${cursor.scopeKey}"}`
    : JSON.stringify({ s: cursor.streamId, n: cursor.sequence, k: cursor.scopeKey })
  return PREFIX + Buffer.from(body, 'utf8').toString('base64url')
}

export function decodeCursor(text: string): HubCursor {
  if (typeof text !== 'string' || !text.startsWith(PREFIX) || text.length > 512) {
    throw new HubProtocolError('invalid_request', 'malformed cursor')
  }
  const encoded = text.slice(PREFIX.length)
  if (!encoded || !/^[A-Za-z0-9_-]+$/u.test(encoded)) {
    throw new HubProtocolError('invalid_request', 'malformed cursor')
  }
  let value: unknown
  try {
    value = JSON.parse(Buffer.from(encoded, 'base64url').toString('utf8')) as unknown
  } catch {
    throw new HubProtocolError('invalid_request', 'malformed cursor')
  }
  if (
    typeof value !== 'object' || value === null
    || typeof (value as { s?: unknown }).s !== 'string' || (value as { s: string }).s.length === 0
    || typeof (value as { k?: unknown }).k !== 'string' || (value as { k: string }).k.length === 0
    || !Number.isSafeInteger((value as { n?: unknown }).n) || (value as { n: number }).n < 0
  ) {
    throw new HubProtocolError('invalid_request', 'malformed cursor')
  }
  const record = value as { s: string; n: number; k: string }
  return { streamId: record.s, sequence: record.n, scopeKey: record.k }
}

export function resolveClientCursor(
  text: string | undefined,
  expected: { readonly streamId: string; readonly scopeKey: string },
): { readonly kind: 'start' } | { readonly kind: 'after'; readonly sequence: number } | { readonly kind: 'stream_replaced' } {
  if (text === undefined) return { kind: 'start' }
  const cursor = decodeCursor(text)
  if (cursor.streamId !== expected.streamId) return { kind: 'stream_replaced' }
  if (cursor.scopeKey !== expected.scopeKey) {
    throw new HubProtocolError('invalid_request', 'cursor was issued for a different subscription scope')
  }
  return { kind: 'after', sequence: cursor.sequence }
}
