// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { SlackTransportError, type SlackIdentity } from './types.js'

export const record = (v: unknown): Record<string, unknown> | undefined =>
  typeof v === 'object' && v !== null && !Array.isArray(v) ? v as Record<string, unknown> : undefined
export const matches = (v: unknown, re: RegExp): v is string => typeof v === 'string' && re.exec(v)?.[0] === v
export const teamId = (v: unknown): v is string => typeof v === 'string' && /^T[A-Z0-9]{1,63}$/u.test(v)
export const userId = (v: unknown): v is string => typeof v === 'string' && /^[UW][A-Z0-9]{1,63}$/u.test(v)
export const channelId = (v: unknown): v is string => typeof v === 'string' && /^[CDG][A-Z0-9]{1,63}$/u.test(v)
export const userToken = (v: unknown): v is string => typeof v === 'string' && /^xoxp-[A-Za-z0-9_-]{1,1019}$/u.test(v)
export const timestamp = (v: unknown): v is string => typeof v === 'string' && /^\d{1,18}\.\d{6}$/u.test(v)
export const sameSlackAccount = (a: SlackIdentity | undefined, b: SlackIdentity): boolean => a?.teamId === b.teamId && a.userId === b.userId
export function identity(v: unknown): SlackIdentity {
  const p = record(v)
  if (!teamId(p?.teamId) || !userId(p?.userId)) throw new SlackTransportError('invalid_request')
  return { teamId: p.teamId, userId: p.userId }
}
