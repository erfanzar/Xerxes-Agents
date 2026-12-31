// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const LEGACY_RETRY_LABEL = 'Retrying connection…'

export type RetryCause = 'empty_reply' | 'connection' | 'timeout' | 'interrupted' | 'unavailable' | 'rate_limit'

export function retryReason(cause: unknown) {
  switch (cause) {
    case 'empty_reply': return 'Empty reply'
    case 'connection': return 'Connection lost'
    case 'timeout': return 'Request timed out'
    case 'interrupted': return 'Reply interrupted'
    case 'unavailable': return 'Provider unavailable'
    case 'rate_limit': return 'Rate limited'
    default: return 'Provider issue'
  }
}

export interface RetryProgress {
  readonly reason: ReturnType<typeof retryReason>
  readonly attempt: number | null
  readonly delayMs: number
  readonly receivedAt: number
}

/** Use only allowlisted copy, never the provider or daemon's free-form text. */
export function retryProgressFrom(payload: Readonly<Record<string, unknown>>, receivedAt: number): RetryProgress | null {
  const { cause, attempt, delay } = payload
  if (cause === undefined) return null // Older daemons only report connection retries.
  return {
    reason: retryReason(cause),
    attempt: typeof attempt === 'number' && Number.isSafeInteger(attempt) && attempt > 0 ? attempt : null,
    delayMs: typeof delay === 'number' && Number.isFinite(delay) && delay > 0 ? delay : 0,
    receivedAt,
  }
}

export function retryProgressLabel({ reason, attempt, delayMs, receivedAt }: RetryProgress, now?: number): string {
  const seconds = now === undefined ? 0 : Math.ceil((delayMs - Math.max(0, now - receivedAt)) / 1_000)
  const retry = attempt === null ? 'retrying' : `retry ${attempt}`
  return `${reason} · ${retry}${seconds > 0 ? ` in ${seconds}s` : ''}`
}
