// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { CompactionStamp } from '../daemon/compactionRunner.js'
import { isRecord } from './shared.js'

const LIMIT = 100
const COUNT_KEYS = ['messages_summarized', 'tokens_before', 'tokens_after'] as const

function stamp(v: unknown): CompactionStamp | undefined {
  if (!isRecord(v) || typeof v.compacted_at !== 'string' || !Number.isFinite(Date.parse(v.compacted_at)) || typeof v.reason !== 'string') return undefined
  for (const k of COUNT_KEYS) if (typeof v[k] !== 'number' || !Number.isSafeInteger(v[k]) || (v[k] as number) < 0) return undefined
  return {
    compacted_at: v.compacted_at, reason: v.reason.slice(0, 256),
    messages_summarized: v.messages_summarized as number, tokens_before: v.tokens_before as number, tokens_after: v.tokens_after as number,
    ...(typeof v.archive_path === 'string' ? { archive_path: v.archive_path.slice(0, 4096) } : {}),
    ...(typeof v.archive_error === 'string' ? { archive_error: v.archive_error.slice(0, 4096) } : {}),
  }
}

export function compactionHistory(metadata: Readonly<Record<string, unknown>> = {}): CompactionStamp[] {
  const history = Array.isArray(metadata.compaction_history)
    ? metadata.compaction_history.slice(-LIMIT).map(stamp).filter((e): e is CompactionStamp => e !== undefined) : []
  const last = stamp(metadata.last_compaction)
  if (last && !history.some(e => JSON.stringify(e) === JSON.stringify(last))) history.push(last)
  return history.slice(-LIMIT)
}

export function recordCompaction(metadata: Record<string, unknown>, value: CompactionStamp): void {
  const validated = stamp(value)
  if (!validated) throw new Error('Invalid compaction history record')
  metadata.compaction_history = [...compactionHistory(metadata), validated].slice(-LIMIT)
  metadata.last_compaction = value
}
