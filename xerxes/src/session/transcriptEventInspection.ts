// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readTranscriptEventRecords } from './transcriptEventLog.js'

export interface TranscriptEventSequenceGap { readonly from: number; readonly to: number }
export interface TranscriptEventInspection {
  readonly duplicateEventIds: readonly string[]
  readonly duplicateSequences: readonly number[]
  readonly eventCount: number
  readonly firstSequence?: number
  readonly gaps: readonly TranscriptEventSequenceGap[]
  readonly lastSequence?: number
  readonly malformedLines: number
  readonly partialTail: boolean
  readonly sessionId: string
}

export function inspectTranscriptEventLog(bytes: Uint8Array, sessionId: string): TranscriptEventInspection {
  const decoded = readTranscriptEventRecords(bytes, sessionId)
  const ids = new Set<string>(), dupIds = new Set<string>(), seqCounts = new Map<number, number>()
  for (const ev of decoded.events) {
    if (ev.eventId !== undefined) {
      if (ids.has(ev.eventId)) dupIds.add(ev.eventId)
      ids.add(ev.eventId)
    }
    if (ev.sequence !== undefined) seqCounts.set(ev.sequence, (seqCounts.get(ev.sequence) ?? 0) + 1)
  }
  const seqs = [...seqCounts.keys()].sort((a, b) => a - b)
  const gaps: TranscriptEventSequenceGap[] = []
  for (let i = 1; i < seqs.length; i += 1) {
    if (seqs[i]! > seqs[i - 1]! + 1) gaps.push({ from: seqs[i - 1]! + 1, to: seqs[i]! - 1 })
  }
  return {
    duplicateEventIds: [...dupIds].sort(),
    duplicateSequences: [...seqCounts].filter(([, c]) => c > 1).map(([s]) => s),
    eventCount: decoded.events.length,
    ...(seqs.length === 0 ? {} : { firstSequence: seqs[0]!, lastSequence: seqs.at(-1)! }),
    gaps, malformedLines: decoded.malformedLines, partialTail: decoded.partialTail, sessionId,
  }
}
