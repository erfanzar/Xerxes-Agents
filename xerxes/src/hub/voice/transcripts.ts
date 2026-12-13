// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { VoiceMode } from './protocol.js'

/** Persisted voice records (transcripts, attribution, interruptions only; never audio bytes). */
export type VoiceTranscriptRecord =
  | {
      readonly kind: 'transcript' | 'submitted'
      readonly conversationId: string; readonly utteranceId: string; readonly userId: string; readonly deviceId: string
      readonly displayName: string; readonly mode: VoiceMode; readonly text: string
      readonly provider?: string; readonly model?: string; readonly edited?: boolean; readonly at: string
    }
  | {
      readonly kind: 'interruption'
      readonly conversationId: string; readonly responseId: string; readonly userId: string; readonly deviceId: string
      readonly playedMs?: number; readonly at: string
    }

export interface VoiceTranscriptStore { append(record: VoiceTranscriptRecord): Promise<void> }

/** Bounded in-memory store: oldest records dropped first. */
export class MemoryVoiceTranscriptStore implements VoiceTranscriptStore {
  readonly records: VoiceTranscriptRecord[] = []
  constructor(private readonly maxRecords = 1000) {}
  async append(record: VoiceTranscriptRecord): Promise<void> {
    this.records.push(record)
    if (this.records.length > this.maxRecords) this.records.splice(0, this.records.length - this.maxRecords)
  }
}
