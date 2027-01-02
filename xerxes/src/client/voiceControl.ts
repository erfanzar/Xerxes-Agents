// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { VoiceStateStore } from './voiceState.js'

/** Push-to-talk & optional live voice seam. Voice only fills editable drafts; never auto-sends or approves. */
export interface VoiceControl {
  start(): Promise<void>
  stop(): Promise<string | undefined>
  cancel(): void
  /** Ends any recording and any recognition still in progress. */
  release?(): void
  readonly state?: VoiceStateStore
  interrupt?(): void
  armReply?(enabled: boolean): Promise<void>
  readonly live?: LiveVoiceControl
}

export interface LiveVoiceControl {
  readonly active: boolean
  start(): Promise<void>
  stop(): void
}
