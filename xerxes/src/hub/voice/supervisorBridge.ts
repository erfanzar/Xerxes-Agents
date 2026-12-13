// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { HubActor } from '../protocol.js'

export interface SupervisorSubmitOutcome { readonly accepted: boolean; readonly duplicate: boolean; readonly messageId?: string }
export interface SupervisorThreadStatus { readonly busy: boolean; readonly agentsWorking?: number; readonly summary?: string }
export interface SupervisorReply { readonly id: string; readonly inReplyTo?: string; readonly text: string }

/** Narrow supervisor bridge: submit, status, cancel (never approve/confirm/review). */
export interface SupervisorVoiceBridge {
  authorize(threadId: string, actor: HubActor): Promise<boolean>
  submit(threadId: string, text: string, actor: HubActor, idempotencyKey: string): Promise<SupervisorSubmitOutcome>
  status(threadId: string): Promise<SupervisorThreadStatus>
  cancel(threadId: string, actor: HubActor): Promise<{ readonly cancelled: boolean }>
  onReply(threadId: string, listener: (reply: SupervisorReply) => void): () => void
}

/** Deduplicates submissions by idempotency key; forgets failed attempts so explicit retries work. */
export class ExactlyOnceSubmitter {
  private readonly entries = new Map<string, Promise<SupervisorSubmitOutcome>>()
  constructor(private readonly bridge: SupervisorVoiceBridge, private readonly maxKeys = 2048) {}

  async submit(threadId: string, text: string, actor: HubActor, idempotencyKey: string): Promise<SupervisorSubmitOutcome> {
    const key = `${threadId}\0${actor.principal_id}\0${idempotencyKey}`
    const existing = this.entries.get(key)
    if (existing !== undefined) return { ...(await existing), duplicate: true }
    const pending = this.bridge.submit(threadId, text, actor, idempotencyKey)
    this.entries.set(key, pending)
    while (this.entries.size > this.maxKeys) {
      const oldest = this.entries.keys().next().value
      if (oldest === undefined) break
      this.entries.delete(oldest)
    }
    try { return await pending } catch (error) {
      if (this.entries.get(key) === pending) this.entries.delete(key)
      throw error
    }
  }
}
