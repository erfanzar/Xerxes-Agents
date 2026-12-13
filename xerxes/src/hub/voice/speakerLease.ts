// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export interface LeaseHolder { readonly userId: string; readonly deviceId: string; readonly connectionId: string }
export type LeaseOutcome = { readonly ok: true; readonly expiresAt: number } | { readonly ok: false; readonly heldBy: { readonly userId: string; readonly deviceId: string }; readonly expiresAt: number }
export interface SpeakerLeaseOptions { readonly ttlMs: number; readonly clock?: () => number; readonly maxConversations?: number }

interface Lease { holder: LeaseHolder; expiresAt: number }
const sameSpeaker = (a: LeaseHolder, b: LeaseHolder): boolean => a.userId === b.userId && a.deviceId === b.deviceId
const denied = (h: { userId: string; deviceId: string }, expiresAt: number): LeaseOutcome => ({ ok: false, heldBy: { userId: h.userId, deviceId: h.deviceId }, expiresAt })

/** One renewable active-speaker lease per conversation (scoped to account + device). */
export class SpeakerLeases {
  private readonly leases = new Map<string, Lease>()
  private readonly ttlMs: number; private readonly clock: () => number; private readonly maxConversations: number

  constructor(options: SpeakerLeaseOptions) {
    if (!Number.isInteger(options.ttlMs) || options.ttlMs < 1) throw new RangeError('ttlMs must be a positive integer')
    this.ttlMs = options.ttlMs; this.clock = options.clock ?? Date.now; this.maxConversations = options.maxConversations ?? 10_000
  }

  acquire(conversationId: string, holder: LeaseHolder): LeaseOutcome {
    const now = this.clock(); let cur = this.leases.get(conversationId)
    if (cur !== undefined && cur.expiresAt <= now) { this.leases.delete(conversationId); cur = undefined }
    if (cur !== undefined && !sameSpeaker(cur.holder, holder)) return denied(cur.holder, cur.expiresAt)
    if (cur === undefined && this.leases.size >= this.maxConversations) {
      this.sweep(now)
      if (this.leases.size >= this.maxConversations) return denied({ userId: '', deviceId: '' }, now + this.ttlMs)
    }
    const expiresAt = now + this.ttlMs; this.leases.set(conversationId, { holder, expiresAt })
    return { ok: true, expiresAt }
  }

  renew(conversationId: string, holder: LeaseHolder): LeaseOutcome {
    const now = this.clock(), cur = this.leases.get(conversationId)
    if (cur === undefined || cur.expiresAt <= now) { if (cur !== undefined) this.leases.delete(conversationId); return denied({ userId: '', deviceId: '' }, now) }
    if (!sameSpeaker(cur.holder, holder)) return denied(cur.holder, cur.expiresAt)
    cur.holder = holder; cur.expiresAt = now + this.ttlMs
    return { ok: true, expiresAt: cur.expiresAt }
  }

  isHolder(conversationId: string, holder: LeaseHolder): boolean {
    const cur = this.leases.get(conversationId)
    return cur !== undefined && cur.expiresAt > this.clock() && sameSpeaker(cur.holder, holder) && cur.holder.connectionId === holder.connectionId
  }

  holder(conversationId: string): { readonly userId: string; readonly deviceId: string; readonly expiresAt: number } | undefined {
    const cur = this.leases.get(conversationId)
    return cur === undefined || cur.expiresAt <= this.clock() ? undefined : { userId: cur.holder.userId, deviceId: cur.holder.deviceId, expiresAt: cur.expiresAt }
  }

  release(conversationId: string, holder: LeaseHolder): boolean { const cur = this.leases.get(conversationId); return cur !== undefined && sameSpeaker(cur.holder, holder) && this.leases.delete(conversationId) }
  releaseConnection(connectionId: string): void { for (const [id, l] of this.leases) if (l.holder.connectionId === connectionId) this.leases.delete(id) }
  get size(): number { this.sweep(this.clock()); return this.leases.size }
  private sweep(now: number): void { for (const [id, l] of this.leases) if (l.expiresAt <= now) this.leases.delete(id) }
}
