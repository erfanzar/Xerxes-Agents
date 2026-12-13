// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { HubEvent } from '../hub/protocol.js'

/** Host-independent client bridge contract & monotonic cursor tracker. Browser-safe. */

export type ConnectionStatus =
  | { readonly state: 'connecting' }
  | { readonly state: 'replaying' }
  | { readonly state: 'live' }
  | { readonly state: 'reconnecting'; readonly attempt: number; readonly lastError?: string }
  | { readonly state: 'revoked'; readonly reason: string }
  | { readonly state: 'closed' }

export interface BridgeScope { readonly workspaceId: string; readonly sessionId?: string }

export interface ClientBridge {
  readonly scope: BridgeScope
  call(method: string, params?: Readonly<Record<string, unknown>>): Promise<Readonly<Record<string, unknown>>>
  onEvent(listener: (event: HubEvent) => void): () => void
  onStatus(listener: (status: ConnectionStatus) => void): () => void
  status(): ConnectionStatus
  dispose(): void
}

export type ApplyOutcome =
  | { readonly kind: 'applied' }
  | { readonly kind: 'duplicate' }
  | { readonly kind: 'gap'; readonly expected: number; readonly received: number }

export class EventCursorTracker {
  private lastSequence: number | undefined
  private lastCursor: string | undefined
  private readonly recentIds: string[] = []
  private readonly recentSet = new Set<string>()
  private readonly memory: number

  constructor(initial?: { readonly sequence: number; readonly cursor: string }, memory = 2048) {
    this.memory = memory
    this.lastSequence = initial?.sequence
    this.lastCursor = initial?.cursor
  }

  get cursor(): string | undefined { return this.lastCursor }
  get sequence(): number | undefined { return this.lastSequence }

  classify(event: HubEvent): ApplyOutcome {
    if (this.recentSet.has(event.event_id)) return { kind: 'duplicate' }
    if (this.lastSequence !== undefined && event.sequence <= this.lastSequence) return { kind: 'duplicate' }
    if (this.lastSequence !== undefined && event.sequence !== this.lastSequence + 1) {
      return { kind: 'gap', expected: this.lastSequence + 1, received: event.sequence }
    }
    return { kind: 'applied' }
  }

  commit(event: HubEvent): void {
    this.lastSequence = event.sequence
    this.lastCursor = event.cursor
    this.recentIds.push(event.event_id)
    this.recentSet.add(event.event_id)
    while (this.recentIds.length > this.memory) {
      const dropped = this.recentIds.shift()
      if (dropped !== undefined) this.recentSet.delete(dropped)
    }
  }

  reset(boundary?: { readonly sequence: number; readonly cursor: string }): void {
    this.lastSequence = boundary?.sequence
    this.lastCursor = boundary?.cursor
    this.recentIds.length = 0
    this.recentSet.clear()
  }
}

export function newCommandId(): string {
  const crypto = globalThis.crypto
  if (crypto && typeof crypto.randomUUID === 'function') return crypto.randomUUID()
  const bytes = new Uint8Array(16)
  if (!crypto || typeof crypto.getRandomValues !== 'function') throw new Error('a secure random source is required to create command ids')
  crypto.getRandomValues(bytes)
  return Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('')
}
