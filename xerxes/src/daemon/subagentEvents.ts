// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { DaemonEvent } from './runtime.js'

export type DaemonSubagentEventListener = (event: DaemonEvent) => void
export interface DaemonSubagentEventSource { subscribe(sessionId: string, listener: DaemonSubagentEventListener): () => void }

const MAX_EVENTS = 256, MAX_SESSIONS = 64

export class DaemonSubagentEventBus {
  private readonly buffered = new Map<string, DaemonEvent[]>()
  private readonly listeners = new Map<string, Set<DaemonSubagentEventListener>>()

  publish(sessionId: string, event: DaemonEvent): void {
    const id = sessionId.trim()
    if (!id) return
    const listeners = this.listeners.get(id)
    if (listeners?.size) { for (const l of listeners) l(event); return }
    if (!this.buffered.has(id) && this.buffered.size >= MAX_SESSIONS) {
      const oldest = this.buffered.keys().next().value
      if (oldest !== undefined) this.buffered.delete(oldest)
    }
    const events = this.buffered.get(id) ?? []
    events.push(event)
    if (events.length > MAX_EVENTS) events.shift()
    this.buffered.set(id, events)
  }

  subscribe(sessionId: string, listener: DaemonSubagentEventListener): () => void {
    const id = sessionId.trim()
    if (!id) return () => undefined
    const listeners = this.listeners.get(id) ?? new Set<DaemonSubagentEventListener>()
    listeners.add(listener); this.listeners.set(id, listeners)
    const buffered = this.buffered.get(id)
    if (buffered?.length) { this.buffered.delete(id); for (const e of buffered) listener(e) }
    return () => { listeners.delete(listener); if (!listeners.size) this.listeners.delete(id) }
  }
}
