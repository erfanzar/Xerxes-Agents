// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

const SESSION_ID = /^[a-zA-Z0-9_-]{1,256}$/

/** Sticky daemon-confirmed session id + resolved cwd for one workspace surface. */
export class SurfaceSession {
  private session: string | null
  private resolved: string | null = null
  constructor(sessionId: string | null) { this.session = sessionId }
  get current(): string | null { return this.session }
  get cwd(): string | null { return this.resolved }
  bind(sessionId: string | null): void { this.session = sessionId; this.resolved = null }
  observe(method: string, result: Record<string, unknown>): boolean {
    if (method !== 'initialize' && method !== 'session.open') return false
    const session = result.session as Record<string, unknown> | undefined
    if (!session || typeof session.id !== 'string' || !SESSION_ID.test(session.id)) return false
    const cwd = typeof result.cwd === 'string' && result.cwd ? result.cwd : typeof session.cwd === 'string' && session.cwd ? session.cwd : null
    if (cwd) this.resolved = cwd
    if (session.id === this.session) return false
    this.session = session.id
    return true
  }
}
