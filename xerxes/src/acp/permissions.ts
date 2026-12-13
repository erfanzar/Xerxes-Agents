// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { JsonObject } from '../types/toolCalls.js'
import { shortId } from './shared.js'

export interface AcpPermissionRequest {
  allowed: boolean; decided: boolean; readonly description: string; readonly id: string
  readonly inputs: JsonObject; readonly metadata: Record<string, unknown>; readonly sessionId: string; readonly toolName: string
}

interface PendingDecision { readonly promise: Promise<boolean>; readonly resolve: (allowed: boolean) => void }

/** Make a fresh permission request suitable for transport over ACP. */
export function routePermission(options: { readonly description: string; readonly inputs: JsonObject; readonly sessionId: string; readonly toolName: string }): AcpPermissionRequest {
  return {
    id: shortId(), sessionId: options.sessionId, toolName: options.toolName,
    description: options.description, inputs: { ...options.inputs }, decided: false, allowed: false, metadata: {},
  }
}

/** Holds ACP approval requests while a streamed turn awaits an editor response (one-shot, idempotent). */
export class AcpPermissionBoard {
  private readonly decisions = new Map<string, PendingDecision>()
  private readonly requests = new Map<string, AcpPermissionRequest>()

  submit(request: AcpPermissionRequest): Promise<boolean> {
    const existing = this.decisions.get(request.id)
    if (existing) return existing.promise
    const { promise, resolve } = Promise.withResolvers<boolean>()
    this.requests.set(request.id, request)
    this.decisions.set(request.id, { promise, resolve })
    return promise
  }

  resolve(requestId: string, allow: boolean): boolean {
    const req = this.requests.get(requestId)
    if (!req || req.decided) return false
    req.decided = true; req.allowed = allow
    this.decisions.get(requestId)?.resolve(allow)
    return true
  }

  snapshotPending(): readonly AcpPermissionRequest[] { return [...this.requests.values()].filter(r => !r.decided) }
  get(requestId: string): AcpPermissionRequest | undefined { return this.requests.get(requestId) }

  drop(requestId: string): void {
    const req = this.requests.get(requestId)
    if (req && !req.decided) { req.decided = true; req.allowed = false }
    this.requests.delete(requestId)
    const dec = this.decisions.get(requestId)
    this.decisions.delete(requestId)
    dec?.resolve(false)
  }

  dropSession(sessionId: string): number { return this.dropMatching(sessionId) }
  clear(): number { return this.dropMatching() }

  private dropMatching(sessionId?: string): number {
    let dropped = 0
    for (const [id, req] of [...this.requests.entries()]) {
      if (sessionId !== undefined && req.sessionId !== sessionId) continue
      const pending = !req.decided
      this.drop(id)
      if (pending) dropped += 1
    }
    return dropped
  }

  async awaitDecision(request: AcpPermissionRequest, signal?: AbortSignal): Promise<boolean> {
    const decision = this.submit(request)
    if (!signal) return decision
    if (signal.aborted) { this.drop(request.id); return false }
    return new Promise(resolve => {
      const onAbort = () => { this.drop(request.id); resolve(false) }
      signal.addEventListener('abort', onAbort, { once: true })
      void decision.then(allowed => { signal.removeEventListener('abort', onAbort); resolve(allowed) })
    })
  }
}
