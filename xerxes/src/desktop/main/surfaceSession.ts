// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { factoryThreadStatus, parseFactoryRun } from '../../client/factory.js'
import { isRecord } from '../../core/parse.js'

const SESSION_ID = /^[a-zA-Z0-9_-]{1,256}$/
type FactoryStatus = ReturnType<typeof factoryThreadStatus>

/** Sticky daemon-confirmed session id + resolved cwd for one workspace surface. */
export class SurfaceSession {
  private session: string | null
  private resolved: string | null = null
  private factoryAllowed = false
  private activity: { id: string; revision: number; status: FactoryStatus } | null = null
  private readonly pending = new Set<symbol>()
  private readonly decisions = new Set<string>()
  constructor(sessionId: string | null) { this.session = sessionId }
  get current(): string | null { return this.session }
  get cwd(): string | null { return this.resolved }
  get factoryStatus(): FactoryStatus { return this.pending.size ? 'working' : this.activity?.status ?? 'idle' }
  bind(sessionId: string | null): void {
    this.session = sessionId; this.resolved = null
    this.factoryAllowed = false; this.activity = null; this.pending.clear(); this.decisions.clear()
  }

  // A new view can trigger eviction before the first daemon reply arrives.
  beginFactoryMutation(action: unknown): (() => void) | undefined {
    if (!this.factoryAllowed || action === 'status' || action === 'board' || action === 'insights') return
    const token = Symbol()
    this.pending.add(token)
    return () => {
      this.pending.delete(token)
      if (this.factoryStatus !== 'working') this.decisions.clear()
    }
  }

  // Factory requests travel only on the owner's socket. Keep just the outstanding
  // IDs here; waiting for a decision must not make the owner eligible for eviction.
  observeInteraction(type: string, payload: Record<string, unknown>): void {
    if (!this.factoryAllowed || payload.session_id !== this.session || this.factoryStatus !== 'working') return
    const request = type === 'approval_request' || type === 'question_request'
    if (!request && type !== 'approval_response' && type !== 'question_response' && type !== 'question_resolved') return
    const id = payload.request_id ?? payload.id
    if (typeof id !== 'string' || !id) return
    const key = type.startsWith('approval_') ? `approval:${id}` : `question:${id}`
    if (request) this.decisions.add(key)
    else this.decisions.delete(key)
  }

  canReturnToFactory(owner: SurfaceSession, id: string, cwd: string): boolean {
    return this.factoryAllowed && this !== owner && owner.factoryAllowed && owner.current === id && owner.cwd === cwd && owner.factoryStatus !== 'idle'
  }

  // Project only an activity label onto existing rows, never the private checkpoint.
  withLocalActivity(rows: readonly unknown[], siblings: readonly SurfaceSession[]): readonly unknown[] {
    if (!this.factoryAllowed || !siblings.length) return rows
    return rows.map(row => {
      if (!isRecord(row) || typeof row.id !== 'string' || typeof row.cwd !== 'string' || row.status === 'waiting' || row.active_turn_id) return row
      const { id, cwd } = row
      const owner = siblings.find(s => this.canReturnToFactory(s, id, cwd))
      return owner ? { ...row, status: owner.decisions.size ? 'waiting' : owner.factoryStatus } : row
    })
  }

  private observeFactory(value: unknown): void {
    if (!this.factoryAllowed) return
    const run = parseFactoryRun(value)
    if (!run || run.sessionId !== this.session || (this.activity && (this.activity.id !== run.id || this.activity.revision >= run.revision))) return
    this.activity = { id: run.id, revision: run.revision, status: factoryThreadStatus(run) }
    if (this.activity.status !== 'working') this.decisions.clear()
  }

  observe(method: string, result: Record<string, unknown>): boolean {
    if (result.ok === false) return false
    if (method === 'factory.run' && result.ok === true) this.observeFactory(result.run)
    if (method !== 'initialize' && method !== 'session.open') return false
    const session = result.session
    if (!isRecord(session) || typeof session.id !== 'string' || !SESSION_ID.test(session.id)) return false
    const cwd = typeof result.cwd === 'string' && result.cwd ? result.cwd : typeof session.cwd === 'string' && session.cwd ? session.cwd : null
    if (cwd) this.resolved = cwd
    const changed = session.id !== this.session
    this.session = session.id
    if (changed || method === 'initialize') {
      this.activity = null; this.pending.clear(); this.decisions.clear()
      this.factoryAllowed = method === 'initialize' && result.personalization_supported === true && result.factory_supported === true &&
        result.session_id === session.id && !!cwd
      this.observeFactory(result.factory_run)
    }
    return changed
  }
}
