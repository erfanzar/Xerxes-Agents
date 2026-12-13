// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'

import { canonicalJson } from '../../security/hubAuthEnvelope.js'
import type { JsonObject } from '../../types/toolCalls.js'
import type { AuthenticatedContext, HubAuditDecision, HubAuditOutcome, HubIdentityPort } from '../identityPort.js'
import { HubProtocolError, type HubActor } from '../protocol.js'

export const SUPERVISOR_PRINCIPAL_ID = 'xerxes-supervisor'
export const SUPERVISOR_DISPLAY_NAME = 'XERXES'

export type SupervisorAuditStage = 'intent' | 'confirm' | 'cancel' | 'dispatch' | 'outcome' | 'denied' | 'expired' | 'notify'

export function supervisorActor(requestedBy: string, confirmedBy?: string): HubActor {
  return {
    principal_kind: 'agent', principal_id: SUPERVISOR_PRINCIPAL_ID, display_name: SUPERVISOR_DISPLAY_NAME,
    requested_by: requestedBy, ...(confirmedBy === undefined ? {} : { confirmed_by: confirmedBy }),
  }
}

export function sha256Hex(text: string): string {
  return createHash('sha256').update(text).digest('hex')
}

export function supervisorRequestHash(tool: string, workspaceId: string | undefined, sessionId: string | undefined, args: unknown): string {
  return sha256Hex(canonicalJson({ tool, workspace_id: workspaceId ?? null, session_id: sessionId ?? null, args }))
}

export function clipText(text: string, max: number): string {
  return text.length <= max ? text : `${text.slice(0, Math.max(0, max - 1))}…`
}

export function flatClip(text: string, max: number): string {
  return clipText(text.replace(/\s+/g, ' ').trim(), max)
}

export function isoOrNull(ms: number | null): string | null {
  return ms === null ? null : new Date(ms).toISOString()
}

export function formatAgo(ms: number): string {
  const s = Math.max(0, Math.round(ms / 1000))
  if (s < 60) return `${s} s`
  const m = Math.round(s / 60)
  return m < 60 ? `${m} min` : `${Math.round(m / 60)} h`
}

export function strArg(args: JsonObject, key: string): string | undefined {
  const v = args[key]
  return typeof v === 'string' ? v : undefined
}

export function exactKeys(params: Readonly<Record<string, unknown>>, allowed: readonly string[]): void {
  for (const key of Object.keys(params)) {
    if (!allowed.includes(key)) throw new HubProtocolError('invalid_request', `unknown parameter ${JSON.stringify(key.slice(0, 40))}`)
  }
}

export function requireSignedInUser(context: AuthenticatedContext, message: string) {
  if (context.principal.kind !== 'user') throw new HubProtocolError('forbidden', message)
  return context.principal
}

export function parseOptionalExpiry(raw: unknown, existing: number | null, enabled: boolean, now: number, maxAheadMs: number): number | null {
  if (raw === null) return null
  if (raw !== undefined) {
    const parsed = typeof raw === 'string' ? Date.parse(raw) : Number.NaN
    if (!Number.isFinite(parsed)) throw new HubProtocolError('invalid_request', 'expires_at must be an ISO timestamp or null')
    if (parsed <= now) throw new HubProtocolError('invalid_request', 'expires_at must be in the future')
    if (parsed > now + maxAheadMs) throw new HubProtocolError('invalid_request', 'expires_at can be at most 30 days ahead')
    return parsed
  }
  if (enabled && existing !== null && existing <= now) throw new HubProtocolError('invalid_request', 'the current expiry has passed; choose a new expiry')
  return existing
}

export interface SupervisorAuditEntry {
  readonly stage: SupervisorAuditStage
  readonly actor: HubActor
  readonly actionId: string
  readonly tool: string
  readonly workspaceId?: string
  readonly sessionId?: string
  readonly requestHash: string
  readonly decision: HubAuditDecision
  readonly outcome: HubAuditOutcome
}

export class SupervisorAudit {
  constructor(
    private readonly identity: Pick<HubIdentityPort, 'audit'>,
    private readonly onError?: (error: unknown, context: string) => void,
  ) {}

  async record(entry: SupervisorAuditEntry): Promise<void> {
    await this.identity.audit({
      actor: entry.actor, action: `supervisor.${entry.stage}:${entry.tool}`,
      ...(entry.workspaceId === undefined ? {} : { workspaceId: entry.workspaceId }),
      ...(entry.sessionId === undefined ? {} : { sessionId: entry.sessionId }),
      submissionId: entry.actionId, requestHash: entry.requestHash, decision: entry.decision, outcome: entry.outcome,
    })
  }

  async recordBestEffort(entry: SupervisorAuditEntry): Promise<void> {
    try { await this.record(entry) } catch (error) { this.onError?.(error, `supervisor audit ${entry.stage}`) }
  }
}
