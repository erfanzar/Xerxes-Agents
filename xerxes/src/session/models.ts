// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'

export const CURRENT_SESSION_SCHEMA_VERSION = 1
export const CURRENT_SCHEMA_VERSION = CURRENT_SESSION_SCHEMA_VERSION
export type SessionId = string
export type WorkspaceId = string
export type SessionRecordData = Record<string, unknown>

export interface ToolCallRecordOptions {
  readonly arguments: Record<string, unknown>; readonly callId: string; readonly durationMs?: number | null
  readonly error?: string | null; readonly extra?: Record<string, unknown>; readonly metadata?: Record<string, unknown>
  readonly result?: unknown; readonly sandboxContext?: string | null; readonly status?: string; readonly toolName: string
}
export interface TurnRecordOptions {
  readonly agentId?: string | null; readonly auditEventIds?: readonly string[]; readonly endedAt?: string | null
  readonly error?: string | null; readonly extra?: Record<string, unknown>; readonly metadata?: Record<string, unknown>
  readonly prompt?: string; readonly responseContent?: string | null; readonly startedAt?: string
  readonly status?: string; readonly toolCalls?: readonly ToolCallRecord[]; readonly turnId: string
}
export interface AgentTransitionRecordOptions {
  readonly extra?: Record<string, unknown>; readonly fromAgent?: string | null; readonly reason?: string | null
  readonly timestamp?: string; readonly toAgent: string; readonly turnId?: string
}
export interface SessionRecordOptions {
  readonly agentId?: string | null; readonly agentTransitions?: readonly AgentTransitionRecord[]; readonly createdAt?: string
  readonly extra?: Record<string, unknown>; readonly metadata?: Record<string, unknown>; readonly parentSessionId?: string | null
  readonly schemaVersion?: number; readonly sessionId: string; readonly turns?: readonly TurnRecord[]
  readonly updatedAt?: string; readonly workspaceId?: string | null
}

export class ToolCallRecord {
  arguments: Record<string, unknown>; callId: string; durationMs: number | null; error: string | null
  extra: Record<string, unknown>; metadata: Record<string, unknown>; result: unknown; sandboxContext: string | null
  status: string; toolName: string

  constructor(o: ToolCallRecordOptions) {
    this.callId = o.callId; this.toolName = o.toolName; this.arguments = { ...o.arguments }
    this.result = o.result ?? null; this.status = o.status ?? 'success'; this.error = o.error ?? null
    this.durationMs = o.durationMs ?? null; this.sandboxContext = o.sandboxContext ?? null
    this.metadata = { ...o.metadata }; this.extra = { ...o.extra }
  }
  toRecord(): SessionRecordData {
    return {
      ...this.extra, call_id: this.callId, tool_name: this.toolName, arguments: { ...this.arguments },
      result: this.result, status: this.status, error: this.error, duration_ms: this.durationMs,
      sandbox_context: this.sandboxContext, metadata: { ...this.metadata },
    }
  }
  toJSON(): SessionRecordData { return this.toRecord() }
  static fromRecord(value: unknown): ToolCallRecord {
    const d = reqRecord(value, 'tool_call')
    const status = optStr(d.status), error = optNullStr(d.error), durationMs = optNullNum(d.duration_ms), sandboxContext = optNullStr(d.sandbox_context)
    return new ToolCallRecord({
      callId: reqStr(d.call_id, 'tool_call.call_id'), toolName: reqStr(d.tool_name, 'tool_call.tool_name'),
      arguments: recVal(d.arguments), ...(Object.hasOwn(d, 'result') ? { result: d.result } : {}),
      ...(status === undefined ? {} : { status }), ...(error === undefined ? {} : { error }),
      ...(durationMs === undefined ? {} : { durationMs }), ...(sandboxContext === undefined ? {} : { sandboxContext }),
      metadata: recVal(d.metadata), extra: extraOf(d, TOOL_CALL_FIELDS),
    })
  }
}

export class TurnRecord {
  agentId: string | null; auditEventIds: string[]; endedAt: string | null; error: string | null
  extra: Record<string, unknown>; metadata: Record<string, unknown>; prompt: string; responseContent: string | null
  startedAt: string; status: string; toolCalls: ToolCallRecord[]; turnId: string

  constructor(o: TurnRecordOptions) {
    this.turnId = o.turnId; this.agentId = o.agentId ?? null; this.prompt = o.prompt ?? ''
    this.responseContent = o.responseContent ?? null; this.toolCalls = (o.toolCalls ?? []).map(tc => new ToolCallRecord(tc))
    this.startedAt = o.startedAt ?? ''; this.endedAt = o.endedAt ?? null; this.status = o.status ?? 'success'
    this.error = o.error ?? null; this.auditEventIds = [...(o.auditEventIds ?? [])]
    this.metadata = { ...o.metadata }; this.extra = { ...o.extra }
  }
  toRecord(): SessionRecordData {
    return {
      ...this.extra, turn_id: this.turnId, agent_id: this.agentId, prompt: this.prompt,
      response_content: this.responseContent, tool_calls: this.toolCalls.map(tc => tc.toRecord()),
      started_at: this.startedAt, ended_at: this.endedAt, status: this.status, error: this.error,
      audit_event_ids: [...this.auditEventIds], metadata: { ...this.metadata },
    }
  }
  toJSON(): SessionRecordData { return this.toRecord() }
  static fromRecord(value: unknown): TurnRecord {
    const d = reqRecord(value, 'turn')
    const agentId = optNullStr(d.agent_id), prompt = optStr(d.prompt), responseContent = optNullStr(d.response_content)
    const startedAt = optStr(d.started_at), endedAt = optNullStr(d.ended_at), status = optStr(d.status), error = optNullStr(d.error)
    return new TurnRecord({
      turnId: reqStr(d.turn_id, 'turn.turn_id'), ...(agentId === undefined ? {} : { agentId }),
      ...(prompt === undefined ? {} : { prompt }), ...(responseContent === undefined ? {} : { responseContent }),
      toolCalls: arrVal(d.tool_calls).map(ToolCallRecord.fromRecord),
      ...(startedAt === undefined ? {} : { startedAt }), ...(endedAt === undefined ? {} : { endedAt }),
      ...(status === undefined ? {} : { status }), ...(error === undefined ? {} : { error }),
      auditEventIds: arrVal(d.audit_event_ids).filter((x): x is string => typeof x === 'string'),
      metadata: recVal(d.metadata), extra: extraOf(d, TURN_FIELDS),
    })
  }
}

export class AgentTransitionRecord {
  extra: Record<string, unknown>; fromAgent: string | null; reason: string | null; timestamp: string; toAgent: string; turnId: string

  constructor(o: AgentTransitionRecordOptions) {
    this.fromAgent = o.fromAgent ?? null; this.toAgent = o.toAgent; this.reason = o.reason ?? null
    this.turnId = o.turnId ?? ''; this.timestamp = o.timestamp ?? ''; this.extra = { ...o.extra }
  }
  toRecord(): SessionRecordData {
    return { ...this.extra, from_agent: this.fromAgent, to_agent: this.toAgent, reason: this.reason, turn_id: this.turnId, timestamp: this.timestamp }
  }
  toJSON(): SessionRecordData { return this.toRecord() }
  static fromRecord(value: unknown): AgentTransitionRecord {
    const d = reqRecord(value, 'agent_transition')
    const fromAgent = optNullStr(d.from_agent), reason = optNullStr(d.reason), turnId = optStr(d.turn_id), timestamp = optStr(d.timestamp)
    return new AgentTransitionRecord({
      toAgent: reqStr(d.to_agent, 'agent_transition.to_agent'), ...(fromAgent === undefined ? {} : { fromAgent }),
      ...(reason === undefined ? {} : { reason }), ...(turnId === undefined ? {} : { turnId }),
      ...(timestamp === undefined ? {} : { timestamp }), extra: extraOf(d, AGENT_TRANSITION_FIELDS),
    })
  }
}

export class SessionRecord {
  agentId: string | null; agentTransitions: AgentTransitionRecord[]; createdAt: string; extra: Record<string, unknown>
  metadata: Record<string, unknown>; parentSessionId: string | null; schemaVersion: number; sessionId: string
  turns: TurnRecord[]; updatedAt: string; workspaceId: string | null

  constructor(o: SessionRecordOptions) {
    this.sessionId = o.sessionId; this.workspaceId = o.workspaceId ?? null; this.createdAt = o.createdAt ?? ''
    this.updatedAt = o.updatedAt ?? ''; this.agentId = o.agentId ?? null
    this.turns = (o.turns ?? []).map(t => new TurnRecord(t))
    this.agentTransitions = (o.agentTransitions ?? []).map(tr => new AgentTransitionRecord(tr))
    this.metadata = { ...o.metadata }; this.parentSessionId = o.parentSessionId ?? null
    this.schemaVersion = normVersion(o.schemaVersion); this.extra = { ...o.extra }
  }
  toRecord(): SessionRecordData {
    return {
      ...this.extra, schema_version: this.schemaVersion, session_id: this.sessionId, workspace_id: this.workspaceId,
      created_at: this.createdAt, updated_at: this.updatedAt, agent_id: this.agentId,
      turns: this.turns.map(t => t.toRecord()), agent_transitions: this.agentTransitions.map(tr => tr.toRecord()),
      metadata: { ...this.metadata }, parent_session_id: this.parentSessionId,
    }
  }
  toJSON(): SessionRecordData { return this.toRecord() }
  static fromRecord(value: unknown): SessionRecord {
    const d = reqRecord(value, 'session')
    const workspaceId = optNullStr(d.workspace_id), createdAt = optStr(d.created_at), updatedAt = optStr(d.updated_at)
    const agentId = optNullStr(d.agent_id), parentSessionId = optNullStr(d.parent_session_id)
    return new SessionRecord({
      sessionId: reqStr(d.session_id, 'session.session_id'), ...(workspaceId === undefined ? {} : { workspaceId }),
      ...(createdAt === undefined ? {} : { createdAt }), ...(updatedAt === undefined ? {} : { updatedAt }),
      ...(agentId === undefined ? {} : { agentId }),
      turns: arrVal(d.turns).map(TurnRecord.fromRecord),
      agentTransitions: arrVal(d.agent_transitions).map(AgentTransitionRecord.fromRecord),
      metadata: recVal(d.metadata), ...(parentSessionId === undefined ? {} : { parentSessionId }),
      schemaVersion: normVersion(typeof d.schema_version === 'number' && Number.isFinite(d.schema_version) ? d.schema_version : undefined),
      extra: extraOf(d, SESSION_FIELDS),
    })
  }
}

export const cloneSessionRecord = (session: SessionRecord): SessionRecord => SessionRecord.fromRecord(deepCopyValue(session.toRecord()))

const TOOL_CALL_FIELDS = new Set(['call_id', 'tool_name', 'arguments', 'result', 'status', 'error', 'duration_ms', 'sandbox_context', 'metadata'])
const TURN_FIELDS = new Set(['turn_id', 'agent_id', 'prompt', 'response_content', 'tool_calls', 'started_at', 'ended_at', 'status', 'error', 'audit_event_ids', 'metadata'])
const AGENT_TRANSITION_FIELDS = new Set(['from_agent', 'to_agent', 'reason', 'turn_id', 'timestamp'])
const SESSION_FIELDS = new Set(['schema_version', 'session_id', 'workspace_id', 'created_at', 'updated_at', 'agent_id', 'turns', 'agent_transitions', 'metadata', 'parent_session_id'])

function deepCopyValue(v: unknown): unknown {
  if (Array.isArray(v)) return v.map(deepCopyValue)
  if (typeof v === 'object' && v !== null) {
    const proto = Object.getPrototypeOf(v)
    if (proto === Object.prototype || proto === null) {
      const out: SessionRecordData = {}
      for (const [k, val] of Object.entries(v)) out[k] = deepCopyValue(val)
      return out
    }
  }
  return v
}

const isRecord = (v: unknown): v is SessionRecordData => typeof v === 'object' && v !== null && !Array.isArray(v)
const arrVal = (v: unknown): unknown[] => Array.isArray(v) ? v : []
const recVal = (v: unknown): Record<string, unknown> => isRecord(v) ? { ...v } : {}
const optStr = (v: unknown): string | undefined => typeof v === 'string' ? v : undefined
const optNullStr = (v: unknown): string | null | undefined => v === null ? null : typeof v === 'string' ? v : undefined
const optNullNum = (v: unknown): number | null | undefined => v === null ? null : (typeof v === 'number' && Number.isFinite(v) ? v : undefined)
const normVersion = (v: number | undefined): number => v !== undefined && Number.isInteger(v) && v >= 1 ? v : CURRENT_SESSION_SCHEMA_VERSION
const extraOf = (d: SessionRecordData, fields: ReadonlySet<string>): Record<string, unknown> => Object.fromEntries(Object.entries(d).filter(([k]) => !fields.has(k)))
const reqRecord = (v: unknown, field: string): SessionRecordData => { if (!isRecord(v)) throw new ValidationError(field, 'must be an object', v); return v }
const reqStr = (v: unknown, field: string): string => { if (typeof v !== 'string' || !v) throw new ValidationError(field, 'must be a non-empty string', v); return v }
