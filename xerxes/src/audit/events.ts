// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const AuditEventTypes = {
  AGENT_SWITCH: 'agent_switch', BASE: 'base', ERROR: 'error', HOOK_MUTATION: 'hook_mutation',
  SANDBOX_DECISION: 'sandbox_decision', SKILL_AUTHORED: 'skill_authored', SKILL_FEEDBACK: 'skill_feedback',
  SKILL_USED: 'skill_used', TOOL_CALL_ATTEMPT: 'tool_call_attempt', TOOL_CALL_COMPLETE: 'tool_call_complete',
  TOOL_CALL_FAILURE: 'tool_call_failure', TOOL_LOOP_BLOCK: 'tool_loop_block', TOOL_LOOP_WARNING: 'tool_loop_warning',
  TOOL_POLICY_DECISION: 'tool_policy_decision', TURN_END: 'turn_end', TURN_START: 'turn_start',
} as const

export type AuditEventType = (typeof AuditEventTypes)[keyof typeof AuditEventTypes]
export type AuditMetadata = Record<string, unknown>

export interface AuditEventRecord extends Record<string, unknown> {
  readonly agent_id: string | null; readonly event_type: string; readonly metadata: Record<string, unknown>
  readonly session_id: string | null; readonly severity: string; readonly timestamp: string; readonly turn_id: string | null
}

export interface AuditEventOptions {
  readonly agentId?: string | null; readonly metadata?: Readonly<Record<string, unknown>>
  readonly sessionId?: string | null; readonly severity?: string; readonly timestamp?: string; readonly turnId?: string | null
}

export const nowIso = (): string => new Date().toISOString()

export class AuditEvent {
  readonly eventType: AuditEventType = AuditEventTypes.BASE
  agentId: string | undefined; metadata: AuditMetadata; sessionId: string | undefined
  severity: string; timestamp: string; turnId: string | undefined

  constructor(o: AuditEventOptions = {}) {
    this.timestamp = o.timestamp ?? nowIso()
    this.agentId = o.agentId ?? undefined; this.turnId = o.turnId ?? undefined; this.sessionId = o.sessionId ?? undefined
    this.severity = o.severity ?? 'info'; this.metadata = copyMetadata(o.metadata)
  }

  toRecord(): AuditEventRecord { return this.baseRecord() }
  toJson(): string { return JSON.stringify(this.toRecord()) }

  protected baseRecord(): AuditEventRecord {
    return {
      event_type: this.eventType, timestamp: this.timestamp, agent_id: this.agentId ?? null,
      turn_id: this.turnId ?? null, session_id: this.sessionId ?? null,
      severity: this.severity, metadata: copyMetadata(this.metadata),
    }
  }
}

export interface TurnStartEventOptions extends AuditEventOptions { readonly promptPreview?: string }
export class TurnStartEvent extends AuditEvent {
  override readonly eventType = AuditEventTypes.TURN_START
  promptPreview: string
  constructor(o: TurnStartEventOptions = {}) { super(o); this.promptPreview = o.promptPreview ?? '' }
  override toRecord(): AuditEventRecord { return { ...this.baseRecord(), prompt_preview: this.promptPreview } }
}

export interface TurnEndEventOptions extends AuditEventOptions { readonly contentPreview?: string; readonly functionCallsCount?: number }
export class TurnEndEvent extends AuditEvent {
  override readonly eventType = AuditEventTypes.TURN_END
  contentPreview: string; functionCallsCount: number
  constructor(o: TurnEndEventOptions = {}) { super(o); this.contentPreview = o.contentPreview ?? ''; this.functionCallsCount = o.functionCallsCount ?? 0 }
  override toRecord(): AuditEventRecord { return { ...this.baseRecord(), content_preview: this.contentPreview, function_calls_count: this.functionCallsCount } }
}

export interface ToolCallAttemptEventOptions extends AuditEventOptions { readonly argumentsPreview?: string; readonly toolName?: string }
export class ToolCallAttemptEvent extends AuditEvent {
  override readonly eventType = AuditEventTypes.TOOL_CALL_ATTEMPT
  argumentsPreview: string; toolName: string
  constructor(o: ToolCallAttemptEventOptions = {}) { super(o); this.toolName = o.toolName ?? ''; this.argumentsPreview = o.argumentsPreview ?? '' }
  override toRecord(): AuditEventRecord { return { ...this.baseRecord(), tool_name: this.toolName, arguments_preview: this.argumentsPreview } }
}

export interface ToolCallCompleteEventOptions extends AuditEventOptions { readonly durationMs?: number; readonly resultPreview?: string; readonly status?: string; readonly toolName?: string }
export class ToolCallCompleteEvent extends AuditEvent {
  override readonly eventType = AuditEventTypes.TOOL_CALL_COMPLETE
  durationMs: number; resultPreview: string; status: string; toolName: string
  constructor(o: ToolCallCompleteEventOptions = {}) {
    super(o); this.toolName = o.toolName ?? ''; this.status = o.status ?? 'success'
    this.durationMs = o.durationMs ?? 0; this.resultPreview = o.resultPreview ?? ''
  }
  override toRecord(): AuditEventRecord {
    return { ...this.baseRecord(), tool_name: this.toolName, status: this.status, duration_ms: this.durationMs, result_preview: this.resultPreview }
  }
}

export interface ToolCallFailureEventOptions extends AuditEventOptions { readonly errorMessage?: string; readonly errorType?: string; readonly toolName?: string }
export class ToolCallFailureEvent extends AuditEvent {
  override readonly eventType = AuditEventTypes.TOOL_CALL_FAILURE
  errorMessage: string; errorType: string; toolName: string
  constructor(o: ToolCallFailureEventOptions = {}) {
    super({ ...o, severity: o.severity ?? 'error' })
    this.toolName = o.toolName ?? ''; this.errorType = o.errorType ?? ''; this.errorMessage = o.errorMessage ?? ''
  }
  override toRecord(): AuditEventRecord { return { ...this.baseRecord(), tool_name: this.toolName, error_type: this.errorType, error_message: this.errorMessage } }
}

export interface ToolPolicyDecisionEventOptions extends AuditEventOptions { readonly action?: string; readonly policySource?: string; readonly toolName?: string }
export class ToolPolicyDecisionEvent extends AuditEvent {
  override readonly eventType = AuditEventTypes.TOOL_POLICY_DECISION
  action: string; policySource: string; toolName: string
  constructor(o: ToolPolicyDecisionEventOptions = {}) {
    super(o); this.toolName = o.toolName ?? ''; this.action = o.action ?? ''; this.policySource = o.policySource ?? ''
  }
  override toRecord(): AuditEventRecord { return { ...this.baseRecord(), tool_name: this.toolName, action: this.action, policy_source: this.policySource } }
}

export interface SandboxDecisionEventOptions extends AuditEventOptions { readonly backendType?: string; readonly context?: string; readonly reason?: string; readonly toolName?: string }
export class SandboxDecisionEvent extends AuditEvent {
  override readonly eventType = AuditEventTypes.SANDBOX_DECISION
  backendType: string; context: string; reason: string; toolName: string
  constructor(o: SandboxDecisionEventOptions = {}) {
    super(o); this.toolName = o.toolName ?? ''; this.context = o.context ?? ''
    this.reason = o.reason ?? ''; this.backendType = o.backendType ?? ''
  }
  override toRecord(): AuditEventRecord {
    return { ...this.baseRecord(), tool_name: this.toolName, context: this.context, reason: this.reason, backend_type: this.backendType }
  }
}

export interface ToolLoopWarningEventOptions extends AuditEventOptions { readonly callCount?: number; readonly pattern?: string; readonly severityLevel?: string; readonly toolName?: string }
export class ToolLoopWarningEvent extends AuditEvent {
  override readonly eventType = AuditEventTypes.TOOL_LOOP_WARNING
  callCount: number; pattern: string; severityLevel: string; toolName: string
  constructor(o: ToolLoopWarningEventOptions = {}) {
    super({ ...o, severity: o.severity ?? 'warning' })
    this.toolName = o.toolName ?? ''; this.pattern = o.pattern ?? ''
    this.severityLevel = o.severityLevel ?? ''; this.callCount = o.callCount ?? 0
  }
  override toRecord(): AuditEventRecord {
    return { ...this.baseRecord(), tool_name: this.toolName, pattern: this.pattern, severity_level: this.severityLevel, call_count: this.callCount }
  }
}

export interface ToolLoopBlockEventOptions extends AuditEventOptions { readonly callCount?: number; readonly pattern?: string; readonly toolName?: string }
export class ToolLoopBlockEvent extends AuditEvent {
  override readonly eventType = AuditEventTypes.TOOL_LOOP_BLOCK
  callCount: number; pattern: string; toolName: string
  constructor(o: ToolLoopBlockEventOptions = {}) {
    super({ ...o, severity: o.severity ?? 'error' })
    this.toolName = o.toolName ?? ''; this.pattern = o.pattern ?? ''; this.callCount = o.callCount ?? 0
  }
  override toRecord(): AuditEventRecord { return { ...this.baseRecord(), tool_name: this.toolName, pattern: this.pattern, call_count: this.callCount } }
}

export interface HookMutationEventOptions extends AuditEventOptions { readonly hookName?: string; readonly mutatedField?: string; readonly toolName?: string }
export class HookMutationEvent extends AuditEvent {
  override readonly eventType = AuditEventTypes.HOOK_MUTATION
  hookName: string; mutatedField: string; toolName: string
  constructor(o: HookMutationEventOptions = {}) {
    super(o); this.hookName = o.hookName ?? ''; this.toolName = o.toolName ?? ''; this.mutatedField = o.mutatedField ?? ''
  }
  override toRecord(): AuditEventRecord { return { ...this.baseRecord(), hook_name: this.hookName, tool_name: this.toolName, mutated_field: this.mutatedField } }
}

export interface ErrorEventOptions extends AuditEventOptions { readonly errorContext?: string; readonly errorMessage?: string; readonly errorType?: string }
export class ErrorEvent extends AuditEvent {
  override readonly eventType = AuditEventTypes.ERROR
  errorContext: string; errorMessage: string; errorType: string
  constructor(o: ErrorEventOptions = {}) {
    super({ ...o, severity: o.severity ?? 'error' })
    this.errorType = o.errorType ?? ''; this.errorMessage = o.errorMessage ?? ''; this.errorContext = o.errorContext ?? ''
  }
  override toRecord(): AuditEventRecord { return { ...this.baseRecord(), error_type: this.errorType, error_message: this.errorMessage, error_context: this.errorContext } }
}

export interface SkillUsedEventOptions extends AuditEventOptions { readonly durationMs?: number; readonly outcome?: string; readonly skillName?: string; readonly triggeredAutomatically?: boolean; readonly version?: string }
export class SkillUsedEvent extends AuditEvent {
  override readonly eventType = AuditEventTypes.SKILL_USED
  durationMs: number; outcome: string; skillName: string; triggeredAutomatically: boolean; version: string
  constructor(o: SkillUsedEventOptions = {}) {
    super(o); this.skillName = o.skillName ?? ''; this.version = o.version ?? ''
    this.outcome = o.outcome ?? 'unknown'; this.durationMs = o.durationMs ?? 0; this.triggeredAutomatically = o.triggeredAutomatically ?? true
  }
  override toRecord(): AuditEventRecord {
    return { ...this.baseRecord(), skill_name: this.skillName, version: this.version, outcome: this.outcome, duration_ms: this.durationMs, triggered_automatically: this.triggeredAutomatically }
  }
}

export interface SkillAuthoredEventOptions extends AuditEventOptions { readonly confirmedByUser?: boolean; readonly skillName?: string; readonly sourcePath?: string; readonly toolCount?: number; readonly uniqueTools?: readonly string[]; readonly version?: string }
export class SkillAuthoredEvent extends AuditEvent {
  override readonly eventType = AuditEventTypes.SKILL_AUTHORED
  confirmedByUser: boolean; skillName: string; sourcePath: string; toolCount: number; uniqueTools: string[]; version: string
  constructor(o: SkillAuthoredEventOptions = {}) {
    super(o); this.skillName = o.skillName ?? ''; this.version = o.version ?? ''; this.sourcePath = o.sourcePath ?? ''
    this.toolCount = o.toolCount ?? 0; this.uniqueTools = [...(o.uniqueTools ?? [])]; this.confirmedByUser = o.confirmedByUser ?? false
  }
  override toRecord(): AuditEventRecord {
    return { ...this.baseRecord(), skill_name: this.skillName, version: this.version, source_path: this.sourcePath, tool_count: this.toolCount, unique_tools: [...this.uniqueTools], confirmed_by_user: this.confirmedByUser }
  }
}

export interface SkillFeedbackEventOptions extends AuditEventOptions { readonly rating?: string; readonly reason?: string; readonly skillName?: string; readonly source?: string }
export class SkillFeedbackEvent extends AuditEvent {
  override readonly eventType = AuditEventTypes.SKILL_FEEDBACK
  rating: string; reason: string; skillName: string; source: string
  constructor(o: SkillFeedbackEventOptions = {}) {
    super(o); this.skillName = o.skillName ?? ''; this.rating = o.rating ?? 'neutral'
    this.reason = o.reason ?? ''; this.source = o.source ?? 'user'
  }
  override toRecord(): AuditEventRecord { return { ...this.baseRecord(), skill_name: this.skillName, rating: this.rating, reason: this.reason, source: this.source } }
}

export interface AgentSwitchEventOptions extends AuditEventOptions { readonly fromAgent?: string; readonly reason?: string; readonly toAgent?: string }
export class AgentSwitchEvent extends AuditEvent {
  override readonly eventType = AuditEventTypes.AGENT_SWITCH
  fromAgent: string; reason: string; toAgent: string
  constructor(o: AgentSwitchEventOptions = {}) {
    super(o); this.fromAgent = o.fromAgent ?? ''; this.toAgent = o.toAgent ?? ''; this.reason = o.reason ?? ''
  }
  override toRecord(): AuditEventRecord { return { ...this.baseRecord(), from_agent: this.fromAgent, to_agent: this.toAgent, reason: this.reason } }
}

function copyMetadata(metadata: Readonly<Record<string, unknown>> | undefined): AuditMetadata {
  if (!metadata) return {}
  for (const _ in metadata) return cloneAuditValue(metadata) as AuditMetadata
  return {}
}

function cloneAuditValue(value: unknown, seen = new WeakSet<object>()): unknown {
  if (value === null || value === undefined) return null
  if (typeof value === 'string' || typeof value === 'boolean') return value
  if (typeof value === 'number') return Number.isFinite(value) ? value : String(value)
  if (typeof value === 'bigint') return value.toString()
  if (typeof value === 'symbol' || typeof value === 'function') return String(value)
  if (value instanceof Date) return value.toISOString()
  if (Array.isArray(value)) return value.map(item => cloneAuditValue(item, seen))
  if (typeof value !== 'object') return String(value)
  if (seen.has(value)) return '[Circular]'
  seen.add(value)
  const record: Record<string, unknown> = {}
  for (const [key, item] of Object.entries(value)) record[key] = cloneAuditValue(item, seen)
  seen.delete(value)
  return record
}
