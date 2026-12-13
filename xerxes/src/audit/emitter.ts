// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { InMemoryCollector, isClosableCollector, isDrainableCollector, type AuditCollector } from './collector.js'
import { redactPayload, redactString } from '../security/redact.js'
import {
  AgentSwitchEvent, type AuditEvent, type AuditEventOptions, ErrorEvent, HookMutationEvent, SandboxDecisionEvent,
  SkillAuthoredEvent, SkillFeedbackEvent, SkillUsedEvent, ToolCallAttemptEvent, ToolCallCompleteEvent,
  ToolCallFailureEvent, ToolLoopBlockEvent, ToolLoopWarningEvent, ToolPolicyDecisionEvent, TurnEndEvent, TurnStartEvent,
} from './events.js'

export interface AuditContext { readonly agentId?: string; readonly sessionId?: string; readonly turnId?: string }
export interface LoopWarningHookPayload extends AuditContext { readonly count: number; readonly pattern: string; readonly severity: string; readonly toolName: string }
export interface AuditHookRunner { hasHooks(hookPoint: string): boolean; run(hookPoint: string, payload: LoopWarningHookPayload): unknown }
export interface AuditEmitterOptions { readonly collector?: AuditCollector; readonly hookRunner?: AuditHookRunner; readonly sessionId?: string }

export interface TurnStartAuditInput extends AuditContext { readonly prompt?: unknown }
export interface TurnEndAuditInput extends AuditContext { readonly content?: unknown; readonly functionCallsCount?: number }
export interface ToolCallAttemptAuditInput extends AuditContext { readonly args?: unknown; readonly toolName: string }
export interface ToolCallCompleteAuditInput extends AuditContext { readonly durationMs?: number; readonly result?: unknown; readonly status?: string; readonly toolName: string }
export interface ToolCallFailureAuditInput extends AuditContext { readonly errorMessage?: string; readonly errorType?: string; readonly toolName: string }
export interface ToolPolicyDecisionAuditInput extends AuditContext { readonly action?: string; readonly source?: string; readonly toolName: string }
export interface ToolLoopWarningAuditInput extends AuditContext { readonly count?: number; readonly pattern?: string; readonly severity?: string; readonly toolName: string }
export interface ToolLoopBlockAuditInput extends AuditContext { readonly count?: number; readonly pattern?: string; readonly toolName: string }
export interface SandboxDecisionAuditInput extends AuditContext { readonly backendType?: string; readonly context?: string; readonly reason?: string; readonly toolName: string }
export interface HookMutationAuditInput extends AuditContext { readonly hookName: string; readonly mutatedField?: string; readonly toolName?: string }
export interface ErrorAuditInput extends AuditContext { readonly context?: string; readonly errorMessage?: string; readonly errorType?: string }
export interface SkillUsedAuditInput extends AuditContext { readonly durationMs?: number; readonly outcome?: string; readonly skillName: string; readonly triggeredAutomatically?: boolean; readonly version?: string }
export interface SkillAuthoredAuditInput extends AuditContext { readonly confirmedByUser?: boolean; readonly skillName: string; readonly sourcePath?: string; readonly toolCount?: number; readonly uniqueTools?: readonly string[]; readonly version?: string }
export interface SkillFeedbackAuditInput extends AuditContext { readonly rating?: string; readonly reason?: string; readonly skillName: string; readonly source?: string }
export interface AgentSwitchAuditInput extends AuditContext { readonly fromAgent: string; readonly reason?: string; readonly toAgent: string }

export class AuditEmitter {
  readonly collector: AuditCollector
  readonly hookRunner: AuditHookRunner | undefined
  sessionId: string | undefined

  constructor(options: AuditEmitterOptions = {}) {
    this.collector = options.collector ?? new InMemoryCollector()
    this.hookRunner = options.hookRunner
    this.sessionId = options.sessionId
  }

  emit(event: AuditEvent): void {
    if (this.sessionId !== undefined) event.sessionId = this.sessionId
    this.collector.emit(event)
  }

  emitTurnStart(i: TurnStartAuditInput = {}): string {
    const turnId = i.turnId ?? generateTurnId()
    this.emit(new TurnStartEvent({ ...ctx(i), turnId, promptPreview: preview(i.prompt) }))
    return turnId
  }

  emitTurnEnd(i: TurnEndAuditInput = {}): void {
    this.emit(new TurnEndEvent({ ...ctx(i), contentPreview: preview(i.content), functionCallsCount: i.functionCallsCount ?? 0 }))
  }

  emitToolCallAttempt(i: ToolCallAttemptAuditInput): void {
    this.emit(new ToolCallAttemptEvent({ ...ctx(i), toolName: i.toolName, argumentsPreview: preview(i.args) }))
  }

  emitToolCallComplete(i: ToolCallCompleteAuditInput): void {
    this.emit(new ToolCallCompleteEvent({ ...ctx(i), toolName: i.toolName, status: i.status ?? 'success', durationMs: i.durationMs ?? 0, resultPreview: preview(i.result) }))
  }

  emitToolCallFailure(i: ToolCallFailureAuditInput): void {
    this.emit(new ToolCallFailureEvent({ ...ctx(i), toolName: i.toolName, errorType: i.errorType ?? '', errorMessage: sanitize(i.errorMessage) }))
  }

  emitToolPolicyDecision(i: ToolPolicyDecisionAuditInput): void {
    this.emit(new ToolPolicyDecisionEvent({ ...ctx(i), toolName: i.toolName, action: i.action ?? '', policySource: i.source ?? '' }))
  }

  emitToolLoopWarning(i: ToolLoopWarningAuditInput): void {
    this.emit(new ToolLoopWarningEvent({ ...ctx(i), toolName: i.toolName, pattern: i.pattern ?? '', severityLevel: i.severity ?? 'warning', callCount: i.count ?? 0 }))
  }

  emitToolLoopBlock(i: ToolLoopBlockAuditInput): void {
    this.emit(new ToolLoopBlockEvent({ ...ctx(i), toolName: i.toolName, pattern: i.pattern ?? '', callCount: i.count ?? 0 }))
  }

  emitSandboxDecision(i: SandboxDecisionAuditInput): void {
    this.emit(new SandboxDecisionEvent({ ...ctx(i), toolName: i.toolName, context: i.context ?? '', reason: i.reason ?? '', backendType: i.backendType ?? '' }))
  }

  emitHookMutation(i: HookMutationAuditInput): void {
    this.emit(new HookMutationEvent({ ...ctx(i), hookName: i.hookName, toolName: i.toolName ?? '', mutatedField: i.mutatedField ?? '' }))
  }

  emitError(i: ErrorAuditInput = {}): void {
    this.emit(new ErrorEvent({ ...ctx(i), errorType: i.errorType ?? '', errorMessage: sanitize(i.errorMessage), errorContext: sanitize(i.context) }))
  }

  emitSkillUsed(i: SkillUsedAuditInput): void {
    this.emit(new SkillUsedEvent({ ...ctx(i), skillName: i.skillName, version: i.version ?? '', outcome: i.outcome ?? 'unknown', durationMs: i.durationMs ?? 0, triggeredAutomatically: i.triggeredAutomatically ?? true }))
  }

  emitSkillAuthored(i: SkillAuthoredAuditInput): void {
    this.emit(new SkillAuthoredEvent({ ...ctx(i), skillName: i.skillName, version: i.version ?? '', sourcePath: i.sourcePath ?? '', toolCount: i.toolCount ?? 0, uniqueTools: i.uniqueTools ?? [], confirmedByUser: i.confirmedByUser ?? false }))
  }

  emitSkillFeedback(i: SkillFeedbackAuditInput): void {
    this.emit(new SkillFeedbackEvent({ ...ctx(i), skillName: i.skillName, rating: i.rating ?? 'neutral', reason: i.reason ?? '', source: i.source ?? 'user' }))
  }

  emitAgentSwitch(i: AgentSwitchAuditInput): void {
    this.emit(new AgentSwitchEvent({ ...ctx(i), fromAgent: i.fromAgent, toAgent: i.toAgent, reason: i.reason ?? '' }))
  }

  emitLoopWarning(i: ToolLoopWarningAuditInput): void {
    if (!this.hookRunner?.hasHooks('on_loop_warning')) { this.emitToolLoopWarning(i); return }
    const sessionId = i.sessionId ?? this.sessionId
    this.hookRunner.run('on_loop_warning', {
      toolName: i.toolName, pattern: i.pattern ?? '', severity: i.severity ?? 'warning', count: i.count ?? 0,
      ...(i.agentId === undefined ? {} : { agentId: i.agentId }),
      ...(sessionId === undefined ? {} : { sessionId }),
      ...(i.turnId === undefined ? {} : { turnId: i.turnId }),
    })
  }

  async flush(): Promise<void> {
    if (isDrainableCollector(this.collector)) await this.collector.drain()
    else this.collector.flush()
  }

  async close(): Promise<void> {
    await this.flush()
    if (isClosableCollector(this.collector)) await this.collector.close()
  }
}

export const generateTurnId = (): string => crypto.randomUUID().replaceAll('-', '').slice(0, 12)

const ctx = (i: AuditContext): AuditEventOptions => ({
  ...(i.agentId === undefined ? {} : { agentId: i.agentId }),
  ...(i.sessionId === undefined ? {} : { sessionId: i.sessionId }),
  ...(i.turnId === undefined ? {} : { turnId: i.turnId }),
})

function preview(value: unknown): string {
  if (value === undefined || value === null) return ''
  if (typeof value === 'string') return redactString(value).slice(0, 200)
  try { return JSON.stringify(redactPayload(value)).slice(0, 200) }
  catch { return redactString(String(value)).slice(0, 200) }
}

const sanitize = (value: string | undefined): string => (value ? redactString(value).slice(0, 1_000) : '')
