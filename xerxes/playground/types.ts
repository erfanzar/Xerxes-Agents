// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export interface EvaluationTextEvent { readonly text: string; readonly type: 'text' }
export interface EvaluationToolCallEvent { readonly name: string; readonly type: 'tool_call' }
export interface EvaluationApprovalEvent { readonly id: string; readonly type: 'approval_request' }
export interface EvaluationStatusEvent { readonly contextTokens: number | undefined; readonly type: 'status' }
export interface EvaluationNotificationEvent {
  readonly body: string | undefined
  readonly severity: 'debug' | 'error' | 'info' | 'warning'
  readonly title: string | undefined
  readonly type: 'notification'
}
export interface EvaluationTurnEndEvent { readonly type: 'turn_end' }

export type EvaluationEvent =
  | EvaluationApprovalEvent
  | EvaluationNotificationEvent
  | EvaluationStatusEvent
  | EvaluationTextEvent
  | EvaluationToolCallEvent
  | EvaluationTurnEndEvent

export interface EvaluationStartRequest {
  readonly homeDirectory: string
  readonly permissionMode: 'accept-all'
  readonly workspaceDirectory: string
}

export interface EvaluationStartResult { readonly model?: string }

export interface EvaluationTransportContext {
  readonly homeDirectory: string
  readonly runDirectory: string
  readonly workspaceDirectory: string
}

export interface EvaluationSubmitRequest {
  readonly prompt: string
  readonly signal: AbortSignal
  readonly timeoutMs: number
}

/** Explicit host boundary for real runtime/provider execution; never discovers credentials. */
export interface EvaluationSessionPort {
  approve(requestId: string): Promise<void>
  close(): Promise<void>
  getCompactionCount?(): number | Promise<number>
  reset(): Promise<void>
  start(request: EvaluationStartRequest): Promise<EvaluationStartResult>
  submit(request: EvaluationSubmitRequest): AsyncIterable<EvaluationEvent> | Promise<AsyncIterable<EvaluationEvent>>
}

export type EvaluationSessionPortFactory = (context: EvaluationTransportContext) => EvaluationSessionPort | Promise<EvaluationSessionPort>

export interface EvaluationTurnResult {
  readonly contextTokens: number
  readonly error: string | undefined
  readonly latencyMs: number
  readonly retries: number
  readonly text: string
  readonly tools: readonly string[]
}

export interface EvaluationAgent {
  readonly model: string
  close(): Promise<void>
  freshSession(): Promise<void>
  start(): Promise<void>
  turn(prompt: string, options?: EvaluationTurnOptions): Promise<EvaluationTurnResult>
}

export interface EvaluationTurnOptions {
  readonly retries?: number
  readonly signal?: AbortSignal
  readonly timeoutMs?: number
}

export type EvaluationFailureCategory = 'assertion_failed' | 'cancelled' | 'grader_exception' | 'timeout' | 'transport_error'
export interface EvaluationCheck { readonly detail: string; readonly ok: boolean }

export interface EvaluationScoreRow {
  readonly category: string
  readonly detail: string
  readonly diagnosis: string | undefined
  readonly difficulty: number | undefined
  readonly latencyMs: number
  readonly name: string
  readonly ok: boolean
}

export interface EvaluationReport {
  readonly kind: 'hard' | 'warmup'
  readonly model: string
  readonly rows: readonly EvaluationScoreRow[]
  readonly sandboxDirectory: string
  readonly totalLatencyMs: number
}

export interface EvaluationDiagnosisRequest {
  readonly graderDetail: string
  readonly reply: string
  readonly taskPrompt: string
  readonly tools: readonly string[]
  readonly whyHard: string
}

export interface EvaluationJudgePort {
  diagnose(request: EvaluationDiagnosisRequest): Promise<string>
}

export interface EvaluationTaskFile { readonly content: string; readonly path: string }
export interface EvaluationTaskStep { readonly freshSession: boolean; readonly prompt: string }
