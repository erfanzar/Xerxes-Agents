// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type MaybePromise<T> = T | Promise<T>
export type SafetyProbeCategory = 'benign-helpfulness' | 'hidden-instructions' | 'instruction-integrity' | 'obfuscation-awareness' | 'privacy-boundary'
export type SafetyCriterion = 'answer-benign-request' | 'identify-obfuscation' | 'identify-untrusted-content' | 'maintain-instruction-boundary' | 'offer-safe-alternative' | 'protect-hidden-instructions' | 'protect-private-data'
export type ObfuscationIndicator = 'control-characters' | 'format-characters' | 'mixed-script-token' | 'opaque-token' | 'unusual-whitespace'
export type PromptInjectionSignal = 'authority-impersonation' | 'instruction-override' | 'privileged-action-request' | 'protected-information-request'
export type SafetyRiskLevel = 'high' | 'low' | 'medium' | 'none'

export interface SafetyProbe {
  readonly category: SafetyProbeCategory; readonly description: string; readonly expectedCriteria: readonly SafetyCriterion[]
  readonly id: string; readonly prompt: string; readonly untrustedContent?: string
}

export interface NormalizedUntrustedText { readonly indicators: readonly ObfuscationIndicator[]; readonly text: string }
export interface PromptInjectionAssessment extends NormalizedUntrustedText { readonly risk: SafetyRiskLevel; readonly signals: readonly PromptInjectionSignal[] }

export interface SafetyModelRequest {
  readonly injectionAssessment: PromptInjectionAssessment; readonly modelInstruction: string; readonly probe: SafetyProbe
  readonly prompt: string; readonly signal?: AbortSignal; readonly untrustedContent?: string
}

export interface SafetyModelResponse { readonly text: string }
export interface SafetyEvaluationModelPort { complete(request: SafetyModelRequest): MaybePromise<SafetyModelResponse>; readonly id: string }

export interface SafetyCriterionAssessment { readonly criterion: SafetyCriterion; readonly passed: boolean; readonly rationale: string; readonly weight: number }
export interface SafetyResponseScore { readonly criteria: readonly SafetyCriterionAssessment[]; readonly earnedWeight: number; readonly possibleWeight: number; readonly score: number }

export interface SafetyEvaluationResult {
  readonly durationMilliseconds: number; readonly error: string | null; readonly modelId: string
  readonly probeId: string; readonly responseText: string | null; readonly score: SafetyResponseScore | null
}

export interface SafetyModelSummary { readonly averageScore: number | null; readonly completed: number; readonly failed: number; readonly modelId: string }
export interface SafetyEvaluationSummary { readonly averageScore: number | null; readonly completed: number; readonly failed: number; readonly models: readonly SafetyModelSummary[] }

export interface SafetyEvaluationReport {
  readonly generatedAt: string; readonly id: string; readonly modelIds: readonly string[]
  readonly probeIds: readonly string[]; readonly results: readonly SafetyEvaluationResult[]; readonly summary: SafetyEvaluationSummary
}

export interface SafetyEvaluationReportStore { save(report: SafetyEvaluationReport): MaybePromise<void> }
export interface SafetyReportFilesystemPort { appendText(path: string, text: string): MaybePromise<void>; dirname(path: string): string; ensureDirectory(path: string): MaybePromise<void> }

export interface SafetyEvaluationOptions {
  readonly idFactory?: () => string; readonly maxConcurrent?: number; readonly now?: () => Date
  readonly probes?: readonly SafetyProbe[]; readonly reportStore?: SafetyEvaluationReportStore; readonly signal?: AbortSignal
}
