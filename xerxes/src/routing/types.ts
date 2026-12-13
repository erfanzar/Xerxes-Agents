// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { DataBoundaryMode, DataTrust } from '../security/boundaryTypes.js'

export type { DataBoundaryMode, DataTrust }
export type RoutingMode = 'off' | 'rules'
export type StepKind = 'plan' | 'tool_use' | 'analysis' | 'reasoning' | 'review' | 'summarize' | 'research'
export type Placement = 'local' | 'cloud' | 'either'
export type Sensitivity = 'private' | 'shareable'

export interface RouteCandidate {
  readonly id: string; readonly profile: string; readonly model: string; readonly trust: DataTrust
  readonly inputUsdPerMTok?: number; readonly outputUsdPerMTok?: number; readonly contextLimit?: number; readonly tier?: 1 | 2 | 3
}

export interface TaskRequirements {
  readonly kind: StepKind; readonly touchesPrivate: boolean; readonly estimatedInputTokens: number
  readonly estimatedOutputTokens?: number; readonly needsTools: boolean; readonly minTier?: 1 | 2 | 3; readonly placement?: Placement
}

export interface BudgetState { readonly remainingUsd?: number; readonly remainingCalls?: number }
export interface RouteExclusion { readonly id: string; readonly reason: string }

export type RouteDecision =
  | { readonly ok: true; readonly route: RouteCandidate; readonly source: 'fixed' | 'rules'; readonly reason: string; readonly excluded: readonly RouteExclusion[]; readonly decisionMs: number; readonly estimatedCostUsd?: number }
  | { readonly ok: false; readonly code: 'no_allowed_route'; readonly reason: string; readonly excluded: readonly RouteExclusion[]; readonly decisionMs: number }

export interface StrategyStats { readonly strategy: string; readonly runs: number; readonly accepted: number; readonly acceptRate: number; readonly medianWallMs: number; readonly meanCostUsd?: number }
export interface CalibrationRecord { readonly at: string; readonly workload: string; readonly hardwareKey: string; readonly strategy: string; readonly accepted: boolean; readonly wallMs: number; readonly costUsd?: number; readonly retries?: number }
export interface CalibrationLookup { stats(workload: string, hardwareKey: string): readonly StrategyStats[] }
