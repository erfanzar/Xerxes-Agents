// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { SkillTelemetry, type SkillTelemetryEvent } from './lifecycle.js'

export { SkillTelemetry, SkillLifecycleManager, SkillVariant, SkillVariantPicker, feedbackScore, percentile, successRate } from './lifecycle.js'
export type {
  DeprecationAction, DeprecationDecision, SkillAuthoredEvent, SkillFeedbackEvent, SkillLifecycleManagerOptions,
  SkillRetirementPort, SkillStats, SkillTelemetryEvent, SkillUsageEvent, SkillVariantOptions,
} from './lifecycle.js'

export interface SkillTelemetrySubscription { unsubscribe(): void }
export interface SkillTelemetrySourcePort { subscribe(listener: (event: SkillTelemetryEvent) => void): (() => void) | SkillTelemetrySubscription }

export function attachSkillTelemetry(telemetry: SkillTelemetry, source: SkillTelemetrySourcePort): () => void {
  let active = true
  const sub = source.subscribe(event => { if (active) telemetry.record(event) })
  const unsubscribe = typeof sub === 'function' ? sub : () => sub.unsubscribe()
  return () => { if (!active) return; active = false; unsubscribe() }
}
