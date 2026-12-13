// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'

import { nonNegativeInteger } from '../../core/parse.js'

export interface SkillUsageEvent {
  readonly durationMs?: number; readonly failureReason?: string; readonly kind: 'used'; readonly outcome: string
  readonly skillName: string; readonly timestamp?: number; readonly version?: string
}
export interface SkillFeedbackEvent { readonly kind: 'feedback'; readonly rating: 'bad' | 'good'; readonly skillName: string }
export interface SkillAuthoredEvent { readonly kind: 'authored'; readonly skillName: string; readonly timestamp?: number; readonly version?: string }
export type SkillTelemetryEvent = SkillAuthoredEvent | SkillFeedbackEvent | SkillUsageEvent

export interface SkillStats {
  readonly authoredAt?: number; readonly durationsMs: readonly number[]; readonly failures: number
  readonly feedbackBad: number; readonly feedbackGood: number; readonly invocations: number
  readonly lastFailureReason: string; readonly lastInvoked?: number; readonly skillName: string
  readonly successes: number; readonly version: string
}

interface MutableSkillStats {
  authoredAt: number | undefined; durationsMs: number[]; failures: number; feedbackBad: number; feedbackGood: number
  invocations: number; lastFailureReason: string; lastInvoked: number | undefined; skillName: string; successes: number; version: string
}

const rate = (value: number, name: string): number => {
  if (!Number.isFinite(value) || value < 0 || value > 1) throw new RangeError(`${name} must be between 0 and 1`)
  return value
}

function insertSorted(values: number[], value: number): void {
  let low = 0, high = values.length
  while (low < high) { const mid = (low + high) >> 1; if ((values[mid] ?? value) < value) low = mid + 1; else high = mid }
  values.splice(low, 0, value)
}

const snapshot = (s: MutableSkillStats): SkillStats => ({
  skillName: s.skillName, version: s.version, invocations: s.invocations, successes: s.successes, failures: s.failures,
  durationsMs: Object.freeze([...s.durationsMs]), lastFailureReason: s.lastFailureReason, feedbackGood: s.feedbackGood, feedbackBad: s.feedbackBad,
  ...(s.lastInvoked === undefined ? {} : { lastInvoked: s.lastInvoked }),
  ...(s.authoredAt === undefined ? {} : { authoredAt: s.authoredAt }),
})

export class SkillTelemetry {
  private readonly entries = new Map<string, MutableSkillStats>()
  private readonly now: () => number
  constructor(options: { readonly now?: () => number } = {}) { this.now = options.now ?? Date.now }

  allStats(): Record<string, SkillStats> {
    const out: Record<string, SkillStats> = {}
    for (const [name, stats] of this.entries) out[name] = snapshot(stats)
    return out
  }

  candidatesForDeprecation(options: { readonly maxSuccessRate?: number; readonly minInvocations?: number } = {}): string[] {
    const min = nonNegativeInteger(options.minInvocations ?? 5, 'minInvocations')
    const max = rate(options.maxSuccessRate ?? 0.4, 'maxSuccessRate')
    return [...this.entries.values()]
      .filter(s => s.invocations >= min && successRate(s) <= max)
      .sort((a, b) => successRate(a) - successRate(b) || a.skillName.localeCompare(b.skillName))
      .map(s => s.skillName)
  }

  record(event: SkillTelemetryEvent): void {
    if (event.kind === 'used') this.recordUsage(event)
    else if (event.kind === 'feedback') this.recordFeedback(event)
    else this.recordAuthored(event)
  }

  recordAuthored(event: Omit<SkillAuthoredEvent, 'kind'>): void {
    const stats = this.entry(event.skillName)
    if (event.version) stats.version = event.version
    stats.authoredAt = event.timestamp ?? this.now()
  }

  recordFeedback(event: Omit<SkillFeedbackEvent, 'kind'>): void {
    const stats = this.entry(event.skillName)
    if (event.rating === 'good') stats.feedbackGood += 1; else stats.feedbackBad += 1
  }

  recordUsage(event: Omit<SkillUsageEvent, 'kind'>): void {
    const stats = this.entry(event.skillName)
    stats.invocations += 1; stats.lastInvoked = event.timestamp ?? this.now()
    if (event.version) stats.version = event.version
    if (event.outcome === 'success') stats.successes += 1
    else { stats.failures += 1; if (event.failureReason || event.outcome) stats.lastFailureReason = event.failureReason ?? event.outcome }
    if (event.durationMs !== undefined) {
      if (!Number.isFinite(event.durationMs) || event.durationMs < 0) throw new RangeError('durationMs must be a finite non-negative number')
      if (event.durationMs > 0) insertSorted(stats.durationsMs, event.durationMs)
    }
  }

  stats(skillName: string): SkillStats | undefined { const s = this.entries.get(skillName); return s ? snapshot(s) : undefined }

  private entry(skillName: string): MutableSkillStats {
    const name = skillName.trim()
    if (!name) throw new TypeError('skillName must not be empty')
    let stats = this.entries.get(name)
    if (!stats) {
      stats = { skillName: name, version: '', invocations: 0, successes: 0, failures: 0, durationsMs: [], lastInvoked: undefined, lastFailureReason: '', feedbackGood: 0, feedbackBad: 0, authoredAt: undefined }
      this.entries.set(name, stats)
    }
    return stats
  }
}

export const feedbackScore = (stats: SkillStats): number => stats.feedbackGood - stats.feedbackBad
export const successRate = (stats: Pick<SkillStats, 'invocations' | 'successes'>): number => (stats.invocations === 0 ? 0 : stats.successes / stats.invocations)

export function percentile(durationsMs: readonly number[], quantile: number): number {
  if (!durationsMs.length) return 0
  if (!Number.isFinite(quantile) || quantile < 0 || quantile > 1) throw new RangeError('quantile must be between 0 and 1')
  return durationsMs[Math.max(0, Math.min(durationsMs.length - 1, Math.round(quantile * (durationsMs.length - 1))))] ?? 0
}

export interface SkillVariantOptions { readonly baseName: string; readonly rollout?: number; readonly variantName: string }

export class SkillVariant {
  readonly baseName: string; readonly rollout: number; readonly variantName: string
  constructor(options: SkillVariantOptions | string, variantName?: string, rollout = 0.5) {
    const resolved = typeof options === 'string' ? { baseName: options, variantName: variantName ?? '', rollout } : options
    if (!resolved.baseName.trim() || !resolved.variantName.trim()) throw new TypeError('variant baseName and variantName must not be empty')
    const r = resolved.rollout ?? 0.5
    if (!Number.isFinite(r)) throw new RangeError('rollout must be finite')
    this.baseName = resolved.baseName; this.variantName = resolved.variantName; this.rollout = Math.max(0, Math.min(1, r))
  }
}

export class SkillVariantPicker {
  private readonly variants = new Map<string, SkillVariant>()
  add(variant: SkillVariant): void { this.variants.set(variant.baseName, variant) }
  all(): Map<string, SkillVariant> { return new Map(this.variants) }
  get(baseName: string): SkillVariant | undefined { return this.variants.get(baseName) }
  remove(baseName: string): boolean { return this.variants.delete(baseName) }

  pick(baseName: string, userId = ''): string {
    const variant = this.variants.get(baseName)
    if (!variant || variant.rollout <= 0) return baseName
    if (variant.rollout >= 1) return variant.variantName
    return createHash('md5').update(`${userId}::${baseName}`, 'utf8').digest().readUInt32BE(0) / 0xffff_ffff < variant.rollout ? variant.variantName : baseName
  }
}

export type DeprecationAction = 'deprecated' | 'kept' | 'missing' | 'proposed' | 'unavailable'
export interface DeprecationDecision { readonly action: DeprecationAction; readonly deprecatedLocation?: string; readonly reason: string; readonly skillName: string }
export interface SkillRetirementPort {
  deprecate(input: { readonly reason: string; readonly skillName: string }): Promise<{ readonly action: 'deprecated' | 'kept' | 'missing'; readonly deprecatedLocation?: string; readonly reason?: string }>
}
export interface SkillLifecycleManagerOptions { readonly maxSuccessRate?: number; readonly minInvocations?: number; readonly retirement?: SkillRetirementPort }

export class SkillLifecycleManager {
  readonly maxSuccessRate: number; readonly minInvocations: number
  private readonly retirement: SkillRetirementPort | undefined; private readonly telemetry: SkillTelemetry

  constructor(telemetry: SkillTelemetry, options: SkillLifecycleManagerOptions = {}) {
    this.telemetry = telemetry
    this.minInvocations = nonNegativeInteger(options.minInvocations ?? 10, 'minInvocations')
    this.maxSuccessRate = rate(options.maxSuccessRate ?? 0.4, 'maxSuccessRate')
    this.retirement = options.retirement
  }

  evaluate(): DeprecationDecision[] {
    return this.telemetry.candidatesForDeprecation({ minInvocations: this.minInvocations, maxSuccessRate: this.maxSuccessRate }).map(skillName => {
      const stats = this.telemetry.stats(skillName)
      return { skillName, action: 'proposed', reason: stats ? `success_rate=${Math.round(successRate(stats) * 100)}% after ${stats.invocations} invocations` : 'stats unavailable' }
    })
  }

  async apply(decisions: readonly DeprecationDecision[] = this.evaluate()): Promise<DeprecationDecision[]> {
    if (!this.retirement) {
      return decisions.map(d => d.action === 'proposed' ? { skillName: d.skillName, action: 'unavailable', reason: `${d.reason}; no retirement port configured` } : d)
    }
    const applied: DeprecationDecision[] = []
    for (const d of decisions) {
      if (d.action !== 'proposed') { applied.push(d); continue }
      try {
        const outcome = await this.retirement.deprecate({ skillName: d.skillName, reason: d.reason })
        applied.push({ skillName: d.skillName, action: outcome.action, reason: outcome.reason ?? d.reason, ...(outcome.deprecatedLocation === undefined ? {} : { deprecatedLocation: outcome.deprecatedLocation }) })
      } catch { applied.push({ skillName: d.skillName, action: 'kept', reason: `${d.reason}; retirement port failed` }) }
    }
    return applied
  }
}
