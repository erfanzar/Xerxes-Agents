// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { renderIntervention } from './interventions.js'

export const DEFAULT_MAX_CONSECUTIVE_DENIALS = 25
export const DEFAULT_MAX_SAME_TOOL_POLICY_DENIALS = 5
export const DENIAL_LOOP_PATTERN = 'tool_denial_loop'

export type DenialKind = 'cancelled' | 'permission_rejected' | 'policy_denied'
export interface DenialRecord { readonly kind: DenialKind; readonly toolName: string }
export interface DenialBudgetOptions { readonly maxSameToolPolicyDenials?: number | null }
export interface DenialBudgetConfigOptions {
  readonly environment?: Readonly<Record<string, string | undefined>>; readonly envVar?: string
  readonly key?: string; readonly sameToolEnvVar?: string; readonly sameToolKey?: string
}

/** Consecutive-refusal counter for one agent turn. */
export class DenialBudget {
  readonly maxDenials: number | undefined
  readonly maxSameToolPolicyDenials: number | undefined
  private consecutiveDenials = 0
  private consecutiveSameToolPolicyDenials = 0
  private lastDenialRecord: DenialRecord | undefined
  /** Model rounds seen, once the loop reports them; unset, every refusal counts on its own. */
  private round: number | undefined
  /** The round that last charged the same-tool streak. */
  private sameToolChargedRound: number | undefined

  constructor(maxDenials?: number | null, options: DenialBudgetOptions = {}) {
    this.maxDenials = maxDenials === undefined ? DEFAULT_MAX_CONSECUTIVE_DENIALS : normalizeMaximum(maxDenials)
    const sameMax = this.maxDenials === undefined ? undefined
      : options.maxSameToolPolicyDenials === undefined ? DEFAULT_MAX_SAME_TOOL_POLICY_DENIALS
      : normalizeMaximum(options.maxSameToolPolicyDenials)
    this.maxSameToolPolicyDenials = this.maxDenials === undefined || sameMax === undefined ? undefined : Math.min(this.maxDenials, sameMax)
  }

  get used(): number { return this.consecutiveDenials }
  get sameToolPolicyStreak(): number { return this.consecutiveSameToolPolicyDenials }
  get lastDenial(): DenialRecord | undefined { return this.lastDenialRecord }
  get exhausted(): boolean {
    return (this.maxDenials !== undefined && this.consecutiveDenials >= this.maxDenials)
      || (this.maxSameToolPolicyDenials !== undefined && this.consecutiveSameToolPolicyDenials >= this.maxSameToolPolicyDenials)
  }
  get remaining(): number | undefined {
    return this.maxDenials === undefined ? undefined : this.exhausted ? 0 : Math.max(0, this.maxDenials - this.consecutiveDenials)
  }

  /**
   * Start a model round. Same-tool policy refusals then count once per round:
   * calls issued together were all sent before the model saw any refusal, so
   * only asking again after one is repeating the blocked tool. A Hybrid lead
   * that opens five private inputs at once has not looped; it gets a round to
   * change course.
   */
  beginRound(): void {
    this.round = (this.round ?? 0) + 1
  }

  /** Charge one refusal and return the new consecutive total. */
  record(kind: DenialKind, toolName: string): number {
    if (kind === 'policy_denied') {
      const repeat = this.lastDenialRecord?.kind === 'policy_denied' && this.lastDenialRecord.toolName === toolName
      if (!repeat) this.consecutiveSameToolPolicyDenials = 1
      else if (this.round === undefined || this.sameToolChargedRound !== this.round) this.consecutiveSameToolPolicyDenials += 1
      this.sameToolChargedRound = this.round
    } else {
      this.consecutiveSameToolPolicyDenials = 0
    }
    this.consecutiveDenials += 1
    this.lastDenialRecord = { kind, toolName }
    return this.consecutiveDenials
  }

  reset(): void { this.consecutiveDenials = 0; this.consecutiveSameToolPolicyDenials = 0; this.lastDenialRecord = undefined }
}

export const denialBudgetStopText = (budget: DenialBudget): string =>
  renderIntervention({ kind: 'denial-budget', ...(budget.lastDenial === undefined ? {} : { lastDenial: budget.lastDenial }), used: budget.used })

const isUnset = (v: unknown): boolean => v === undefined || v === null || (typeof v === 'string' && v.trim() === '')

export function denialBudgetFromConfig(config: Readonly<Record<string, unknown>>, options: DenialBudgetConfigOptions = {}): DenialBudget {
  const env = options.environment ?? process.env
  const pick = (k: string, e: string): unknown => (isUnset(config[k]) ? env[e] : config[k])
  const raw = pick(options.key ?? 'max_consecutive_denials', options.envVar ?? 'XERXES_MAX_CONSECUTIVE_DENIALS')
  const sameRaw = pick(options.sameToolKey ?? 'max_same_tool_policy_denials', options.sameToolEnvVar ?? 'XERXES_MAX_SAME_TOOL_POLICY_DENIALS')
  return new DenialBudget(
    isUnset(raw) ? undefined : parseMaximum(raw),
    isUnset(sameRaw) ? {} : { maxSameToolPolicyDenials: parseMaximum(sameRaw) },
  )
}

function normalizeMaximum(value: number | null): number | undefined {
  if (value === null || value <= 0) return undefined
  if (!Number.isSafeInteger(value)) throw new RangeError('maxDenials must be a safe integer')
  return value
}

function parseMaximum(value: unknown): number {
  const parsed = typeof value === 'number' ? value : typeof value === 'string' && /^[-+]?\d+$/.test(value.trim()) ? Number(value) : Number.NaN
  if (!Number.isSafeInteger(parsed) || parsed <= 0) throw new RangeError('denial budget maximum must be a positive safe integer; got ' + JSON.stringify(value))
  return parsed
}
