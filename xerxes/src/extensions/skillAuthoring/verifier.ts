// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../../core/parse.js'
import type { SkillCandidate, ToolArguments, ToolCallEvent } from './model.js'

export type VerificationStepKind = 'args_subset' | 'call_count' | 'sequence_position' | 'status_success' | 'tool_called'
export interface VerificationStep { readonly argsRequired?: ToolArguments; readonly expectedCount?: number; readonly kind: VerificationStepKind | string; readonly message: string; readonly position?: number; readonly toolName?: string }
export interface VerificationFailure { readonly index: number; readonly reason: string }
export interface VerificationResult { readonly failedSteps: readonly VerificationFailure[]; readonly passed: boolean; readonly passedSteps: readonly number[] }
export interface SkillVerifierOptions { readonly compareArgumentValues?: boolean }

const eventAt = (position: number | undefined, events: readonly ToolCallEvent[]): ToolCallEvent | undefined =>
  position !== undefined && Number.isInteger(position) && position >= 0 ? events[position] : undefined

function valuesEqual(left: unknown, right: unknown): boolean {
  if (Object.is(left, right)) return true
  if (Array.isArray(left) && Array.isArray(right)) return left.length === right.length && left.every((v, i) => valuesEqual(v, right[i]))
  if (isRecord(left) && isRecord(right)) {
    const lk = Object.keys(left).sort(), rk = Object.keys(right).sort()
    return lk.length === rk.length && lk.every((k, i) => k === rk[i] && valuesEqual(left[k], right[k]))
  }
  return false
}

export class SkillVerifier {
  private readonly compareArgumentValues: boolean
  constructor(options: SkillVerifierOptions = {}) { this.compareArgumentValues = options.compareArgumentValues ?? false }

  generate(candidate: SkillCandidate): VerificationStep[] {
    const successful = candidate.successfulEvents
    const steps: VerificationStep[] = [{ kind: 'call_count', expectedCount: successful.length, message: `expects ${successful.length} successful tool calls` }]
    for (let position = 0; position < successful.length; position += 1) {
      const event = successful[position]
      if (!event) continue
      steps.push({ kind: 'sequence_position', toolName: event.toolName, position, message: `position ${position} should call ${event.toolName}` })
      const keys = Object.keys(event.arguments).slice(0, 3)
      if (keys.length) {
        const argsRequired: Record<string, unknown> = {}
        for (const k of keys) argsRequired[k] = event.arguments[k]
        steps.push({ kind: 'args_subset', toolName: event.toolName, position, argsRequired, message: `${event.toolName} expects keys ${keys.join(', ')}` })
      }
    }
    return steps
  }

  verify(steps: readonly VerificationStep[], candidate: SkillCandidate): VerificationResult {
    const observed = candidate.successfulEvents, passedSteps: number[] = [], failedSteps: VerificationFailure[] = []
    for (let index = 0; index < steps.length; index += 1) {
      const step = steps[index]
      if (!step) continue
      const reason = this.evaluateStep(step, observed)
      if (reason === undefined) passedSteps.push(index); else failedSteps.push({ index, reason })
    }
    return { passed: failedSteps.length === 0, passedSteps, failedSteps }
  }

  private evaluateStep(step: VerificationStep, observed: readonly ToolCallEvent[]): string | undefined {
    switch (step.kind) {
      case 'call_count': return step.expectedCount !== undefined && observed.length !== step.expectedCount ? `expected ${step.expectedCount} successful calls, got ${observed.length}` : undefined
      case 'tool_called': return !step.toolName || !observed.some(e => e.toolName === step.toolName) ? `tool ${String(step.toolName)} was never called` : undefined
      case 'sequence_position': {
        const event = eventAt(step.position, observed)
        return !event ? `position ${String(step.position)} not in observed sequence` : event.toolName !== step.toolName ? `expected ${String(step.toolName)} at pos ${step.position}, got ${event.toolName}` : undefined
      }
      case 'args_subset': {
        const event = eventAt(step.position, observed)
        if (!event) return 'position out of range'
        for (const [key, value] of Object.entries(step.argsRequired ?? {})) {
          if (!Object.hasOwn(event.arguments, key)) return `missing required arg key ${key}`
          if (this.compareArgumentValues && !valuesEqual(event.arguments[key], value)) return `argument value did not match for key ${key}`
        }
        return undefined
      }
      case 'status_success': {
        const event = eventAt(step.position, observed)
        return !event ? 'position out of range' : event.status === 'success' ? undefined : 'non-success status'
      }
      default: return `unknown step kind ${step.kind}`
    }
  }
}
