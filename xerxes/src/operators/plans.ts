// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { OperatorPlanStateSnapshot, OperatorPlanStep } from './types.js'

export interface PlanStateManagerOptions { readonly now?: () => Date }

export class PlanStateManager {
  private explanation: string | undefined
  private revision = 0
  private steps: OperatorPlanStep[] = []
  private updatedAt: string
  private readonly now: () => Date

  constructor(options: PlanStateManagerOptions = {}) {
    this.now = options.now ?? (() => new Date())
    this.updatedAt = this.now().toISOString()
  }

  get state(): OperatorPlanStateSnapshot { return this.snapshot() }

  update(explanation: string | undefined, plan: readonly OperatorPlanStep[]): OperatorPlanStateSnapshot {
    this.explanation = explanation?.trim() || undefined
    this.steps = plan.map(s => {
      const step = s.step.trim()
      if (!step) throw new TypeError('Plan step must not be empty')
      return Object.freeze({ step, status: s.status.trim() || 'pending' })
    })
    this.revision += 1
    this.updatedAt = this.now().toISOString()
    return this.snapshot()
  }

  summary(): string {
    return this.steps.length ? this.steps.slice(0, 3).map(s => `${s.status}:${s.step}`).join(', ') : 'No plan'
  }

  private snapshot(): OperatorPlanStateSnapshot {
    return Object.freeze({
      ...(this.explanation === undefined ? {} : { explanation: this.explanation }),
      revision: this.revision, updatedAt: this.updatedAt,
      steps: Object.freeze(this.steps.map(s => Object.freeze({ ...s }))),
    })
  }
}
