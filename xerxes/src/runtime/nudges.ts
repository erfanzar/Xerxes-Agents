// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export interface NudgeContextOptions {
  readonly lastAssistantMessage?: string; readonly lastUserMessage?: string
  readonly memoryWritesSinceLastFire?: number; readonly memoryWritesThisTurn?: number
  readonly metadata?: Readonly<Record<string, unknown>>; readonly successfulToolCallsThisTurn?: number
  readonly toolCallsThisTurn?: number; readonly turnIndex: number
}
export interface NudgeRule { readonly name: string; message(context: NudgeContext): string; shouldFire(context: NudgeContext): boolean }
export type NudgeResult = readonly [name: string, message: string]

const nonNegInt = (v: number, name: string): number => { if (!Number.isSafeInteger(v) || v < 0) throw new RangeError(`${name} must be a non-negative safe integer`); return v }
const posInt = (v: number, name: string): number => { if (!Number.isSafeInteger(v) || v <= 0) throw new RangeError(`${name} must be a positive safe integer`); return v }

export class NudgeContext {
  readonly lastAssistantMessage: string; readonly lastUserMessage: string
  readonly memoryWritesSinceLastFire: number; readonly memoryWritesThisTurn: number
  readonly metadata: Readonly<Record<string, unknown>>; readonly successfulToolCallsThisTurn: number
  readonly toolCallsThisTurn: number; readonly turnIndex: number

  constructor(options: NudgeContextOptions) {
    this.turnIndex = nonNegInt(options.turnIndex, 'turnIndex')
    this.toolCallsThisTurn = nonNegInt(options.toolCallsThisTurn ?? 0, 'toolCallsThisTurn')
    this.successfulToolCallsThisTurn = nonNegInt(options.successfulToolCallsThisTurn ?? 0, 'successfulToolCallsThisTurn')
    this.memoryWritesThisTurn = nonNegInt(options.memoryWritesThisTurn ?? 0, 'memoryWritesThisTurn')
    this.memoryWritesSinceLastFire = nonNegInt(options.memoryWritesSinceLastFire ?? 0, 'memoryWritesSinceLastFire')
    this.lastUserMessage = options.lastUserMessage ?? ''
    this.lastAssistantMessage = options.lastAssistantMessage ?? ''
    this.metadata = Object.freeze({ ...(options.metadata ?? {}) })
    Object.freeze(this)
  }
}

export class MemoryNudge implements NudgeRule {
  static readonly DURABLE_HINTS = Object.freeze(['decided', 'prefers', 'will always', 'should never', 'username', 'deadline', 'remember'])
  readonly name = 'memory'
  readonly interval: number

  constructor(options: { readonly interval?: number } = {}) { this.interval = posInt(options.interval ?? 8, 'interval') }

  shouldFire(context: NudgeContext): boolean {
    if (context.memoryWritesSinceLastFire > 0 || (context.turnIndex + 1) % this.interval !== 0) return false
    const text = `${context.lastUserMessage} ${context.lastAssistantMessage}`.toLowerCase()
    return MemoryNudge.DURABLE_HINTS.some(h => text.includes(h))
  }

  message(_context: NudgeContext): string {
    return "[NUDGE] You haven't written to memory in a while and the recent turn looks like it had durable user info (preferences, decisions, deadlines). Consider calling `save_memory(content=...)` so this doesn't get lost across sessions."
  }
}

export class SkillNudge implements NudgeRule {
  readonly name = 'skill'
  readonly threshold: number
  constructor(options: { readonly threshold?: number } = {}) { this.threshold = nonNegInt(options.threshold ?? 6, 'threshold') }
  shouldFire(context: NudgeContext): boolean { return context.successfulToolCallsThisTurn >= this.threshold }
  message(_context: NudgeContext): string {
    return "[NUDGE] The just-finished turn used many tools successfully. If this pattern is likely to recur, consider `skill_manage(intent='create', name=..., body=...)` to capture it as a reusable skill."
  }
}

export class NudgeManager {
  private readonly disabledRules = new Set<string>()
  private readonly firedCounts = new Map<string, number>()
  private readonly ruleList: NudgeRule[]

  constructor(rules: readonly NudgeRule[] = []) { this.ruleList = rules.length ? [...rules] : [new MemoryNudge(), new SkillNudge()] }
  get rules(): NudgeRule[] { return [...this.ruleList] }
  disable(ruleName: string): void { this.disabledRules.add(ruleName) }
  enable(ruleName: string): void { this.disabledRules.delete(ruleName) }
  disabled(): Set<string> { return new Set(this.disabledRules) }
  firedCount(ruleName: string): number { return this.firedCounts.get(ruleName) ?? 0 }

  check(context: NudgeContext): NudgeResult[] {
    const results: NudgeResult[] = []
    for (const rule of this.ruleList) {
      if (this.disabledRules.has(rule.name) || !rule.shouldFire(context)) continue
      results.push([rule.name, rule.message(context)])
      this.firedCounts.set(rule.name, this.firedCount(rule.name) + 1)
    }
    return results
  }
}
