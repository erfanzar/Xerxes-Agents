// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { SmartTokenCounter, type ContextMessage } from '../context/index.js'

export interface MessageCompactor {
  summarizeMessages(messages: readonly ContextMessage[]): Promise<ContextMessage[]> | ContextMessage[]
}

export interface AutoCompactAgentOptions {
  readonly autoCompact?: boolean
  readonly compactTarget?: number
  readonly compactThreshold?: number
  readonly compactionStrategy?: string
  readonly compactor?: MessageCompactor
  readonly liveTailHint?: number
  readonly maxContextTokens?: number
  readonly model?: string
  readonly preserveSystemPrompt?: boolean
  readonly tokenCounter?: SmartTokenCounter
}

export interface AutoCompactionMetadata {
  readonly reason?: 'below_threshold' | 'disabled' | 'no_summary_agent' | 'unknown_context'
  readonly summaryCreated: boolean
  readonly tokensAfter: number
  readonly tokensBefore: number
}

export interface AutoCompactionResult {
  readonly messages: ContextMessage[]
  readonly metadata: AutoCompactionMetadata
}

/** Token-budget watchdog for an injected context compactor. */
export class AutoCompactAgent {
  readonly autoCompact: boolean
  readonly compactTarget: number
  readonly compactThreshold: number
  readonly compactionStrategy: string
  readonly liveTailHint: number
  readonly maxContextTokens: number | undefined
  readonly model: string
  readonly preserveSystemPrompt: boolean
  readonly targetTokens: number
  readonly thresholdTokens: number
  private compactionCount = 0
  private tokensSaved = 0
  private readonly compactor: MessageCompactor | undefined
  private readonly tokenCounter: SmartTokenCounter

  constructor(options: AutoCompactAgentOptions = {}) {
    this.model = options.model ?? ''
    this.autoCompact = options.autoCompact ?? true
    this.compactThreshold = checkRange(options.compactThreshold ?? 0.8, 'compactThreshold', 'fraction')
    this.compactTarget = checkRange(options.compactTarget ?? 0.5, 'compactTarget', 'fraction')
    this.maxContextTokens = options.maxContextTokens === undefined ? undefined : checkRange(options.maxContextTokens, 'maxContextTokens', 'pos')
    this.compactionStrategy = options.compactionStrategy?.trim() || 'summarize'
    this.preserveSystemPrompt = options.preserveSystemPrompt ?? true
    this.liveTailHint = checkRange(options.liveTailHint ?? 5, 'liveTailHint', 'nonneg')
    this.compactor = options.compactor
    this.tokenCounter = options.tokenCounter ?? new SmartTokenCounter({ model: this.model })
    this.thresholdTokens = this.maxContextTokens === undefined ? 0 : Math.floor(this.maxContextTokens * this.compactThreshold)
    this.targetTokens = this.maxContextTokens === undefined ? 0 : Math.floor(this.maxContextTokens * this.compactTarget)
  }

  getStatistics(): Readonly<Record<string, number | string>> {
    return Object.freeze({
      compactionCount: this.compactionCount, tokensSaved: this.tokensSaved,
      ...(this.maxContextTokens === undefined ? {} : { maxContextTokens: this.maxContextTokens }),
      thresholdTokens: this.thresholdTokens, targetTokens: this.targetTokens, strategy: this.compactionStrategy,
    })
  }

  checkUsage(): Readonly<Record<string, number>> {
    return Object.freeze({
      ...(this.maxContextTokens === undefined ? {} : { maxContextTokens: this.maxContextTokens }),
      thresholdTokens: this.thresholdTokens, compactThreshold: this.compactThreshold, compactTarget: this.compactTarget,
    })
  }

  recordCompaction(tokensBefore: number, tokensAfter: number): void {
    this.compactionCount += 1
    this.tokensSaved += tokensBefore - tokensAfter
  }

  shouldCompact(messages: readonly ContextMessage[]): boolean {
    return this.autoCompact && this.maxContextTokens !== undefined && this.tokenCounter.countTokens(messages) >= this.thresholdTokens
  }

  async compact(messages: readonly ContextMessage[]): Promise<AutoCompactionResult> {
    const original = [...messages]
    const tokensBefore = this.tokenCounter.countTokens(original)
    const skip = (reason: NonNullable<AutoCompactionMetadata['reason']>): AutoCompactionResult =>
      Object.freeze({ messages: original, metadata: Object.freeze({ summaryCreated: false, reason, tokensBefore, tokensAfter: tokensBefore }) })
    if (!this.autoCompact) return skip('disabled')
    if (this.maxContextTokens === undefined) return skip('unknown_context')
    if (tokensBefore < this.thresholdTokens) return skip('below_threshold')
    if (this.compactor === undefined) return skip('no_summary_agent')
    const compacted = await this.compactor.summarizeMessages(original)
    const tokensAfter = this.tokenCounter.countTokens(compacted)
    const summaryCreated = original.length !== compacted.length || original.some((m, i) => JSON.stringify(m) !== JSON.stringify(compacted[i]))
    if (summaryCreated) this.recordCompaction(tokensBefore, tokensAfter)
    return Object.freeze({ messages: [...compacted], metadata: Object.freeze({ summaryCreated, tokensBefore, tokensAfter }) })
  }
}

function checkRange(value: number, name: string, mode: 'fraction' | 'nonneg' | 'pos'): number {
  if (mode === 'fraction' && (!Number.isFinite(value) || value < 0 || value > 1)) throw new TypeError(`${name} must be between 0 and 1`)
  if (mode === 'pos' && (!Number.isSafeInteger(value) || value <= 0)) throw new TypeError(`${name} must be a positive safe integer`)
  if (mode === 'nonneg' && (!Number.isSafeInteger(value) || value < 0)) throw new TypeError(`${name} must be a non-negative safe integer`)
  return value
}
