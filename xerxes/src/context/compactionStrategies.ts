// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { CompactionProvisioner, type CompactionModelPort, type CompactionSummaryAgent } from './compactionProvisioner.js'
import type { ContextMessage } from './compressor.js'
import { nonEmptyStr, positiveInt } from './shared.js'
import type { SmartTokenCounter } from './tokenCounter.js'

export enum CompactionStrategy {
  SUMMARIZE = 'summarize', SLIDING_WINDOW = 'sliding_window', PRIORITY_BASED = 'priority_based',
  SMART = 'smart', TRUNCATE = 'truncate', ADVANCED = 'advanced',
}
export const COMPACTION_STRATEGIES = Object.values(CompactionStrategy)

export interface CompactionStrategyStats {
  readonly compactedCount: number; readonly messagesKept?: number; readonly messagesSummarized?: number
  readonly originalCount: number; readonly reason?: string; readonly strategy: string
  readonly substrategy?: string; readonly summaryCreated: boolean; readonly tokensAfter?: number; readonly tokensBefore?: number
}
export interface CompactionStrategyResult { readonly messages: ContextMessage[]; readonly stats: CompactionStrategyStats }
export interface BaseCompactionStrategyOptions {
  readonly model?: string; readonly modelPort?: CompactionModelPort; readonly preserveSystem?: boolean
  readonly summaryAgent?: CompactionSummaryAgent; readonly summaryMaxTokens?: number; readonly summaryTemperature?: number
  readonly targetTokens: number; readonly tokenCounter?: SmartTokenCounter
}
export type PriorityScorer = (message: ContextMessage, index: number, metadata?: Readonly<Record<string, unknown>>) => number
export interface PriorityBasedStrategyOptions extends BaseCompactionStrategyOptions { readonly priorityScorer?: PriorityScorer }
export interface CompactionStrategyOptions extends PriorityBasedStrategyOptions {}

export abstract class BaseCompactionStrategy {
  readonly model: string; readonly preserveSystem: boolean; readonly strategyName: string; readonly targetTokens: number
  protected readonly modelPort: CompactionModelPort | undefined; protected readonly summaryAgent: CompactionSummaryAgent | undefined
  protected readonly summaryMaxTokens: number | undefined; protected readonly summaryTemperature: number | undefined
  protected readonly tokenCounter: SmartTokenCounter | undefined

  protected constructor(options: BaseCompactionStrategyOptions, strategyName: string) {
    this.strategyName = strategyName
    this.targetTokens = positiveInt(options.targetTokens, 'targetTokens')
    this.model = nonEmptyStr(options.model ?? 'gpt-4', 'model')
    this.preserveSystem = options.preserveSystem ?? true
    if (options.summaryAgent !== undefined && typeof options.summaryAgent !== 'function') throw new TypeError('summaryAgent must be a function')
    if (options.modelPort !== undefined && typeof options.modelPort !== 'function') throw new TypeError('modelPort must be a function')
    this.summaryAgent = options.summaryAgent; this.modelPort = options.modelPort
    this.summaryMaxTokens = options.summaryMaxTokens; this.summaryTemperature = options.summaryTemperature
    this.tokenCounter = options.tokenCounter
  }

  compact(messages: readonly ContextMessage[], _metadata?: Readonly<Record<string, unknown>>): CompactionStrategyResult {
    return this.runProvisioner(messages)
  }

  protected runProvisioner(messages: readonly ContextMessage[], strategy = this.strategyName): CompactionStrategyResult {
    if (this.summaryAgent === undefined && this.modelPort === undefined) {
      return { messages: [...messages], stats: { originalCount: messages.length, compactedCount: messages.length, strategy, summaryCreated: false, reason: 'no_summary_agent' } }
    }
    const p = new CompactionProvisioner({
      model: this.model, maxContextTokens: Math.max(this.targetTokens * 2, this.targetTokens + 1), targetTokens: this.targetTokens, thresholdTokens: 1,
      ...(this.summaryAgent === undefined ? {} : { summaryAgent: this.summaryAgent }),
      ...(this.modelPort === undefined ? {} : { modelPort: this.modelPort }),
      ...(this.summaryMaxTokens === undefined ? {} : { summaryMaxTokens: this.summaryMaxTokens }),
      ...(this.summaryTemperature === undefined ? {} : { summaryTemperature: this.summaryTemperature }),
      ...(this.tokenCounter === undefined ? {} : { tokenCounter: this.tokenCounter }),
    }).compact(messages, { force: true })
    if (!p.compacted) {
      return { messages: [...messages], stats: { originalCount: messages.length, compactedCount: messages.length, strategy, summaryCreated: false, reason: p.reason, tokensBefore: p.tokensBefore, tokensAfter: p.tokensAfter } }
    }
    return {
      messages: p.messages,
      stats: { originalCount: messages.length, compactedCount: p.messages.length, strategy, summaryCreated: p.summarizedCount > 0, messagesSummarized: p.summarizedCount, messagesKept: p.keptCount, reason: p.reason, tokensBefore: p.tokensBefore, tokensAfter: p.tokensAfter },
    }
  }
}

export class SummarizationStrategy extends BaseCompactionStrategy { constructor(o: BaseCompactionStrategyOptions) { super(o, 'summarization') } }
export class SlidingWindowStrategy extends BaseCompactionStrategy { constructor(o: BaseCompactionStrategyOptions) { super(o, 'sliding_window') } }
export class PriorityBasedStrategy extends BaseCompactionStrategy {
  readonly priorityScorer: PriorityScorer
  constructor(o: PriorityBasedStrategyOptions) { super(o, 'priority_based'); this.priorityScorer = o.priorityScorer ?? defaultPriorityScorer }
}
export class SmartCompactionStrategy extends BaseCompactionStrategy {
  constructor(o: BaseCompactionStrategyOptions) { super(o, 'smart') }
  override compact(messages: readonly ContextMessage[]): CompactionStrategyResult {
    const r = this.runProvisioner(messages, 'smart')
    return { ...r, stats: { ...r.stats, substrategy: r.stats.summaryCreated ? 'summarization' : r.stats.reason === 'pruned' ? 'prune_only' : 'no_summary_agent' } }
  }
}
export class TruncateStrategy extends BaseCompactionStrategy { constructor(o: BaseCompactionStrategyOptions) { super(o, 'truncate') } }
export class AdvancedCompactionStrategy extends BaseCompactionStrategy { constructor(o: BaseCompactionStrategyOptions) { super(o, 'advanced') } }

const CTORS: Readonly<Record<string, new (o: CompactionStrategyOptions) => BaseCompactionStrategy>> = {
  sliding_window: SlidingWindowStrategy, priority_based: PriorityBasedStrategy, smart: SmartCompactionStrategy,
  truncate: TruncateStrategy, advanced: AdvancedCompactionStrategy, summarize: SummarizationStrategy,
}

export function getCompactionStrategy(strategy: CompactionStrategy | string, options: CompactionStrategyOptions): BaseCompactionStrategy {
  return new (Object.hasOwn(CTORS, strategy) ? CTORS[strategy]! : SummarizationStrategy)(options)
}

export function defaultPriorityScorer(message: ContextMessage, index: number, _metadata?: Readonly<Record<string, unknown>>): number {
  let score = 0.5
  if (message.role === 'system') score += 0.3
  if ('function_call' in message || 'tool_calls' in message) score += 0.2
  if (String(message.content ?? '').length > 500) score += 0.1
  return Math.min(score + Math.min(0.1 * (index / 100), 0.1), 1)
}
