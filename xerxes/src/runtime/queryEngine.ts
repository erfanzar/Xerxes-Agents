// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ContextCompressor } from '../context/compressor.js'
import { repairToolMessageSequence } from '../context/toolPairRepair.js'
import type { ToolExecutor } from '../executors/toolRegistry.js'
import { requireConfiguredModel } from '../llms/client.js'
import { createAgentState, type StreamEvent } from '../streaming/events.js'
import { runTurn, type TurnDependencies } from '../streaming/loop.js'
import { DEFAULT_PERMISSION_MODE, type PermissionMode } from '../streaming/permissions.js'
import type { ToolDefinition } from '../types/toolCalls.js'
import { runCascadingTurn, type CascadeStep, type CascadingTurnOptions } from './cascade.js'
import { CostTracker } from './costTracker.js'

export interface QueryEngineConfig {
  readonly agentId?: string; readonly compactAfterTurns: number; readonly maxBudgetTokens?: number
  readonly maxTokens?: number; readonly maxTurns: number; readonly model: string
  readonly permissionMode: PermissionMode; readonly systemPrompt?: string
  readonly thinking: boolean; readonly thinkingBudget?: number
}

export interface TurnResult {
  readonly inputTokens: number; readonly output: string; readonly outputTokens: number; readonly prompt: string
  readonly stopReason?: 'budget_exhausted' | 'max_turns'; readonly toolCalls: readonly string[]; readonly cascade?: readonly CascadeStep[]
}

export const DEFAULT_QUERY_ENGINE_CONFIG: QueryEngineConfig = {
  compactAfterTurns: 20, maxBudgetTokens: 500_000, maxTurns: 50, model: '', permissionMode: DEFAULT_PERMISSION_MODE, thinking: false,
}

export class QueryEngine {
  readonly config: QueryEngineConfig
  readonly costTracker: CostTracker
  readonly sessionId: string
  readonly state = createAgentState()
  private readonly contextCompressor: ContextCompressor | undefined
  private readonly dependencies: TurnDependencies
  private readonly tools: readonly ToolDefinition[]
  private readonly cascade: Omit<CascadingTurnOptions, 'onStep'> | undefined
  private submissionTail: Promise<void> = Promise.resolve()
  private turnCount = 0

  constructor(
    dependencies: TurnDependencies,
    options: {
      readonly config?: Partial<QueryEngineConfig>; readonly contextCompressor?: ContextCompressor
      readonly costTracker?: CostTracker; readonly sessionId?: string
      readonly tools?: readonly ToolDefinition[]; readonly cascade?: Omit<CascadingTurnOptions, 'onStep'>
    } = {},
  ) {
    const cfg = { ...DEFAULT_QUERY_ENGINE_CONFIG, ...options.config }
    this.config = { ...cfg, model: requireConfiguredModel(cfg.model) }
    this.contextCompressor = options.contextCompressor
    this.dependencies = dependencies
    this.sessionId = options.sessionId ?? crypto.randomUUID()
    this.costTracker = options.costTracker ?? new CostTracker({ sessionId: this.sessionId, ...(this.config.agentId ? { agentId: this.config.agentId } : {}) })
    this.tools = options.tools ?? []
    this.cascade = options.cascade
  }

  get totalCost(): number { return this.costTracker.totalCostUsd }

  async submit(prompt: string, signal?: AbortSignal): Promise<TurnResult> {
    const events = this.submitStream(prompt, signal)
    for (;;) { const next = await events.next(); if (next.done) return next.value }
  }

  async *submitStream(prompt: string, signal?: AbortSignal): AsyncGenerator<StreamEvent, TurnResult, void> {
    const previous = this.submissionTail
    let release!: () => void
    const completion = new Promise<void>(r => { release = r })
    this.submissionTail = previous.then(() => completion)
    try {
      await waitForSubmission(previous, signal)
      const stopped = this.stopResult(prompt)
      if (stopped) return stopped
      this.turnCount += 1
      const turnNumber = this.turnCount
      const output: string[] = [], tools: string[] = [], steps: CascadeStep[] = []
      let inputTokens = 0, outputTokens = 0
      const request = {
        sessionId: this.sessionId, ...(this.config.agentId ? { agentId: this.config.agentId } : {}),
        model: this.config.model, permissionMode: this.config.permissionMode, state: this.state, tools: this.tools, userMessage: prompt,
        ...(this.config.thinking ? { thinking: { effort: 'medium', ...(this.config.thinkingBudget !== undefined ? { budgetTokens: this.config.thinkingBudget } : {}) } } : {}),
        ...(this.config.systemPrompt ? { systemPrompt: this.config.systemPrompt } : {}),
      }
      const events = this.cascade
        ? runCascadingTurn(request, this.dependencies, {
          ...this.cascade,
          onStep: s => { if (s.findings.length || s.escalation || s.checkError || s.escalationError) steps.push(s) },
        }, signal)
        : runTurn(request, this.dependencies, signal)
      for await (const event of events) {
        if (event.type === 'text') output.push(event.text)
        else if (event.type === 'tool_start') tools.push(event.call.function.name)
        else if (event.type === 'turn_done') {
          inputTokens += event.usage.inputTokens
          outputTokens += event.usage.outputTokens
          this.costTracker.recordTurn(this.config.model, event.usage.inputTokens, event.usage.outputTokens, `turn_${turnNumber}`, {
            sessionId: this.sessionId, ...(this.config.agentId ? { agentId: this.config.agentId } : {}),
            ...(event.usage.cacheReadTokens === undefined ? {} : { cacheReadTokens: event.usage.cacheReadTokens }),
            ...(event.usage.cacheCreationTokens === undefined ? {} : { cacheCreationTokens: event.usage.cacheCreationTokens }),
            ...(event.usage.serviceTier === undefined ? {} : { serviceTier: event.usage.serviceTier }),
          })
        }
        yield event
      }
      this.compactIfDue()
      return { prompt, output: output.join(''), toolCalls: tools, inputTokens, outputTokens, ...(steps.length ? { cascade: steps } : {}) }
    } finally { release() }
  }

  private compactIfDue(): void {
    if (!this.contextCompressor || this.turnCount === 0 || this.turnCount % this.config.compactAfterTurns !== 0) return
    const result = this.contextCompressor.compress(this.state.messages.map(m => ({ ...m }) as Record<string, unknown>))
    if (!result.compressed) return
    const repaired = repairToolMessageSequence(result.messages)
    this.state.messages.splice(0, this.state.messages.length, ...(repaired as unknown as typeof this.state.messages))
    this.state.metadata.lastCompaction = {
      compressed_count: result.compressedCount, pruned_tool_results: result.prunedToolResults,
      strategy: result.metadata.strategy ?? 'unknown', tokens_before: result.tokensBefore, tokens_after: result.tokensAfter,
    }
  }

  private stopResult(prompt: string): TurnResult | undefined {
    if (this.turnCount >= this.config.maxTurns) {
      return { prompt, output: 'Max turns reached.', toolCalls: [], inputTokens: 0, outputTokens: 0, stopReason: 'max_turns' }
    }
    const budget = this.config.maxBudgetTokens
    if (budget !== undefined && this.state.totalInputTokens + this.state.totalOutputTokens >= budget) {
      return { prompt, output: `Session token budget (${budget.toLocaleString()}) exhausted.`, toolCalls: [], inputTokens: 0, outputTokens: 0, stopReason: 'budget_exhausted' }
    }
    return undefined
  }
}

const abortReason = (s: AbortSignal): Error => (s.reason instanceof Error ? s.reason : new Error('Query submission was cancelled.'))

function waitForSubmission(previous: Promise<void>, signal?: AbortSignal): Promise<void> {
  if (!signal) return previous
  if (signal.aborted) return Promise.reject(abortReason(signal))
  return new Promise<void>((resolve, reject) => {
    const onAbort = () => { signal.removeEventListener('abort', onAbort); reject(abortReason(signal)) }
    signal.addEventListener('abort', onAbort, { once: true })
    void previous.then(() => { signal.removeEventListener('abort', onAbort); if (signal.aborted) reject(abortReason(signal)); else resolve() })
  })
}

export type { ToolExecutor }
