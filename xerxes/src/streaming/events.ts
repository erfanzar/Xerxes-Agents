// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { JsonObject, ToolCall } from '../types/toolCalls.js'
import type { TokenUsage } from '../llms/client.js'
import type { ChatMessage } from '../types/messages.js'
import type { SensitiveAsk } from '../security/sensitiveAccess.js'

export interface AgentState {
  apiCallsComplete: boolean
  readonly messages: ChatMessage[]
  metadata: Record<string, unknown>
  thinkingContent: string[]
  toolExecutions: ToolExecutionRecord[]
  totalApiCalls: number
  totalCacheCreationTokens: number
  totalCacheReadTokens: number
  totalInputTokens: number
  totalOutputTokens: number
  turnCount: number
  usageComplete: boolean
}

export interface ToolExecutionRecord {
  readonly durationMs: number
  readonly inputs: JsonObject
  readonly name: string
  readonly permitted: boolean
  readonly result: string
  readonly toolCallId: string
}

export interface PermissionRequest {
  readonly description: string
  /** The question is whether a cloud model may read these files, and not whether the tool may run. */
  readonly sensitive?: SensitiveAsk
  readonly inputs: JsonObject
  readonly requestId: string
  readonly toolCall: ToolCall
}

export interface ToolResult {
  readonly durationMs: number
  readonly name: string
  readonly permitted: boolean
  readonly result: string
  readonly toolCallId: string
}

export type TurnStopReason =
  | 'aborted'
  | 'completed'
  | 'context_overflow'
  | 'objective_guard_exhausted'
  | 'objective_verified'
  | 'output_limit'
  | 'provider_failed'
  | 'tool_budget_exhausted'
  | 'turn_failed'
  | 'unconfigured_tools'

export type StreamEvent =
  | { readonly type: 'provider_wait'; readonly active: boolean; readonly promptTokens?: number }
  | { readonly type: 'compaction'; readonly active: boolean; readonly compacted?: boolean; readonly tokensBefore?: number; readonly tokensAfter?: number }
  | { readonly text: string; readonly type: 'text' }
  | { readonly text: string; readonly type: 'thinking' }
  | { readonly attempt: number; readonly cause?: 'reply_budget'; readonly delay: number; readonly error: string; readonly final: boolean; readonly maxAttempts: number; readonly type: 'provider_retry' }
  | { readonly call: ToolCall; readonly reasoning?: string; readonly type: 'tool_start' }
  | { readonly request: PermissionRequest; readonly type: 'permission_request' }
  | { readonly result: ToolResult; readonly reasoning?: string; readonly type: 'tool_end' }
  | { readonly apiCallsCount?: number; readonly model: string; readonly reason?: TurnStopReason; readonly toolCallsCount: number; readonly type: 'turn_done'; readonly usage: TokenUsage; readonly usageComplete?: boolean }
  | { readonly cumulative: TokenUsage; readonly durationMs?: number; readonly cacheHitRate?: number; readonly model: string; readonly ttftMs?: number; readonly tokensPerSecond?: number; readonly type: 'usage_update'; readonly usage: TokenUsage }
  | { readonly description: string; readonly skillName: string; readonly sourcePath: string; readonly toolCount: number; readonly type: 'skill_suggestion'; readonly uniqueTools: readonly string[]; readonly version: string }

export function createAgentState(messages: ChatMessage[] = []): AgentState {
  return {
    apiCallsComplete: true,
    messages,
    metadata: {},
    thinkingContent: [],
    toolExecutions: [],
    totalApiCalls: 0,
    totalCacheCreationTokens: 0,
    totalCacheReadTokens: 0,
    totalInputTokens: 0,
    totalOutputTokens: 0,
    turnCount: 0,
    usageComplete: true,
  }
}
