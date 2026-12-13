// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { AgentSwitchTrigger, FUNCTION_CALLING_CAPABILITY } from '../agents/orchestrator.js'
import { CompactionStrategy } from '../context/compactionStrategies.js'
import { asRecord } from '../core/parse.js'
import { ExecutionStatus, type ExecutionStatus as RuntimeExecutionStatus } from '../runtime/executionRegistry.js'
import { isJsonObject, type JsonObject, type ToolCall } from './toolCalls.js'

export { AgentSwitchTrigger, CompactionStrategy, ExecutionStatus, FUNCTION_CALLING_CAPABILITY }
export type { AgentCapability } from '../agents/orchestrator.js'
export type FunctionExecutionStatus = RuntimeExecutionStatus

export const FunctionCallStrategy = Object.freeze({ SEQUENTIAL: 'sequential', PARALLEL: 'parallel', CONDITIONAL: 'conditional', PIPELINE: 'pipeline' } as const)
export type FunctionCallStrategy = (typeof FunctionCallStrategy)[keyof typeof FunctionCallStrategy]
export type FunctionCallIdFactory = () => string

export interface RequestFunctionCallInput {
  readonly agentId?: string; readonly arguments: JsonObject; readonly callId?: string; readonly dependencies?: readonly string[]
  readonly error?: string; readonly id?: string; readonly maxRetries?: number; readonly name: string
  readonly result?: unknown; readonly retryCount?: number; readonly status?: FunctionExecutionStatus; readonly timeout?: number
}
export interface RequestFunctionCallFactoryOptions { readonly idFactory?: FunctionCallIdFactory }
export interface RequestFunctionCall {
  readonly agentId?: string; readonly arguments: JsonObject; readonly callId: string; readonly dependencies: readonly string[]
  readonly error?: string; readonly id: string; readonly maxRetries: number; readonly name: string
  readonly result?: unknown; readonly retryCount: number; readonly status: FunctionExecutionStatus; readonly timeout?: number
}
export interface FunctionExecutionResult { readonly error?: string; readonly result?: unknown; readonly status: FunctionExecutionStatus }
export interface FunctionSwitchContext { readonly bufferedContent?: string; readonly executionError: boolean; readonly functionResults: readonly FunctionExecutionResult[] }
export interface ToolCallStreamChunk { readonly arguments?: string; readonly functionName?: string; readonly id: string; readonly index?: number; readonly isComplete: boolean; readonly type: 'function' }
export interface StreamChunkInput {
  readonly agentId?: string; readonly bufferedContent?: string; readonly bufferedReasoningContent?: string; readonly chunk?: unknown
  readonly content?: string; readonly functionCallsDetected?: boolean; readonly reasoningContent?: string; readonly reinvoked?: boolean
  readonly streamingToolCalls?: readonly ToolCallStreamChunk[]; readonly toolCalls?: readonly ToolCallStreamChunk[]
}
export interface StreamChunk extends StreamChunkInput { readonly agentId: string; readonly reinvoked: boolean; readonly type: 'stream_chunk' }
export interface FunctionDetection { readonly agentId: string; readonly message: string; readonly type: 'function_detection' }
export interface FunctionCallInfo { readonly id: string; readonly name: string }
export interface FunctionCallsExtracted { readonly agentId: string; readonly functionCalls: readonly FunctionCallInfo[]; readonly type: 'function_calls_extracted' }
export interface FunctionExecutionStart { readonly agentId: string; readonly functionId: string; readonly functionName: string; readonly progress: string; readonly type: 'function_execution_start' }
export interface FunctionExecutionComplete { readonly agentId: string; readonly error?: string; readonly functionId: string; readonly functionName: string; readonly result?: unknown; readonly status: string; readonly type: 'function_execution_complete' }
export interface AgentSwitch { readonly fromAgent: string; readonly reason: string; readonly toAgent: string; readonly type: 'agent_switch' }
export interface Completion { readonly agentId: string; readonly executionHistory: readonly unknown[]; readonly finalContent: string; readonly functionCallsExecuted: number; readonly reasoningContent: string; readonly type: 'completion' }
export interface ResponseResult {
  readonly agentId: string; readonly completion?: Completion; readonly content: string; readonly executionHistory: readonly unknown[]
  readonly functionCalls: readonly unknown[]; readonly reasoningContent: string; readonly reinvoked: boolean; readonly response?: unknown
}
export interface ReinvokeSignal { readonly agentId: string; readonly message: string; readonly type: 'reinvoke_signal' }
export type StreamingResponseType = AgentSwitch | Completion | FunctionCallsExtracted | FunctionDetection | FunctionExecutionComplete | FunctionExecutionStart | ReinvokeSignal | StreamChunk

export function createRequestFunctionCall(input: RequestFunctionCallInput, options: RequestFunctionCallFactoryOptions = {}): RequestFunctionCall {
  const name = reqText(input.name, 'name')
  if (!isJsonObject(input.arguments)) throw new TypeError('arguments must be a JSON object')
  const callId = input.callId?.trim() || input.id?.trim() || reqText((options.idFactory ?? defaultCallId)(), 'idFactory result')
  const agentId = optText(input.agentId, 'agentId'), error = optText(input.error, 'error')
  const timeout = optNonNegNum(input.timeout, 'timeout')
  return {
    name, arguments: { ...input.arguments }, id: callId, callId,
    dependencies: (input.dependencies ?? []).map((d, i) => reqText(d, `dependencies[${i}]`)),
    retryCount: nonNegInt(input.retryCount ?? 0, 'retryCount'),
    maxRetries: nonNegInt(input.maxRetries ?? 3, 'maxRetries'),
    status: input.status ?? ExecutionStatus.PENDING,
    ...(agentId === undefined ? {} : { agentId }), ...(timeout === undefined ? {} : { timeout }),
    ...(input.result === undefined ? {} : { result: input.result }), ...(error === undefined ? {} : { error }),
  }
}

export const withRequestFunctionCall = (call: RequestFunctionCall, changes: Partial<RequestFunctionCallInput>): RequestFunctionCall =>
  createRequestFunctionCall({ ...call, ...changes, id: changes.id ?? call.id, callId: changes.callId ?? call.callId })

export const requestFunctionCallFromToolCall = (call: ToolCall, options: Omit<RequestFunctionCallInput, 'arguments' | 'callId' | 'id' | 'name'> = {}): RequestFunctionCall =>
  createRequestFunctionCall({ ...options, id: call.id, callId: call.id, name: call.function.name, arguments: call.function.arguments })

export const toolCallFromRequestFunctionCall = (call: RequestFunctionCall): ToolCall => ({
  id: call.callId, type: 'function', function: { name: call.name, arguments: { ...call.arguments } },
})

export function createStreamChunk(input: StreamChunkInput = {}): StreamChunk {
  return {
    type: 'stream_chunk', agentId: input.agentId ?? '', reinvoked: input.reinvoked ?? false,
    ...(input.chunk === undefined ? {} : { chunk: input.chunk }),
    ...(input.content === undefined ? {} : { content: input.content }),
    ...(input.bufferedContent === undefined ? {} : { bufferedContent: input.bufferedContent }),
    ...(input.reasoningContent === undefined ? {} : { reasoningContent: input.reasoningContent }),
    ...(input.bufferedReasoningContent === undefined ? {} : { bufferedReasoningContent: input.bufferedReasoningContent }),
    ...(input.functionCallsDetected === undefined ? {} : { functionCallsDetected: input.functionCallsDetected }),
    ...(input.toolCalls === undefined ? {} : { toolCalls: [...input.toolCalls] }),
    ...(input.streamingToolCalls === undefined ? {} : { streamingToolCalls: [...input.streamingToolCalls] }),
  }
}

export function geminiContent(stream: StreamChunk): string | undefined {
  const result = asRecord(asRecord(stream.chunk)?._result)
  return result !== undefined ? (typeof result.text === 'string' ? result.text : stream.content ?? '') : (stream.content || undefined)
}

export function streamChunkIsThinking(stream: Pick<StreamChunk, 'bufferedContent'>): boolean {
  const c = stream.bufferedContent
  if (!c) return false
  return (c.match(/<(think|thinking|reason|reasoning)>/gi)?.length ?? 0) > (c.match(/<\/(think|thinking|reason|reasoning)>/gi)?.length ?? 0)
}

function reqText(v: unknown, field: string): string {
  if (typeof v !== 'string' || !v.trim()) throw new TypeError(`${field} must be a non-empty string`)
  return v
}
const optText = (v: unknown, field: string): string | undefined => (v === undefined ? undefined : reqText(v, field))
function optNonNegNum(v: unknown, field: string): number | undefined {
  if (v === undefined) return undefined
  if (typeof v !== 'number' || !Number.isFinite(v) || v < 0) throw new TypeError(`${field} must be a finite number greater than or equal to zero`)
  return v
}
function nonNegInt(v: unknown, field: string): number {
  if (typeof v !== 'number' || !Number.isInteger(v) || v < 0) throw new TypeError(`${field} must be an integer greater than or equal to zero`)
  return v
}
const defaultCallId = (): string => `call_${crypto.randomUUID().replaceAll('-', '')}`
