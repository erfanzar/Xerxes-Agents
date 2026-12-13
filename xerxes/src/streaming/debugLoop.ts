// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { FunctionExecutionError } from '../core/errors.js'
import type { ToolExecutor } from '../executors/toolRegistry.js'
import { createLlmClient, type LlmClient, type OpenAiCompatibleClientOptions } from '../llms/client.js'
import type { ProviderOverrides } from '../llms/providerRegistry.js'
import type { StreamEvent } from './events.js'
import { runTurn, type TurnDependencies, type TurnRequest } from './loop.js'
import type { ThinkingPart, ThinkingStreamParser } from './thinkingParser.js'

export const DEFAULT_DEBUG_MAX_TOOL_TURNS = 8
export const MAX_DEBUG_TOOL_TURNS = 10

export interface DebugTurnRequest extends Omit<TurnRequest, 'interactionMode' | 'maxToolTurns'> { readonly maxToolTurns?: number }
export interface DebugTurnDependencies extends Omit<TurnDependencies, 'retryDelays' | 'thinkingParserFactory' | 'toolExecutor'> {
  readonly toolExecutor?: ToolExecutor
}
export type DebugLlmClientOptions = Omit<OpenAiCompatibleClientOptions, 'promptCaching' | 'providerName'>

export function createDebugLlmClient(model: string, overrides: ProviderOverrides = {}, options: DebugLlmClientOptions = {}): LlmClient {
  return createLlmClient(model, overrides, { ...options, promptCaching: false })
}

export async function* runDebugTurn(
  request: DebugTurnRequest,
  dependencies: DebugTurnDependencies,
  signal?: AbortSignal,
): AsyncGenerator<StreamEvent> {
  if (signal?.aborted) return
  const turns = request.maxToolTurns ?? DEFAULT_DEBUG_MAX_TOOL_TURNS
  if (!Number.isSafeInteger(turns) || turns < 1 || turns > MAX_DEBUG_TOOL_TURNS) {
    throw new RangeError(`debug maxToolTurns must be an integer from 1 to ${MAX_DEBUG_TOOL_TURNS}`)
  }
  yield* runTurn(
    { ...request, interactionMode: 'code', maxToolTurns: turns },
    {
      ...dependencies,
      retryDelays: [],
      thinkingParserFactory: () => new DebugThinkingParser(),
      toolExecutor: dependencies.toolExecutor ?? unavailableDebugToolExecutor,
    },
    signal,
  )
}

export class DebugThinkingParser implements ThinkingStreamParser {
  private static readonly openTag = '<think>'
  private static readonly closeTag = '</think>'
  private buffer = ''
  private inThinking = false
  private thinkingBuffer = ''

  process(chunk: string): readonly ThinkingPart[] {
    const parts: ThinkingPart[] = []
    this.buffer += chunk
    const finalFlush = chunk.length === 0
    if (finalFlush && this.inThinking) {
      this.thinkingBuffer += this.buffer
      this.buffer = ''
      if (this.thinkingBuffer) parts.push({ type: 'thinking', text: this.thinkingBuffer })
      this.thinkingBuffer = ''
      this.inThinking = false
      return parts
    }
    while (this.buffer) {
      const tag = this.inThinking ? DebugThinkingParser.closeTag : DebugThinkingParser.openTag
      const index = this.buffer.indexOf(tag)
      if (index < 0) {
        const heldBack = finalFlush ? 0 : partialTagTail(this.buffer, tag)
        const slice = heldBack ? this.buffer.slice(0, -heldBack) : this.buffer
        if (this.inThinking) this.thinkingBuffer += slice
        else if (slice) parts.push({ type: 'text', text: slice })
        this.buffer = heldBack ? this.buffer.slice(-heldBack) : ''
        break
      }
      if (index > 0) {
        const before = this.buffer.slice(0, index)
        if (this.inThinking) this.thinkingBuffer += before
        else parts.push({ type: 'text', text: before })
      }
      this.buffer = this.buffer.slice(index + tag.length)
      if (this.inThinking) {
        this.inThinking = false
        if (this.thinkingBuffer) { parts.push({ type: 'thinking', text: this.thinkingBuffer }); this.thinkingBuffer = '' }
      } else {
        this.inThinking = true
        this.thinkingBuffer = ''
      }
    }
    return parts
  }
}

const unavailableDebugToolExecutor: ToolExecutor = {
  async execute(call): Promise<string> {
    throw new FunctionExecutionError(call.function.name, 'no tool executor is configured for the diagnostic loop')
  },
}

function partialTagTail(value: string, tag: string): number {
  const lt = value.lastIndexOf('<')
  if (lt < 0 || value.length - lt >= tag.length) return 0
  const suffix = value.slice(lt)
  return tag.startsWith(suffix) ? suffix.length : 0
}
