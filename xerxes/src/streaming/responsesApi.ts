// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { parseStreamingJson } from '../llms/streamingJson.js'
import { ProviderError, StreamTruncatedError } from '../core/errors.js'
import type { LlmDelta, TokenUsage } from '../llms/client.js'
import { isJsonObject, parseToolArguments, type ToolCall } from '../types/toolCalls.js'

export interface ResponsesUsage extends TokenUsage {
  readonly finishReason: string
  readonly toolCalls: readonly ToolCall[]
}

interface PendingFunctionCall {
  argumentsText: string
  customProperty?: string
  readonly id: string
  name: string
}

/** Stateful normalizer for streamed OpenAI Responses API events into neutral LlmDeltas. */
export class ResponsesEventTranslator {
  usage: ResponsesUsage = { inputTokens: 0, outputTokens: 0, toolCalls: [], finishReason: 'stop' }
  private readonly pendingCalls = new Map<string, PendingFunctionCall>()
  private readonly pendingAliases = new Map<string, string>()
  private readonly completedCallIds = new Set<string>()
  private thinkingText = ''
  private terminal = false

  constructor(private readonly grammarToolInputProperties: ReadonlyMap<string, string> = new Map()) {}

  translate(event: Readonly<Record<string, unknown>>): LlmDelta[] {
    const type = str(event.type)
    if (type === 'response.failed' || type === 'error') throw new ProviderError('responses', responsesErrorMessage(event))
    if (this.terminal) return []
    if (type === 'response.output_text.delta' || type === 'response.refusal.delta') {
      const text = str(event.delta) || str(event.text)
      return text ? [{ content: text }] : []
    }
    if (type === 'response.reasoning_summary_text.delta' || type === 'response.reasoning_text.delta' || type === 'response.reasoning.delta') {
      const thinking = str(event.delta) || str(event.text)
      if (!thinking) return []
      this.thinkingText += thinking
      return [{ thinking }]
    }
    if (type === 'response.reasoning_summary_part.done') {
      this.thinkingText += '\n\n'
      return [{ thinking: '\n\n' }]
    }
    if (type === 'response.output_item.added') { this.upsertPendingCall(rec(event.item)); return [] }
    if (type === 'response.function_call_arguments.delta' || type === 'response.custom_tool_call_input.delta' || type === 'response.custom_tool_call_input.done') {
      const rawId = str(event.item_id) || str(event.call_id)
      if (!rawId) return []
      const id = this.pendingAliases.get(rawId) ?? rawId
      const pending = this.pendingCalls.get(id) ?? { id, name: '', argumentsText: '' }
      if (type !== 'response.function_call_arguments.delta') pending.customProperty ??= 'input'
      if (type === 'response.custom_tool_call_input.done') {
        const authoritative = str(event.input)
        if (authoritative && !authoritative.startsWith(pending.argumentsText)) {
          throw new ProviderError('responses', `grammar tool input for "${pending.name || rawId}" changed non-monotonically`)
        }
        pending.argumentsText = authoritative || pending.argumentsText
      } else {
        pending.argumentsText += str(event.delta)
      }
      this.pendingCalls.set(id, pending)
      this.pendingAliases.set(rawId, id)
      return []
    }
    if (type === 'response.output_item.done') {
      const item = rec(event.item)
      if (str(item.type) === 'reasoning') return this.completeReasoning(item)
      this.completeFunctionCall(item)
      return []
    }
    const response = rec(event.response)
    const doneStatus = type === 'response.done' ? str(response.status) : undefined
    if (type === 'response.completed' || (type === 'response.done' && doneStatus !== 'incomplete')) {
      this.completeUsage(response)
      this.terminal = true
      return [this.completionDelta()]
    }
    if (type === 'response.incomplete' || type === 'response.done') {
      this.completeUsage(response)
      const reason = str(rec(response.incomplete_details).reason)
      this.usage = { ...this.usage, finishReason: reason === 'max_output_tokens' ? 'length' : (reason || str(response.status) || 'incomplete') }
      this.terminal = true
      return [this.completionDelta()]
    }
    return []
  }

  *translateAll(events: Iterable<Readonly<Record<string, unknown>>>): Generator<LlmDelta> {
    for (const event of events) yield* this.translate(event)
    this.finish()
  }

  finish(): void {
    if (!this.terminal) throw new StreamTruncatedError('responses', 'Responses API stream ended before a terminal response event')
  }

  private completeReasoning(item: Readonly<Record<string, unknown>>): LlmDelta[] {
    let completeText = ''
    for (const key of ['summary', 'content']) {
      if (!Array.isArray(item[key])) continue
      const joined = (item[key] as unknown[]).map(p => str(rec(p).text)).filter(Boolean).join('\n\n')
      if (joined) { completeText = joined; break }
    }
    const delta = completeText && completeText.startsWith(this.thinkingText)
      ? completeText.slice(this.thinkingText.length)
      : this.thinkingText ? '' : completeText
    if (delta) this.thinkingText += delta
    return [{ ...(delta ? { thinking: delta } : {}), thinkingSignature: JSON.stringify(item) }]
  }

  private completeFunctionCall(item: Readonly<Record<string, unknown>>): void {
    const itemId = str(item.id)
    const callId = str(item.call_id)
    if ((itemId && this.completedCallIds.has(itemId)) || (callId && this.completedCallIds.has(callId))) return
    const upserted = this.upsertPendingCall(item)
    if (!upserted) return
    this.pendingCalls.delete(upserted.id)
    this.recordToolCall(upserted.pending, [itemId, callId])
  }

  private upsertPendingCall(item: Readonly<Record<string, unknown>>): { id: string; pending: PendingFunctionCall } | undefined {
    const itemType = str(item.type)
    if (itemType !== 'function_call' && itemType !== 'tool_call' && itemType !== 'custom_tool_call') return undefined
    const itemId = str(item.id)
    const callId = str(item.call_id)
    let id = this.findPendingKey(itemId, callId) ?? (itemId || callId)
    if (!id) return undefined
    let pending = this.pendingCalls.get(id) ?? { id: callId || itemId, name: '', argumentsText: '' }
    if (itemId && id !== itemId) { this.pendingCalls.delete(id); id = itemId }
    const correlationId = callId || itemId
    if (correlationId && pending.id !== correlationId) pending = { ...pending, id: correlationId }
    const name = str(item.name)
    const isCustom = itemType === 'custom_tool_call'
    if (isCustom) pending.customProperty ??= (name ? this.grammarToolInputProperties.get(name) : undefined) ?? 'input'
    const argValue = isCustom ? str(item.input) : typeof item.arguments === 'string' ? item.arguments : isJsonObject(item.arguments) ? JSON.stringify(item.arguments) : ''
    if (name) pending.name = name
    if (argValue) pending.argumentsText = argValue
    this.pendingCalls.set(id, pending)
    if (itemId) this.pendingAliases.set(itemId, id)
    if (callId) this.pendingAliases.set(callId, id)
    return { id, pending }
  }

  private findPendingKey(...ids: string[]): string | undefined {
    for (const id of ids) {
      if (!id) continue
      const resolved = this.pendingAliases.get(id) ?? id
      if (this.pendingCalls.has(resolved)) return resolved
    }
    return undefined
  }

  private completeUsage(response: Readonly<Record<string, unknown>>): void {
    const usage = rec(response.usage)
    const inputDetails = rec(usage.input_tokens_details)
    const outputDetails = rec(usage.output_tokens_details)
    const cacheReadTokens = num(usage.cache_read_tokens) ?? num(inputDetails.cached_tokens)
    const cacheCreationTokens = num(usage.cache_creation_tokens) ?? num(inputDetails.cache_write_tokens) ?? num(outputDetails.cache_creation_tokens)
    const reasoningTokens = num(outputDetails.reasoning_tokens)
    for (const [id, pending] of this.pendingCalls) { this.pendingCalls.delete(id); this.recordToolCall(pending) }
    this.pendingAliases.clear()
    const status = str(response.status)
    const serviceTier = str(response.service_tier)
    this.usage = {
      inputTokens: Math.max(0, (num(usage.input_tokens) ?? 0) - (cacheReadTokens ?? 0) - (cacheCreationTokens ?? 0)),
      outputTokens: num(usage.output_tokens) ?? 0,
      toolCalls: this.usage.toolCalls,
      finishReason: this.usage.toolCalls.length > 0 ? 'tool_calls' : (!status || status === 'completed' ? 'stop' : status),
      ...(cacheReadTokens === undefined ? {} : { cacheReadTokens }),
      ...(cacheCreationTokens === undefined ? {} : { cacheCreationTokens }),
      ...(reasoningTokens === undefined ? {} : { reasoningTokens }),
      ...(serviceTier ? { serviceTier } : {}),
    }
  }

  private recordToolCall(pending: PendingFunctionCall, aliases: readonly string[] = []): void {
    if (!pending.name) return
    if (pending.id) this.completedCallIds.add(pending.id)
    for (const id of aliases) if (id) this.completedCallIds.add(id)
    const args = pending.customProperty !== undefined
      ? { [pending.customProperty]: pending.argumentsText }
      : (() => { const p = parseStreamingJson(pending.argumentsText); return isJsonObject(p) ? p : parseToolArguments(pending.argumentsText) })()
    this.usage = { ...this.usage, toolCalls: [...this.usage.toolCalls, { id: pending.id, type: 'function', function: { name: pending.name, arguments: args } }] }
  }

  private completionDelta(): LlmDelta {
    const u = this.usage
    return {
      finishReason: u.finishReason,
      usage: {
        inputTokens: u.inputTokens,
        outputTokens: u.outputTokens,
        ...(u.cacheReadTokens === undefined ? {} : { cacheReadTokens: u.cacheReadTokens }),
        ...(u.cacheCreationTokens === undefined ? {} : { cacheCreationTokens: u.cacheCreationTokens }),
        ...(u.reasoningTokens === undefined ? {} : { reasoningTokens: u.reasoningTokens }),
        ...(u.serviceTier === undefined ? {} : { serviceTier: u.serviceTier }),
      },
      ...(u.toolCalls.length ? { toolCalls: u.toolCalls } : {}),
    }
  }
}

function responsesErrorMessage(event: Readonly<Record<string, unknown>>): string {
  const nested = rec(rec(event.response).error)
  const direct = rec(event.error)
  const code = str(nested.code) || str(direct.code) || str(event.code)
  const message = str(nested.message) || str(direct.message) || str(event.message)
  return `stream returned API error${code ? ` (${code})` : ''}: ${message || 'unknown error'}`
}

const num = (v: unknown): number | undefined => typeof v === 'number' && Number.isFinite(v) ? v : undefined
const rec = (v: unknown): Readonly<Record<string, unknown>> => typeof v === 'object' && v !== null && !Array.isArray(v) ? v as Record<string, unknown> : {}
const str = (v: unknown): string => typeof v === 'string' ? v : ''
