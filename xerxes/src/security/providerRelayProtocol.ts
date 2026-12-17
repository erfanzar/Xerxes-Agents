// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { parseChatCompletionRequest } from '../api-server/protocol.js'
import { COMPACTION_SUMMARY_MARKER } from '../context/compressor.js'
import { isRecord } from '../core/parse.js'
import { isQuerySource, type CompletionRequest, type LlmDelta } from '../llms/client.js'
import { isHarnessOrigin, parseThinkingBlocks } from '../types/messages.js'
import type { ToolDefinition } from '../types/toolCalls.js'
import { LocalProviderRelayError, type RelayFailureCode } from './localProviderRelay.js'

export type ProviderRelayRequest = { op: 'next'; id: string; request?: CompletionRequest } | { op: 'cancel'; id: string }
export type ProviderRelayReply = { done: boolean; deltas?: LlmDelta[] } | { error: RelayFailureCode }
export const MAX_RELAY_REQUEST_BYTES = 16 * 1024 * 1024
export const MAX_RELAY_DELTA_BYTES = 1024 * 1024

const bad = (): never => { throw new LocalProviderRelayError('invalid_request') }
const obj = (v: unknown): Record<string, unknown> => (isRecord(v) ? v : bad())
const str = (v: unknown): string => (typeof v === 'string' ? v : bad())
const bool = (v: unknown): boolean => (typeof v === 'boolean' ? v : bad())
const num = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) ? v : bad())
const arr = (v: unknown): unknown[] => (Array.isArray(v) ? v : bad())
const keys = (v: Record<string, unknown>, allowed: readonly string[]): void => { if (Object.keys(v).some(k => !allowed.includes(k))) bad() }
const bounded = (v: unknown, limit: number): void => { try { if (Buffer.byteLength(JSON.stringify(v)) > limit) bad() } catch { bad() } }

export function decodeRelayCompletion(value: unknown): CompletionRequest {
  try {
    bounded(value, MAX_RELAY_REQUEST_BYTES)
    const raw = obj(value)
    keys(raw, ['model', 'messages', 'frequencyPenalty', 'maxTokens', 'minP', 'presencePenalty', 'querySource', 'systemSegments', 'thinking', 'repetitionPenalty', 'serviceTier', 'sessionId', 'stop', 'temperature', 'toolChoice', 'toolChoiceFunctionName', 'tools', 'topK', 'topP'])
    const parsed = parseChatCompletionRequest({
      model: raw.model, messages: raw.messages, tools: raw.tools, max_tokens: raw.maxTokens,
      frequency_penalty: raw.frequencyPenalty, presence_penalty: raw.presencePenalty, stop: raw.stop, temperature: raw.temperature, top_p: raw.topP,
      tool_choice: raw.toolChoiceFunctionName === undefined ? raw.toolChoice : { type: 'function', function: { name: str(raw.toolChoiceFunctionName) } },
    }).completion
    const messages = parsed.messages.map((m, i) => {
      const s = obj((raw.messages as unknown[])[i])
      keys(s, ['role', 'content', ...(m.role === 'assistant' ? ['thinking', 'thinking_signature', 'thinking_blocks', 'tool_calls'] : m.role === 'tool' ? ['name', 'tool_call_id', 'is_error', 'added_tool_names'] : m.role === 'user' ? ['displayText', 'origin', COMPACTION_SUMMARY_MARKER] : [])])
      if (m.role === 'assistant') return { ...m, ...(s.thinking === undefined ? {} : { thinking: str(s.thinking) }), ...(s.thinking_signature === undefined ? {} : { thinking_signature: str(s.thinking_signature) }), ...(s.thinking_blocks === undefined ? {} : { thinking_blocks: parseThinkingBlocks(s.thinking_blocks) ?? bad() }) }
      if (m.role === 'tool') return { ...m, ...(s.is_error === undefined ? {} : { is_error: bool(s.is_error) }), ...(s.added_tool_names === undefined ? {} : { added_tool_names: arr(s.added_tool_names).map(str) }) }
      if (s[COMPACTION_SUMMARY_MARKER] !== undefined) bool(s[COMPACTION_SUMMARY_MARKER])
      if (s.origin !== undefined && !isHarnessOrigin(s.origin)) bad()
      return m
    })
    const tools = parsed.tools?.map((tool, i): ToolDefinition => {
      const s = obj((raw.tools as unknown[])[i]); keys(s, ['type', 'function', 'constrainedSampling'])
      if (s.constrainedSampling === undefined) return tool
      if (s.constrainedSampling === false) return { ...tool, constrainedSampling: false }
      const c = obj(s.constrainedSampling); keys(c, ['type', 'variants'])
      if (c.type !== 'grammar') bad()
      const v = obj(c.variants); keys(v, ['openai_lark', 'openai_regex'])
      return { ...tool, constrainedSampling: { type: 'grammar', variants: { ...(v.openai_lark === undefined ? {} : { openai_lark: str(v.openai_lark) }), ...(v.openai_regex === undefined ? {} : { openai_regex: str(v.openai_regex) }) } } }
    })
    const extra: { minP?: number; repetitionPenalty?: number; topK?: number } = {}
    for (const k of ['minP', 'repetitionPenalty', 'topK'] as const) if (raw[k] !== undefined) {
      const n = num(raw[k]); if (n < 0 || (k === 'minP' && n > 1) || (k === 'topK' && !Number.isSafeInteger(n))) bad(); extra[k] = n
    }
    let thinking: CompletionRequest['thinking']
    if (raw.thinking !== undefined) {
      const t = obj(raw.thinking); keys(t, ['effort', 'budgetTokens'])
      if (t.budgetTokens !== undefined && (!Number.isSafeInteger(t.budgetTokens) || num(t.budgetTokens) < 0)) bad()
      thinking = { ...(t.effort === undefined ? {} : { effort: str(t.effort) }), ...(t.budgetTokens === undefined ? {} : { budgetTokens: num(t.budgetTokens) }) }
    }
    const segments = raw.systemSegments === undefined ? undefined : arr(raw.systemSegments).map(v => {
      const seg = obj(v); keys(seg, ['name', 'text', 'volatile'])
      return { name: str(seg.name), text: str(seg.text), ...(seg.volatile === undefined ? {} : { volatile: bool(seg.volatile) }) }
    })
    if (raw.querySource !== undefined && !isQuerySource(raw.querySource)) bad()
    return {
      ...parsed, messages, ...extra, ...(tools ? { tools } : {}), ...(thinking ? { thinking } : {}),
      ...(segments ? { systemSegments: segments } : {}), ...(isQuerySource(raw.querySource) ? { querySource: raw.querySource } : {}),
      ...(raw.serviceTier === undefined ? {} : { serviceTier: str(raw.serviceTier) }),
      ...(raw.sessionId === undefined ? {} : { sessionId: str(raw.sessionId) }),
    }
  } catch { return bad() }
}

export function decodeRelayRequest(value: unknown): ProviderRelayRequest {
  bounded(value, MAX_RELAY_REQUEST_BYTES)
  const raw = obj(value); keys(raw, ['op', 'id', 'request'])
  const id = str(raw.id)
  if (!/^[a-zA-Z0-9_-]{1,64}$/.test(id)) bad()
  if (raw.op === 'cancel' && raw.request === undefined) return { op: 'cancel', id }
  if (raw.op !== 'next') return bad()
  return { op: 'next', id, ...(raw.request === undefined ? {} : { request: decodeRelayCompletion(raw.request) }) }
}

export function decodeRelayDelta(value: unknown): LlmDelta {
  bounded(value, MAX_RELAY_DELTA_BYTES)
  const raw = obj(value); keys(raw, ['content', 'finishReason', 'thinking', 'thinkingSignature', 'toolCalls', 'usage'])
  const text: { content?: string; finishReason?: string; thinking?: string; thinkingSignature?: string } = {}
  for (const k of ['content', 'finishReason', 'thinking', 'thinkingSignature'] as const) if (raw[k] !== undefined) text[k] = str(raw[k])
  const toolMsg = raw.toolCalls === undefined ? undefined : parseChatCompletionRequest({ model: 'relay-validation', messages: [{ role: 'assistant', content: '', tool_calls: raw.toolCalls }] }).completion.messages[0]
  let usage: LlmDelta['usage']
  if (raw.usage !== undefined) {
    const u = obj(raw.usage); keys(u, ['inputTokens', 'outputTokens', 'cacheCreationTokens', 'cacheReadTokens', 'reasoningTokens', 'serviceTier'])
    const tok: { cacheCreationTokens?: number; cacheReadTokens?: number; reasoningTokens?: number } = {}
    for (const k of ['inputTokens', 'outputTokens', 'cacheCreationTokens', 'cacheReadTokens', 'reasoningTokens'] as const) {
      if (u[k] === undefined && k !== 'inputTokens' && k !== 'outputTokens') continue
      if (!Number.isSafeInteger(u[k]) || num(u[k]) < 0) bad()
      if (k !== 'inputTokens' && k !== 'outputTokens') tok[k] = num(u[k])
    }
    usage = { inputTokens: num(u.inputTokens), outputTokens: num(u.outputTokens), ...tok, ...(u.serviceTier === undefined ? {} : { serviceTier: str(u.serviceTier) }) }
  }
  return { ...text, ...(toolMsg?.role === 'assistant' ? { toolCalls: toolMsg.tool_calls ?? [] } : {}), ...(usage ? { usage } : {}) }
}
