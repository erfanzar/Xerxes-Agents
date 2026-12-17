// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'
import type { OpenAiCustomToolCall, OpenAiToolCall, ToolCall } from './toolCalls.js'
import { toolCallToOpenAi, toolCallToOpenAiCustom } from './toolCalls.js'

export interface TextContentPart { readonly type: 'text'; readonly text: string }
export interface ImageUrlContentPart { readonly type: 'image_url'; readonly image_url: { readonly url: string; readonly detail?: 'auto' | 'high' | 'low' } }
export type ContentPart = ImageUrlContentPart | TextContentPart
export type MessageContent = ContentPart[] | string
export type MessageRole = 'assistant' | 'system' | 'tool' | 'user'
export interface SystemMessage { readonly role: 'system'; readonly content: MessageContent }
export type HarnessOrigin = 'goal' | 'monitor' | 'schedule' | 'harness' | 'agent'
export type XerxesActionKind = 'submit' | 'steer' | 'continuation'

export const isHarnessOrigin = (v: unknown): v is HarnessOrigin =>
  v === 'goal' || v === 'monitor' || v === 'schedule' || v === 'harness' || v === 'agent'

export interface XerxesActor {
  readonly principal_kind: 'user' | 'agent'; readonly principal_id: string; readonly user_id?: string; readonly device_id?: string
  readonly display_name: string; readonly action_id: string; readonly submission_id?: string; readonly interaction_id?: string
  readonly action_kind: XerxesActionKind | 'permission' | 'question'; readonly recorded_at: string
  readonly requested_by?: string; readonly confirmed_by?: string
}

export const isXerxesActor = (v: unknown): v is XerxesActor =>
  isRecord(v) && (v.principal_kind === 'user' || v.principal_kind === 'agent')
  && typeof v.principal_id === 'string' && typeof v.display_name === 'string'
  && typeof v.action_id === 'string' && typeof v.action_kind === 'string' && typeof v.recorded_at === 'string'

export interface XerxesInteractionRecord {
  readonly interaction_id: string; readonly kind: 'permission' | 'question'; readonly decision: string
  readonly decided_by: XerxesActor; readonly revision: number; readonly recorded_at: string
  readonly tool_name?: string; readonly tool_call_id?: string
}

export const PROVIDER_OMITTED_MESSAGE_FIELDS = ['xerxes_actor', 'xerxes_interaction'] as const

export function withoutXerxesAnnotations<T extends object>(messages: readonly T[]): readonly T[] {
  const hasAny = (m: object) => PROVIDER_OMITTED_MESSAGE_FIELDS.some(f => f in m)
  if (!messages.some(hasAny)) return messages
  return messages.map(m => {
    if (!hasAny(m)) return m
    const copy = { ...m } as Record<string, unknown>
    for (const f of PROVIDER_OMITTED_MESSAGE_FIELDS) delete copy[f]
    return copy as unknown as T
  })
}

export interface UserMessage {
  readonly role: 'user'; readonly content: MessageContent; readonly displayText?: string; readonly origin?: HarnessOrigin
  readonly xerxes_compaction_summary?: true; readonly xerxes_actor?: XerxesActor; readonly xerxes_interaction?: readonly XerxesInteractionRecord[]
}
export interface AssistantMessage {
  readonly role: 'assistant'; readonly content: MessageContent; readonly thinking?: string
  readonly thinking_signature?: string; readonly tool_calls?: readonly ToolCall[]
  /**
   * Provider reasoning blocks in stream order, each with its own signature, present only when a round
   * produced more than one block. `thinking`/`thinking_signature` stay populated for UI and older readers.
   */
  readonly thinking_blocks?: readonly ThinkingBlock[]
}

/** One provider reasoning block: signed (or unsigned) visible thinking, or an opaque redacted block. */
export type ThinkingBlock = { readonly thinking: string; readonly signature?: string } | { readonly redacted: string }

/** Validate persisted/relayed reasoning blocks; undefined when the value is not a well-formed list. */
export function parseThinkingBlocks(value: unknown): ThinkingBlock[] | undefined {
  if (!Array.isArray(value)) return undefined
  const out: ThinkingBlock[] = []
  for (const b of value) {
    if (!isRecord(b)) return undefined
    const keys = Object.keys(b)
    if (typeof b.redacted === 'string' && keys.length === 1) { out.push({ redacted: b.redacted }); continue }
    if (typeof b.thinking !== 'string' || keys.some(k => k !== 'thinking' && k !== 'signature')) return undefined
    if (b.signature !== undefined && typeof b.signature !== 'string') return undefined
    out.push({ thinking: b.thinking, ...(typeof b.signature === 'string' ? { signature: b.signature } : {}) })
  }
  return out
}

/** Spread helper for message readers: `{ thinking_blocks }` only when the stored value is valid and non-empty. */
export function thinkingBlocksField(value: unknown): { readonly thinking_blocks?: readonly ThinkingBlock[] } {
  const blocks = parseThinkingBlocks(value)
  return blocks?.length ? { thinking_blocks: blocks } : {}
}
export interface ToolMessage {
  readonly added_tool_names?: readonly string[]; readonly role: 'tool'; readonly content: string
  readonly name?: string; readonly is_error?: boolean; readonly tool_call_id: string
  readonly xerxes_interaction?: readonly XerxesInteractionRecord[]
}
export type ChatMessage = AssistantMessage | SystemMessage | ToolMessage | UserMessage

export interface OpenAiChatMessage {
  readonly role: MessageRole; readonly content: MessageContent; readonly name?: string; readonly tool_call_id?: string
  readonly tool_calls?: readonly (OpenAiCustomToolCall | OpenAiToolCall)[]; readonly reasoning_content?: string
}

export const messageText = (message: ChatMessage): string =>
  typeof message.content === 'string' ? message.content
  : message.content.filter((p): p is TextContentPart => p.type === 'text').map(p => p.text).join('')

const EMPTY_GRAMMAR = new Map<string, string>()

export function messageToOpenAi(message: ChatMessage, grammarProperties: ReadonlyMap<string, string> = EMPTY_GRAMMAR): OpenAiChatMessage {
  const base: { content: MessageContent; role: MessageRole } = { role: message.role, content: message.content }
  if (message.role === 'assistant') {
    return {
      ...base,
      ...(message.tool_calls?.length ? {
        tool_calls: message.tool_calls.map(c => {
          const gp = grammarProperties.get(c.function.name)
          return gp === undefined ? toolCallToOpenAi(c) : toolCallToOpenAiCustom(c, gp)
        }),
      } : {}),
      ...(message.thinking ? { reasoning_content: message.thinking } : {}),
    }
  }
  if (message.role === 'tool') return { ...base, ...(message.name ? { name: message.name } : {}), tool_call_id: message.tool_call_id }
  return base
}

export const messagesToOpenAi = (messages: readonly ChatMessage[], grammarProperties: ReadonlyMap<string, string> = EMPTY_GRAMMAR): OpenAiChatMessage[] =>
  messages.map(m => messageToOpenAi(m, grammarProperties))
