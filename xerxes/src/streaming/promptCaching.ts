// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const SUPPORTS_CACHING = Object.freeze(['anthropic'] as const)
export const EPHEMERAL_CACHE_CONTROL = Object.freeze({ type: 'ephemeral' as const })

export interface CachedSystemTextBlock {
  readonly cache_control?: typeof EPHEMERAL_CACHE_CONTROL
  readonly text: string
  readonly type: 'text'
}

export type CachedSystemPrompt = string | readonly CachedSystemTextBlock[]
export type CacheableToolSchema = Readonly<Record<string, unknown>>

export interface SystemPromptSegment {
  readonly name: string
  readonly text: string
  readonly volatile?: boolean
}

export interface AnthropicCacheableMessage {
  readonly content: string | readonly Readonly<Record<string, unknown>>[]
  readonly role: string
}

const SEGMENT_SEPARATOR = '\n\n'
const SEGMENT_REGISTRY_LIMIT = 8
const segmentRegistry = new Map<string, readonly SystemPromptSegment[]>()

export function wrapSystemWithCache(systemText: string): CachedSystemPrompt {
  return systemText ? [{ type: 'text', text: systemText, cache_control: EPHEMERAL_CACHE_CONTROL }] : ''
}

export function wrapSystemSegmentsWithCache(segments: readonly SystemPromptSegment[]): CachedSystemPrompt {
  const ordered = orderSystemSegments(segments)
  if (!ordered.length) return ''
  const prefix = ordered.filter(s => !s.volatile).map(s => s.text).join(SEGMENT_SEPARATOR)
  const tail = ordered.filter(s => s.volatile).map(s => s.text).join(SEGMENT_SEPARATOR)
  if (!prefix) return [{ type: 'text', text: tail }]
  const prefixBlock: CachedSystemTextBlock = { type: 'text', text: prefix, cache_control: EPHEMERAL_CACHE_CONTROL }
  return tail ? [prefixBlock, { type: 'text', text: `${SEGMENT_SEPARATOR}${tail}` }] : [prefixBlock]
}

export function joinSystemSegments(segments: readonly SystemPromptSegment[]): string {
  const ordered = orderSystemSegments(segments)
  const joined = ordered.map(s => s.text).join(SEGMENT_SEPARATOR)
  if (!joined) return ''
  segmentRegistry.delete(joined)
  segmentRegistry.set(joined, ordered)
  for (const key of segmentRegistry.keys()) {
    if (segmentRegistry.size <= SEGMENT_REGISTRY_LIMIT) break
    segmentRegistry.delete(key)
  }
  return joined
}

export function cacheableSystemPrompt(systemText: string): CachedSystemPrompt {
  const segments = segmentRegistry.get(systemText)
  return segments ? wrapSystemSegmentsWithCache(segments) : wrapSystemWithCache(systemText)
}

export function orderSystemSegments(segments: readonly SystemPromptSegment[]): readonly SystemPromptSegment[] {
  const present = segments.filter(s => s.text !== '')
  return [...present.filter(s => !s.volatile), ...present.filter(s => s.volatile)]
}

export function wrapToolsWithCache(toolSchemas: readonly CacheableToolSchema[]): readonly CacheableToolSchema[] {
  if (!toolSchemas.length) return toolSchemas
  return toolSchemas.map((tool, index) => {
    const { cache_control: _cc, ...rest } = tool
    return index === toolSchemas.length - 1 ? { ...rest, cache_control: EPHEMERAL_CACHE_CONTROL } : rest
  })
}

export function extractCacheTokens(usage: unknown): readonly [number, number] {
  return [cacheTokenAt(usage, 'cache_read_input_tokens'), cacheTokenAt(usage, 'cache_creation_input_tokens')]
}

function cacheTokenAt(usage: unknown, name: string): number {
  if ((typeof usage !== 'object' && typeof usage !== 'function') || usage === null) return 0
  const v = (usage as Record<string, unknown>)[name]
  if (typeof v === 'number' && Number.isFinite(v)) return Math.trunc(v)
  if (typeof v !== 'string' || !/^[+-]?\d+$/.test(v)) return 0
  const parsed = Number(v)
  return Number.isSafeInteger(parsed) ? parsed : 0
}

/**
 * Conversation breakpoints: the last block (rolling mark) plus the last block of the message just
 * before the newest assistant message, which is where the previous request ended. Anthropic looks
 * back only 20 blocks from a breakpoint, so a step that adds more blocks than that would otherwise
 * miss the previous request's cache entry. Two conversation marks plus tools and system stay
 * within the 4-breakpoint limit.
 */
export function markLastMessageForCache(messages: readonly AnthropicCacheableMessage[]): readonly AnthropicCacheableMessage[] {
  if (!messages.length) return messages
  let lastAssistant = -1
  for (let i = messages.length - 1; i >= 0; i--) if (messages[i]?.role === 'assistant') { lastAssistant = i; break }
  const previousEnd = lastAssistant > 0 && lastAssistant - 1 < messages.length - 1 ? lastAssistant - 1 : -1
  return messages.map((message, index) => {
    const isLast = index === messages.length - 1 || index === previousEnd
    const content = isLast
      ? markLastBlock(typeof message.content === 'string' ? [{ type: 'text', text: message.content }] : message.content)
      : typeof message.content === 'string'
        ? message.content
        : message.content.map(({ cache_control: _cc, ...rest }) => rest)
    return { ...message, content } as AnthropicCacheableMessage
  })
}

function markLastBlock(blocks: readonly Readonly<Record<string, unknown>>[]): readonly Readonly<Record<string, unknown>>[] {
  if (!blocks.length) return blocks
  return blocks.map(({ cache_control: _cc, ...rest }, index) =>
    index === blocks.length - 1 ? { ...rest, cache_control: EPHEMERAL_CACHE_CONTROL } : rest)
}
