// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { screenshotParts, type ScreenshotParts } from '../context/screenshotSuperseder.js'
import { ValidationError } from '../core/errors.js'
import type { ChatMessage, ContentPart, MessageContent } from '../types/messages.js'
import { isJsonObject, toolCallToOpenAi, type JsonObject, type OpenAiToolCall, type ToolCall } from '../types/toolCalls.js'

const DATA_IMAGE_URL_PATTERN = /^data:(image\/[A-Za-z0-9.+-]+);base64,([A-Za-z0-9+/=\s]+)$/i

export type NeutralMessage = ChatMessage

export interface OpenAiWireMessage {
  readonly content: MessageContent | null
  readonly name?: string
  readonly reasoning_content?: string
  readonly role: 'assistant' | 'system' | 'tool' | 'user'
  readonly tool_call_id?: string
  readonly tool_calls?: readonly OpenAiToolCall[]
}

export interface OpenAiMessageInputToolCall {
  readonly function: { readonly arguments?: unknown; readonly name: string }
  readonly id: string
  readonly type: 'function'
}

export interface OpenAiMessageInput {
  readonly content?: MessageContent | null
  readonly name?: string
  readonly reasoning_content?: string | null
  readonly role: 'assistant' | 'system' | 'tool' | 'user'
  readonly tool_call_id?: string
  readonly tool_calls?: readonly OpenAiMessageInputToolCall[]
}

export interface OpenAiMessageDecodeOptions {
  readonly preserveSystemRole?: boolean
}

export interface AnthropicTextBlock { readonly text: string; readonly type: 'text' }
export interface AnthropicImageBlock {
  readonly source: { readonly data: string; readonly media_type: string; readonly type: 'base64' }
  readonly type: 'image'
}
export interface AnthropicThinkingBlock { readonly signature: string; readonly thinking: string; readonly type: 'thinking' }
export interface AnthropicToolUseBlock { readonly id: string; readonly input: JsonObject; readonly name: string; readonly type: 'tool_use' }
export interface AnthropicToolResultBlock {
  readonly content: string | readonly AnthropicUserContentBlock[]
  readonly is_error?: boolean
  readonly name?: string
  readonly tool_use_id: string
  readonly type: 'tool_result'
}
export type AnthropicUserContentBlock = AnthropicImageBlock | AnthropicTextBlock
export type AnthropicWireContentBlock = AnthropicImageBlock | AnthropicTextBlock | AnthropicThinkingBlock | AnthropicToolResultBlock | AnthropicToolUseBlock
export interface AnthropicWireMessage { readonly content: string | readonly AnthropicWireContentBlock[]; readonly role: 'assistant' | 'user' }
export interface AnthropicWirePayload { readonly messages: readonly AnthropicWireMessage[]; readonly system?: string }

export function messagesToOpenAi(messages: readonly NeutralMessage[], system?: string): OpenAiWireMessage[] {
  const result: OpenAiWireMessage[] = system ? [{ role: 'system', content: system }] : []
  for (const m of messages) {
    if (m.role === 'user' || m.role === 'system') {
      result.push({ role: m.role, content: copyContent(m.content) })
    } else if (m.role === 'assistant') {
      result.push({
        role: 'assistant',
        content: typeof m.content === 'string' ? (m.content || null) : (m.content.length ? copyContent(m.content) : null),
        ...(m.tool_calls?.length ? { tool_calls: m.tool_calls.map(toolCallToOpenAi) } : {}),
        ...(m.thinking ? { reasoning_content: m.thinking } : {}),
      })
    } else {
      result.push({ role: 'tool', content: m.content, tool_call_id: m.tool_call_id, ...(m.name === undefined ? {} : { name: m.name }) })
    }
  }
  return splitScreenshotToolMessages(result)
}

/** User turn carrying the real image parts split out of screenshot tool results. */
export interface ScreenshotImageFollowUp { readonly content: ContentPart[]; readonly role: 'user' }

/** Image parts (with a short caption naming the tool call) for one parsed screenshot envelope. */
export function screenshotImageParts(toolCallId: string, shot: ScreenshotParts): ContentPart[] {
  return [
    { type: 'text', text: `Screenshot attached by tool call ${toolCallId}:` },
    ...shot.images.map((img): ContentPart => ({ type: 'image_url', image_url: { url: `data:${img.mediaType};base64,${img.data}` } })),
  ]
}

/**
 * Chat Completions tool messages are text-only, so a `_multimodal` screenshot
 * envelope would otherwise reach the model as raw base64 JSON. Each such tool
 * message keeps only the text summary, and the images follow in ONE user
 * message placed just before the next user/assistant message (or at the end),
 * so every assistant tool_call is still answered before any user turn. Other
 * interleaved messages (e.g. Kimi deferred-tool system entries) stay in place.
 */
export function splitScreenshotToolMessages<T extends object>(messages: readonly T[]): (ScreenshotImageFollowUp | T)[] {
  const out: (ScreenshotImageFollowUp | T)[] = []
  let pending: ContentPart[] = []
  const flush = (): void => { if (pending.length) { out.push({ role: 'user', content: pending }); pending = [] } }
  for (const m of messages) {
    const fields = m as { readonly content?: unknown; readonly role?: unknown; readonly tool_call_id?: unknown }
    if (fields.role === 'user' || fields.role === 'assistant') flush()
    const shot = fields.role === 'tool' ? screenshotParts(fields.content) : undefined
    if (!shot) { out.push(m); continue }
    out.push({ ...m, content: shot.text })
    pending.push(...screenshotImageParts(typeof fields.tool_call_id === 'string' ? fields.tool_call_id : 'unknown', shot))
  }
  flush()
  return out
}

export function messagesFromOpenAi(messages: readonly OpenAiMessageInput[], options: OpenAiMessageDecodeOptions = {}): ChatMessage[] {
  const preserveSystemRole = options.preserveSystemRole ?? false
  const result: ChatMessage[] = []
  for (const m of messages) {
    if (m.role === 'system' || m.role === 'user') {
      const content = m.content === null || m.content === undefined ? '' : copyContent(m.content)
      result.push({ role: m.role === 'system' && preserveSystemRole ? 'system' : 'user', content })
    } else if (m.role === 'assistant') {
      const toolCalls = (m.tool_calls ?? []).map((call): ToolCall => {
        if (!call.id || !call.function?.name) throw new ValidationError('tool_call', 'must include id and function name', call)
        return { id: call.id, type: 'function', function: { name: call.function.name, arguments: normalizeOpenAiToolArguments(call.function.arguments) } }
      })
      result.push({
        role: 'assistant',
        content: m.content === null || m.content === undefined ? '' : copyContent(m.content),
        ...(toolCalls.length ? { tool_calls: toolCalls } : {}),
        ...(m.reasoning_content ? { thinking: m.reasoning_content } : {}),
      })
    } else {
      if (!m.tool_call_id) throw new ValidationError('tool_call_id', 'must be provided for OpenAI tool messages', m)
      result.push({ role: 'tool', tool_call_id: m.tool_call_id, content: contentAsText(m.content), ...(m.name === undefined ? {} : { name: m.name }) })
    }
  }
  return result
}

export function normalizeOpenAiToolArguments(value: unknown): JsonObject {
  if (value === undefined || value === null) return {}
  if (isJsonObject(value)) return value
  if (typeof value !== 'string') return {}
  const text = value.trim()
  if (!text) return {}
  let parsed: unknown
  try { parsed = JSON.parse(text) as unknown } catch { throw new ValidationError('tool_call.arguments', 'must be valid JSON', value) }
  if (!isJsonObject(parsed)) throw new ValidationError('tool_call.arguments', 'must decode to a JSON object', value)
  return parsed
}

export function messagesToAnthropic(messages: readonly NeutralMessage[]): AnthropicWireMessage[] {
  const result: AnthropicWireMessage[] = []
  for (let i = 0; i < messages.length;) {
    const m = messages[i]!
    if (m.role === 'system') { i += 1; continue }
    if (m.role === 'user') {
      const run: MessageContent[] = []
      while (i < messages.length && messages[i]?.role === 'user') { run.push(messages[i]!.content); i += 1 }
      result.push({ role: 'user', content: run.length === 1 ? anthropicUserContent(run[0]!) : coalescedUserContent(run) })
      continue
    }
    if (m.role === 'assistant') {
      const blocks: AnthropicWireContentBlock[] = []
      if (m.thinking && m.thinking_signature) blocks.push({ type: 'thinking', thinking: m.thinking, signature: m.thinking_signature })
      const text = contentAsText(m.content)
      if (text) blocks.push({ type: 'text', text })
      for (const call of m.tool_calls ?? []) blocks.push({ type: 'tool_use', id: call.id, name: call.function.name, input: call.function.arguments })
      result.push({ role: 'assistant', content: blocks })
      i += 1
      continue
    }
    const toolResults: AnthropicToolResultBlock[] = []
    while (i < messages.length && messages[i]?.role === 'tool') {
      const tm = messages[i] as Extract<NeutralMessage, { role: 'tool' }>
      toolResults.push({ type: 'tool_result', tool_use_id: tm.tool_call_id, content: tm.content, ...(tm.is_error ? { is_error: true } : {}) })
      i += 1
    }
    if (toolResults.length) result.push({ role: 'user', content: toolResults })
  }
  return result
}

export function messagesToAnthropicPayload(messages: readonly NeutralMessage[]): AnthropicWirePayload {
  const system = messages
    .filter((m): m is Extract<NeutralMessage, { role: 'system' }> => m.role === 'system')
    .map(m => contentAsText(m.content))
    .filter(Boolean)
    .join('\n\n')
  return { messages: messagesToAnthropic(messages), ...(system ? { system } : {}) }
}

export function messagesFromAnthropic(messages: readonly AnthropicWireMessage[]): ChatMessage[] {
  const result: ChatMessage[] = []
  for (const m of messages) {
    if (typeof m.content === 'string') { result.push({ role: m.role, content: m.content }); continue }
    const contentParts: ContentPart[] = []
    const toolCalls: ToolCall[] = []
    const toolResults: ChatMessage[] = []
    let thinking = ''
    let thinkingSignature: string | undefined
    for (const block of m.content) {
      if (block.type === 'text') contentParts.push({ type: 'text', text: block.text })
      else if (block.type === 'image') contentParts.push({ type: 'image_url', image_url: { url: imageDataUrl(block) } })
      else if (block.type === 'thinking') {
        thinking = thinking ? `${thinking}\n${block.thinking}` : block.thinking
        thinkingSignature = block.signature || thinkingSignature
      } else if (block.type === 'tool_use') {
        toolCalls.push({ id: block.id, type: 'function', function: { name: block.name, arguments: block.input } })
      } else {
        toolResults.push({
          role: 'tool',
          tool_call_id: block.tool_use_id,
          content: typeof block.content === 'string'
            ? block.content
            : block.content.map(b => b.type === 'text' ? b.text : `[Image: ${imageDataUrl(b)}]`).join('\n'),
          ...(block.name === undefined ? {} : { name: block.name }),
          ...(block.is_error ? { is_error: true } : {}),
        })
      }
    }
    if (toolCalls.length) {
      result.push({
        role: 'assistant',
        content: contentFromParts(contentParts),
        tool_calls: toolCalls,
        ...(thinking ? { thinking } : {}),
        ...(thinking && thinkingSignature ? { thinking_signature: thinkingSignature } : {}),
      })
    } else if (toolResults.length) {
      result.push(...toolResults)
    } else {
      result.push({ role: m.role, content: contentFromParts(contentParts) })
    }
  }
  return result
}

function copyContent(content: MessageContent): MessageContent {
  if (typeof content === 'string') return content
  return content.map(p => p.type === 'text'
    ? { type: 'text', text: p.text }
    : { type: 'image_url', image_url: { url: p.image_url.url, ...(p.image_url.detail === undefined ? {} : { detail: p.image_url.detail }) } })
}

function contentAsText(content: MessageContent | null | undefined): string {
  if (content === null || content === undefined) return ''
  if (typeof content === 'string') return content
  return content.map(p => p.type === 'text' ? p.text : `[Image: ${p.image_url.url}]`).join('')
}

function anthropicUserContent(content: MessageContent): string | AnthropicUserContentBlock[] {
  if (typeof content === 'string') return content
  return content.map(p => {
    if (p.type === 'text') return { type: 'text', text: p.text }
    const m = DATA_IMAGE_URL_PATTERN.exec(p.image_url.url)
    return m?.[1] && m[2]
      ? { type: 'image', source: { type: 'base64', media_type: m[1].toLowerCase(), data: m[2].replace(/\s/g, '') } }
      : { type: 'text', text: `[Image: ${p.image_url.url}]` }
  })
}

function coalescedUserContent(contents: readonly MessageContent[]): string | AnthropicUserContentBlock[] {
  const blocks: AnthropicUserContentBlock[] = []
  for (const content of contents) {
    const converted = anthropicUserContent(content)
    if (typeof converted !== 'string') blocks.push(...converted)
    else if (converted) blocks.push({ type: 'text', text: converted })
  }
  return blocks.length ? blocks : ''
}

const imageDataUrl = (block: AnthropicImageBlock): string => `data:${block.source.media_type};base64,${block.source.data}`

function contentFromParts(parts: readonly ContentPart[]): MessageContent {
  if (!parts.length) return ''
  if (parts.every(p => p.type === 'text')) return parts.map(p => p.type === 'text' ? p.text : '').join('\n')
  return copyContent([...parts])
}
