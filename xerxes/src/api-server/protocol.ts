// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'
import type { CompletionRequest, TokenUsage } from '../llms/client.js'
import type { ChatMessage, ContentPart, MessageContent } from '../types/messages.js'
import { isJsonObject, parseToolArguments, toolCallToOpenAi, type JsonObject, type ToolCall, type ToolChoice, type ToolDefinition } from '../types/toolCalls.js'

declare module '../llms/client.js' {
  interface CompletionRequest { readonly toolChoiceFunctionName?: string }
}

export const FORCED_TOOL_CHOICE_HEADER = 'x-xerxes-forced-tool-choice'

export interface ParsedChatCompletionRequest {
  readonly completion: CompletionRequest; readonly includeUsage?: boolean
  readonly metadata?: unknown; readonly toolChoiceFunctionName?: string; readonly stream: boolean
}
export interface OpenAiUsage { readonly completion_tokens: number; readonly prompt_tokens: number; readonly total_tokens: number }

export class ApiRequestError extends Error {
  constructor(message: string, readonly parameter: string | null) { super(message); this.name = 'ApiRequestError' }
}

function fail(message: string, parameter: string): never { throw new ApiRequestError(message, parameter) }
const rec = (value: unknown, p: string): Record<string, unknown> => (isRecord(value) ? value : fail('must be an object.', p))
const reqStr = (value: unknown, p: string): string => (typeof value === 'string' && value.trim() ? value : fail('must be a non-empty string.', p))
const optStr = (v: unknown, p: string): string | undefined => v == null ? undefined : typeof v === 'string' ? v : fail('must be a string.', p)
const optBool = (v: unknown, p: string): boolean | undefined => v == null ? undefined : typeof v === 'boolean' ? v : fail('must be a boolean.', p)
const optInt = (v: unknown, p: string, min: number): number | undefined =>
  v == null ? undefined : typeof v === 'number' && Number.isSafeInteger(v) && v >= min ? v : fail(`must be a safe integer greater than or equal to ${min}.`, p)
const optNum = (v: unknown, p: string, min: number, max: number): number | undefined =>
  v == null ? undefined : typeof v === 'number' && Number.isFinite(v) && v >= min && v <= max ? v : fail(`must be a finite number between ${min} and ${max}.`, p)

export function parseChatCompletionRequest(value: unknown): ParsedChatCompletionRequest {
  const body = rec(value, 'body'), model = reqStr(body.model, 'model')
  if (!Array.isArray(body.messages)) fail('messages must be an array.', 'messages')
  if (body.messages.length === 0) fail('messages must contain at least one message.', 'messages')
  const messages = body.messages.map((m, i) => parseMessage(m, i))
  const stream = optBool(body.stream, 'stream') ?? false
  const includeUsage = body.stream_options == null ? undefined : optBool(rec(body.stream_options, 'stream_options').include_usage, 'stream_options.include_usage')
  if (body.n != null && body.n !== 1) fail('only n=1 is supported.', 'n')

  const hasMaxComp = body.max_completion_tokens !== undefined && body.max_completion_tokens !== null
  const maxTokens = optInt(hasMaxComp ? body.max_completion_tokens : body.max_tokens, hasMaxComp ? 'max_completion_tokens' : 'max_tokens', 1)
  const frequencyPenalty = optNum(body.frequency_penalty, 'frequency_penalty', -2, 2)
  const presencePenalty = optNum(body.presence_penalty, 'presence_penalty', -2, 2)
  const temperature = optNum(body.temperature, 'temperature', 0, 2)
  const topP = optNum(body.top_p, 'top_p', 0, 1)
  const stop = parseStop(body.stop)
  const tools = parseTools(body.tools)
  const tc = parseToolChoice(body.tool_choice, new Set((tools ?? []).map(t => t.function.name)))

  return {
    completion: {
      model, messages,
      ...(maxTokens === undefined ? {} : { maxTokens }),
      ...(frequencyPenalty === undefined ? {} : { frequencyPenalty }),
      ...(presencePenalty === undefined ? {} : { presencePenalty }),
      ...(temperature === undefined ? {} : { temperature }),
      ...(topP === undefined ? {} : { topP }),
      ...(stop === undefined ? {} : { stop }),
      ...(tools === undefined ? {} : { tools }),
      ...(tc === undefined ? {} : { toolChoice: tc.choice }),
      ...(tc?.name === undefined ? {} : { toolChoiceFunctionName: tc.name }),
    },
    stream,
    ...(includeUsage === undefined ? {} : { includeUsage }),
    ...(body.metadata === undefined ? {} : { metadata: body.metadata }),
    ...(tc?.name === undefined ? {} : { toolChoiceFunctionName: tc.name }),
  }
}

export function toOpenAiUsage(usage: TokenUsage | undefined): OpenAiUsage {
  const prompt_tokens = usage?.inputTokens ?? 0, completion_tokens = usage?.outputTokens ?? 0
  return { prompt_tokens, completion_tokens, total_tokens: prompt_tokens + completion_tokens }
}

export const toOpenAiToolCalls = (toolCalls: readonly ToolCall[]): ReturnType<typeof toolCallToOpenAi>[] => toolCalls.map(toolCallToOpenAi)

function parseMessage(value: unknown, index: number): ChatMessage {
  const p = `messages[${index}]`, msg = rec(value, p), role = reqStr(msg.role, `${p}.role`)
  if (role === 'system' || role === 'developer' || role === 'user') {
    return { role: role === 'developer' ? 'system' : role, content: parseContent(msg.content, `${p}.content`, false) }
  }
  if (role === 'assistant') {
    const content = parseContent(msg.content, `${p}.content`, true)
    const toolCalls = parseToolCalls(msg.tool_calls, `${p}.tool_calls`)
    return toolCalls.length ? { role, content, tool_calls: toolCalls } : { role, content }
  }
  if (role === 'tool') {
    const parsed = parseContent(msg.content, `${p}.content`, false)
    const content = typeof parsed === 'string' ? parsed
      : parsed.every(part => part.type === 'text') ? parsed.map(part => part.text).join('')
      : fail('tool message content must be a string or an array of text parts.', `${p}.content`)
    const name = optStr(msg.name, `${p}.name`)
    return { role, content, tool_call_id: reqStr(msg.tool_call_id, `${p}.tool_call_id`), ...(name ? { name } : {}) }
  }
  fail('role must be one of system, developer, user, assistant, or tool.', `${p}.role`)
}

function parseContent(value: unknown, p: string, allowsEmpty: boolean): MessageContent {
  if (value == null && allowsEmpty) return ''
  if (typeof value === 'string') return value
  if (!Array.isArray(value)) fail('content must be a string or an array of supported content parts.', p)
  return value.map((item, i): ContentPart => {
    const pp = `${p}[${i}]`, part = rec(item, pp), type = reqStr(part.type, `${pp}.type`)
    if (type === 'text') { if (typeof part.text !== 'string') fail('must be a string.', `${pp}.text`); return { type, text: part.text } }
    if (type !== 'image_url') fail('only text and image_url content parts are supported.', `${pp}.type`)
    const img = rec(part.image_url, `${pp}.image_url`), detail = optStr(img.detail, `${pp}.image_url.detail`)
    if (detail !== undefined && detail !== 'auto' && detail !== 'high' && detail !== 'low') fail('detail must be auto, high, or low.', `${pp}.image_url.detail`)
    return { type, image_url: { url: reqStr(img.url, `${pp}.image_url.url`), ...(detail ? { detail } : {}) } }
  })
}

function parseToolCalls(value: unknown, p: string): ToolCall[] {
  if (value === undefined) return []
  if (!Array.isArray(value)) fail('tool_calls must be an array.', p)
  return value.map((item, i) => {
    const pp = `${p}[${i}]`, raw = rec(item, pp)
    if (raw.type !== undefined && raw.type !== 'function') fail('tool call type must be function.', `${pp}.type`)
    const fn = rec(raw.function, `${pp}.function`), rawArgs = fn.arguments
    let args: JsonObject
    if (isJsonObject(rawArgs)) args = rawArgs
    else if (typeof rawArgs === 'string') {
      try { args = parseToolArguments(rawArgs) }
      catch { fail('tool call arguments must be a JSON object or JSON-encoded object.', `${pp}.function.arguments`) }
    } else fail('tool call arguments must be a JSON object or JSON-encoded object.', `${pp}.function.arguments`)
    return { id: reqStr(raw.id, `${pp}.id`), type: 'function', function: { name: reqStr(fn.name, `${pp}.function.name`), arguments: args } }
  })
}

function parseTools(value: unknown): ToolDefinition[] | undefined {
  if (value == null) return undefined
  if (!Array.isArray(value)) fail('tools must be an array.', 'tools')
  return value.map((item, i) => {
    const p = `tools[${i}]`, tool = rec(item, p)
    if (tool.type !== 'function') fail('tool type must be function.', `${p}.type`)
    const fn = rec(tool.function, `${p}.function`), desc = fn.description
    if (desc != null && typeof desc !== 'string') fail('description must be a string.', `${p}.function.description`)
    const params = fn.parameters ?? {}
    if (!isJsonObject(params)) fail('parameters must be a JSON object.', `${p}.function.parameters`)
    return { type: 'function', function: { name: reqStr(fn.name, `${p}.function.name`), description: typeof desc === 'string' ? desc : '', parameters: params } }
  })
}

function parseToolChoice(value: unknown, toolNames: ReadonlySet<string>): { readonly choice: ToolChoice; readonly name?: string } | undefined {
  if (value == null) return undefined
  if (value === 'auto' || value === 'none') return { choice: value }
  if (value === 'required') return { choice: 'any' }
  if (isRecord(value)) {
    if (value.type !== 'function') fail('tool_choice.type must be "function".', 'tool_choice')
    const name = reqStr(rec(value.function, 'tool_choice.function').name, 'tool_choice.function.name')
    if (!toolNames.has(name)) fail(`tool_choice names '${name}', which is not present in tools.`, 'tool_choice')
    return { choice: 'any', name }
  }
  fail('tool_choice must be auto, none, required, or {"type":"function","function":{"name":"..."}}.', 'tool_choice')
}

function parseStop(value: unknown): readonly string[] | undefined {
  if (value == null) return undefined
  if (typeof value === 'string') return [value]
  if (!Array.isArray(value) || !value.every((i): i is string => typeof i === 'string')) fail('stop must be a string or an array of strings.', 'stop')
  return value
}
