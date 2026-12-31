// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'
import type { CompletionRequest, TokenUsage } from '../llms/client.js'
import { DEFAULT_MIN_P, DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_TOP_P } from '../llms/samplingDefaults.js'
import { messageToOpenAi, type ChatMessage, type ContentPart, type MessageContent } from './messages.js'
import { toolCallFromOpenAi, toolCallToOpenAi, type JsonSchema, type OpenAiCustomToolCall, type OpenAiToolCall, type ToolCall, type ToolChoice, type ToolDefinition } from './toolCalls.js'

export const MAX_OPENAI_TOKENS = 1_000_000
const COMMON_FIELDS = ['model', 'max_tokens', 'presence_penalty', 'frequency_penalty', 'repetition_penalty', 'temperature', 'top_p', 'top_k', 'min_p', 'suppress_tokens', 'n', 'stream', 'stop', 'logit_bias', 'user']
const CHAT_COMPLETION_FIELDS = new Set([...COMMON_FIELDS, 'messages', 'functions', 'function_call', 'tools', 'tool_choice', 'chat_template_kwargs'])
const COMPLETION_FIELDS = new Set([...COMMON_FIELDS, 'prompt'])
const MESSAGE_FIELDS = new Set(['role', 'content', 'name', 'tool_call_id', 'tool_calls', 'function_call'])

export class OpenAiProtocolValidationError extends Error {
  constructor(readonly field: string, message: string, readonly value: unknown) { super(`${field}: ${message}`); this.name = 'OpenAiProtocolValidationError' }
}

export type OpenAiContentPart = ContentPart | Readonly<Record<string, unknown>>
export type OpenAiMessageContent = string | readonly OpenAiContentPart[] | null
export type OpenAiMessageRole = 'assistant' | 'function' | 'system' | 'tool' | 'user'
export interface OpenAiLegacyFunctionCall { readonly arguments?: string; readonly name?: string }
export interface OpenAiProtocolMessage {
  readonly content?: OpenAiMessageContent; readonly extensions?: Readonly<Record<string, unknown>>
  readonly function_call?: OpenAiLegacyFunctionCall; readonly name?: string; readonly role: OpenAiMessageRole
  readonly tool_call_id?: string; readonly tool_calls?: readonly (OpenAiCustomToolCall | OpenAiToolCall)[]
}
export interface OpenAiFunctionCallDelta { readonly arguments?: string; readonly name?: string }
export interface OpenAiToolCallDelta { readonly function?: OpenAiFunctionCallDelta; readonly id?: string; readonly index: number; readonly type?: 'function' }
export interface OpenAiMessageDelta { readonly content?: string | readonly OpenAiContentPart[]; readonly function_call?: OpenAiLegacyFunctionCall; readonly role?: OpenAiMessageRole; readonly tool_calls?: readonly OpenAiToolCallDelta[] }
export interface OpenAiFunctionDefinition { readonly description?: string; readonly name: string; readonly parameters: JsonSchema }
export interface OpenAiToolDefinition { readonly function: OpenAiFunctionDefinition; readonly type: 'function' }
export type OpenAiFunctionSelection = string | Readonly<Record<string, unknown>>
export interface OpenAiUsageInfo { readonly completion_tokens: number | null; readonly processing_time: number; readonly prompt_tokens: number; readonly tokens_per_second: number; readonly total_tokens: number }

interface SamplingBase {
  readonly extensions: Readonly<Record<string, unknown>>; readonly frequency_penalty: number; readonly logit_bias?: Readonly<Record<string, number>>
  readonly max_tokens: number; readonly min_p: number; readonly model: string; readonly n: number; readonly presence_penalty: number
  readonly repetition_penalty: number; readonly stop?: readonly string[]; readonly stream: boolean; readonly suppress_tokens: readonly number[]
  readonly temperature: number; readonly top_k: number; readonly top_p: number; readonly user?: string
}
export interface OpenAiChatCompletionRequest extends SamplingBase {
  readonly chat_template_kwargs?: Readonly<Record<string, boolean | number | string>>; readonly function_call?: OpenAiFunctionSelection
  readonly functions?: readonly OpenAiFunctionDefinition[]; readonly messages: readonly OpenAiProtocolMessage[]
  readonly tool_choice?: OpenAiFunctionSelection; readonly tools?: readonly OpenAiToolDefinition[]
}
export interface OpenAiCompletionRequest extends SamplingBase { readonly prompt: readonly string[] | string }
export interface OpenAiCountTokenRequest { readonly conversation: readonly OpenAiProtocolMessage[] | string; readonly model: string }
export type OpenAiChatFinishReason = 'abort' | 'function_call' | 'length' | 'stop' | 'tool_calls' | null
export type OpenAiCompletionFinishReason = 'function_call' | 'length' | 'stop' | null
export interface OpenAiChatCompletionChoice { readonly finish_reason: OpenAiChatFinishReason; readonly index: number; readonly message: OpenAiProtocolMessage }
export interface OpenAiChatCompletionStreamChoice { readonly delta: OpenAiMessageDelta; readonly finish_reason: OpenAiChatFinishReason; readonly index: number }
export interface OpenAiChatCompletionResponse { readonly choices: readonly OpenAiChatCompletionChoice[]; readonly created: number; readonly id: string; readonly model: string; readonly object: 'chat.completion'; readonly usage: OpenAiUsageInfo }
export interface OpenAiChatCompletionStreamResponse { readonly choices: readonly OpenAiChatCompletionStreamChoice[]; readonly created: number; readonly id: string; readonly model: string; readonly object: 'chat.completion.chunk'; readonly usage: OpenAiUsageInfo }
export interface OpenAiCompletionLogprobs { readonly text_offset?: readonly number[]; readonly token_logprobs: readonly number[]; readonly tokens: readonly string[]; readonly top_logprobs?: readonly Readonly<Record<string, number>>[] }
export interface OpenAiCompletionChoice { readonly finish_reason: OpenAiCompletionFinishReason; readonly index: number; readonly logprobs?: OpenAiCompletionLogprobs; readonly text: string }
export interface OpenAiCompletionStreamChoice { readonly finish_reason: OpenAiCompletionFinishReason; readonly index: number; readonly logprobs?: OpenAiCompletionLogprobs; readonly text: string }
export interface OpenAiCompletionResponse { readonly choices: readonly OpenAiCompletionChoice[]; readonly created: number; readonly id: string; readonly model: string; readonly object: 'text_completion'; readonly usage: OpenAiUsageInfo }
export interface OpenAiCompletionStreamResponse { readonly choices: readonly OpenAiCompletionStreamChoice[]; readonly created: number; readonly id: string; readonly model: string; readonly object: 'text_completion.chunk'; readonly usage?: OpenAiUsageInfo }

export const OpenAiFunctionCallFormat = Object.freeze({ OPENAI: 'openai', JSON_SCHEMA: 'json_schema', XML_TAG: 'xml_tag', GORILLA: 'gorilla', QWEN: 'qwen' } as const)
export type OpenAiFunctionCallFormat = (typeof OpenAiFunctionCallFormat)[keyof typeof OpenAiFunctionCallFormat]
export interface OpenAiExtractedToolCallInformation { readonly content?: string; readonly tool_calls: readonly OpenAiToolCall[]; readonly tools_called: boolean }
export interface OpenAiMessageConversionOptions { readonly legacyToolCallId?: (functionName: string) => string }
export interface OpenAiUsageConversionOptions { readonly processingTime?: number; readonly tokensPerSecond?: number }
export interface OpenAiChatCompletionResponseInput { readonly choices: readonly OpenAiChatCompletionChoice[]; readonly created?: number; readonly id?: string; readonly model: string; readonly usage: OpenAiUsageInfo }
export interface OpenAiChatCompletionStreamResponseInput { readonly choices: readonly OpenAiChatCompletionStreamChoice[]; readonly created?: number; readonly id?: string; readonly model: string; readonly usage: OpenAiUsageInfo }
export interface OpenAiCompletionResponseInput { readonly choices: readonly OpenAiCompletionChoice[]; readonly created?: number; readonly id?: string; readonly model: string; readonly usage: OpenAiUsageInfo }
export interface OpenAiCompletionStreamResponseInput { readonly choices: readonly OpenAiCompletionStreamChoice[]; readonly created?: number; readonly id?: string; readonly model: string; readonly usage?: OpenAiUsageInfo }

const vErr = (field: string, msg: string, value: unknown): OpenAiProtocolValidationError => new OpenAiProtocolValidationError(field, msg, value)
const rec = (value: unknown, field: string): Readonly<Record<string, unknown>> => { if (!isRecord(value)) throw vErr(field, 'must be an object', value); return value }
const reqText = (v: unknown, f: string): string => { if (typeof v !== 'string' || !v.trim()) throw vErr(f, 'must be a non-empty string', v); return v }
const optText = (v: unknown, f: string): string | undefined => { if (v == null) return undefined; if (typeof v !== 'string') throw vErr(f, 'must be a string', v); return v }
const reqArr = <T>(v: unknown, f: string, parse: (x: unknown) => T): T[] => { if (!Array.isArray(v)) throw vErr(f, 'must be an array', v); return v.map(parse) }
const optArr = <T>(v: unknown, f: string, parse: (x: unknown) => T): T[] | undefined => (v == null ? undefined : reqArr(v, f, parse))

function parseSampling(body: Readonly<Record<string, unknown>>, fields: ReadonlySet<string>): SamplingBase {
  const stop = optStop(body.stop, 'stop'), logitBias = optLogitBias(body.logit_bias, 'logit_bias'), user = optText(body.user, 'user')
  return {
    model: reqText(body.model, 'model'),
    max_tokens: intInRange(body.max_tokens, 'max_tokens', 128, 1, MAX_OPENAI_TOKENS),
    presence_penalty: finiteNum(body.presence_penalty, 'presence_penalty', 0),
    frequency_penalty: finiteNum(body.frequency_penalty, 'frequency_penalty', 0),
    repetition_penalty: finiteNum(body.repetition_penalty, 'repetition_penalty', 1),
    temperature: finiteNum(body.temperature, 'temperature', DEFAULT_TEMPERATURE),
    top_p: finiteNum(body.top_p, 'top_p', DEFAULT_TOP_P),
    top_k: intInRange(body.top_k, 'top_k', DEFAULT_TOP_K, 0),
    min_p: finiteNum(body.min_p, 'min_p', DEFAULT_MIN_P),
    suppress_tokens: intArr(body.suppress_tokens, 'suppress_tokens'),
    n: intInRange(body.n, 'n', 1, 1),
    stream: boolVal(body.stream, 'stream', false),
    extensions: extractExt(body, fields),
    ...(stop === undefined ? {} : { stop }), ...(logitBias === undefined ? {} : { logit_bias: logitBias }), ...(user === undefined ? {} : { user }),
  }
}

export function parseOpenAiChatCompletionRequest(value: unknown): OpenAiChatCompletionRequest {
  const body = rec(value, 'body')
  const functions = optArr(body.functions, 'functions', parseFnDef), tools = optArr(body.tools, 'tools', parseToolDef)
  const functionCall = optFnSel(body.function_call, 'function_call'), toolChoice = optFnSel(body.tool_choice, 'tool_choice')
  const templateArgs = optTemplateArgs(body.chat_template_kwargs, 'chat_template_kwargs')
  return {
    ...parseSampling(body, CHAT_COMPLETION_FIELDS),
    messages: reqArr(body.messages, 'messages', parseOpenAiProtocolMessage),
    ...(functions === undefined ? {} : { functions }), ...(functionCall === undefined ? {} : { function_call: functionCall }),
    ...(tools === undefined ? {} : { tools }), ...(toolChoice === undefined ? {} : { tool_choice: toolChoice }),
    ...(templateArgs === undefined ? {} : { chat_template_kwargs: templateArgs }),
  }
}

export function parseOpenAiCompletionRequest(value: unknown): OpenAiCompletionRequest {
  const body = rec(value, 'body'), prompt = body.prompt
  if (typeof prompt !== 'string' && (!Array.isArray(prompt) || prompt.some(i => typeof i !== 'string'))) {
    throw vErr('prompt', 'must be a string or an array of strings', prompt)
  }
  return { ...parseSampling(body, COMPLETION_FIELDS), prompt: typeof prompt === 'string' ? prompt : [...prompt] }
}

export function parseOpenAiCountTokenRequest(value: unknown): OpenAiCountTokenRequest {
  const body = rec(value, 'body')
  return {
    model: reqText(body.model, 'model'),
    conversation: typeof body.conversation === 'string' ? body.conversation : reqArr(body.conversation, 'conversation', parseOpenAiProtocolMessage),
  }
}

export function parseOpenAiProtocolMessage(value: unknown): OpenAiProtocolMessage {
  const msg = rec(value, 'message'), role = reqText(msg.role, 'message.role')
  if (role !== 'assistant' && role !== 'function' && role !== 'system' && role !== 'tool' && role !== 'user') {
    throw vErr('message.role', 'must be one of assistant, function, system, tool, or user', role)
  }
  const rawC = msg.content
  const content: OpenAiMessageContent = rawC == null ? null : typeof rawC === 'string' ? rawC
    : Array.isArray(rawC) ? rawC.map((p, i) => ({ ...rec(p, `message.content[${i}]`) }))
    : (() => { throw vErr('message.content', 'must be a string, an array of objects, or null', rawC) })()
  const name = optText(msg.name, 'message.name'), toolCallId = optText(msg.tool_call_id, 'message.tool_call_id')
  const functionCall = optLegacyFn(msg.function_call, 'message.function_call')
  const toolCalls = optArr(msg.tool_calls, 'message.tool_calls', parseOpenAiToolCall)
  const extra = extractExt(msg, MESSAGE_FIELDS)
  return {
    role, ...(content === null ? {} : { content }), ...(name === undefined ? {} : { name }),
    ...(toolCallId === undefined ? {} : { tool_call_id: toolCallId }),
    ...(functionCall === undefined ? {} : { function_call: functionCall }),
    ...(toolCalls === undefined ? {} : { tool_calls: toolCalls }),
    ...(Object.keys(extra).length === 0 ? {} : { extensions: extra }),
  }
}

export function chatMessageFromOpenAi(message: OpenAiProtocolMessage, options: OpenAiMessageConversionOptions = {}): ChatMessage {
  const content = message.content ?? null
  if (message.role === 'system' || message.role === 'user') return { role: message.role, content: canonicalContent(content, 'message.content', false) }
  if (message.role === 'tool') {
    const toolCallId = reqText(message.tool_call_id, 'message.tool_call_id')
    if (typeof content !== 'string') throw vErr('message.content', 'tool messages require string content', content)
    return { role: 'tool', content, tool_call_id: toolCallId, ...(message.name === undefined ? {} : { name: message.name }) }
  }
  if (message.role === 'function') {
    throw vErr('message.role', 'legacy function result messages require an explicit tool_call_id before they can enter the neutral runtime', message)
  }
  const toolCalls = (message.tool_calls ?? []).map(call => call.type === 'custom'
    ? { id: reqText(call.id, 'message.tool_calls[].id'), type: 'function' as const, function: { name: reqText(call.custom.name, 'message.tool_calls[].custom.name'), arguments: { input: call.custom.input } } }
    : toolCallFromOpenAi(call))
  if (message.function_call !== undefined) {
    const fnName = reqText(message.function_call.name, 'message.function_call.name')
    const id = reqText(options.legacyToolCallId?.(fnName) ?? `call_legacy_${crypto.randomUUID().replaceAll('-', '')}`, 'legacyToolCallId')
    toolCalls.push(toolCallFromOpenAi({ id, type: 'function', function: { name: fnName, arguments: message.function_call.arguments ?? '' } }))
  }
  return { role: 'assistant', content: canonicalContent(content, 'message.content', true), ...(toolCalls.length === 0 ? {} : { tool_calls: toolCalls }) }
}

export function chatMessageToOpenAi(message: ChatMessage): OpenAiProtocolMessage {
  const o = messageToOpenAi(message)
  return {
    role: o.role, content: o.content, ...(o.name === undefined ? {} : { name: o.name }),
    ...(o.tool_call_id === undefined ? {} : { tool_call_id: o.tool_call_id }), ...(o.tool_calls === undefined ? {} : { tool_calls: o.tool_calls }),
  }
}

export const chatMessagesFromOpenAi = (messages: readonly OpenAiProtocolMessage[], options: OpenAiMessageConversionOptions = {}): ChatMessage[] =>
  messages.map(m => chatMessageFromOpenAi(m, options))
export const chatMessagesToOpenAi = (messages: readonly ChatMessage[]): OpenAiProtocolMessage[] => messages.map(chatMessageToOpenAi)

export const toolDefinitionFromOpenAi = (v: OpenAiToolDefinition): ToolDefinition => ({
  type: 'function', function: { name: v.function.name, description: v.function.description ?? '', parameters: v.function.parameters },
})
export const toolDefinitionToOpenAi = (v: ToolDefinition): OpenAiToolDefinition => ({
  type: 'function', function: { name: v.function.name, ...(v.function.description ? { description: v.function.description } : {}), parameters: v.function.parameters },
})
export const toolCallFromOpenAiProtocol = (v: OpenAiToolCall): ToolCall => toolCallFromOpenAi(v)
export const toolCallToOpenAiProtocol = (v: ToolCall): OpenAiToolCall => toolCallToOpenAi(v)

export function completionRequestFromOpenAi(request: OpenAiChatCompletionRequest, options: OpenAiMessageConversionOptions = {}): CompletionRequest {
  const tools = request.tools?.map(toolDefinitionFromOpenAi) ?? request.functions?.map(fn => toolDefinitionFromOpenAi({ type: 'function', function: fn }))
  const rawChoice = request.tool_choice ?? request.function_call
  const choice: ToolChoice | undefined = rawChoice === undefined ? undefined
    : rawChoice === 'auto' || rawChoice === 'none' ? rawChoice
    : rawChoice === 'required' ? 'any'
    : (() => { throw vErr('tool_choice', 'named function selection is not representable by the provider-neutral ToolChoice; apply it at the caller boundary', rawChoice) })()
  return {
    model: request.model, messages: chatMessagesFromOpenAi(request.messages, options),
    maxTokens: request.max_tokens, temperature: request.temperature, topK: request.top_k, topP: request.top_p,
    ...(request.stop === undefined ? {} : { stop: request.stop }), ...(tools === undefined ? {} : { tools }),
    ...(choice === undefined ? {} : { toolChoice: choice }),
  }
}

export function usageInfoFromTokenUsage(usage: TokenUsage | undefined, options: OpenAiUsageConversionOptions = {}): OpenAiUsageInfo {
  const prompt_tokens = usage?.inputTokens ?? 0, completion_tokens = usage?.outputTokens ?? 0
  return {
    prompt_tokens, completion_tokens, total_tokens: prompt_tokens + completion_tokens,
    tokens_per_second: finiteOpt(options.tokensPerSecond, 'tokensPerSecond', 0),
    processing_time: finiteOpt(options.processingTime, 'processingTime', 0),
  }
}

const makeResp = <O extends string, C>(object: O, prefix: string, input: { readonly id?: string; readonly created?: number; readonly model: string; readonly choices: readonly C[] }) => ({
  id: input.id !== undefined ? reqText(input.id, 'id') : `${prefix}${crypto.randomUUID().replaceAll('-', '')}`,
  object, created: respCreated(input.created), model: reqText(input.model, 'model'), choices: [...input.choices],
})

export const createOpenAiChatCompletionResponse = (i: OpenAiChatCompletionResponseInput): OpenAiChatCompletionResponse => ({ ...makeResp('chat.completion', 'chat-', i), usage: i.usage })
export const createOpenAiChatCompletionStreamResponse = (i: OpenAiChatCompletionStreamResponseInput): OpenAiChatCompletionStreamResponse => ({ ...makeResp('chat.completion.chunk', 'chat-', i), usage: i.usage })
export const createOpenAiCompletionResponse = (i: OpenAiCompletionResponseInput): OpenAiCompletionResponse => ({ ...makeResp('text_completion', 'cmpl-', i), usage: i.usage })
export const createOpenAiCompletionStreamResponse = (i: OpenAiCompletionStreamResponseInput): OpenAiCompletionStreamResponse => ({ ...makeResp('text_completion.chunk', 'cmpl-', i), ...(i.usage === undefined ? {} : { usage: i.usage }) })

function parseFnDef(value: unknown): OpenAiFunctionDefinition {
  const fn = rec(value, 'function'), description = optText(fn.description, 'function.description'), parameters = fn.parameters ?? {}
  if (!isRecord(parameters)) throw vErr('function.parameters', 'must be an object', parameters)
  return { name: reqText(fn.name, 'function.name'), parameters: { ...parameters }, ...(description === undefined ? {} : { description }) }
}
function parseToolDef(value: unknown): OpenAiToolDefinition {
  const tool = rec(value, 'tool')
  if (tool.type !== 'function') throw vErr('tool.type', 'must equal "function"', tool.type)
  return { type: 'function', function: parseFnDef(tool.function) }
}
function parseOpenAiToolCall(value: unknown): OpenAiToolCall {
  const call = rec(value, 'tool_call')
  if (call.type !== undefined && call.type !== 'function') throw vErr('tool_call.type', 'must equal "function"', call.type)
  const fn = rec(call.function, 'tool_call.function'), args = fn.arguments
  let serialized: string
  if (typeof args === 'string') serialized = args
  else if (isRecord(args)) { try { serialized = JSON.stringify(args) } catch { throw vErr('tool_call.function.arguments', 'must be JSON serializable', args) } }
  else throw vErr('tool_call.function.arguments', 'must be a JSON string or object', args)
  return { id: reqText(call.id, 'tool_call.id'), type: 'function', function: { name: reqText(fn.name, 'tool_call.function.name'), arguments: serialized } }
}
function optLegacyFn(v: unknown, f: string): OpenAiLegacyFunctionCall | undefined {
  if (v == null) return undefined
  const call = rec(v, f), name = optText(call.name, `${f}.name`), args = call.arguments
  if (args !== undefined && typeof args !== 'string') throw vErr(`${f}.arguments`, 'must be a string', args)
  return { ...(name === undefined ? {} : { name }), ...(args === undefined ? {} : { arguments: args }) }
}
function canonicalContent(content: OpenAiMessageContent, field: string, emptyWhenNull: boolean): MessageContent {
  if (content === null) { if (emptyWhenNull) return ''; throw vErr(field, 'must be provided', content) }
  if (typeof content === 'string') return content
  return content.map((part, i): ContentPart => {
    const f = `${field}[${i}]`, raw = rec(part, f), type = reqText(raw.type, `${f}.type`)
    if (type === 'text') return { type, text: reqText(raw.text, `${f}.text`) }
    if (type !== 'image_url') throw vErr(`${f}.type`, 'must equal "text" or "image_url" for the neutral runtime', type)
    const img = rec(raw.image_url, `${f}.image_url`), detail = optText(img.detail, `${f}.image_url.detail`)
    if (detail !== undefined && detail !== 'auto' && detail !== 'high' && detail !== 'low') throw vErr(`${f}.image_url.detail`, 'must be auto, high, or low', detail)
    return { type, image_url: { url: reqText(img.url, `${f}.image_url.url`), ...(detail === undefined ? {} : { detail }) } }
  })
}
function optFnSel(v: unknown, f: string): OpenAiFunctionSelection | undefined {
  if (v == null) return undefined
  if (typeof v === 'string') return v
  if (!isRecord(v)) throw vErr(f, 'must be a string or an object', v)
  return { ...v }
}
function optStop(v: unknown, f: string): readonly string[] | undefined {
  if (v == null) return undefined
  if (typeof v === 'string') return [v]
  if (!Array.isArray(v) || v.some(i => typeof i !== 'string')) throw vErr(f, 'must be a string or an array of strings', v)
  return [...v]
}
function optLogitBias(v: unknown, f: string): Readonly<Record<string, number>> | undefined {
  if (v == null) return undefined
  const out: Record<string, number> = {}
  for (const [k, e] of Object.entries(rec(v, f))) { if (typeof e !== 'number' || !Number.isFinite(e)) throw vErr(`${f}.${k}`, 'must be a finite number', e); out[k] = e }
  return out
}
function optTemplateArgs(v: unknown, f: string): Readonly<Record<string, boolean | number | string>> | undefined {
  if (v == null) return undefined
  const out: Record<string, boolean | number | string> = {}
  for (const [k, e] of Object.entries(rec(v, f))) {
    if (typeof e !== 'boolean' && typeof e !== 'number' && typeof e !== 'string') throw vErr(`${f}.${k}`, 'must be a boolean, number, or string', e)
    out[k] = e
  }
  return out
}
function intArr(v: unknown, f: string): number[] {
  if (v == null) return []
  if (!Array.isArray(v) || v.some(i => typeof i !== 'number' || !Number.isInteger(i))) throw vErr(f, 'must be an array of integers', v)
  return [...v]
}
function intInRange(v: unknown, f: string, fb: number, min: number, max = Number.MAX_SAFE_INTEGER): number {
  if (v == null) return fb
  if (typeof v !== 'number' || !Number.isInteger(v) || v < min || v > max) throw vErr(f, `must be an integer between ${min} and ${max}`, v)
  return v
}
function finiteNum(v: unknown, f: string, fb: number): number {
  if (v == null) return fb
  if (typeof v !== 'number' || !Number.isFinite(v)) throw vErr(f, 'must be a finite number', v)
  return v
}
function finiteOpt(v: number | undefined, f: string, fb: number): number {
  if (v === undefined) return fb
  if (!Number.isFinite(v)) throw vErr(f, 'must be a finite number', v)
  return v
}
function boolVal(v: unknown, f: string, fb: boolean): boolean {
  if (v == null) return fb
  if (typeof v !== 'boolean') throw vErr(f, 'must be a boolean', v)
  return v
}
function respCreated(v: number | undefined): number {
  if (v === undefined) return Math.floor(Date.now() / 1_000)
  if (!Number.isInteger(v) || v < 0) throw vErr('created', 'must be a non-negative integer', v)
  return v
}
function extractExt(r: Readonly<Record<string, unknown>>, fields: ReadonlySet<string>): Readonly<Record<string, unknown>> {
  const out: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(r)) if (!fields.has(k)) out[k] = v
  return out
}
