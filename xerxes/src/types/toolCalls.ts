// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import { isRecord } from '../core/parse.js'

export type JsonPrimitive = boolean | null | number | string
export type JsonValue = JsonPrimitive | JsonValue[] | { [key: string]: JsonValue }
export type JsonObject = { [key: string]: JsonValue }
export type JsonSchema = Readonly<Record<string, unknown>>

export interface FunctionDefinition { readonly name: string; readonly description: string; readonly parameters: JsonSchema }
export interface ToolDefinition {
  readonly constrainedSampling?: false | { readonly type: 'grammar'; readonly variants: Partial<Record<'openai_lark' | 'openai_regex', string>> }
  readonly type: 'function'; readonly function: FunctionDefinition
}
export type ToolChoice = 'any' | 'auto' | 'none'
export interface FunctionCall { readonly name: string; readonly arguments: JsonObject }
export interface ToolCall {
  readonly id: string; readonly type: 'function'; readonly function: FunctionCall
  /**
   * Set by provider adapters when the final argument text could not be parsed as
   * a JSON object (reason plus a ≤120-char excerpt). The call must be answered
   * with this error, never run. Harness-only: wire serializers never emit it.
   */
  readonly argumentsError?: string
}
export interface OpenAiToolCall { readonly id: string; readonly type: 'function'; readonly function: { readonly name: string; readonly arguments: string } }
export interface OpenAiCustomToolCall { readonly id: string; readonly type: 'custom'; readonly custom: { readonly name: string; readonly input: string } }

export const isJsonObject = (value: unknown): value is JsonObject => isRecord(value)

export function parseToolArguments(value: string | JsonObject | undefined): JsonObject {
  if (value === undefined || value === '') return {}
  if (isJsonObject(value)) return value
  try {
    const parsed: unknown = JSON.parse(value)
    if (!isJsonObject(parsed)) throw new ValidationError('arguments', 'must decode to a JSON object', value)
    return parsed
  } catch (error) {
    if (error instanceof ValidationError) throw error
    throw new ValidationError('arguments', 'must be valid JSON', value)
  }
}

export function toolCallFromOpenAi(value: OpenAiToolCall): ToolCall {
  if (!value.id || !value.function?.name) throw new ValidationError('tool_call', 'must include id and function name', value as unknown as JsonObject)
  return { id: value.id, type: 'function', function: { name: value.function.name, arguments: parseToolArguments(value.function.arguments) } }
}

export const toolCallToOpenAi = (value: ToolCall): OpenAiToolCall => ({
  id: value.id, type: 'function', function: { name: value.function.name, arguments: JSON.stringify(value.function.arguments) },
})

export function toolCallToOpenAiCustom(value: ToolCall, inputProperty: string): OpenAiCustomToolCall {
  const input = value.function.arguments[inputProperty]
  if (typeof input !== 'string') {
    throw new ValidationError('tool_call', `grammar tool call "${value.function.name}" requires argument "${inputProperty}" to be a string`, value.function.arguments)
  }
  return { id: value.id, type: 'custom', custom: { name: value.function.name, input } }
}

export const toolDefinitionToOpenAi = (value: ToolDefinition): ToolDefinition => value
