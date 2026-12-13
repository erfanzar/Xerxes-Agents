// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../../core/errors.js'
import { deterministicToolCallId } from '../toolCallIds.js'
import { isJsonObject, type JsonObject, type ToolCall } from '../../types/toolCalls.js'

export type ToolCallParserName =
  | 'deepseek_v3' | 'deepseek_v3_1' | 'glm45' | 'glm47' | 'kimi_k2'
  | 'llama' | 'longcat' | 'mistral' | 'qwen' | 'qwen3_coder' | 'xml_tool_call'

export interface ParsedToolCall { readonly arguments: JsonObject; readonly name: string; readonly rawId: string }
export interface ToolCallTextParser { readonly name: ToolCallParserName; readonly parse: (text: string) => ParsedToolCall[] }

export const createToolCallParser = (name: ToolCallParserName, parse: (text: string) => ParsedToolCall[]): ToolCallTextParser =>
  Object.freeze({ name, parse })

export function normalizeParsedToolCalls(calls: readonly ParsedToolCall[]): ToolCall[] {
  const seen = new Map<string, number>()
  return calls.map((candidate, i) => {
    if (!isJsonObject(candidate)) throw new ValidationError(`parsedToolCalls[${i}]`, 'must be an object', candidate)
    if (typeof candidate.name !== 'string' || !candidate.name.trim()) throw new ValidationError(`parsedToolCalls[${i}].name`, 'must be a non-empty string', candidate.name)
    if (!isJsonObject(candidate.arguments)) throw new ValidationError(`parsedToolCalls[${i}].arguments`, 'must be a JSON object', candidate.arguments)
    if (typeof candidate.rawId !== 'string') throw new ValidationError(`parsedToolCalls[${i}].rawId`, 'must be a string', candidate.rawId)
    const name = candidate.name.trim()
    let id = candidate.rawId.trim()
    if (!id) {
      const gen = deterministicToolCallId(name, candidate.arguments)
      const count = seen.get(gen) ?? 0
      seen.set(gen, count + 1)
      id = count === 0 ? gen : `${gen}#${count + 1}`
    }
    return { id, type: 'function', function: { name, arguments: candidate.arguments } }
  })
}
