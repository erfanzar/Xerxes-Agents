// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { parseLlamaToolCalls, parseXmlToolCalls } from './common.js'
import { parseDeepSeekV3ToolCalls, parseDeepSeekV31ToolCalls } from './deepseek.js'
import { parseGlm45ToolCalls, parseGlm47ToolCalls } from './glm.js'
import { parseKimiK2ToolCalls } from './kimi.js'
import { parseLongCatToolCalls } from './longcat.js'
import { parseMistralToolCalls } from './mistral.js'
import { parseQwen3CoderToolCalls, parseQwenToolCalls } from './qwen.js'
import { createToolCallParser, type ParsedToolCall, type ToolCallParserName, type ToolCallTextParser } from './types.js'

export * from './common.js'
export * from './deepseek.js'
export * from './glm.js'
export * from './kimi.js'
export * from './longcat.js'
export * from './mistral.js'
export * from './qwen.js'
export * from './types.js'

export const TOOL_CALL_PARSER_REGISTRY: Readonly<Record<ToolCallParserName, ToolCallTextParser>> = Object.freeze({
  xml_tool_call: createToolCallParser('xml_tool_call', parseXmlToolCalls),
  llama: createToolCallParser('llama', parseLlamaToolCalls),
  mistral: createToolCallParser('mistral', parseMistralToolCalls),
  qwen: createToolCallParser('qwen', parseQwenToolCalls),
  qwen3_coder: createToolCallParser('qwen3_coder', parseQwen3CoderToolCalls),
  deepseek_v3: createToolCallParser('deepseek_v3', parseDeepSeekV3ToolCalls),
  deepseek_v3_1: createToolCallParser('deepseek_v3_1', parseDeepSeekV31ToolCalls),
  glm45: createToolCallParser('glm45', parseGlm45ToolCalls),
  glm47: createToolCallParser('glm47', parseGlm47ToolCalls),
  kimi_k2: createToolCallParser('kimi_k2', parseKimiK2ToolCalls),
  longcat: createToolCallParser('longcat', parseLongCatToolCalls),
})

const FORMAT_RULES: ReadonlyArray<readonly [readonly string[], ToolCallParserName]> = [
  [['hermes'], 'xml_tool_call'],
  [['llama', 'llama-3'], 'llama'],
  [['mistral', 'mixtral'], 'mistral'],
  [['qwen3-coder', 'qwen-coder'], 'qwen3_coder'],
  [['qwen'], 'qwen'],
  [['deepseek-v3.1', 'deepseek-v3-1'], 'deepseek_v3_1'],
  [['deepseek'], 'deepseek_v3'],
  [['glm-4.7', 'glm47'], 'glm47'],
  [['glm-4.5', 'glm45'], 'glm45'],
  [['kimi-k2', 'kimi'], 'kimi_k2'],
  [['longcat'], 'longcat'],
]

export function getToolCallParser(name: string): ToolCallTextParser | undefined {
  return Object.hasOwn(TOOL_CALL_PARSER_REGISTRY, name) ? TOOL_CALL_PARSER_REGISTRY[name as ToolCallParserName] : undefined
}

export function detectToolCallFormat(model: string): ToolCallParserName | undefined {
  const norm = model.toLowerCase()
  for (const [tokens, format] of FORMAT_RULES) {
    if (tokens.some(t => norm.includes(t))) return format
  }
  return undefined
}

export function parseToolCallsForModel(model: string, text: string): ParsedToolCall[] {
  const format = detectToolCallFormat(model)
  return format ? TOOL_CALL_PARSER_REGISTRY[format].parse(text) : []
}
