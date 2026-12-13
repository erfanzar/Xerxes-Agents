// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isJsonObject } from '../../types/toolCalls.js'
import { assertParserText, decodeJsonCompositeAt, skipWhitespace, stringFromJson } from './common.js'
import type { ParsedToolCall } from './types.js'

export function parseMistralToolCalls(text: string): ParsedToolCall[] {
  assertParserText(text)
  const marker = text.indexOf('[TOOL_CALLS]')
  if (marker < 0) return []
  const decoded = decodeJsonCompositeAt(text, skipWhitespace(text, marker + '[TOOL_CALLS]'.length))
  if (!decoded || !Array.isArray(decoded.value)) return []
  const calls: ParsedToolCall[] = []
  for (const entry of decoded.value) {
    if (!isJsonObject(entry) || !entry.name) continue
    const args = entry.arguments || entry.parameters || {}
    calls.push({ name: String(entry.name), arguments: isJsonObject(args) ? args : {}, rawId: stringFromJson(entry.id) })
  }
  return calls
}
