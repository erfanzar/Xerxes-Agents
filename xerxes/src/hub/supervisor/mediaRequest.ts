// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ChatMessage } from '../../types/messages.js'
import type { ToolDefinition } from '../../types/toolCalls.js'
import { HUB_LIMITS } from '../protocol.js'
import { fenceUntrusted } from './digests.js'

// Both model routes cap the JSON request at 1 MiB. Allow for the fields added
// downstream, even if profile (512), model (512) and effort (64) all need JSON escapes.
const BODY_BYTES = HUB_LIMITS.maxFrameBytes - 8192
const bytes = (value: unknown) => Buffer.byteLength(JSON.stringify(value))

/** Preserve every admitted image, the current prompt and all call/result pairs. */
export function fitMediaMessages(system: string, tools: readonly ToolDefinition[], messages: readonly ChatMessage[], historyCount: number) {
  if (!messages.some(m => Array.isArray(m.content) && m.content.some(p => p.type === 'image_url'))) return messages
  let excess = bytes({ system, tools, messages }) - BODY_BYTES
  if (excess <= 0) return messages
  // Only the leading thread history is disposable. The runner orders the
  // current owner message last, before notebook data and this turn's tools.
  let start = 0
  while (excess > 0 && start < historyCount) excess -= bytes(messages[start++]) + 1
  const fitted = messages.slice(start)
  for (const [i, m] of fitted.entries()) {
    if (excess <= 0) break
    if (m.role !== 'tool' || m.content.length <= 512) continue
    const body = m.content.indexOf('\n') + 1
    const content = fenceUntrusted(`tool_result.${m.name}`, m.content.slice(body, body + 160) + '\n[Result shortened to fit the image request.]')
    excess -= bytes(m.content) - bytes(content)
    fitted[i] = { ...m, content }
  }
  if (excess > 0) throw new Error('The prompt and tool calls leave too little room for these images. Try a shorter prompt or fewer frames.')
  return fitted
}
