// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'
import type { StreamEvent } from '../streaming/events.js'
import { safeJsonStringify } from './shared.js'
import type { AcpWireEvent } from './types.js'

/** Event kinds exposed by Xerxes' Agent Client Protocol adapter. */
export enum AcpEventKind {
  TEXT_DELTA = 'text_delta',
  THINKING_DELTA = 'thinking_delta',
  TOOL_CALL_START = 'tool_call_start',
  TOOL_CALL_END = 'tool_call_end',
  PERMISSION_REQUEST = 'permission_request',
  TURN_END = 'turn_end',
  USAGE_UPDATE = 'usage_update',
  SKILL_SUGGESTION = 'skill_suggestion',
  UNKNOWN = 'unknown',
}

/** A tagged ACP event with its payload separated for convenient in-process use. */
export class AcpEvent {
  constructor(
    readonly kind: AcpEventKind,
    readonly payload: Readonly<Record<string, unknown>> = {},
  ) {}

  toWire(): AcpWireEvent { return { kind: this.kind, ...this.payload } }
}

/** Convert a portable streaming-loop event into the ACP event vocabulary. */
export function toAcpEvent(event: StreamEvent | unknown): AcpEvent {
  if (!isRecord(event) || typeof event.type !== 'string') {
    return new AcpEvent(AcpEventKind.UNKNOWN, { repr: safeJsonStringify(event, String(event)) })
  }
  const ev = event as StreamEvent
  switch (ev.type) {
    case 'usage_update':
      return new AcpEvent(AcpEventKind.USAGE_UPDATE, {
        model: ev.model, input_tokens: ev.cumulative.inputTokens, output_tokens: ev.cumulative.outputTokens,
        ...(ev.cumulative.cacheReadTokens === undefined ? {} : { cache_read_tokens: ev.cumulative.cacheReadTokens }),
        ...(ev.cumulative.cacheCreationTokens === undefined ? {} : { cache_creation_tokens: ev.cumulative.cacheCreationTokens }),
      })
    case 'text': return new AcpEvent(AcpEventKind.TEXT_DELTA, { text: ev.text })
    case 'thinking': return new AcpEvent(AcpEventKind.THINKING_DELTA, { text: ev.text })
    case 'tool_start':
      return new AcpEvent(AcpEventKind.TOOL_CALL_START, { name: ev.call.function.name, inputs: ev.call.function.arguments, tool_call_id: ev.call.id })
    case 'tool_end':
      return new AcpEvent(AcpEventKind.TOOL_CALL_END, { name: ev.result.name, result: ev.result.result, permitted: ev.result.permitted, tool_call_id: ev.result.toolCallId, duration_ms: ev.result.durationMs })
    case 'permission_request':
      return new AcpEvent(AcpEventKind.PERMISSION_REQUEST, { tool_name: ev.request.toolCall.function.name, description: ev.request.description, inputs: ev.request.inputs })
    case 'turn_done':
      return new AcpEvent(AcpEventKind.TURN_END, {
        input_tokens: ev.usage.inputTokens, output_tokens: ev.usage.outputTokens, tool_calls_count: ev.toolCallsCount, model: ev.model,
        cache_read_tokens: ev.usage.cacheReadTokens ?? 0, cache_creation_tokens: ev.usage.cacheCreationTokens ?? 0,
      })
    case 'skill_suggestion':
      return new AcpEvent(AcpEventKind.SKILL_SUGGESTION, { skill_name: ev.skillName, description: ev.description })
    default:
      return new AcpEvent(AcpEventKind.UNKNOWN, { repr: safeJsonStringify(ev, String(ev)), type: ev.type })
  }
}
