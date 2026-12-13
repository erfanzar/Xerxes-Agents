// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'

export type WireRecord = Readonly<Record<string, unknown>>
export type WireEventName = 'approval_request' | 'notification' | 'status_update' | 'text_part' | 'think_part' | 'tool_call' | 'tool_result'

export const WIRE_EVENT_NAME_BY_INTERNAL: Readonly<Record<WireEventName, string>> = Object.freeze({
  text_part: 'TextPart',
  think_part: 'ThinkPart',
  tool_call: 'ToolCall',
  approval_request: 'ApprovalRequest',
  tool_result: 'ToolResult',
  status_update: 'StatusUpdate',
  notification: 'Notification',
})

const INTERNAL_WIRE_EVENT_NAME_BY_KIMI: Readonly<Record<string, WireEventName>> = Object.freeze(
  Object.fromEntries(Object.entries(WIRE_EVENT_NAME_BY_INTERNAL).map(([k, v]) => [v, k as WireEventName])),
)

export interface WireEvent<Name extends WireEventName, Payload extends WireRecord> {
  readonly event_type: Name
  readonly payload: Payload
}
export interface TextPartPayload extends WireRecord { readonly text: string }
export interface ThinkPartPayload extends WireRecord { readonly think: string }
export interface ToolCallPayload extends WireRecord {
  readonly arguments: string | null
  readonly id: string
  readonly name: string
  readonly tool_call_id?: string
}
export interface ApprovalRequestPayload extends WireRecord {
  readonly action: string
  readonly description: string
  readonly id?: string
  readonly inputs?: WireRecord
  readonly name?: string
  readonly request_id?: string
  readonly tool_call_id?: string
  readonly tool_name?: string
}
export interface ToolResultPayload extends WireRecord {
  readonly display_blocks: readonly WireRecord[]
  readonly duration_ms: number
  readonly permitted?: boolean
  readonly result?: string
  readonly return_value?: string
  readonly tool_call_id: string
}
export interface StatusUpdatePayload extends WireRecord {
  readonly cache_hit_rate?: number
  readonly context_tokens?: number
  readonly llm_duration_ms?: number
  readonly max_context?: number
  readonly mcp_status?: WireRecord
  readonly mode?: string
  readonly model?: string
  readonly plan_mode?: boolean
  readonly reasoning_effort?: string
  readonly tokens_per_second?: number
  readonly ttft_ms?: number
  readonly usage?: WireRecord
}
export interface NotificationPayload extends WireRecord {
  readonly body?: string
  readonly level?: string
  readonly message?: string
  readonly payload?: WireRecord
  readonly severity?: string
  readonly title?: string
}

export type TextPart = WireEvent<'text_part', TextPartPayload>
export type ThinkPart = WireEvent<'think_part', ThinkPartPayload>
export type ToolCall = WireEvent<'tool_call', ToolCallPayload>
export type ApprovalRequest = WireEvent<'approval_request', ApprovalRequestPayload>
export type ToolResult = WireEvent<'tool_result', ToolResultPayload>
export type StatusUpdate = WireEvent<'status_update', StatusUpdatePayload>
export type Notification = WireEvent<'notification', NotificationPayload>
export type KnownWireEvent = ApprovalRequest | Notification | StatusUpdate | TextPart | ThinkPart | ToolCall | ToolResult
export interface GenericWireEvent { readonly event_type: 'generic'; readonly raw: WireRecord }
export type WireEventType = GenericWireEvent | KnownWireEvent
export interface WireEventEnvelope { readonly payload: WireRecord; readonly type: string }
export interface JSONRPCEventMessage { readonly jsonrpc: '2.0'; readonly method: 'event'; readonly params: WireEventEnvelope }

export class WireEventValidationError extends ValidationError {}

export const toKimiEventName = (eventType: string): string => WIRE_EVENT_NAME_BY_INTERNAL[eventType as WireEventName] ?? eventType
export const toInternalEventName = (eventType: string): string => INTERNAL_WIRE_EVENT_NAME_BY_KIMI[eventType] ?? eventType

export function eventFromDict(value: unknown): WireEventType {
  const record = readRecord(value, 'event')
  if (typeof record.type !== 'string') return { event_type: 'generic', raw: record }
  const eventType = toInternalEventName(record.type)
  if (!Object.hasOwn(WIRE_EVENT_NAME_BY_INTERNAL, eventType)) return { event_type: 'generic', raw: record }
  const envelope = Object.hasOwn(record, 'payload') && isRecord(record.payload) && Object.keys(record).every(k => k === 'type' || k === 'payload')
  const payload = envelope ? readRecord(record.payload, 'event.payload') : (() => { const { type: _t, ...rest } = record; return rest })()
  return createWireEvent(eventType as WireEventName, payload)
}

export function createWireEvent<Name extends WireEventName>(eventType: Name, value: unknown): Extract<KnownWireEvent, { event_type: Name }> {
  return validatePayload(eventType, readRecord(value, `${eventType}.payload`)) as Extract<KnownWireEvent, { event_type: Name }>
}

export function eventToDict(event: WireEventType): WireEventEnvelope {
  return event.event_type === 'generic'
    ? { type: 'generic', payload: { raw: event.raw } }
    : { type: toKimiEventName(event.event_type), payload: { ...event.payload } }
}

export const jsonRpcEventMessage = (event: WireEventType): JSONRPCEventMessage => ({ jsonrpc: '2.0', method: 'event', params: eventToDict(event) })

export function eventFromJsonRpcMessage(value: unknown): WireEventType {
  const msg = readRecord(value, 'jsonRpcEvent')
  if (msg.jsonrpc !== '2.0') throw new WireEventValidationError('jsonrpc', 'must equal "2.0"', msg.jsonrpc)
  if (msg.method !== 'event') throw new WireEventValidationError('method', 'must equal "event"', msg.method)
  return eventFromDict(readRecord(msg.params, 'params'))
}

function validatePayload(eventType: WireEventName, payload: WireRecord): KnownWireEvent {
  switch (eventType) {
    case 'text_part':
      return { event_type: eventType, payload: { ...payload, text: reqText(payload, 'text') } }
    case 'think_part':
      return { event_type: eventType, payload: { ...payload, think: reqText(payload, 'think') } }
    case 'tool_call': {
      const args = payload.arguments
      if (args !== null && typeof args !== 'string') throw new WireEventValidationError('arguments', 'must be a string or null', args)
      const toolCallId = optText(payload, 'tool_call_id')
      return { event_type: eventType, payload: { ...payload, id: reqText(payload, 'id'), name: reqText(payload, 'name'), arguments: args, ...(toolCallId === undefined ? {} : { tool_call_id: toolCallId }) } }
    }
    case 'approval_request': {
      const id = optText(payload, 'id')
      const requestId = optText(payload, 'request_id')
      if (!id && !requestId) throw new WireEventValidationError('approval_request.id', 'must provide id or request_id', payload)
      const inputs = payload.inputs === undefined ? undefined : readRecord(payload.inputs, 'inputs')
      return {
        event_type: eventType,
        payload: {
          ...payload,
          action: reqText(payload, 'action'),
          description: reqText(payload, 'description'),
          ...(id === undefined ? {} : { id }),
          ...(requestId === undefined ? {} : { request_id: requestId }),
          ...optTextMap(payload, ['tool_call_id', 'name', 'tool_name']),
          ...(inputs === undefined ? {} : { inputs }),
        },
      }
    }
    case 'tool_result': {
      const blocks = payload.display_blocks
      if (!Array.isArray(blocks)) throw new WireEventValidationError('display_blocks', 'must be an array of objects', blocks)
      const permitted = optBool(payload, 'permitted')
      return {
        event_type: eventType,
        payload: {
          ...payload,
          tool_call_id: reqText(payload, 'tool_call_id'),
          duration_ms: reqNum(payload, 'duration_ms'),
          display_blocks: blocks.map((b, i) => readRecord(b, `display_blocks[${i}]`)),
          ...optTextMap(payload, ['return_value', 'result']),
          ...(permitted === undefined ? {} : { permitted }),
        },
      }
    }
    case 'status_update':
      for (const f of ['model', 'mode', 'reasoning_effort']) optText(payload, f)
      for (const f of ['cache_hit_rate', 'context_tokens', 'llm_duration_ms', 'max_context', 'tokens_per_second', 'ttft_ms']) {
        if (payload[f] !== undefined) reqNum(payload, f)
      }
      optBool(payload, 'plan_mode')
      for (const f of ['mcp_status', 'usage']) if (payload[f] !== undefined) readRecord(payload[f], f)
      return { event_type: eventType, payload: { ...payload } }
    case 'notification':
      for (const f of ['level', 'message', 'severity', 'title', 'body']) optText(payload, f)
      if (payload.payload !== undefined) readRecord(payload.payload, 'payload')
      return { event_type: eventType, payload: { ...payload } }
  }
}

function reqText(p: WireRecord, f: string): string {
  const v = p[f]
  if (typeof v !== 'string') throw new WireEventValidationError(f, 'must be a string', v)
  return v
}
function optText(p: WireRecord, f: string): string | undefined {
  const v = p[f]
  if (v === undefined) return undefined
  if (typeof v !== 'string') throw new WireEventValidationError(f, 'must be a string', v)
  return v
}
function optTextMap(p: WireRecord, fields: readonly string[]): Record<string, string> {
  const out: Record<string, string> = {}
  for (const f of fields) { const v = optText(p, f); if (v !== undefined) out[f] = v }
  return out
}
function reqNum(p: WireRecord, f: string): number {
  const v = p[f]
  if (typeof v !== 'number' || !Number.isFinite(v)) throw new WireEventValidationError(f, 'must be a finite number', v)
  return v
}
function optBool(p: WireRecord, f: string): boolean | undefined {
  const v = p[f]
  if (v === undefined) return undefined
  if (typeof v !== 'boolean') throw new WireEventValidationError(f, 'must be a boolean', v)
  return v
}
function readRecord(value: unknown, field: string): WireRecord {
  if (!isRecord(value)) throw new WireEventValidationError(field, 'must be an object', value)
  return { ...value }
}
const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
