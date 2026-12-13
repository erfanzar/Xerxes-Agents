// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { daemonEvent, type DaemonEventFrame, type JsonRpcPayload } from '../protocol/jsonRpc.js'

export type WireEventNameStyle = 'daemon' | 'kimi'
export interface WireRequestFrame {
  readonly id: string; readonly jsonrpc: '2.0'; readonly method: 'request'
  readonly params: { readonly payload: JsonRpcPayload; readonly type: string }
}
export type BridgeWireFrame = DaemonEventFrame | WireRequestFrame
export interface WireEventSink { emit(frame: BridgeWireFrame): void }
export type WireIdFactory = () => string
export interface WireEventEmitterOptions {
  readonly eventNameStyle?: WireEventNameStyle; readonly idFactory: WireIdFactory
  readonly sink: WireEventSink; readonly subagentPreviewChars?: number
}
export interface WireNotification {
  readonly body: string; readonly category: string; readonly id: string
  readonly payload?: JsonRpcPayload; readonly severity: string; readonly title: string; readonly type: string
}
export interface WireToolResult { readonly durationMs?: number; readonly permitted?: boolean; readonly returnValue: string; readonly toolCallId?: string }
export type SubagentSummaryEvent = 'agent_spawn' | 'agent_text' | 'agent_thinking' | 'agent_tool_start' | 'agent_tool_end' | 'agent_done'
export type SubagentSummaryData = Readonly<Record<string, unknown>>

const DEFAULT_SUBAGENT_PREVIEW_CHARS = 100
const SUBAGENT_EVENTS = new Set<string>(['agent_spawn', 'agent_text', 'agent_thinking', 'agent_tool_start', 'agent_tool_end', 'agent_done'])
const KIMI_EVENT_NAME_BY_INTERNAL: Readonly<Record<string, string>> = Object.freeze({
  init_done: 'InitDone', turn_begin: 'TurnBegin', turn_end: 'TurnEnd',
  step_begin: 'StepBegin', step_end: 'StepEnd', step_interrupted: 'StepInterrupted',
  steer_input: 'SteerInput', compaction_begin: 'CompactionBegin', compaction_end: 'CompactionEnd',
  hook_triggered: 'HookTriggered', hook_resolved: 'HookResolved',
  mcp_loading_begin: 'MCPLoadingBegin', mcp_loading_end: 'MCPLoadingEnd',
  btw_begin: 'BtwBegin', btw_end: 'BtwEnd',
  text_part: 'TextPart', think_part: 'ThinkPart',
  image_url_part: 'ImageURLPart', audio_url_part: 'AudioURLPart', video_url_part: 'VideoURLPart',
  tool_call: 'ToolCall', tool_call_part: 'ToolCallPart', tool_result: 'ToolResult',
  tool_call_request: 'ToolCallRequest', approval_request: 'ApprovalRequest', approval_response: 'ApprovalResponse',
  question_request: 'QuestionRequest', question_response: 'QuestionResponse',
  status_update: 'StatusUpdate', notification: 'Notification', plan_display: 'PlanDisplay', subagent_event: 'SubagentEvent',
})
const INTERNAL_EVENT_NAME_BY_KIMI: Readonly<Record<string, string>> = Object.freeze(
  Object.fromEntries(Object.entries(KIMI_EVENT_NAME_BY_INTERNAL).map(([k, v]) => [v, k])),
)

export const toKimiWireEventName = (eventType: string): string => KIMI_EVENT_NAME_BY_INTERNAL[eventType] ?? eventType
export const toDaemonWireEventName = (eventType: string): string => INTERNAL_EVENT_NAME_BY_KIMI[eventType] ?? eventType
export const wireEventFrame = (eventType: string, payload: JsonRpcPayload, style: WireEventNameStyle = 'daemon'): DaemonEventFrame =>
  daemonEvent(wireEventName(eventType, style), payload)
export const wireRequestFrame = (requestId: string, requestType: string, payload: JsonRpcPayload, style: WireEventNameStyle = 'daemon'): WireRequestFrame =>
  ({ id: requiredText(requestId, 'requestId'), jsonrpc: '2.0', method: 'request', params: { payload, type: wireEventName(requestType, style) } })

export class WireEventSerializationError extends Error {
  constructor(message: string) { super(`Wire frame serialization failed: ${message}`); this.name = 'WireEventSerializationError' }
}

export const serializeWireFrame = (frame: BridgeWireFrame): string => strictJson(frame, 'frame is not JSON serializable')

export class WireEventEmitter {
  private currentToolCallId = ''
  private readonly eventNameStyle: WireEventNameStyle
  private readonly idFactory: WireIdFactory
  private readonly sink: WireEventSink
  private readonly subagentParentTool = new Map<string, string>()
  private readonly subagentPreviewChars: number
  private readonly subagentBuffers = { text: new Map<string, string>(), thinking: new Map<string, string>() }
  private readonly subagentToolIdFifo = new Map<string, string[]>()
  private stepCount = 0
  private suppressBuffer = ''
  private suppressingFunctionTag = false

  constructor(options: WireEventEmitterOptions) {
    this.sink = options.sink
    this.idFactory = options.idFactory
    this.eventNameStyle = options.eventNameStyle ?? 'daemon'
    const chars = options.subagentPreviewChars
    if (chars !== undefined && (!Number.isSafeInteger(chars) || chars <= 0)) throw new TypeError('subagentPreviewChars must be a positive safe integer')
    this.subagentPreviewChars = chars ?? DEFAULT_SUBAGENT_PREVIEW_CHARS
  }

  get activeToolCallId(): string { return this.currentToolCallId }
  get currentStep(): number { return this.stepCount }
  emitEvent(eventType: string, payload: JsonRpcPayload): void { this.sink.emit(wireEventFrame(requiredText(eventType, 'eventType'), payload, this.eventNameStyle)) }
  emitRequest(requestId: string, requestType: string, payload: JsonRpcPayload): void { this.sink.emit(wireRequestFrame(requestId, requestType, payload, this.eventNameStyle)) }
  emitToolArgsPart(argumentsPart: string): void { this.emitEvent('tool_call_part', { arguments_part: argumentsPart }) }
  emitThink(thinking: string): void { this.emitEvent('think_part', { think: thinking }) }
  emitTurnBegin(userInput: string): void { this.stepCount = 0; this.emitEvent('turn_begin', { user_input: [{ type: 'text', text: userInput }] }) }
  emitTurnEnd(): void { this.emitEvent('turn_end', {}) }
  emitStepBegin(step: number): void { this.stepCount = step; this.emitEvent('step_begin', { n: step }) }
  emitCompactionBegin(): void { this.emitEvent('compaction_begin', {}) }
  emitCompactionEnd(): void { this.emitEvent('compaction_end', {}) }
  emitInitDone(payload: JsonRpcPayload): void { this.emitEvent('init_done', payload) }
  emitStatus(payload: JsonRpcPayload): void { this.emitEvent('status_update', payload) }

  emitToolStart(toolCallId: string, name: string, arguments_: JsonRpcPayload): string {
    const id = toolCallId.trim() || this.generatedId('call_')
    this.currentToolCallId = id
    this.emitEvent('tool_call', { id, name, arguments: strictJson(arguments_, 'arguments are not JSON serializable') })
    return id
  }

  emitToolResult(result: WireToolResult): void {
    this.emitEvent('tool_result', {
      tool_call_id: result.toolCallId?.trim() || this.currentToolCallId,
      return_value: result.returnValue,
      duration_ms: typeof result.durationMs === 'number' && Number.isFinite(result.durationMs) ? result.durationMs : 0,
      display_blocks: [],
    })
  }

  emitNotification(n: WireNotification): void {
    this.emitEvent('notification', {
      id: requiredText(n.id, 'notification.id'), category: n.category, type: n.type,
      severity: n.severity, title: n.title, body: n.body, payload: n.payload ?? {},
    })
  }

  emitPermissionRequest(toolCallId: string, name: string, description: string): string {
    const id = this.nextId()
    this.emitRequest(id, 'approval_request', { id, tool_call_id: toolCallId, action: name, description })
    return id
  }

  emitQuestionRequest(questions: readonly JsonRpcPayload[]): string {
    const id = this.nextId()
    this.emitRequest(id, 'question_request', { id, questions: [...questions] })
    return id
  }

  emitText(text: string): void {
    if (this.suppressingFunctionTag) { this.suppressBuffer += text; this.finishFunctionSuppressionIfClosed(); return }
    const start = text.indexOf('<function=')
    if (start >= 0) {
      const before = text.slice(0, start)
      if (before.trim()) this.emitEvent('text_part', { text: before })
      this.suppressingFunctionTag = true
      this.suppressBuffer = text.slice(start)
      this.finishFunctionSuppressionIfClosed()
      return
    }
    const stripped = text.trim()
    if (!stripped || (stripped.startsWith('{"name":') && stripped.includes('"arguments"'))) return
    this.emitEvent('text_part', { text })
  }

  emitSubagentSummary(eventType: string, data: SubagentSummaryData): boolean {
    if (!SUBAGENT_EVENTS.has(eventType)) return false
    const agentType = textField(data, 'agent_type', 'agentType')
    const agentName = textField(data, 'agent_name', 'agentName') || agentType || 'subagent'
    const taskId = textField(data, 'task_id', 'taskId')
    const shortId = taskId.length > 8 ? `${taskId.slice(0, 8)}…` : taskId
    const prefix = shortId ? `${agentName}#${shortId}` : agentName
    switch (eventType as SubagentSummaryEvent) {
      case 'agent_spawn':
        if (taskId && this.currentToolCallId) this.subagentParentTool.set(taskId, this.currentToolCallId)
        this.emitNotification({
          id: this.nextId(), category: 'subagent', type: eventType, severity: 'info', title: '',
          body: `${prefix} spawned (depth=${textField(data, 'depth') || '?'}): ${textField(data, 'prompt').slice(0, 140)}`,
        })
        this.emitSubagentStream(taskId, prefix, 'starting…')
        return true
      case 'agent_text':
      case 'agent_thinking':
        this.streamSubagentChunk(taskId, prefix, textField(data, 'text'), eventType === 'agent_text' ? 'text' : 'thinking')
        return true
      case 'agent_tool_start': {
        this.emitSubagentToolEvent(taskId, agentType, data, 'start')
        const first = isRecord(data.inputs) ? Object.values(data.inputs)[0] : undefined
        this.emitSubagentStream(taskId, prefix, `◐ ${textField(data, 'tool_name', 'toolName') || 'tool'}(${previewValue(first).slice(0, 80)})`)
        return true
      }
      case 'agent_tool_end': {
        this.emitSubagentToolEvent(taskId, agentType, data, 'end')
        const mark = typeof data.permitted === 'boolean' && !data.permitted ? '✗' : '✓'
        const dur = Math.round(numberField(data, 'duration_ms', 'durationMs'))
        this.emitSubagentStream(taskId, prefix, `${mark} ${textField(data, 'tool_name', 'toolName') || 'tool'} — ${dur}ms`)
        return true
      }
      case 'agent_done':
        this.subagentParentTool.delete(taskId); this.subagentToolIdFifo.delete(taskId)
        this.subagentBuffers.text.delete(taskId); this.subagentBuffers.thinking.delete(taskId)
        this.emitSubagentStream(taskId, prefix, '')
        return true
    }
  }

  emitSubagentToolEvent(taskId: string, agentType: string, data: SubagentSummaryData, kind: 'end' | 'start'): boolean {
    const parentToolCallId = this.subagentParentTool.get(taskId) || this.currentToolCallId
    const rawInnerId = textField(data, 'tool_call_id', 'toolCallId')
    let innerId = rawInnerId
    const ids = this.subagentToolIdFifo.get(taskId) ?? []
    if (kind === 'start') { innerId ||= this.generatedId('sub_'); ids.push(innerId); this.subagentToolIdFifo.set(taskId, ids) }
    else if (rawInnerId) { const idx = ids.indexOf(rawInnerId); if (idx >= 0) ids.splice(idx, 1) }
    else { innerId = ids.shift() ?? '' }
    if (!parentToolCallId || !innerId) return false
    const event = kind === 'start'
      ? { type: 'ToolCall', payload: { id: innerId, name: textField(data, 'tool_name', 'toolName'), arguments: tryJson(isRecord(data.inputs) ? data.inputs : {}) } }
      : { type: 'ToolResult', payload: { tool_call_id: innerId, return_value: data.result ? String(data.result) : '', display_blocks: [] } }
    this.emitEvent('subagent_event', { id: this.nextId(), parent_tool_call_id: parentToolCallId, agent_id: taskId, subagent_type: agentType, event })
    return true
  }

  private emitSubagentStream(taskId: string, label: string, body: string): void {
    this.emitNotification({ id: this.nextId(), category: 'subagent_stream', type: 'subagent_stream', severity: 'info', title: '', body, payload: { task_id: taskId, label } })
  }

  private finishFunctionSuppressionIfClosed(): void {
    const closeIdx = this.suppressBuffer.indexOf('</function>')
    if (closeIdx < 0) return
    const after = this.suppressBuffer.slice(closeIdx + 11)
    this.suppressingFunctionTag = false; this.suppressBuffer = ''
    if (after.trim()) this.emitEvent('text_part', { text: after })
  }

  private generatedId(prefix: string): string { const raw = this.nextId(); return prefix + (raw.replaceAll('-', '') || raw).slice(0, 12) }
  private nextId(): string { return requiredText(this.idFactory(), 'idFactory result') }

  private streamSubagentChunk(taskId: string, prefix: string, text: string, kind: 'text' | 'thinking'): void {
    if (!taskId || !text) return
    const buffers = this.subagentBuffers[kind]
    const cap = this.subagentPreviewChars * 2
    let merged = (buffers.get(taskId) ?? '') + text
    if (merged.length > cap) merged = merged.slice(-cap)
    buffers.set(taskId, merged)
    let tail = merged.replaceAll(/\s+/g, ' ').trim()
    if (!tail) return
    if (tail.length > this.subagentPreviewChars) tail = `…${tail.slice(-this.subagentPreviewChars)}`
    this.emitSubagentStream(taskId, kind === 'thinking' ? `${prefix} (thinking)` : prefix, tail)
  }
}

function strictJson(value: unknown, fallbackError: string): string {
  try {
    const serialized = JSON.stringify(value)
    if (serialized === undefined) throw new TypeError(fallbackError)
    return serialized
  } catch (error) { throw new WireEventSerializationError(error instanceof Error ? error.message : String(error)) }
}
const tryJson = (v: unknown): string => { try { return JSON.stringify(v) ?? '' } catch { return '' } }
const previewValue = (v: unknown): string => v === undefined || v === null ? ''
  : typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean' || typeof v === 'bigint' ? String(v) : tryJson(v)
const textField = (d: SubagentSummaryData, snake: string, camel?: string): string => {
  const v = d[snake] ?? (camel === undefined ? undefined : d[camel])
  return typeof v === 'string' ? v : v === undefined || v === null ? '' : String(v)
}
const numberField = (d: SubagentSummaryData, snake: string, camel: string): number => {
  const v = d[snake] ?? d[camel]
  return typeof v === 'number' && Number.isFinite(v) ? v : 0
}
const requiredText = (v: string, field: string): string => {
  if (typeof v !== 'string' || !v.trim()) throw new TypeError(`${field} must be a non-empty string`)
  return v.trim()
}
const wireEventName = (eventType: string, style: WireEventNameStyle): string => {
  const internal = toDaemonWireEventName(requiredText(eventType, 'eventType'))
  return style === 'kimi' ? toKimiWireEventName(internal) : internal
}
const isRecord = (v: unknown): v is JsonRpcPayload => typeof v === 'object' && v !== null && !Array.isArray(v)
