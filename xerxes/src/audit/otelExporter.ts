// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import {
  type AuditEvent, ErrorEvent, SkillUsedEvent, ToolCallAttemptEvent,
  ToolCallCompleteEvent, ToolCallFailureEvent, TurnEndEvent, TurnStartEvent,
} from './events.js'
import type { AuditCollector } from './collector.js'

export type OTelAttributeValue = boolean | number | string
export type OTelAttributes = Readonly<Record<string, OTelAttributeValue>>
export interface OTelSpan { addEvent(name: string, attributes?: OTelAttributes): void; end(): void; setAttribute(key: string, value: OTelAttributeValue): void }
export interface OTelTracer { startSpan(name: string, options?: Readonly<{ attributes?: OTelAttributes }>): OTelSpan }
export interface OTelCollectorOptions { readonly serviceName?: string; readonly tracer?: OTelTracer; readonly maxOpenTurns?: number; readonly maxFallbackEntries?: number }
export interface OTelFallbackEntry { readonly attributes: OTelAttributes; readonly name: string }

export class OTelCollector implements AuditCollector {
  static readonly DEFAULT_MAX_OPEN_TURNS = 1_000
  static readonly DEFAULT_MAX_FALLBACK_ENTRIES = 10_000

  private noopLog: OTelFallbackEntry[] = []
  private noopHead = 0
  private readonly openTurnSpans = new Map<string, OTelSpan>()
  private readonly maxOpenTurns: number
  private readonly maxFallbackEntries: number
  private evictedTurns = 0; private evictedFallbacks = 0
  readonly serviceName: string
  readonly tracer: OTelTracer | undefined

  constructor(options?: OTelCollectorOptions)
  constructor(serviceName?: string, tracer?: OTelTracer)
  constructor(opts: OTelCollectorOptions | string = {}, tracer?: OTelTracer) {
    if (typeof opts === 'string') {
      this.serviceName = opts; this.tracer = tracer
      this.maxOpenTurns = OTelCollector.DEFAULT_MAX_OPEN_TURNS
      this.maxFallbackEntries = OTelCollector.DEFAULT_MAX_FALLBACK_ENTRIES
    } else {
      this.serviceName = opts.serviceName ?? 'xerxes'; this.tracer = opts.tracer
      this.maxOpenTurns = boundedSize(opts.maxOpenTurns, OTelCollector.DEFAULT_MAX_OPEN_TURNS, 'maxOpenTurns')
      this.maxFallbackEntries = boundedSize(opts.maxFallbackEntries, OTelCollector.DEFAULT_MAX_FALLBACK_ENTRIES, 'maxFallbackEntries')
    }
  }

  emit(event: AuditEvent): void {
    try {
      if (event instanceof TurnStartEvent) { this.onTurnStart(event); return }
      if (event instanceof TurnEndEvent) { this.onTurnEnd(event); return }
      const name =
        event instanceof ToolCallAttemptEvent ? `tool.attempt:${event.toolName}`
        : event instanceof ToolCallCompleteEvent ? `tool.complete:${event.toolName}`
        : event instanceof ToolCallFailureEvent ? `tool.failure:${event.toolName}`
        : event instanceof SkillUsedEvent ? `skill.used:${event.skillName}`
        : event instanceof ErrorEvent ? `error:${event.errorType}`
        : event.eventType
      this.recordEvent(name, event)
    } catch { this.recordFallback('audit.export_error', cleanOtelAttributes(event.toRecord())) }
  }

  flush(): void {
    for (const span of this.openTurnSpans.values()) try { span.end() } catch { /* best effort */ }
    this.openTurnSpans.clear()
  }

  get hasOtel(): boolean { return this.tracer !== undefined }
  get fallbackLog(): OTelFallbackEntry[] { return this.noopLog.slice(this.noopHead).map(e => ({ name: e.name, attributes: { ...e.attributes } })) }
  get openTurnCount(): number { return this.openTurnSpans.size }
  get evictedTurnCount(): number { return this.evictedTurns }
  get evictedFallbackCount(): number { return this.evictedFallbacks }

  private onTurnStart(event: TurnStartEvent): void {
    const attributes = cleanOtelAttributes({
      'xerxes.turn_id': event.turnId, 'xerxes.agent_id': event.agentId, 'xerxes.session_id': event.sessionId,
      'xerxes.prompt_preview': event.promptPreview, 'service.name': this.serviceName,
    })
    if (this.tracer === undefined || event.turnId === undefined) { this.recordFallback('turn', attributes); return }
    const existing = this.openTurnSpans.get(event.turnId)
    if (existing !== undefined) { this.openTurnSpans.delete(event.turnId); try { existing.end() } catch { /* ignore */ } }
    while (this.openTurnSpans.size >= this.maxOpenTurns) {
      const oldest = this.openTurnSpans.keys().next().value
      if (oldest === undefined) break
      const stale = this.openTurnSpans.get(oldest)
      this.openTurnSpans.delete(oldest); this.evictedTurns += 1
      try { stale?.end() } catch { /* ignore */ }
    }
    this.openTurnSpans.set(event.turnId, this.tracer.startSpan('xerxes.turn', { attributes }))
  }

  private onTurnEnd(event: TurnEndEvent): void {
    if (event.turnId === undefined) return
    const span = this.openTurnSpans.get(event.turnId)
    if (span === undefined) return
    this.openTurnSpans.delete(event.turnId)
    try { span.setAttribute('xerxes.function_calls_count', event.functionCallsCount); span.end() } catch { /* ignore */ }
  }

  private recordEvent(name: string, event: AuditEvent): void {
    const attributes = cleanOtelAttributes(event.toRecord())
    const turnSpan = event.turnId === undefined ? undefined : this.openTurnSpans.get(event.turnId)
    if (this.tracer !== undefined && turnSpan !== undefined) { turnSpan.addEvent(name, attributes); return }
    if (this.tracer === undefined) { this.recordFallback(name, attributes); return }
    const span = this.tracer.startSpan(name, { attributes })
    try { /* attributes carried on span */ } finally { span.end() }
  }

  private recordFallback(name: string, attributes: OTelAttributes): void {
    this.noopLog.push({ name, attributes: { ...attributes } })
    const overflow = (this.noopLog.length - this.noopHead) - this.maxFallbackEntries
    if (overflow > 0) {
      this.noopHead += overflow; this.evictedFallbacks += overflow
      if (this.noopHead >= 64 && this.noopHead * 2 >= this.noopLog.length) { this.noopLog = this.noopLog.slice(this.noopHead); this.noopHead = 0 }
    }
  }
}

function boundedSize(value: number | undefined, fallback: number, name: string): number {
  if (value === undefined) return fallback
  if (!Number.isInteger(value) || value <= 0) throw new Error(`OTelCollector ${name} must be a positive integer`)
  return value
}

export function cleanOtelAttributes(values: Readonly<Record<string, unknown>>): OTelAttributes {
  const attributes: Record<string, OTelAttributeValue> = {}
  for (const [key, value] of Object.entries(values)) {
    if (value === undefined || value === null) continue
    if (typeof value === 'string' || typeof value === 'boolean') attributes[key] = value
    else if (typeof value === 'number') attributes[key] = Number.isFinite(value) ? value : String(value)
    else if (value instanceof Date) attributes[key] = value.toISOString()
    else {
      let rendered: string | undefined
      try { rendered = JSON.stringify(value) } catch { /* fall through */ }
      attributes[key] = (rendered ?? String(value)).slice(0, 200)
    }
  }
  return attributes
}
