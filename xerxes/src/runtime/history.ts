// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export interface HistoryEventOptions {
  readonly detail?: string; readonly kind: string; readonly metadata?: Readonly<Record<string, unknown>>
  readonly timestamp?: string; readonly title: string
}
export interface HistoryLogOptions { readonly now?: () => Date }

export class HistoryEvent {
  readonly detail: string; readonly kind: string; readonly metadata: Readonly<Record<string, unknown>>
  readonly timestamp: string; readonly title: string

  constructor(options: HistoryEventOptions) {
    this.kind = textVal(options.kind, 'kind')
    this.title = textVal(options.title, 'title')
    this.detail = textVal(options.detail ?? '', 'detail')
    this.timestamp = timestampVal(options.timestamp ?? new Date().toISOString())
    this.metadata = freezeRecord(options.metadata ?? {})
    Object.freeze(this)
  }

  toRecord(): Readonly<Record<string, unknown>> {
    return Object.freeze({ kind: this.kind, title: this.title, detail: this.detail, timestamp: this.timestamp, ...freezeRecord(this.metadata) })
  }
}

export class HistoryLog {
  private readonly clock: () => Date
  private readonly ledger: HistoryEvent[] = []

  constructor(options: HistoryLogOptions = {}) { this.clock = options.now ?? (() => new Date()) }
  get events(): readonly HistoryEvent[] { return this.ledger.map(copyEvent) }
  get eventCount(): number { return this.ledger.length }

  add(kind: string, title: string, detail = '', metadata: Readonly<Record<string, unknown>> = {}): HistoryEvent {
    const now = this.clock()
    if (!(now instanceof Date) || Number.isNaN(now.valueOf())) throw new RangeError('now must return a valid Date')
    const event = new HistoryEvent({ kind, title, detail, metadata, timestamp: now.toISOString() })
    this.ledger.push(event)
    return copyEvent(event)
  }

  addToolCall(name: string, resultPreview = '', durationMs = 0): HistoryEvent { return this.add('tool_call', name, resultPreview.slice(0, 200), { duration_ms: durationMs }) }
  addError(message: string, source = ''): HistoryEvent { return this.add('error', message, source) }
  addTurn(model: string, inputTokens = 0, outputTokens = 0): HistoryEvent { return this.add('turn', `Turn completed (${model})`, `in=${inputTokens}, out=${outputTokens}`, { model, in_tokens: inputTokens, out_tokens: outputTokens }) }
  addPermission(toolName: string, granted: boolean): HistoryEvent { const s = granted ? 'granted' : 'denied'; return this.add(`permission_${s}`, `${toolName}: ${s}`) }
  filterByKind(kind: string): HistoryEvent[] { return this.ledger.filter(e => e.kind === kind).map(copyEvent) }

  last(count = 10): HistoryEvent[] {
    if (!Number.isInteger(count)) throw new RangeError('count must be an integer')
    return this.ledger.slice(-Math.max(0, count)).map(copyEvent)
  }

  clear(): void { this.ledger.length = 0 }

  asMarkdown(): string {
    return ['# Session History', '', `Events: ${this.eventCount}`, '', ...this.ledger.map(e => `- [${e.timestamp.slice(0, 19)}] **${e.kind}**: ${e.title}${e.detail ? ` — ${e.detail}` : ''}`)].join('\n')
  }

  asDicts(): ReadonlyArray<Readonly<Record<string, unknown>>> { return this.ledger.map(e => e.toRecord()) }
}

const copyEvent = (e: HistoryEvent): HistoryEvent => new HistoryEvent({ kind: e.kind, title: e.title, detail: e.detail, timestamp: e.timestamp, metadata: e.metadata })
const textVal = (v: unknown, name: string): string => { if (typeof v !== 'string') throw new TypeError(`${name} must be a string`); return v }
const timestampVal = (v: unknown): string => { if (typeof v !== 'string' || Number.isNaN(new Date(v).valueOf())) throw new RangeError('timestamp must be a valid ISO timestamp'); return v }
function freezeRecord(r: Readonly<Record<string, unknown>>): Readonly<Record<string, unknown>> {
  const copy: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(r)) copy[k] = freezeVal(v)
  return Object.freeze(copy)
}
const freezeVal = (v: unknown): unknown =>
  Array.isArray(v) ? Object.freeze(v.map(freezeVal)) : v instanceof Date ? v.toISOString() : v && typeof v === 'object' ? freezeRecord(v as Record<string, unknown>) : v
