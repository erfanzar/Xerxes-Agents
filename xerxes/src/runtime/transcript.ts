// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export interface TranscriptEntryOptions {
  readonly content: string; readonly metadata?: Readonly<Record<string, unknown>>
  readonly role: string; readonly timestamp?: string
}
export interface TranscriptStoreOptions { readonly now?: () => Date }

export class TranscriptEntry {
  readonly content: string; readonly metadata: Readonly<Record<string, unknown>>; readonly role: string; readonly timestamp: string

  constructor(options: TranscriptEntryOptions) {
    this.role = textVal(options.role, 'role')
    this.content = textVal(options.content, 'content')
    this.timestamp = timestampVal(options.timestamp ?? new Date().toISOString())
    this.metadata = freezeRecord(options.metadata ?? {})
    Object.freeze(this)
  }
}

export class TranscriptStore {
  private readonly clock: () => Date
  private readonly ledger: TranscriptEntry[] = []
  private persisted = false

  constructor(options: TranscriptStoreOptions = {}) { this.clock = options.now ?? (() => new Date()) }
  get entries(): readonly TranscriptEntry[] { return this.ledger.map(copyEntry) }
  get flushed(): boolean { return this.persisted }
  get turnCount(): number { return this.ledger.filter(e => e.role === 'user').length }
  get messageCount(): number { return this.ledger.length }

  append(role: string, content: string, metadata: Readonly<Record<string, unknown>> = {}): void {
    const now = this.clock()
    if (!(now instanceof Date) || Number.isNaN(now.valueOf())) throw new RangeError('now must return a valid Date')
    this.ledger.push(new TranscriptEntry({ role, content, metadata, timestamp: now.toISOString() }))
    this.persisted = false
  }

  appendEntry(entry: TranscriptEntry): void {
    if (!(entry instanceof TranscriptEntry)) throw new TypeError('entry must be a TranscriptEntry')
    this.ledger.push(copyEntry(entry))
    this.persisted = false
  }

  replay(): readonly TranscriptEntry[] { return Object.freeze(this.ledger.map(copyEntry)) }
  toMessages(): ReadonlyArray<Readonly<Record<string, unknown>>> { return this.ledger.map(e => Object.freeze({ ...freezeRecord(e.metadata), role: e.role, content: e.content })) }
  toRecords(): ReadonlyArray<Readonly<Record<string, unknown>>> { return this.ledger.map(e => Object.freeze({ ...freezeRecord(e.metadata), role: e.role, content: e.content, timestamp: e.timestamp })) }
  flush(): void { this.persisted = true }
  clear(): void { this.ledger.length = 0; this.persisted = false }

  asMarkdown(): string {
    return [
      '# Transcript', '', `Messages: ${this.messageCount}`, '',
      ...this.ledger.map(e => `- **${e.role}**: ${e.content.length > 200 ? `${e.content.slice(0, 200)}...` : e.content}`),
    ].join('\n')
  }
}

const copyEntry = (e: TranscriptEntry): TranscriptEntry => new TranscriptEntry({ role: e.role, content: e.content, timestamp: e.timestamp, metadata: e.metadata })
const textVal = (v: unknown, name: string): string => { if (typeof v !== 'string') throw new TypeError(`${name} must be a string`); return v }
const timestampVal = (v: unknown): string => { if (typeof v !== 'string' || Number.isNaN(new Date(v).valueOf())) throw new RangeError('timestamp must be a valid ISO timestamp'); return v }
function freezeRecord(r: Readonly<Record<string, unknown>>): Readonly<Record<string, unknown>> {
  const copy: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(r)) copy[k] = freezeVal(v)
  return Object.freeze(copy)
}
const freezeVal = (v: unknown): unknown =>
  Array.isArray(v) ? Object.freeze(v.map(freezeVal)) : v instanceof Date ? v.toISOString() : v && typeof v === 'object' ? freezeRecord(v as Record<string, unknown>) : v
