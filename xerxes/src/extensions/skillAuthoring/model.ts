// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type ToolArguments = Readonly<Record<string, unknown>>

export interface ToolCallEvent {
  readonly arguments: ToolArguments; readonly durationMs: number; readonly errorMessage?: string
  readonly errorType?: string; readonly retryOf?: number; readonly status: string; readonly timestamp: number; readonly toolName: string
}

export interface ToolCallInput {
  readonly arguments?: ToolArguments; readonly durationMs?: number; readonly errorMessage?: string
  readonly errorType?: string; readonly status?: string; readonly toolName: string
}

export interface SkillCandidateOptions {
  readonly agentId?: string; readonly completedAt?: number; readonly events?: readonly ToolCallEvent[]
  readonly finalResponse?: string; readonly turnId?: string; readonly userPrompt?: string
}

export interface ToolSequenceTrackerOptions { readonly now?: () => number; readonly monotonicNow?: () => number }

const copyEvent = (e: ToolCallEvent): ToolCallEvent => Object.freeze({
  toolName: e.toolName, arguments: Object.freeze({ ...e.arguments }), status: e.status, durationMs: e.durationMs, timestamp: e.timestamp,
  ...(e.errorType === undefined ? {} : { errorType: e.errorType }),
  ...(e.errorMessage === undefined ? {} : { errorMessage: e.errorMessage }),
  ...(e.retryOf === undefined ? {} : { retryOf: e.retryOf }),
})

function stableValueKey(value: unknown, ancestors = new Set<object>()): string {
  if (value === null) return 'null'
  if (typeof value === 'boolean' || typeof value === 'number' || typeof value === 'string') return `${typeof value}:${JSON.stringify(value)}`
  if (value === undefined) return 'undefined'
  if (typeof value !== 'object') return `${typeof value}:${String(value)}`
  if (ancestors.has(value)) throw new TypeError('tool call arguments must not contain circular values')
  ancestors.add(value)
  try {
    if (Array.isArray(value)) return `[${value.map(item => stableValueKey(item, ancestors)).join(',')}]`
    const rec = value as Record<string, unknown>
    return `{${Object.keys(rec).sort().map(k => `${JSON.stringify(k)}:${stableValueKey(rec[k], ancestors)}`).join(',')}}`
  } finally { ancestors.delete(value) }
}

export class SkillCandidate {
  readonly agentId: string | undefined; readonly completedAt: number; readonly events: readonly ToolCallEvent[]
  readonly finalResponse: string; readonly turnId: string | undefined; readonly userPrompt: string

  constructor(options: SkillCandidateOptions = {}) {
    this.agentId = options.agentId; this.completedAt = options.completedAt ?? Date.now()
    this.events = Object.freeze((options.events ?? []).map(copyEvent))
    this.finalResponse = options.finalResponse ?? ''; this.turnId = options.turnId; this.userPrompt = options.userPrompt ?? ''
  }

  get retries(): number { return this.events.filter(e => e.retryOf !== undefined).length }
  get successfulEvents(): readonly ToolCallEvent[] { return this.events.filter(e => e.status === 'success') }
  get totalDurationMs(): number { return this.events.reduce((sum, e) => sum + e.durationMs, 0) }
  get uniqueTools(): readonly string[] { return [...new Set(this.events.map(e => e.toolName))] }
  signature(): string { return this.events.map(e => e.toolName).join('>') }
}

export class ToolSequenceTracker {
  private agentId: string | undefined; private callStartedAt: number | undefined
  private readonly events: ToolCallEvent[] = []; private readonly now: () => number; private readonly monotonicNow: () => number
  private readonly signatures = new Map<string, number>(); private turnId: string | undefined; private userPrompt = ''

  constructor(options: ToolSequenceTrackerOptions = {}) {
    this.now = options.now ?? Date.now
    this.monotonicNow = options.monotonicNow ?? (() => performance.now())
  }

  get callCount(): number { return this.events.length }
  get observedEvents(): readonly ToolCallEvent[] { return this.events.map(copyEvent) }
  markCallStart(): void { this.callStartedAt = this.monotonicNow() }

  beginTurn(options: { readonly agentId?: string; readonly turnId?: string; readonly userPrompt?: string } = {}): void {
    this.events.length = 0; this.signatures.clear()
    this.agentId = options.agentId; this.turnId = options.turnId; this.userPrompt = options.userPrompt ?? ''; this.callStartedAt = undefined
  }

  recordCall(input: ToolCallInput): ToolCallEvent {
    const toolName = input.toolName.trim()
    if (!toolName) throw new TypeError('toolName must not be empty')
    const args = Object.freeze({ ...(input.arguments ?? {}) })
    const sig = `${toolName}::${stableValueKey(args)}`
    const retryOf = this.signatures.get(sig)
    this.signatures.set(sig, this.events.length)
    let durationMs = 0
    if (input.durationMs !== undefined) {
      if (!Number.isFinite(input.durationMs) || input.durationMs < 0) throw new RangeError('durationMs must be a finite non-negative number')
      durationMs = input.durationMs
    } else if (this.callStartedAt !== undefined) {
      durationMs = Math.max(0, this.monotonicNow() - this.callStartedAt); this.callStartedAt = undefined
    }
    const event: ToolCallEvent = Object.freeze({
      toolName, arguments: args, status: input.status ?? 'success', durationMs, timestamp: this.now(),
      ...(input.errorType === undefined ? {} : { errorType: input.errorType }),
      ...(input.errorMessage === undefined ? {} : { errorMessage: input.errorMessage }),
      ...(retryOf === undefined ? {} : { retryOf }),
    })
    this.events.push(event)
    return copyEvent(event)
  }

  endTurn(finalResponse = ''): SkillCandidate {
    const candidate = new SkillCandidate({
      ...(this.agentId === undefined ? {} : { agentId: this.agentId }),
      ...(this.turnId === undefined ? {} : { turnId: this.turnId }),
      userPrompt: this.userPrompt, finalResponse, events: this.events, completedAt: this.now(),
    })
    this.beginTurn()
    return candidate
  }
}
